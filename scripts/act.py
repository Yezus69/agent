import argparse
import collections
import json
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.one import NA, STICK, Health
from couch.agent.world import NSC, World
from learn import COIN, STAR
from one import BUTTONS, CORE, NB, NOPAD, Archive, Scalars, Senses, Telem, ignored, jsonl, pads, unstick

POLICY = ("enc.", "inp.", "gru.", "gn.", "prior.", "post.", "actor.")


class Rows:
    def __init__(self, out, name, n, chunk, hold):
        self.out, self.name, self.n, self.chunk, self.hold, self.q, self.t0, self.late, self.threads = Path(out), name, n, chunk, hold, collections.deque(), 0, 0, []
        self.out.mkdir(parents=True, exist_ok=True)

    def add(self, t, tok, sc, act, first):
        if not self.q:
            self.t0 = t
        self.q.append({"tok": tok, "sc": sc.astype(np.float16), "act": act.astype(np.uint8), "first": np.asarray(first, bool).copy(), "reward": np.zeros(self.n, np.float32), "cont": np.ones(self.n, bool)})
        if len(self.q) >= self.chunk + self.hold:
            self.flush(self.chunk)

    def stamp(self, tick, body, reward=0.0, end=False, first=False):
        i = int(tick) - self.t0
        if not 0 <= i < len(self.q):
            self.late += 1
            return False
        r = self.q[i]
        r["reward"][body] += reward
        r["cont"][body] &= not end
        r["first"][body] |= first
        return True

    def flush(self, k):
        rows, t0 = [self.q.popleft() for _ in range(min(k, len(self.q)))], self.t0
        self.t0 += len(rows)
        if not rows or not self.name:
            return
        th = threading.Thread(target=self.write, args=(rows, t0), daemon=True)
        th.start()
        self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def write(self, rows, t0):
        tmp = self.out / f"{self.name}_{t0:09d}.part"
        with open(tmp, "wb") as f:
            np.savez(f, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        tmp.rename(self.out / f"{self.name}_{t0:09d}.npz")

    def close(self):
        while self.q:
            self.flush(self.chunk)
        for th in self.threads:
            th.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pool", default="", help="the learner's directory: policy.pt is read from it and played ticks are written to its chunks/")
    ap.add_argument("--frozen", default="", help="play these weights and write nothing for the learner (a frozen read)")
    ap.add_argument("--name", default="a0")
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--saves", default="")
    ap.add_argument("--restart-every", type=float, default=60.0)
    ap.add_argument("--stuck", type=int, default=250)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--hold", type=int, default=600, help="ticks kept back before they are written, so a death or a star read later is stamped on the tick it happened")
    ap.add_argument("--archive", type=int, default=0)
    ap.add_argument("--rt", type=int, default=0)
    ap.add_argument("--reader", default=str(CORE / "senses" / "reader.pt"))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run, n, dev = Path(a.run), a.envs, torch.device(a.device)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    json.dump(vars(a), open(run / "config.json", "w"), indent=1)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    gpus = tuple(int(g) for g in a.gpus.split(","))
    if a.rt:
        from couch.adapter.sm64_rt import RtFleet
        env = RtFleet(n, Path(a.saves) if a.saves else run / "sims", a.seed, gpus=gpus, buttons=BUTTONS)
    else:
        from couch.adapter.fleet import make
        env = make(n, Path(a.saves) if a.saves else run / "sims", a.seed, shards=min(8, n), buttons=BUTTONS, gpus=gpus, restart_every=round(a.restart_every * 600))
    from couch.agent.hud import Ledger
    senses, health, counters, scal, telem = Senses(n, dev, a.reader), Health().to(dev).eval(), Ledger(n), Scalars(n), Telem(run)
    health.load_state_dict({"gate": torch.zeros(())} | dict(torch.load(CORE / "senses" / "health.pt", map_location=dev, weights_only=False)["health"]))
    archive = Archive(run) if a.archive else None
    src, world, mark, step = Path(a.frozen) if a.frozen else Path(a.pool) / "policy.pt", None, None, -1

    def reload():
        nonlocal world, mark, step
        if not src.exists() or src.stat().st_mtime_ns == mark:
            return
        try:
            st = torch.load(src, map_location=dev, weights_only=False)
        except Exception:
            return
        if world is None:
            world = World(st["size"]).to(dev).eval()
        world.load_state_dict({k: v for k, v in st["world"].items() if k.startswith(POLICY)}, strict=False)
        mark, step = src.stat().st_mtime_ns, int(st["step"])

    reload()
    if world is None:
        world = World("M").to(dev).eval()
    rows = Rows(Path(a.pool) / "chunks" if a.pool and not a.frozen else run, "" if a.frozen else a.name, n, a.chunk, a.hold)
    state, prev = world.initial(n, dev), torch.zeros(n, NA, device=dev)
    lid, start, fresh, blind = np.zeros(n, int), np.zeros(n, int), np.ones(n, bool), np.zeros(n, int)
    acc, secs, t, t_wall, last = collections.Counter(), collections.Counter(), 0, time.time(), time.time()

    def end(i, why):
        jsonl(run / "lives.jsonl", {"body": int(i), "life": int(lid[i]), "start": int(start[i]), "end": int(t), "why": why})
        lid[i], start[i] = lid[i] + 1, t

    frames = env.step(pads(np.tile(NOPAD, (n, 1)), n))
    try:
        while time.time() - t_wall < a.minutes * 60 and not (run / "STOP").exists():
            c0 = time.perf_counter()
            first = np.asarray(env.dones(), bool)
            tok, lives_seen, dark, events = senses(t, frames, first)
            tok = tok.to(torch.int8)
            sc = scal.step(t, first, dark, health.read(tok).cpu().numpy(), lives_seen, counters, start)[:, :NSC]
            for i in np.flatnonzero(first if t else np.zeros(n, bool)):
                end(i, "restart")
            c1 = time.perf_counter()
            with torch.autocast("cuda", torch.bfloat16):
                act, state = world.act(tok, torch.as_tensor(sc, device=dev), prev, torch.as_tensor(first | fresh, device=dev), state, gen)
            pad = np.concatenate([act[:, :STICK].argmax(-1, keepdim=True).cpu().numpy(), act[:, STICK:].cpu().numpy()], 1).astype(np.uint8)
            rows.add(t, tok.cpu().numpy(), sc, pad, first | fresh)
            fresh[:] = False
            for e in events:
                if ignored(e, start, t) or e["kind"] != "death":
                    acc["ignored"] += e["kind"] == "death"
                    continue
                rows.stamp(e["a"] - 1, e["body"], end=True)
                rows.stamp(e["a"], e["body"], first=True)
                acc["death"] += 1
                end(e["body"], "death")
                jsonl(run / "events.jsonl", {"kind": "death", "tick": int(t), "body": int(e["body"]), "a": int(e["a"]), "b": int(e["b"])})
            rd = senses.read
            for i, tick, kind, c_ in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                rows.stamp(tick, int(i), reward=COIN * c_ if kind == "coin" else STAR)
                acc[kind] += c_
                if kind == "star":
                    jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(counters.star_ref[i])})
            blind, stuck = unstick(blind, lives_seen, first, a.stuck)
            if stuck.any():
                env.restart(stuck)
                acc["stuck"] += int(stuck.sum())
            if archive is not None:
                archive.add(t, frames, pad, lives_seen, first)
            c2 = time.perf_counter()
            frames = env.step(pads(pad, n))
            telem.add(t, env.telem())
            prev = act
            c3 = time.perf_counter()
            secs["sense"], secs["think"], secs["env"] = secs["sense"] + c1 - c0, secs["think"] + c2 - c1, secs["env"] + c3 - c2
            acc["ticks"] += 1
            acc["press"] = acc["press"] + pad[:, 1:].sum(0) if "press" in acc else pad[:, 1:].sum(0).astype(np.int64)
            acc["still"] += int((pad[:, 0] == 12).sum())
            t += 1
            if t % 50 == 0 and not a.frozen:
                reload()
            if time.time() - last >= 60:
                k = max(acc["ticks"], 1)
                print(json.dumps({"minutes": round((time.time() - t_wall) / 60, 1), "tick": t, "weights_step": step, "ms_per_tick": {q: round(1000 * v / k, 1) for q, v in secs.items()}, "death": acc["death"], "coin": acc["coin"], "star": acc["star"],
                                  "stuck": acc["stuck"], "late_stamps": rows.late, "stick_still": round(acc["still"] / (k * n), 3), "press": dict(zip(BUTTONS[:NB], (acc["press"] / (k * n)).round(3).tolist()))}), flush=True)
                acc, secs, last = collections.Counter(), collections.Counter(), time.time()
    finally:
        rows.close()
        telem.flush()
        if archive is not None:
            archive.close()
        env.close()


if __name__ == "__main__":
    main()
