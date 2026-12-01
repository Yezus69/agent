import argparse
import importlib
import importlib.util
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch.adapter.base import CELLS, STICK
from couch.brain.perception import Eye

NEUTRAL = STICK["center"]
ARRAYS = ("X", "D", "S", "pad", "prev", "first", "fresh", "stream")


def load_module(spec):
    if spec.endswith(".py"):
        s = importlib.util.spec_from_file_location(Path(spec).stem, spec)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return m
    return importlib.import_module(spec)


def log(f, **kw):
    line = json.dumps({"time": round(time.time(), 1), **kw})
    print(line, flush=True)
    if f is not None:
        with open(f, "a") as fh:
            fh.write(line + "\n")


class Babble:
    def __init__(self, n, nb, hold, dev, seed):
        self.n, self.nb, self.p, self.dev = n, nb, 1.0 / hold, dev
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.pad = torch.zeros(n, 1 + nb, dtype=torch.long, device=dev)

    def __call__(self, first):
        r = lambda *s: torch.rand(*s, generator=self.g, device=self.dev)
        fresh = first | (r(self.n) < self.p)
        new = torch.cat([torch.randint(0, CELLS, (self.n, 1), generator=self.g, device=self.dev), (r(self.n, self.nb) < 1.0 / self.nb).long()], 1)
        self.pad = torch.where(fresh[:, None], new, self.pad)
        return self.pad, fresh


def write_shard(out, name, cpu, meta):
    for k, v in cpu.items():
        np.save(out / f"{name}_{k}.npy", v)
    (out / f"{name}.ok").write_text(json.dumps(meta))


def actor(a):
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stop = Path(a.stop) if a.stop else out / "STOP"
    B, N, k, nb = a.worlds, a.shard_ticks, a.still_every, a.n_buttons
    sim = load_module(a.sim).make(B, str(dev), a.seed, bindings=a.bindings, episodes=a.episodes, hw=a.hw, n_buttons=nb)
    eye = Eye(dev, n_streams=B, graph=False, chunk=a.chunk, n0=a.n0, seed=a.eye_seed)
    if a.eye_from:
        eye.load_state_dict(torch.load(a.eye_from, map_location=dev))
    eye.feed_prior[:] = bool(a.feed_prior)
    bab = Babble(B, nb, a.hold, dev, a.seed + 1)
    z = lambda *s, dt=torch.float16: torch.zeros(B, *s, dtype=dt, device=dev)
    buf = {"X": z(N, 64, 256), "D": z(N, 16, 256), "S": z(N // k, 64, 256), "pad": z(N, 1 + nb, dt=torch.int8),
           "prev": z(N, 1 + nb, dt=torch.int8), "first": z(N, dt=torch.bool), "fresh": z(N, dt=torch.bool), "stream": z(N, dt=torch.long)}
    neutral = torch.zeros(B, 1 + nb, dtype=torch.long, device=dev)
    neutral[:, 0] = NEUTRAL
    last, sid, next_id = neutral.clone(), torch.zeros(B, dtype=torch.long, device=dev), a.id_base
    shard = len(list(out.glob(f"a{a.actor}_*.ok")))
    q = queue.Queue(maxsize=2)
    w = threading.Thread(target=lambda: [write_shard(*job) for job in iter(q.get, None)], daemon=True)
    w.start()
    meta = {"sim": sim.label, "bindings": a.bindings, "episodes": a.episodes, "hold": a.hold, "still_every": k, "shard_ticks": N,
            "worlds": B, "chunk": a.chunk, "seed": a.seed, "feed_prior": bool(a.feed_prior), "n0": a.n0, "eye_seed": a.eye_seed, "hw": a.hw, "n_buttons": nb}
    (out / f"actor{a.actor}_{a.seed}.json").write_text(json.dumps({**meta, "args": vars(a)}))
    frames, first = sim.reset()
    t0 = tl = time.time()
    ticks, t = 0, 0
    while not stop.exists() and (t > 0 or a.minutes <= 0 or time.time() - t0 < 60 * a.minutes) and (a.shards <= 0 or shard < a.shards):
        n_new = int(first.sum())
        if n_new:
            sid[first] = next_id + torch.arange(n_new, device=dev)
            next_id += n_new
        X, D = eye.step(frames, new=first)
        if t % k == 0:
            buf["S"][:, t // k] = eye.still(frames).half()
        pad, fresh = bab(first)
        prev = torch.where(first[:, None], neutral, last)
        for key, v in (("X", X), ("D", D), ("pad", pad), ("prev", prev), ("first", first), ("fresh", fresh), ("stream", sid)):
            buf[key][:, t] = v.to(buf[key].dtype)
        frames, first = sim.step(pad)
        last = pad
        t += 1
        if t == N:
            ticks += B * N
            cpu = {key: v.cpu().numpy() for key, v in buf.items()}
            m = {**meta, "shard": shard, "actor": a.actor, "ticks": B * N, "episodes": int(np.unique(cpu["stream"]).size),
                 "fresh_frac": float(cpu["fresh"].mean()), "wall": time.time()}
            q.put((out, f"a{a.actor}_{shard:06d}", cpu, m))
            torch.save(eye.state_dict(), out / f"eye_a{a.actor}.pt")
            now = time.time()
            log(out / f"actor{a.actor}.jsonl", shard=shard, ticks=ticks, episodes_started=next_id - a.id_base,
                ticks_per_s=round(B * N / (now - tl), 1), minutes=round((now - t0) / 60, 2))
            shard, t, tl = shard + 1, 0, now
    q.put(None)
    w.join()
    torch.save(eye.state_dict(), out / f"eye_a{a.actor}.pt")
    (out / f"ACTOR{a.actor}_DONE_{a.seed}").write_text(json.dumps({"ticks": ticks, "episodes_started": next_id - a.id_base}))


def shards(dirs):
    rows = [(json.loads(p.read_text()), p.parent, p.name[:-3]) for d in dirs for p in Path(d).glob("*.ok")]
    return [(d, n, m) for m, d, n in sorted(rows, key=lambda r: r[0]["wall"])]


class Replay:
    def __init__(self, dirs, slots, dev, seed):
        self.dirs, self.K, self.dev = [Path(d) for d in dirs], slots, dev
        self.rng = np.random.default_rng(seed)
        self.buf, self.keys, self.sid, self.uids, self.next = None, [], [], [], 0
        self.loaded, self.eps, self.ticks_seen, self.uid, self.job, self.ready = set(), set(), 0, 0, None, None
        while len(self.keys) < self.K and self._prepare():
            self._load()

    def _prepare(self):
        idx = shards(self.dirs)
        pool = [(d, n) for d, n, _ in idx if (d, n) not in self.loaded] or [(d, n) for d, n, _ in idx if (d, n) not in self.keys]
        if not pool:
            return False
        d, n = pool[self.rng.integers(len(pool))]
        self.ready = ((d, n), {k: np.load(d / f"{n}_{k}.npy") for k in ARRAYS})
        return True

    def _load(self):
        key, cpu = self.ready
        self.ready = None
        if self.buf is None:
            self.buf = {k: torch.empty((self.K, *v.shape), dtype=torch.from_numpy(v).dtype, device=self.dev) for k, v in cpu.items()}
        if len(self.keys) < self.K:
            i = len(self.keys)
            self.keys.append(key), self.sid.append(None), self.uids.append(0)
        else:
            i, self.next = self.next, (self.next + 1) % self.K
        for k, v in cpu.items():
            self.buf[k][i].copy_(torch.from_numpy(v))
        self.keys[i], self.sid[i], self.uids[i] = key, cpu["stream"], self.uid
        self.uid += 1
        if key not in self.loaded:
            self.loaded.add(key)
            self.ticks_seen += cpu["stream"].size
            self.eps.update(np.unique(cpu["stream"]).tolist())

    def swap(self):
        if self.job is not None and not self.job.is_alive() and self.ready is not None:
            self._load()
            self.job = None
        if self.job is not None and not self.job.is_alive():
            self.job = None  # the last _prepare found no shard to load (every shard resident): look again
        if self.job is None:
            self.job = threading.Thread(target=self._prepare, daemon=True)
            self.job.start()

    def sample(self, G, S, T, P, L, rng=None):
        rng = self.rng if rng is None else rng
        Bw, N = self.sid[0].shape
        k = N // self.buf["S"].shape[2]
        r = (1.0 - 1.0 / L) ** k
        si, wi, s0, pi, pw, pa, pp, pe = [], [], [], [], [], [], [], []
        for _ in range(G):
            i, w, u = rng.integers(len(self.keys)), rng.integers(Bw), rng.integers(N)
            row = self.sid[i][w]
            m = np.flatnonzero(row == row[u])
            a, b = int(m[0]), int(m[-1])
            si += [i] * S
            wi += [w] * S
            s0.append(np.clip(rng.integers(a, b + 1, size=S) - rng.integers(T, size=S), 0, N - T))
            st = np.arange(-(-a // k) * k, b + 1, k)
            if st.size >= 2:
                ia = rng.integers(st.size - 1, size=P)
                j = ia + 1 + np.floor(np.log(1 - rng.random(P) * (1 - r ** (st.size - 1 - ia))) / np.log(r)).astype(int)
                pi += [i] * P
                pw += [w] * P
                pa.append(st[ia])
                pp.append(st[np.minimum(j, st.size - 1)])
                pe += [int(row[u])] * P
        tt = lambda x: torch.as_tensor(np.asarray(x), device=self.dev)
        I, W, t = tt(si)[:, None], tt(wi)[:, None], tt(np.concatenate(s0)[:, None] + np.arange(T))
        g = lambda key: self.buf[key][I, W, t]
        still = t % k == 0
        batch = {"X": g("X"), "D": g("D"), "pad": g("pad").long(), "prev": g("prev").long(), "fresh": g("fresh"), "stream": g("stream"),
                 "Xs": self.buf["S"][I, W, t // k] * still[..., None, None], "still": still}
        if pi:
            I, W, ta, tp = tt(pi), tt(pw), tt(np.concatenate(pa)), tt(np.concatenate(pp))
            uid = tt(self.uids)[I] * 10 ** 9 + W * 10 ** 5
            batch.update(pa=self.buf["S"][I, W, ta // k], pp=self.buf["S"][I, W, tp // k], pdt=tp - ta, pstream=tt(pe), pa_id=uid + ta, pp_id=uid + tp)
        return batch


def fixed_batches(dirs, n, dev, seed, a, replay=None):
    rp = replay or Replay(dirs, len(shards(dirs)), dev, seed)
    rng = np.random.default_rng(seed)
    out = [{k: v.cpu().pin_memory() for k, v in rp.sample(a.eval_groups, a.windows, a.T, a.pairs, a.L, rng).items()} for _ in range(n)]
    del rp
    torch.cuda.empty_cache()
    return out


WEIGHT = {"cf_acc_layout_H": "cf_rows_H", "cf_acc_motion_H": "cf_rows_H", "cf_acc_layout_mean": "cf_rows_H",
          "cf_acc_motion_mean": "cf_rows_H", "cf_acc_layout_H_fresh": "cf_rows_H_fresh", "cf_acc_motion_H_fresh": "cf_rows_H_fresh",
          "cf_chance_H": "cf_rows_H", "place_acc": "place_rows", "place_chance": "place_rows", "copy_cons_h": "cons_rows",
          "copy_cons_phi": "cons_rows", "cons_h": "cons_rows", "cons_phi": "cons_rows"}


class Mean:
    def __init__(self):
        self.s, self.w = {}, {}

    def add(self, parts):
        for k, v in parts.items():
            v = float(v)
            wk = float(parts.get(WEIGHT.get(k, ""), 1.0))
            if np.isfinite(v) and wk > 0:
                self.s[k] = self.s.get(k, 0.0) + v * wk
                self.w[k] = self.w.get(k, 0.0) + wk

    def get(self):
        return {k: round(self.s[k] / self.w[k], 5) if k not in WEIGHT.values() else self.s[k] for k in self.s}


def evaluate(brain, batches, dev):
    m = Mean()
    brain.eval()
    with torch.no_grad(), torch.random.fork_rng(devices=[dev]), torch.autocast("cuda", torch.bfloat16):
        torch.cuda.manual_seed(0)
        for b in batches:
            m.add(brain.losses({k: v.to(dev, non_blocking=True) for k, v in b.items()}, update=False)[1])
    brain.train()
    return m.get()


def learner(a):
    from couch.brain.core import Brain, random_xf
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stop, logf = out / "STOP", out / "log.jsonl"
    ck = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    cfg = ck["cfg"] if ck else {"L": a.L, "H": a.H, "n_buttons": a.n_buttons, **json.loads(a.brain)}
    brain = Brain(**cfg).to(dev).train()
    a.L, a.H = brain.L, brain.H
    opt = torch.optim.AdamW(brain.param_groups(a.wd), lr=a.lr)
    life = {"step": 0, "samples": 0, "minutes_total": 0.0, "ticks_seen": 0, "episodes_seen": 0, "lineage": []}
    if ck:
        brain.load_state_dict(ck["brain"])
        opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:
            g["lr"] = a.lr
        life = {k: ck[k] for k in life}
    g = torch.Generator().manual_seed(a.seed + 2)
    meta = json.loads(next(Path(a.data[0]).glob("actor*.json")).read_text())
    replay = Replay(a.data, a.slots, dev, a.seed)
    evals = {"train_worlds": fixed_batches(None, a.eval_batches, dev, 7, a, replay=replay)}
    for d in a.heldout:
        evals[Path(d).name] = fixed_batches([d], a.eval_batches, dev, 7, a)
    eps_all, counted = set(), set()
    log(logf, event="start", args=vars(a), cfg=cfg, sim=meta["sim"], bindings=meta["bindings"], params_M=round(sum(p.numel() for p in brain.parameters()) / 1e6, 3),
        replay_shards=len(replay.keys), replay_GB=round(torch.cuda.memory_allocated(dev) / 1e9, 2), resumed=a.resume or None,
        **{"eval_" + k: evaluate(brain, v, dev) for k, v in evals.items()})

    def save(name, minutes):
        nonlocal saved
        saved = step
        eye = torch.load(Path(a.data[0]) / "eye_a0.pt", map_location="cpu")
        torch.save({"cfg": brain.cfg, "brain": brain.state_dict(), "opt": opt.state_dict(), "eye": eye, "step": life["step"] + step,
                    "samples": life["samples"] + step * a.groups * a.windows * a.T, "minutes": round(minutes, 2),
                    "minutes_total": round(life["minutes_total"] + minutes, 2), "ticks_seen": life["ticks_seen"] + replay.ticks_seen,
                    "episodes_seen": life["episodes_seen"] + len(replay.eps), "sim": meta["sim"], "bindings": meta["bindings"],
                    "transform": bool(a.transform), "data": a.data, "args": vars(a),
                    "lineage": life["lineage"] + [{"run": str(out), "minutes": round(minutes, 2), "steps": step, "data": a.data}]},
                   out / name)

    rng, acc = np.random.default_rng(a.seed + 1), Mean()
    step, t0, tlog, nck, skipped, saved = 0, time.time(), time.time(), 1, 0, -1
    while True:
        minutes = (time.time() - t0) / 60
        if minutes >= a.ckpt_minutes * nck:
            save(f"ckpt_{a.ckpt_minutes * nck:g}min.pt", minutes)
            nck += 1
        if stop.exists() or minutes >= a.minutes:
            break
        if step % a.swap_every == 0:
            replay.swap()
        batch = replay.sample(a.groups, a.windows, a.T, a.pairs, a.L, rng)
        if a.transform:
            batch["xf_rot"], batch["xf_perm"] = (v.to(dev) for v in random_xf(batch["X"].shape[0], brain.nb, generator=g))
        with torch.autocast("cuda", torch.bfloat16):
            total, parts = brain.losses(batch)
        opt.zero_grad(set_to_none=True)
        total.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(brain.parameters(), float("inf")))
        if np.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        acc.add({**parts, "grad_norm": gn, "total": float(total.detach())})
        step += 1
        if time.time() - tlog >= 60 * a.log_minutes:
            idx = shards(a.data)
            for d, n, _ in idx:
                if (d, n) not in counted:
                    counted.add((d, n))
                    eps_all.update(np.unique(np.load(d / f"{n}_stream.npy")).tolist())
            ticks = sum(m["ticks"] for _, _, m in idx)
            act = [json.loads(l) for l in (Path(a.data[0]) / "actor0.jsonl").read_text().splitlines()[-1:]]
            now = time.time()
            log(logf, event="interval", minutes=round((now - t0) / 60, 2), step=step, steps_per_s=round(step / (now - t0), 3),
                samples=step * a.groups * a.windows * a.T, skipped_steps=skipped, ticks_collected=ticks, shards=len(idx),
                episodes_collected=len(eps_all), collect_ticks_per_s=act[-1]["ticks_per_s"] if act else None, replay_shards=len(replay.keys), ticks_seen=replay.ticks_seen,
                episodes_seen=len(replay.eps), train_batch=acc.get(), **{"eval_" + k: evaluate(brain, v, dev) for k, v in evals.items()})
            acc, tlog = Mean(), time.time()
    minutes = (time.time() - t0) / 60
    log(logf, event="end", minutes=round(minutes, 2), step=step, stopped=stop.exists(),
        **{"eval_" + k: evaluate(brain, v, dev) for k, v in evals.items()})
    if saved != step:
        save(f"ckpt_{'stop' if stop.exists() else 'end'}_{minutes:.1f}min.pt", minutes)
    (out / a.done).write_text(json.dumps({"minutes": round(minutes, 2), "steps": step}))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="role", required=True)
    s = sp.add_parser("learner")
    s.add_argument("--data", nargs="+", required=True)
    s.add_argument("--heldout", nargs="*", default=[])
    s.add_argument("--out", required=True)
    s.add_argument("--done", default="DONE")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--resume", default="")
    s.add_argument("--brain", default="{}")
    s.add_argument("--transform", type=int, default=0)
    s.add_argument("--L", type=int, default=64)
    s.add_argument("--H", type=int, default=8)
    s.add_argument("--T", type=int, default=64)
    s.add_argument("--n-buttons", type=int, default=9)
    s.add_argument("--groups", type=int, default=8)
    s.add_argument("--windows", type=int, default=4)
    s.add_argument("--pairs", type=int, default=16)
    s.add_argument("--eval-groups", type=int, default=8)
    s.add_argument("--eval-batches", type=int, default=8)
    s.add_argument("--slots", type=int, default=8)
    s.add_argument("--swap-every", type=int, default=25)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--wd", type=float, default=0.01)
    s.add_argument("--minutes", type=float, default=45)
    s.add_argument("--ckpt-minutes", type=float, default=15)
    s.add_argument("--log-minutes", type=float, default=1)
    s.add_argument("--seed", type=int, default=0)
    c = sp.add_parser("actor")
    c.add_argument("--sim", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--device", default="cuda:0")
    c.add_argument("--worlds", type=int, default=64)
    c.add_argument("--chunk", type=int, default=8)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--bindings", choices=("mixed", "canonical", "random", "family", "diagonal"), default="random")
    c.add_argument("--episodes", default="0.75:48-96,0.25:256-640")
    c.add_argument("--hold", type=float, default=8.0)
    c.add_argument("--still-every", type=int, default=4)
    c.add_argument("--shard-ticks", type=int, default=256)
    c.add_argument("--hw", type=int, default=256)
    c.add_argument("--n-buttons", type=int, default=9)
    c.add_argument("--n0", type=float, default=1.0)
    c.add_argument("--eye-seed", type=int, default=0)
    c.add_argument("--eye-from", default="")
    c.add_argument("--feed-prior", type=int, default=1)
    c.add_argument("--actor", type=int, default=0)
    c.add_argument("--id-base", type=int, default=0)
    c.add_argument("--minutes", type=float, default=0)
    c.add_argument("--shards", type=int, default=0)
    c.add_argument("--stop", default="")
    a = p.parse_args()
    {"actor": actor, "learner": learner}[a.role](a)


if __name__ == "__main__":
    main()
