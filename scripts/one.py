import argparse
import collections
import copy
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import (EFF, GRID, HEADS, K, NA, NB, NMEM, NSC, STICK, TAPE, Cache, Health, Pain, Reach, Tape, TwoHot, mem_tick, Vault, load_net, probs, publish, reach_loss, returns,
                             rl_loss, sample, sil_loss, step, tape_windows, trunk_hash)

CORE = Path("/home/yezus/agent/runs/core")
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
NOPAD = np.array([12] + [0] * NB, np.uint8)
PERIOD = 3600.0


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def pads(act, n):
    out = np.zeros((n, 1 + len(BUTTONS)), np.int64)
    out[:, :1 + NB] = act
    return out


def recipe(a):
    return {"coin": a.coin_pay, "star": a.star_pay, "death": a.death_cost, "pain": a.pain_cost, "reach": a.reach_pay, "tau": a.reach_tau, "rare": a.reach_rare, "sub": a.reach_sub, "gap": a.reach_gap}


class Senses:
    def __init__(self, n, dev, reader):
        from couch.agent.climb import Sense
        from couch.agent.hud import Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n = n
        self.eyes = Eyes(dev, batch_size=n)
        self.tokens = Tokens().to(dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(CORE / "senses" / "tokens_start.pt", map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives = Reader(str(CORE / "senses" / "lives_head.pt"), dev)
        self.counters = Reader(reader, dev)
        self.sense = Sense(n, 0.1252)
        self.read = None

    @torch.no_grad()
    def __call__(self, t, frames, first):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        lives = np.where(dark, -1, self.lives(frames)["lives"])
        self.read = self.counters(frames)
        return tok, lives, dark, self.sense.step(t, dark, lives, tok.float().mean((1, 2)).cpu().numpy(), first)


class Scalars:
    def __init__(self, n):
        self.n = n
        self.health, self.lives, self.t_restart, self.life0 = np.full(n, -1.0), np.full(n, -1.0), np.zeros(n), np.full(n, -1)

    def step(self, t, first, dark, sensed, lives, counters, start):
        first, dark = np.asarray(first, bool), np.asarray(dark, bool)
        self.t_restart[first] = t
        new = first | (np.asarray(start) != self.life0)
        self.health[new], self.life0 = -1.0, np.asarray(start).copy()
        s = np.asarray(sensed, float)
        self.health = np.where((s >= 0) & ~dark, s, self.health)
        lv = np.asarray(lives, float)
        self.lives = np.where((lv >= 0) & ~dark, lv, self.lives)
        sc = np.zeros((self.n, NSC), np.float32)
        sc[:, 0], sc[:, 1] = np.clip(self.health, 0, 8) / 8.0, self.health >= 0
        sc[:, 2], sc[:, 3] = np.clip(self.lives, 0, 8) / 8.0, self.lives >= 0
        sc[:, 4], sc[:, 5] = np.clip(counters.coin_ref, 0, 100) / 100.0, np.clip(counters.star_ref, 0, 120) / 120.0
        sc[:, 6] = np.clip(t - self.t_restart, 0, PERIOD) / PERIOD
        sc[:, 7] = np.clip(t - np.asarray(start), 0, PERIOD) / PERIOD
        return sc


class Telem:
    COLS = ("level", "pos", "health", "action", "stars", "reach")

    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel, reach):
        if not self.rows:
            self.k0 = t
        self.rows.append((tel["level"].astype(np.int16), np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), tel["health"].astype(np.int16),
                          tel["action"].astype(np.uint32), tel["stars"].astype(np.int16), reach.astype(np.float16)))
        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            np.savez(self.dir / f"t{self.k0:08d}.npz", **{c: np.stack([r[j] for r in self.rows]) for j, c in enumerate(self.COLS)})
            self.rows = []


class Keep:
    def __init__(self, run, n, L):
        self.dir, self.n, self.L = Path(run) / "kept", n, L
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tok = np.zeros((L, n, *GRID, K), np.int8)
        self.pad, self.sc = np.zeros((L, n, 1 + NB), np.uint8), np.zeros((L, n, NSC), np.float16)
        self.first, self.lit, self.rew = np.zeros((L, n), bool), np.zeros((L, n), bool), np.zeros((L, n), np.float32)
        self.t, self.record = 0, 0.0

    def add(self, t, tok, pad, sc, first, lit):
        k = t % self.L
        self.tok[k], self.pad[k], self.sc[k], self.first[k], self.lit[k], self.rew[k] = tok, pad, sc, first, lit, 0.0
        self.t = t + 1

    def pay(self, row, i, v):
        if self.t - self.L <= row < self.t:
            self.rew[row % self.L, i] += v

    def end(self, i, start, t, reach, star, life):
        if not (star or reach > self.record) or t - start < 50:
            return False
        self.record = max(self.record, reach)
        rows = np.arange(max(start, t - self.L, 0), t) % self.L
        threading.Thread(target=np.savez, args=(self.dir / f"b{i}_l{life}_t{t}.npz",), kwargs=dict(tok=self.tok[rows, i], pad=self.pad[rows, i], sc=self.sc[rows, i],
                         first=self.first[rows, i], lit=self.lit[rows, i], rew=self.rew[rows, i], start=start, end=t, reach=reach, star=star), daemon=True).start()
        return True


class Archive:
    def __init__(self, run, size=96, stride=10, every=1000):
        self.dir, self.size, self.stride, self.every, self.buf, self.t0, self.threads = Path(run) / "archive", size, stride, every, [], 0, []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, lives, first):
        import cv2
        if t % self.stride:
            return
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (self.size, self.size * 3 // 4), interpolation=cv2.INTER_AREA) for f in frames], act, lives, first))
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if self.buf:
            buf, t0, self.buf = self.buf, self.t0, []
            th = threading.Thread(target=self._write, args=(buf, t0), daemon=True)
            th.start()
            self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, buf, t0):
        import cv2
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), act=np.stack([r[1] for r in buf]),
                 lives=np.stack([r[2] for r in buf]), first=np.stack([r[3] for r in buf]), n=len(buf[0][0]), stride=self.stride)

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


def load_reach(net, path):
    z = torch.load(path, map_location="cpu", weights_only=False)
    net.reach.load_state_dict(z["reach"])
    return float(z.get("lam", 1.0))


def play(a):
    from couch.adapter.fleet import SAVE, merge_saves
    from couch.agent.hud import Ledger
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run, n, dev = Path(a.run), a.envs, torch.device(a.device)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    rng, gen = np.random.default_rng(a.seed), torch.Generator(device=dev).manual_seed(a.seed)
    net, s0, missing = load_net(a.ckpt, dev)
    if any(k.startswith("reach.") for k in missing):
        if not a.reach_init:
            raise SystemExit(f"{a.ckpt} has no reach head; pass --reach-init")
        load_reach(net, a.reach_init)
    th = TwoHot().to(dev)
    tape, pool = None, Path(a.pool) if a.pool else None
    if pool is not None:
        if a.frozen:
            raise SystemExit("a frozen read keeps its weights and writes no tape")
        pool.mkdir(parents=True, exist_ok=True)
        tape = Tape(str(pool / f"{run.name}-{os.urandom(4).hex()}"), n, net.d, a.tape_cap, create=True, meta={"trunk": trunk_hash(net), "reward": recipe(a)})
    json.dump(vars(a) | {"trunk": trunk_hash(net), "start_rl_updates": s0.get("rl_updates")}, open(run / "config.json", "w"), indent=1)
    sims = run / "sims"
    if a.lineage:
        print(json.dumps({"lineage_stars": [merge_saves([a.lineage, sims / f"sim{i}" / SAVE], sims / f"sim{i}" / SAVE) for i in range(n)]}), flush=True)
    if a.rt:
        from couch.adapter.sm64_rt import RtFleet
        env = RtFleet(n, sims, a.seed, gpus=tuple(int(g) for g in a.gpus.split(",")), buttons=BUTTONS)
    else:
        from couch.adapter.fleet import make
        env = make(n, sims, a.seed, shards=min(8, n), buttons=BUTTONS, gpus=tuple(int(g) for g in a.gpus.split(",")), restart_every=round(a.restart_every * 600))
    senses = Senses(n, dev, a.reader)
    health = Health().to(dev).eval()
    health.load_state_dict({"gate": torch.zeros(())} | dict(torch.load(CORE / "senses" / "health.pt", map_location=dev, weights_only=False)["health"]))
    pain, counters, scal, reach = Pain(n), Ledger(n), Scalars(n), Reach(n, dev, gap=a.reach_gap, rare=a.reach_rare, tau=a.reach_tau, sub=a.reach_sub)
    telem, archive = Telem(run), Archive(run, stride=a.archive_stride) if a.archive else None
    keep = Keep(run, n, a.keep_ticks) if a.keep_ticks else None
    stars_life = np.zeros(n, bool)
    cache = Cache(net, n, dev)
    mem = torch.zeros(n, NMEM, device=dev)
    lid, start = np.arange(n, dtype=np.int64) * 0, np.zeros(n, np.int64)
    paid, coins, best = np.zeros(n), np.zeros(n, np.int64), np.zeros(n)
    prev_pad, hist, blind = np.tile(NOPAD, (n, 1)), np.zeros((n, EFF, NB), np.float32), np.zeros(n, np.int64)
    acc = collections.Counter()
    stop = lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60) or (run / "STOP").exists()
    t, t_wall = 0, time.time()
    t_log = t_load = t_save = t_wall
    pol_mt, pol_up, delays = 0, s0.get("rl_updates", 0), collections.Counter()

    def pay(row, i, v, kind):
        acc[kind] += v
        paid[i] += v
        if tape is not None:
            tape.pay(row, i, v)
        if keep is not None:
            keep.pay(row, i, v)

    def end(i, why):
        jsonl(run / "lives.jsonl", {"body": int(i), "life": int(lid[i]), "start": int(start[i]), "end": int(t), "why": why, "paid": round(float(paid[i]), 4),
                                    "coins": int(coins[i]), "reach": round(float(reach.best[i]), 2)})
        best[i] = max(best[i], reach.best[i])
        if keep is not None and keep.end(int(i), int(start[i]), t, float(reach.best[i]), bool(stars_life[i] or why == "star"), int(lid[i])):
            jsonl(run / "events.jsonl", {"kind": "kept", "tick": int(t), "body": int(i), "life": int(lid[i]), "reach": round(float(reach.best[i]), 2), "why": why})
        stars_life[i] = False
        lid[i] += 1
        start[i], paid[i], coins[i] = t, 0.0, 0
        reach.reset(i)

    frames = env.step(pads(prev_pad, n))
    try:
        while not stop(t, time.time() - t_wall):
            first = env.dones()
            tok, lives_seen, dark, events = senses(t, frames, first)
            lit = ~np.asarray(dark, bool)
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            sensed = health.read(tok).cpu().numpy()
            sc = scal.step(t, first, dark, sensed, lives_seen, counters, start).astype(np.float16)
            if tape is not None:
                tape.open(t)
            hist = np.concatenate([hist[:, 1:], (prev_pad[:, None, 1:1 + NB] > 0).astype(np.float32)], 1)
            blind = np.where(np.asarray(lives_seen) < 0, blind + 1, 0)
            stuck = (blind >= a.stuck) & ~np.asarray(first, bool)
            blind[stuck] = 0
            for e in events:
                if e.get("gameover") or e.get("a", t) < start[e["body"]]:
                    continue
                if e["kind"] == "death":
                    acc["deaths"] += 1
                    pay(e["a"], e["body"], -a.death_cost, "death_pay")
                    if tape is not None:
                        tape.end(int(e["a"]), t, int(e["body"]))
                    end(e["body"], "death")
            rd = senses.read
            for i, tick, kind, c in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & lit, dark):
                if kind == "coin":
                    coins[i] += c
                    acc["coins"] += c
                    pay(tick, i, a.coin_pay * c, "coin_pay")
                else:
                    acc["stars"] += 1
                    stars_life[i] = True
                    pay(tick, i, a.star_pay, "star_pay")
                    jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(counters.star_ref[i])})
                    if tape is not None:
                        tape.end(int(tick), t, int(i))
                    if start[i] <= tick:
                        end(i, "star")
            lost, back = pain.step(sensed, first, dark)
            for i in np.flatnonzero(lost):
                acc["pain"] += int(lost[i])
                pay(t - int(back[i]), i, -a.pain_cost * float(lost[i]), "pain_pay")
            ef = torch.as_tensor(hist.reshape(n, -1), device=dev)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                h = step(net, cache, tok.to(torch.int8), torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev))
                h, mem = mem_tick(net, h, mem)
                rs_np = np.stack([reach.d, reach.best], 1).astype(np.float16)
                rs = torch.as_tensor(rs_np, device=dev)
                lg = net.act(h, ef, rs).float()
                v = net.critic(h, th, rs)[1].float()
            if keep is not None:
                keep.add(t, tok.cpu().numpy(), prev_pad, sc, first, lit)
            gain = reach.step(net, h, lit)
            for i in np.flatnonzero(gain > 0):
                pay(t, i, a.reach_pay * float(gain[i]), "reach_pay")
            pa, sw = sample(lg, gen)
            fresh = sw.cpu().numpy()
            hp = np.where(fresh[:, None], pa.cpu().numpy(), prev_pad).astype(np.uint8)
            mu = probs(lg).cpu().numpy().astype(np.float16)
            if stuck.any():
                env.restart(stuck)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "body": int(i), "tick": int(t), "why": "lives unreadable"})
            shown = frames.copy() if archive is not None and t % archive.stride == 0 else None
            frames = env.step(pads(hp, n))
            applied = env.executed_actions()[:, :1 + NB].astype(np.uint8) if a.rt else hp
            received = ~env.dones() & ~stuck
            if a.rt:
                received &= env.live() & ~env.late_actions()
                lat = env.latency_ms()
                delays.update(np.rint(lat[np.isfinite(lat)] * 10).astype(np.int64))
            if tape is not None:
                tape.fill(t, h.detach().half().cpu().numpy(), applied, mu, fresh & received, lit, lid.astype(np.int32), received, rs_np)
            if shown is not None:
                archive.add(t, shown, applied, lives_seen, first)
            telem.add(t, env.telem(), a.reach_pay * gain)
            prev_pad = applied
            acc["v"] += float(v.mean())
            acc["ticks"] += n
            acc["fresh"] += int(fresh.sum())
            t += 1
            now = time.time()
            if pool is not None and now - t_load >= a.pub_every:
                t_load = now
                f = pool / "policy.pt"
                if f.exists() and f.stat().st_mtime_ns != pol_mt:
                    try:
                        pol_mt = f.stat().st_mtime_ns
                        got = torch.load(f, map_location=dev, weights_only=False)
                        if got["trunk"] != trunk_hash(net):
                            raise ValueError("published heads belong to another trunk")
                        net.load_state_dict(got["heads"], strict=False)
                        reach.refit(net)
                        pol_up = got["updates"]
                    except Exception as e_:
                        print(json.dumps({"policy_load_failed": repr(e_)}), flush=True)
            if a.lineage and now - t_save >= a.save_every * 60:
                t_save = now
                print(json.dumps({"t": t, "lineage_stars": merge_saves([a.lineage] + sorted(sims.glob(f"sim*/{SAVE}")), a.lineage)}), flush=True)
            if now - t_log >= a.log_every:
                row = {"tick": t, "minutes": round((now - t_wall) / 60, 2), "body_hours": round(t * n / 36000, 3), "steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                       "updates": pol_up, "deaths": acc["deaths"], "coins": acc["coins"], "stars": acc["stars"], "pain": acc["pain"],
                       "pay": {k: round(acc[k], 3) for k in ("reach_pay", "coin_pay", "star_pay", "death_pay", "pain_pay")},
                       "v": round(acc["v"] / max(acc["ticks"] / n, 1), 4), "reach_now": round(float(reach.best.mean()), 2), "reach_life_best": round(float(np.maximum(best, reach.best).max()), 2)}
                if a.rt and delays:
                    ms = np.array(sorted(delays), np.int64)
                    cum = np.cumsum([delays[k] for k in ms])
                    row["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95))}
                jsonl(run / "log.jsonl", row)
                print(json.dumps(row), flush=True)
                acc, t_log = collections.Counter(), now
    finally:
        telem.flush()
        if archive is not None:
            archive.close()
        if a.lineage:
            try:
                print(json.dumps({"lineage_stars": merge_saves([a.lineage] + sorted(sims.glob(f"sim*/{SAVE}")), a.lineage)}), flush=True)
            except Exception as e_:
                print(json.dumps({"save_failed": repr(e_)}), flush=True)
        out = {"ticks": t, "body_hours": round(t * n / 36000, 4)}
        if delays:
            ms = np.array(sorted(delays), np.int64)
            cum = np.cumsum([delays[k] for k in ms])
            out["frame_to_pad_ms"] = {q: float(ms[np.searchsorted(cum, p * cum[-1])] / 10) for q, p in (("p50", .5), ("p95", .95), ("p99", .99))}
        json.dump(out, open(run / "meta.json", "w"), indent=1)
        env.close()


def learn(a):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    run, pool = Path(a.run), Path(a.pool)
    run.mkdir(parents=True, exist_ok=True)
    pool.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    net, s0, missing = load_net(a.ckpt, dev)
    lam = float(s0.get("reach_lam", 1.0))
    if any(k.startswith("reach.") for k in missing) or a.reach_reset:
        lam = load_reach(net, a.reach_init)
    trunk = trunk_hash(net)
    prior = copy.deepcopy(net).eval()
    for p in prior.parameters():
        p.requires_grad_(False)
    for name, p in net.named_parameters():
        p.requires_grad_(name.startswith(HEADS))
    groups = [[p for name, p in net.named_parameters() if name.startswith(pre)] for pre in (("pi.", "eff.", "fast_", "rs_pi.", "sw."), ("v.", "rs_v."), ("reach.",))]
    opt = torch.optim.Adam([{"params": groups[0], "lr": a.lr}, {"params": groups[1], "lr": a.vlr}, {"params": groups[2], "lr": a.reach_lr}], eps=1e-6)
    resumed = "learn_opt" in s0 and s0.get("recipe") == recipe(a)
    if resumed:
        try:
            opt.load_state_dict(s0["learn_opt"])
        except ValueError as e_:
            resumed = False
            jsonl(run / "learn.jsonl", {"fresh_optimizer": repr(e_)})
    if a.fresh_v and s0.get("recipe") != recipe(a):
        with torch.no_grad():
            for p in net.v[-1].parameters():
                p.zero_()
    scale = float(s0.get("scale", 1.0)) if "learn_opt" in s0 else 1.0
    adv_sd = float(s0.get("adv_sd", 0.0)) or None
    th, rng = TwoHot().to(dev), np.random.default_rng([a.seed, 29])
    P, T, B = EFF, a.T, a.bs
    vault = Vault(a.vault)
    if resumed and s0.get("vault") and Path(s0["vault"]).exists():
        vault.lives = [(sc_, l | {k: np.zeros((len(l["h"]),) + TAPE[k][0], TAPE[k][1]) for k in TAPE if k not in l}
                        | ({"mu": np.concatenate([l["mu"], np.full((len(l["mu"]), 1), 0.25, np.float16)], 1)} if l["mu"].shape[1] == NA else {}))
                       for sc_, l in torch.load(s0["vault"], weights_only=False)]
    tapes, cursor, seen, credit = {}, {}, {}, 0.0
    updates, base = 0, int(s0.get("rl_updates", 0))
    json.dump(vars(a) | {"trunk": trunk, "resumed": resumed}, open(run / "config.json", "w"), indent=1)

    def pub():
        publish({"heads": {k: v.detach().cpu() for k, v in net.state_dict().items() if k.startswith(HEADS)}, "updates": base + updates, "trunk": trunk}, pool / "policy.pt")

    def save(final=False):
        k = base + updates
        vf = run / f"vault_u{k}.pt"
        publish(vault.lives, vf)
        publish({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "rl_updates": k, "learn_opt": opt.state_dict(), "scale": scale, "adv_sd": adv_sd or 0.0, "reach_lam": lam,
                 "recipe": recipe(a), "vault": str(vf)}, run / ("net.pt" if final else f"net_u{k}.pt"))

    pub()
    t0 = t_scan = t_pub = t_log = t_keep = time.time()
    acc, cnt = collections.Counter(), 0
    while not (run / "STOP").exists() and not (a.minutes and time.time() - t0 >= a.minutes * 60):
        if time.time() - t_scan >= 20:
            t_scan = time.time()
            for m in sorted(pool.glob("*/meta.json")):
                name = m.parent.name
                if name in tapes:
                    continue
                tp = Tape(str(m.parent))
                if tp.meta.get("trunk") != trunk or tp.meta.get("reward") != recipe(a):
                    jsonl(run / "learn.jsonl", {"skipped_tape": name, "meta": tp.meta})
                    tapes[name] = None
                    continue
                tapes[name], cursor[name] = tp, [max(0, tp.t - tp.c + 1), np.full(tp.n, -1, np.int64), np.full(tp.n, -1, np.int64)]
                seen.setdefault(name, max(0, tp.t - a.lag - 4 * a.T))
            for name, tp in tapes.items():
                if tp is None:
                    continue
                s_, st_, lid0 = cursor[name]
                hi = tp.t - a.lag
                if hi <= s_:
                    continue
                if s_ <= tp.t - tp.c:
                    s_, st_[:], lid0[:] = tp.t - tp.c + 1, -1, -1
                rows = np.arange(s_, hi)
                L = tp.lid[rows % tp.c]
                for b in range(tp.n):
                    for c_ in np.flatnonzero(np.diff(np.r_[lid0[b], L[:, b]]) != 0):
                        lo, end_row = max(st_[b], tp.t - tp.c + 1), rows[c_] - 1
                        if st_[b] >= 0 and end_row - lo >= P + T:
                            k = np.arange(lo, end_row + 1) % tp.c
                            life = {key: np.asarray(getattr(tp, key)[k, b]).copy() for key in TAPE}
                            life["ret"] = returns(life["rew"], life["cut"], life["lid"], a.gamma, life["ok"])
                            peak = int(np.argmax(life["ret"]))
                            score = float(life["ret"][peak]) + (100.0 if (life["rew"] >= 0.5 * a.star_pay).any() else 0.0)
                            if vault.offer(score, life, peak):
                                jsonl(run / "vault.jsonl", {"tape": name, "body": int(b), "start": int(lo), "end": int(end_row), "score": round(score, 3)})
                        st_[b] = rows[c_]
                    if len(L):
                        lid0[b] = L[-1, b]
                cursor[name][0] = hi
                until = hi
                frm = max(0, tp.t - tp.c + 1, seen.get(name, 0))
                if until > frm:
                    credit += (until - frm) * tp.n * a.ratio
                    seen[name] = until
        live = [tp for tp in tapes.values() if tp is not None]
        if not live or credit < B * T:
            time.sleep(0.2)
            continue
        bt = tape_windows(live, rng, B, T, P, a.lag)
        if bt is None:
            time.sleep(1.0)
            continue
        bt = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in bt.items()}
        loss, st, vs, valid = rl_loss(net, prior, th, bt, P, a.gamma, a.lam, scale, a.ent, a.kl, adv_sd or 1.0)
        b_sd = st["adv_sd_batch"]
        if b_sd > 0:
            adv_sd = b_sd if adv_sd is None else 0.99 * adv_sd + 0.01 * b_sd
        r_loss, viol, st_r = reach_loss(net, bt, lam)
        vb = vault.windows(rng, max(1, B // 4), T, P) if a.sil > 0 else None
        if vb is not None:
            vb = {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in vb.items()}
            l_sil, s_sil = sil_loss(net, th, vb, P, scale)
            loss = loss + a.sil * l_sil
            r_loss = r_loss + 0.25 * reach_loss(net, vb, lam)[0]
            st |= s_sil
        total = loss + r_loss
        if not torch.isfinite(total):
            opt.zero_grad(set_to_none=True)
            acc["skipped"] += 1
            continue
        opt.zero_grad(set_to_none=True)
        total.backward()
        g = [float(torch.nn.utils.clip_grad_norm_(grp, c)) for grp, c in zip(groups, (a.clip, a.clip, 10.0))]
        opt.step()
        lam = max(0.0, lam + a.reach_eta * (viol - 0.01))
        updates += 1
        credit -= B * T
        cnt += 1
        if valid.any():
            q = torch.quantile(vs[valid].float(), torch.tensor([0.05, 0.95], device=dev))
            scale = max(1.0, 0.99 * scale + 0.01 * float(q[1] - q[0]))
        for k, v in (st | st_r | {"g_pi": g[0], "g_v": g[1], "g_reach": g[2]}).items():
            acc[k] += v
        now = time.time()
        if now - t_pub >= a.pub_every:
            pub()
            t_pub = now
        if now - t_keep >= a.keep_min * 60:
            save()
            t_keep = now
        if now - t_log >= a.log_every:
            row = {"minutes": round((now - t0) / 60, 2), "updates": base + updates, "updates_per_s": round(cnt / (now - t_log), 2), "scale": round(scale, 3), "adv_sd": round(adv_sd or 0.0, 5), "lam": round(lam, 2),
                   "tapes": len(live), "vault": len(vault.lives), "vault_top": [round(s, 2) for s, _ in vault.lives[:5]]} | {k: round(v / cnt, 5) for k, v in acc.items()}
            jsonl(run / "learn.jsonl", row)
            print(json.dumps(row), flush=True)
            acc, cnt, t_log = collections.Counter(), 0, now
    pub()
    save(final=True)


def args(argv=None):
    ap = argparse.ArgumentParser(description="One: a frozen DINO trunk, a policy and critic learned online from the agent's own play, paid by game outcomes and by reach (getting further, in learned steps, than before in this life)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--learn", type=int, default=0, help="1: the learner process that reads the actors' tapes in --pool and publishes heads there")
    ap.add_argument("--pool", default="", help="folder of actor tapes and the published heads (put it in /dev/shm)")
    ap.add_argument("--reach-init", default="", help="reach weights for a checkpoint that has none (runs/lab/One-explore/20261118/psi_init.pt)")
    ap.add_argument("--reach-reset", type=int, default=0, help="learner: replace the checkpoint's reach head with --reach-init")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--death-cost", type=float, default=1.0)
    ap.add_argument("--pain-cost", type=float, default=0.2)
    ap.add_argument("--reach-pay", type=float, default=0.02, help="pay per learned step of reach beyond the life's best so far")
    g = ap.add_argument_group("actor")
    g.add_argument("--envs", type=int, default=32)
    g.add_argument("--gpus", default="0")
    g.add_argument("--hours", type=float, default=0.0, help="body-hours")
    g.add_argument("--frozen", type=int, default=0, help="1: fixed weights, no tape (an exam)")
    g.add_argument("--rt", type=int, default=0, help="1: real-time fleet at 10 Hz")
    g.add_argument("--stuck", type=int, default=250, help="restart a game whose lives count is unreadable this many ticks")
    g.add_argument("--restart-every", type=float, default=0.0, help="minutes between scheduled game restarts (0: none)")
    g.add_argument("--lineage", default="", help="save file whose stars every game starts with; new stars are merged back")
    g.add_argument("--save-every", type=float, default=15.0)
    g.add_argument("--reader", default=str(CORE / "senses" / "reader.pt"))
    g.add_argument("--tape-cap", type=int, default=16384)
    g.add_argument("--archive", type=int, default=1)
    g.add_argument("--archive-stride", type=int, default=10)
    g.add_argument("--reach-gap", type=int, default=0, help="dark ticks that start a new reach segment (0: one segment per life)")
    g.add_argument("--reach-tau", type=float, default=0.0, help="pay a new place, one more than tau reach steps from every place of this life, instead of distance from the life's start")
    g.add_argument("--reach-sub", type=float, default=0.0, help="subtract this from the rarity scale (1: places no rarer than typical pay nothing)")
    g.add_argument("--reach-rare", type=int, default=0, help="size of the lifelong archive of reach states that scales pay by rarity (0: off)")
    g.add_argument("--keep-ticks", type=int, default=3000, help="frame tokens kept per body; a life that sets a reach record or takes a star is written to kept/")
    g = ap.add_argument_group("learner")
    g.add_argument("--T", type=int, default=80)
    g.add_argument("--bs", type=int, default=96)
    g.add_argument("--lag", type=int, default=400)
    g.add_argument("--ratio", type=float, default=4.0)
    g.add_argument("--lr", type=float, default=5e-5)
    g.add_argument("--vlr", type=float, default=3e-4)
    g.add_argument("--reach-lr", type=float, default=1e-4)
    g.add_argument("--reach-eta", type=float, default=1.0)
    g.add_argument("--gamma", type=float, default=0.995)
    g.add_argument("--lam", type=float, default=0.95)
    g.add_argument("--ent", type=float, default=3e-3)
    g.add_argument("--kl", type=float, default=0.02)
    g.add_argument("--sil", type=float, default=0.5)
    g.add_argument("--vault", type=int, default=32)
    g.add_argument("--clip", type=float, default=1.0)
    g.add_argument("--fresh-v", type=int, default=1)
    g.add_argument("--keep-min", type=float, default=30.0)
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = args()
    learn(a) if a.learn else play(a)
