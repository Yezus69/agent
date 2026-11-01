import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
from couch.agent.judge import (
    ANSWER,
    BASE,
    DEV,
    GAME_RUBRIC,
    LABEL,
    REVIEW,
    RUBRIC,
    game_review_prompt,
    game_rubric_prompt,
    game_zoom_prompt,
    life_sheets,
    prompt,
    review_pairs,
    review_prompt,
    rubric_prompt,
    sheet,
)
from couch.agent.squirrel import NB, NSC, SCENE_C, STICK, Judged, Pain, Stores, load, onehot, policy

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
LIVES = "/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt"
TOKENS = "/home/yezus/agent/runs/n5/start.pt"
CLEAN = "/home/yezus/agent/runs/s5/learner/CLEAN_STORES.json"
HZ = 10


class Senses:
    def __init__(self, n, device, reader="", place=""):
        from couch.agent.climb import Sense
        from couch.agent.hud import Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n, self.dev = n, torch.device(device)
        self.eyes = Eyes(self.dev, batch_size=n)
        self.tokens = Tokens().to(self.dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(TOKENS, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives = Reader(LIVES, self.dev)
        self.counters = Reader(reader, self.dev) if reader else None
        self.place, self.emb, self.theta = None, None, None
        if place:
            from couch.agent.place import Place
            p = torch.load(place, map_location="cpu", weights_only=False)
            self.place, self.theta = Place().to(self.dev).eval(), float(p["theta"])
            self.place.load_state_dict(p["place"])
        self.sense = Sense(n, SCENE_C)

    @torch.no_grad()
    def __call__(self, t, frames, first):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        lives = np.where(dark, -1, self.lives(frames)["lives"])
        mt = tok.float().mean((1, 2)).cpu().numpy()
        self.read = self.counters(frames) if self.counters is not None else None
        self.emb = self.place(tok) if self.place is not None else None
        return tok, lives, dark, self.sense.step(t, dark, lives, mt, first)


def pads(act, n):
    out = np.zeros((n, 1 + len(BUTTONS)), np.int64)
    out[:, :1 + NB] = act
    return out


class Telem:
    COLS = ("level", "pos", "health", "action", "stars")

    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel):
        if not self.rows:
            self.k0 = t
        self.rows.append((tel["level"].astype(np.int16), np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), tel["health"].astype(np.int16),
                          tel["action"].astype(np.uint32), tel["stars"].astype(np.int16)))
        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            np.savez(self.dir / f"t{self.k0:08d}.npz", **{c: np.stack([r[j] for r in self.rows]) for j, c in enumerate(self.COLS)})
            self.rows = []


class Archive:
    def __init__(self, run, every=1000):
        self.dir, self.every, self.buf, self.t0, self.threads = Path(run) / "archive", every, [], 0, []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, lives, first):
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (96, 72), interpolation=cv2.INTER_AREA) for f in frames], act, lives, first))
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        buf, t0, self.buf = self.buf, self.t0, []
        th = threading.Thread(target=self._write, args=(buf, t0), daemon=True)
        th.start()
        self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, buf, t0):
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        off = np.cumsum([0] + [len(j) for j in jp])
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=off, act=np.stack([r[1] for r in buf]), lives=np.stack([r[2] for r in buf]),
                 first=np.stack([r[3] for r in buf]), n=len(buf[0][0]))

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


class Frames:
    def __init__(self, run, every=10, size=(256, 192), chunk=600):
        self.dir, self.every, self.size, self.chunk, self.buf, self.threads = Path(run) / "frames", every, size, chunk, [], []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames):
        if t % self.every == 0:
            self.buf.append((t, [cv2.resize(f, self.size, interpolation=cv2.INTER_AREA) for f in frames]))
            if len(self.buf) * self.every >= self.chunk:
                self.flush()

    def flush(self):
        if self.buf:
            buf, self.buf = self.buf, []
            th = threading.Thread(target=self._write, args=(buf,), daemon=True)
            th.start()
            self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, buf):
        jp = [cv2.imencode(".jpg", np.ascontiguousarray(f[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for _, fs in buf for f in fs]
        n = len(buf[0][1])
        np.savez(self.dir / f"f{buf[0][0]:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), tick=np.repeat([t for t, _ in buf], n), body=np.tile(np.arange(n), len(buf)))

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


class Scalars:
    def __init__(self, n, period):
        self.n, self.period = n, float(period)
        self.health, self.lives, self.t_restart, self.life0 = np.full(n, -1.0), np.full(n, -1.0), np.zeros(n), np.full(n, -1)

    def step(self, t, first, dark, sensed, lives, counters, prog):
        first, dark = np.asarray(first, bool), np.asarray(dark, bool)
        self.t_restart[first] = t
        start = np.where(first, t, prog.start) if prog is not None else self.t_restart
        new = first | (start != self.life0)
        self.health[new], self.life0 = -1.0, np.asarray(start).copy()
        if sensed is not None:
            s = np.asarray(sensed, float)
            self.health = np.where((s >= 0) & ~dark, s, self.health)
        lv = np.asarray(lives, float)
        self.lives = np.where((lv >= 0) & ~dark, lv, self.lives)
        sc = np.zeros((self.n, NSC), np.float32)
        sc[:, 0], sc[:, 1] = np.clip(self.health, 0, 8) / 8.0, self.health >= 0
        sc[:, 2], sc[:, 3] = np.clip(self.lives, 0, 8) / 8.0, self.lives >= 0
        if counters is not None:
            sc[:, 4], sc[:, 5] = np.clip(counters.coin_ref, 0, 100) / 100.0, np.clip(counters.star_ref, 0, 120) / 120.0
        if prog is not None:
            gap = np.nan_to_num(prog.lv - prog.ref) if prog.records else np.zeros(self.n)
            sc[:, 6], sc[:, 7] = np.clip(gap, -5, 5) / 5.0, np.clip(np.nan_to_num(prog.lv), -10, 10) / 10.0
        sc[:, 8] = np.clip(t - self.t_restart, 0, self.period) / self.period
        sc[:, 9] = np.clip(t - np.asarray(start), 0, self.period) / self.period
        return sc


class Bar:
    def __init__(self, q=75.0, w=128, need=16, k=20):
        self.q, self.w, self.need, self.k, self.hist, self.value, self.old = float(q), int(w), int(need), int(k), [], np.inf, None

    def add(self, level, rows, body):
        self.hist = (self.hist + [[float(level), np.asarray(rows, np.int64), int(body)]])[-self.w:]
        self.update()

    def update(self):
        self.value = float(np.percentile([h[0] for h in self.hist], self.q)) if len(self.hist) >= self.need else np.inf

    def levels(self, ag):
        rp = ag.replay
        lo = max(0, rp.t - rp.c)
        ok = [j for j, h in enumerate(self.hist) if len(h[1]) and (h[1] >= lo).all() and (h[1] < rp.t).all() and rp.hk[h[1] % rp.c, h[2]].all()]
        if not ok:
            return {}
        rows = np.concatenate([self.hist[j][1] for j in ok])
        bodies = np.concatenate([np.full(len(self.hist[j][1]), self.hist[j][2]) for j in ok])
        k = rows % rp.c
        h = torch.as_tensor(rp.hs[k, bodies].astype(np.float32), device=ag.dev)
        z = torch.nn.functional.one_hot(torch.as_tensor(rp.zs[k, bodies].astype(np.int64), device=ag.dev).clamp(min=0), 32).float().flatten(-2)
        p = ag.progress(torch.cat([h, z], -1)).float().cpu().numpy()
        out, o = {}, 0
        for j in ok:
            m = len(self.hist[j][1])
            out[j], o = float(np.median(p[o:o + m])), o + m
        return out

    def pre(self, ag):
        self.old = self.levels(ag) if self.hist else None

    def rebase(self, ag, fallback=0.0):
        if self.old is None:
            return
        new = self.levels(ag)
        sh = {j: new[j] - v for j, v in self.old.items() if j in new}
        mean = float(np.mean(list(sh.values()))) if sh else float(fallback)
        for j, h in enumerate(self.hist):
            h[0] += sh.get(j, mean)
        self.old = None
        self.update()


class Progress:
    def __init__(self, run, agent, n, note=0.1, alpha=0.9, theta=0.5, median=0, cost=0.0, records=False, bar=None):
        self.run, self.ag, self.n, self.note, self.alpha, self.theta, self.median, self.cost, self.records = Path(run), agent, n, note, alpha, theta, median, cost, bool(records)
        self.sm, self.ref, self.lv = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
        self.ring, self.pos = np.full((max(median, 1), n), np.nan, np.float32), np.zeros(n, int)
        self.life, self.start, self.lid = np.zeros(n, np.float32), np.zeros(n, int), np.zeros(n, int)
        self.began, self.spans = {(i, 0): "restart" for i in range(n)}, {}
        self.lastf, self.rows, self.old = None, [], None
        self.bar = bar
        if bar is not None:
            self.rring, self.peak, self.prow = np.full((max(median, 1), n), -1, np.int64), np.full(n, -np.inf, np.float32), [np.zeros(0, np.int64) for _ in range(n)]
        self.acc = self.fresh()
        (self.run / "progress").mkdir(parents=True, exist_ok=True)

    def flush(self):
        if self.rows:
            np.savez(self.run / "progress" / f"p{self.rows[0][0]:08d}.npz", tick=np.array([k for k, _ in self.rows]), p=np.stack([p for _, p in self.rows]))
            self.rows = []

    @staticmethod
    def fresh():
        return {"paid_pos": 0.0, "paid_neg": 0.0, "forfeit": 0.0, "writes": 0, "late": 0, "lives_ended": 0, "life_paid_max": 0.0}

    def end(self, i, t, why, forfeit=0.0):
        with open(self.run / "lives.jsonl", "a") as fh:
            fh.write(json.dumps({"body": int(i), "start": int(self.start[i]), "end": int(t), "why": why, "paid": round(float(self.life[i]), 4), "forfeit": round(forfeit, 4),
                                 "began": self.began.get((int(i), int(self.lid[i])), "restart")}) + "\n")
        self.acc["lives_ended"] += 1
        self.acc["life_paid_max"] = max(self.acc["life_paid_max"], float(self.life[i]))
        keep = self.records and why == "death" and self.bar is None
        if self.bar is not None and why != "death":
            if np.isfinite(self.peak[i]) and len(self.prow[i]):
                self.bar.add(self.peak[i], self.prow[i], i)
            self.peak[i], self.prow[i] = -np.inf, np.zeros(0, np.int64)
        self.spans[(int(i), int(self.lid[i]))] = (int(self.start[i]), int(t))
        self.life[i], self.sm[i], self.start[i], self.lv[i] = 0.0, np.nan, t, np.nan
        self.ref[i] = self.ref[i] if keep else np.nan
        self.ring[:, i], self.pos[i] = np.nan, 0
        if self.bar is not None:
            self.rring[:, i] = -1
        self.lid[i] += 1
        self.began[(int(i), int(self.lid[i]))] = why

    def death(self, row, i, t):
        v = -self.cost if self.records else -max(float(self.life[i]), 0.0) - self.cost
        ok = self.ag.replay.reward(row, i, v, death=True) if self.ag.learn else True
        self.acc["forfeit"] += v
        self.acc["late"] += int(not ok)
        self.end(i, t, "death", v)
        return v

    def step(self, row, first, dark, t):
        first, dark = np.asarray(first, bool), np.asarray(dark, bool)
        for i in np.flatnonzero(first):
            self.end(i, t, "restart")
        f = torch.cat([self.ag.h, self.ag.z], -1)
        p = self.ag.progress(f).cpu().numpy()
        lit = ~dark
        self.sm = np.where(lit, np.where(np.isnan(self.sm), p, self.alpha * self.sm + (1 - self.alpha) * p), self.sm).astype(np.float32)
        lv = self.sm
        if self.median:
            on = np.flatnonzero(lit)
            self.ring[self.pos[on] % self.median, on] = self.sm[on]
            if self.bar is not None and row is not None:
                self.rring[self.pos[on] % self.median, on] = row
            self.pos[on] += 1
            lv = np.where(self.pos >= self.median, np.median(self.ring, 0), np.nan).astype(np.float32)
        ok = lit & np.isfinite(lv)
        self.lv = np.where(ok, lv, self.lv).astype(np.float32)
        self.ref = np.where(ok & np.isnan(self.ref), lv, self.ref).astype(np.float32)
        if self.bar is not None:
            for i in np.flatnonzero(ok & (lv > self.peak)):
                self.peak[i] = lv[i]
                r_ = self.rring[:, i]
                r_ = np.sort(r_[r_ >= 0])
                self.prow[i] = r_[np.linspace(0, len(r_) - 1, min(self.bar.k, len(r_))).round().astype(int)] if len(r_) else r_
            gap = lv - np.fmax(self.ref, np.float32(self.bar.value))
        else:
            gap = lv - self.ref
        d = np.where(ok & ((gap >= self.theta) if self.records else (np.abs(gap) >= self.theta)), gap, 0.0).astype(np.float32)
        self.ref = np.where(d != 0, lv, self.ref).astype(np.float32)
        self.lastf = f.clone() if self.lastf is None else torch.where(torch.as_tensor(lit, device=f.device)[:, None], f, self.lastf)
        self.life += d
        for i in np.flatnonzero(np.abs(d) > 1e-4):
            ok = self.ag.replay.reward(row, int(i), float(d[i]), death=False, note=self.note) if self.ag.learn else True
            self.acc["writes" if ok else "late"] += 1
            if self.bar is not None and self.ag.learn:
                with open(self.run / "pays.jsonl", "a") as fh:
                    fh.write(json.dumps({"tick": int(t), "body": int(i), "row": int(row), "pay": round(float(d[i]), 4), "level": round(float(lv[i]), 4), "bar": round(float(self.bar.value), 4)}) + "\n")
        self.acc["paid_pos"] += float(d[d > 0].sum())
        self.acc["paid_neg"] += float(d[d < 0].sum())
        if (t - 1) % 10 == 0:
            self.rows.append((t - 1, np.where(dark, np.nan, p).astype(np.float32)))
            if len(self.rows) >= 60:
                self.flush()
        return d, p

    def pre(self):
        self.old = self.ag.progress(self.lastf).cpu().numpy() if self.lastf is not None else None
        if self.bar is not None and self.ag.learn:
            self.bar.pre(self.ag)

    def rebase(self):
        if self.old is not None:
            shift = np.nan_to_num(self.ag.progress(self.lastf).cpu().numpy() - self.old)
            self.sm, self.ref, self.old = (self.sm + shift).astype(np.float32), (self.ref + shift).astype(np.float32), None
            self.ring, self.lv = (self.ring + shift).astype(np.float32), (self.lv + shift).astype(np.float32)
            if self.bar is not None:
                self.peak = (self.peak + shift).astype(np.float32)
                if self.ag.learn:
                    self.bar.rebase(self.ag, float(shift.mean()))

    def report(self):
        out, self.acc = {k: round(v, 4) if isinstance(v, float) else v for k, v in self.acc.items()}, self.fresh()
        out |= {"bar": round(self.bar.value, 4) if np.isfinite(self.bar.value) else None, "bar_n": len(self.bar.hist)} if self.bar is not None else {}
        return out | {"life_paid_mean": round(float(self.life.mean()), 4), "p_mean": round(float(np.nanmean(self.sm)), 4) if np.isfinite(self.sm).any() else None}


class Hurt:
    def __init__(self, agent, n, w, run):
        self.ag, self.w, self.sense, self.path = agent, float(w), Pain(n), Path(run) / "pain.jsonl"
        self.acc = self.fresh()

    @staticmethod
    def fresh():
        return {"events": 0, "units": 0, "late": 0, "heals": 0}

    def step(self, row, first, dark, t):
        lost, up, back = self.sense.step(self.ag.sensed, first, dark)
        if lost.any():
            with open(self.path, "a") as fh:
                for i in np.flatnonzero(lost):
                    ok = self.ag.replay.reward(row - int(back[i]), int(i), -self.w * float(lost[i]), death=False, pain=True)
                    self.acc["late"] += int(not ok)
                    fh.write(json.dumps({"tick": int(t - back[i]), "body": int(i), "units": int(lost[i]), "row": int(row - back[i]), "seen": int(t)}) + "\n")
        self.acc["events"] += int((lost > 0).sum())
        self.acc["units"] += int(lost.sum())
        self.acc["heals"] += int(up.sum())

    def report(self):
        out, self.acc = dict(self.acc), self.fresh()
        return out


def use_health(agent, path):
    s = torch.load(path, map_location=agent.dev, weights_only=False)
    agent.health.put(s["health"])
    agent.health_ok.fill_(True)
    return s.get("meta", {})


def repay(rp, median, theta, cost, note=0.1):
    lo, t = max(0, rp.t - rp.c), rp.t
    k = np.arange(lo, t) % rp.c
    pain, cnt = rp.pain[k].copy(), rp.cnt[k].copy()
    r, f, dead = rp.paid(k), rp.f[k].copy(), rp.dead[k].copy()
    rp.clear_rewards()
    for j, i in np.argwhere(pain != 0):
        rp.reward(lo + int(j), int(i), float(pain[j, i]), death=False, pain=True)
    for j, i in np.argwhere(cnt != 0):
        rp.reward(lo + int(j), int(i), float(cnt[j, i]), death=False, counter=True)
    n = rp.n
    lvl, life, ref, pos, ring = np.zeros(n), np.zeros(n), np.full(n, np.nan), np.zeros(n, int), np.full((median, n), np.nan)
    out = {"rows": len(k), "writes": 0, "deaths": 0, "paid_pos": 0.0, "paid_neg": 0.0, "old_paid_pos": float(r[(r > 0) & ~dead].sum()), "old_paid_neg": float(r[(r < 0) & ~dead].sum())}
    for j in range(len(k)):
        new = f[j] | (j == 0)
        lvl[new], life[new], ref[new], pos[new], ring[:, new] = 0.0, 0.0, np.nan, 0, np.nan
        for i in np.flatnonzero(dead[j]):
            rp.reward(lo + j, int(i), -max(float(life[i]), 0.0) - cost, death=True)
            out["deaths"] += 1
        d = dead[j]
        lvl[d], life[d], ref[d], pos[d], ring[:, d] = 0.0, 0.0, np.nan, 0, np.nan
        on = ~d
        lvl[on] += r[j, on]
        ring[pos[on] % median, np.flatnonzero(on)] = lvl[on]
        pos[on] += 1
        lv = np.where(pos >= median, np.median(ring, 0), np.nan)
        ok = on & np.isfinite(lv)
        ref = np.where(ok & np.isnan(ref), lv, ref)
        gap = np.where(ok, lv - ref, 0.0)
        for i in np.flatnonzero(np.abs(gap) >= theta):
            rp.reward(lo + j, int(i), float(gap[i]), death=False, note=note)
            life[i] += gap[i]
            ref[i] = lv[i]
            out["writes"] += 1
            out["paid_pos" if gap[i] > 0 else "paid_neg"] += float(gap[i])
    return {k_: round(v, 3) if isinstance(v, float) else v for k_, v in out.items()}


def repay_records(rp, theta, cost, note=0.1):
    lo, t = max(0, rp.t - rp.c), rp.t
    k = np.arange(lo, t) % rp.c
    pain, cnt = rp.pain[k].copy(), rp.cnt[k].copy()
    r, f, dead = rp.paid(k), rp.f[k].copy(), rp.dead[k].copy()
    rp.clear_rewards()
    for j, i in np.argwhere(pain != 0):
        rp.reward(lo + int(j), int(i), float(pain[j, i]), death=False, pain=True)
    for j, i in np.argwhere(cnt != 0):
        rp.reward(lo + int(j), int(i), float(cnt[j, i]), death=False, counter=True)
    n = rp.n
    lvl, top = np.zeros(n), np.zeros(n)
    out = {"rows": len(k), "writes": 0, "deaths": 0, "paid": 0.0, "old_paid_pos": float(r[(r > 0) & ~dead].sum()), "old_paid_neg": float(r[(r < 0) & ~dead].sum())}
    for j in range(len(k)):
        new = f[j] | (j == 0) | dead[j]
        lvl[new], top[new] = 0.0, 0.0
        for i in np.flatnonzero(dead[j]):
            rp.reward(lo + j, int(i), -cost, death=True)
            out["deaths"] += 1
        on = ~dead[j]
        lvl[on] += r[j, on]
        for i in np.flatnonzero(on & (lvl - top >= theta)):
            rp.reward(lo + j, int(i), float(lvl[i] - top[i]), death=False, note=note)
            out["writes"] += 1
            out["paid"] += float(lvl[i] - top[i])
            top[i] = lvl[i]
    return {k_: round(v, 3) if isinstance(v, float) else v for k_, v in out.items()}


def review_ticks(born, end, frames=96):
    ks = list(range(born, end + 1, 10))
    return [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, min(frames, len(ks))).round().astype(int).tolist()))]


def dense_ticks(ks, vals, frames, uniform, top=0.3):
    ks = list(ks)
    if not uniform or len(ks) <= frames:
        return [ks[j] for j in sorted(set(np.linspace(0, len(ks) - 1, min(frames, len(ks))).round().astype(int).tolist()))]
    u = set(np.linspace(0, len(ks) - 1, min(uniform, len(ks))).round().astype(int).tolist())
    v = np.asarray(vals, np.float64)
    fin = np.isfinite(v)
    if fin.sum() >= 2:
        hi = np.flatnonzero(fin & (v >= np.percentile(v[fin], 100 * (1 - top))))
        if len(hi) and frames > len(u):
            u |= set(hi[np.linspace(0, len(hi) - 1, min(frames - len(u), len(hi))).round().astype(int)].tolist())
    return [ks[j] for j in sorted(u)]


def smooth3(v):
    v = np.asarray(v, np.float64)
    return np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")


def relabel(rp, i, lo, hi, rows, vals, theta=0.1, scale=5.0, note=0.1, bar=None):
    if not (max(0, rp.t - rp.c) <= lo and hi < rp.t) or len(vals) < 3:
        return None
    s = np.arange(lo, hi + 1)
    sl = s % rp.c
    old = rp.paid(sl, i)
    dead = rp.dead[sl, i].copy()
    for j in np.flatnonzero((old != 0) & ~dead):
        rp.reward(int(s[j]), i, -float(old[j]), death=False, note=np.inf)
    sm = smooth3(vals)
    top, paid, writes = (sm[0], 0.0, 0) if bar is None else (float(bar), 0.0, 0)
    for k in range(1 if bar is None else 0, len(sm)):
        g = (sm[k] - top) / scale
        if g >= theta:
            row = int(rows[k])
            if lo <= row <= hi and not rp.dead[row % rp.c, i]:
                rp.reward(row, i, float(g), death=False, note=note)
                paid, writes = paid + g, writes + 1
            top = sm[k]
    return {"old": round(float(old[(old != 0) & ~dead].sum()), 4), "new": round(paid, 4), "writes": writes, "peak": round(float(sm.max()), 2), "peak_k": int(np.argmax(sm))} | (
        {"bar": round(float(bar), 2)} if bar is not None else {})


class TerraBar:
    def __init__(self, q=90.0, w=64, need=16):
        self.q, self.w, self.need, self.hist = float(q), int(w), int(need), []

    def value(self):
        return float(np.percentile(self.hist[-self.w:], self.q)) if len(self.hist) >= self.need else None

    def add(self, vals):
        self.hist.append(float(smooth3(vals).max()))


def repay_bar(rp, cost):
    lo, t = max(0, rp.t - rp.c), rp.t
    k = np.arange(lo, t) % rp.c
    pain, cnt, dead = rp.pain[k].copy(), rp.cnt[k].copy(), rp.dead[k].copy()
    r = rp.paid(k)
    rp.clear_rewards()
    for j, i in np.argwhere(pain != 0):
        rp.reward(lo + int(j), int(i), float(pain[j, i]), death=False, pain=True)
    for j, i in np.argwhere(cnt != 0):
        rp.reward(lo + int(j), int(i), float(cnt[j, i]), death=False, counter=True)
    for j, i in np.argwhere(dead):
        rp.reward(lo + int(j), int(i), -cost, death=True)
    return {"rows": len(k), "deaths": int(dead.sum()), "old_paid_pos": round(float(r[(r > 0) & ~dead].sum()), 3), "old_paid_neg": round(float(r[(r < 0) & ~dead].sum()), 3)}


def relabel_from(rp, path, shuffle=False, seed=0, theta=0.1, tbar=None):
    out = {"reviews": 0, "relabelled": 0, "skipped_after_death": 0, "outside": 0, "no_life": 0, "warm": 0, "old": 0.0, "new": 0.0}
    lives, prev = {}, {}
    for x in open(Path(path).with_name("lives.jsonl")):
        if x.strip():
            L = json.loads(x)
            lives.setdefault(L["body"], []).append(L)
    for b, ls in lives.items():
        ls.sort(key=lambda L: L["start"])
        for j, L in enumerate(ls):
            prev[(b, L["start"])] = ls[j - 1]["why"] if j else "restart"
    for x in open(path):
        p = json.loads(x)
        if p.get("kind") != "review" or not p.get("progress"):
            continue
        out["reviews"] += 1
        kk = p["tk"] if "tk" in p else review_ticks(p["born"], p["end"], p.get("frames", 96))
        vals = np.array(p["progress"], float)
        if len(vals) != len(kk):
            continue
        if shuffle:
            vals = np.random.default_rng([seed, out["reviews"]]).permutation(vals)
        bar = tbar.value() if tbar is not None else None
        if tbar is not None and len(vals) >= 3:
            tbar.add(vals)
        off, i = p["row_off"], p["body"]
        L = next((L for L in lives.get(i, []) if p["born"] - 10 <= L["start"] <= p["born"]), None)
        if L is None:
            out["no_life"] += 1
            continue
        lo, hi = L["start"] + off, L["end"] + off - 1
        if not (max(0, rp.t - rp.c) <= lo and hi < rp.t):
            out["outside"] += 1
            continue
        if tbar is None and prev[(i, L["start"])] == "death":
            out["skipped_after_death"] += 1
            continue
        if tbar is not None and bar is None:
            out["warm"] += 1
            continue
        res = relabel(rp, i, lo, hi, [k + off for k in kk], vals, theta, bar=bar)
        if res:
            out["relabelled"] += 1
            out["old"] += res["old"]
            out["new"] += res["new"]
    return {k_: round(v, 3) if isinstance(v, float) else v for k_, v in out.items()}


class Thinker:
    def __init__(self, run, agent, n, every, k, s2, text, seed=0, keep=420, lo=30, hi=300, prog=None, review=0, brief="", star="", rubric=None, frames=96, margin=5.0, per=64, fine=True, anchors=24, top=0,
                 relabel=False, shuffle=False, game=False, held=None, zoom=0, tbar=None, dense=0, fine_rubric=False):
        self.run, self.ag, self.n, self.every, self.k, self.s2, self.text, self.top = Path(run), agent, n, every, k, s2, text, top
        self.tbar, self.dense, self.fine_rubric = tbar, int(dense), bool(fine_rubric)
        self.game, self.held, self.notes, self.asks = bool(game), held or (lambda i: 0), {}, {}
        self.zoom, self.zring = int(zoom), {}
        (self.run / "rubrics").mkdir(parents=True, exist_ok=True)
        self.relabel, self.shuffle, self.rng_sh = bool(relabel), bool(shuffle), np.random.default_rng([seed, 31])
        for d in ("judged", "judge_sheets"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.rng, self.keep, self.lo, self.hi, self.prog = np.random.default_rng([seed, 7]), keep, lo, hi, prog
        self.review, self.brief, self.star, self.rubric, self.frames, self.margin, self.per, self.fine, self.anchors = review, brief, star, rubric, frames, margin, per, fine, anchors
        self.ring, self.paid, self.lit, self.lid, self.val, self.sum = {}, {}, {}, {}, {}, np.zeros(n, np.float32)
        self.cur, self.born, self.queue = np.full(n, -1), np.zeros(n, int), []
        self.t_next, self.pending, self.chunk = time.time() + every, [], 1 + max([int(p.stem[1:]) for p in (self.run / "judged").glob("c*.npz")], default=0)
        self.stats = {"rounds": 0, "asked": 0, "answered": 0, "kept": 0, "relabelled": 0, "relabel_old": 0.0, "relabel_new": 0.0, "after_death": 0, "zoom_asked": 0, "zoomed": 0}

    def tick(self, t, frames, d, dark):
        self.sum += d
        if self.zoom and t % 3 == 0:
            self.zring[t] = [cv2.imencode(".jpg", np.ascontiguousarray(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for f in frames]
            if t % 300 == 0:
                for k in [k for k in self.zring if k < t - 10 * self.keep]:
                    self.zring.pop(k)
        if t % 10:
            return
        small = [cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA) for f in frames]
        self.ring[t] = [cv2.imencode(".jpg", np.ascontiguousarray(s[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for s in small]
        self.paid[t], self.lit[t], self.sum = self.sum.copy(), ~np.asarray(dark, bool), np.zeros(self.n, np.float32)
        if self.prog is not None:
            lid = self.prog.lid.copy()
            self.lid[t], self.val[t] = lid, self.prog.sm.copy()
            for i in np.flatnonzero(lid != self.cur):
                if self.cur[i] >= 0:
                    self.queue.append((int(i), int(self.cur[i]), int(self.born[i]), int(t - 10)))
                self.cur[i], self.born[i] = lid[i], t
        for k in [k for k in self.ring if k < t - 10 * self.keep]:
            for m in (self.ring, self.paid, self.lit, self.lid, self.val):
                m.pop(k, None)

    def frame(self, t, i, life=None):
        j = self.ring.get(t)
        if j is None or (life is not None and t in self.lid and self.lid[t][i] != life):
            return np.zeros((192, 256, 3), np.uint8)
        return cv2.imdecode(j[i], cv2.IMREAD_COLOR)[..., ::-1]

    def moment(self, m):
        k, i = m
        life = self.lid[k][i] if k in self.lid else None
        return [self.frame(k - 10 * o, i, life) for o in (2, 1, 0)]

    def ask(self, t, off):
        cand = [(k, i) for k in self.ring if t - 10 * self.hi <= k <= t - 10 * self.lo for i in range(self.n) if self.lit[k][i]]
        if len(cand) < 4 * self.k:
            return
        paid = np.array([self.paid[k][i] for k, i in cand])
        top = [cand[j] for j in np.argsort(-paid)[:self.k] if paid[j] > 0]
        rest = [c for c in cand if c not in set(top)]
        for m in top:
            r = rest[int(self.rng.integers(len(rest)))]
            a, b = (m, r) if self.rng.random() < 0.5 else (r, m)
            img = sheet(self.moment(a), self.moment(b))
            key = f"r{self.stats['rounds']:03d}_{len(self.pending):02d}"
            cv2.imwrite(str(self.run / "judge_sheets" / f"{key}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.pending.append({"key": key, "a": a, "b": b, "top": "A" if a == m else "B", "paid": float(self.paid[m[0]][m[1]]), "row_off": off,
                                 "fut": self.s2.ask(self.text, [img], schema=ANSWER, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += len(top)

    def reviews(self, t, off):
        lo = min(self.ring) if self.ring else t
        self.queue = [q for q in self.queue if q[2] >= lo]
        cand = [q for q in self.queue if (q[3] - q[2]) // 10 + 1 >= 60]
        if not cand:
            return
        peak = {q: max([float(self.val[k][q[0]]) for k in range(q[2], q[3] + 1, 10) if k in self.val and np.isfinite(self.val[k][q[0]])], default=-np.inf) for q in cand}
        top = sorted(cand, key=lambda q: -peak[q])[:self.review // 2]
        rest = [q for q in cand if q not in top]
        pick = top + [rest[j] for j in self.rng.permutation(len(rest))[:self.review - len(top)]]
        for q in pick:
            self.queue.remove(q)
            i, life, born, end = q
            ks = [k for k in range(born, end + 1, 10) if k in self.ring]
            if self.dense:
                kk = dense_ticks(ks, [float(self.val[k][i]) if k in self.val else np.nan for k in ks], self.frames, self.dense)
            else:
                kk = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, min(self.frames, len(ks))).round().astype(int).tolist()))]
            imgs = life_sheets([self.frame(k, i, life) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            key = f"v{self.stats['rounds']:03d}_{len(self.pending):02d}_b{i}"
            if self.stats["rounds"] < 3:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if self.game:
                h = self.held(i)
                rub = self.book(h)
                if rub is None:
                    continue
                text = game_review_prompt(self.brief, h, len(kk), (end - born) // 10, rub, self.fine)
            else:
                text = review_prompt(self.brief, self.star, len(kk), (end - born) // 10, self.rubric, self.fine)
            self.pending.append({"key": key, "kind": "review", "body": i, "life": life, "born": born, "end": end, "peak": round(peak[q], 3), "why": "peak" if q in top else "random", "ticks": kk, "row_off": off,
                                 "fut": self.s2.ask(text, imgs, schema=REVIEW, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += len(pick)

    def book(self, h):
        if h in self.notes:
            return self.notes[h]
        p = self.run / "rubrics" / f"stars{h}.json"
        if p.exists():
            self.notes[h] = json.load(open(p))["stars"]
            return self.notes[h]
        f = self.asks.get(h)
        if f is None:
            self.asks[h] = self.s2.ask(game_rubric_prompt(self.brief, h, fine=self.fine_rubric), [], schema=GAME_RUBRIC, key=f"rubric{h}")
        elif f.done():
            ans = f.result() or {}
            del self.asks[h]
            if ans.get("stars"):
                json.dump(ans, open(p, "w"), indent=1)
                self.notes[h] = ans["stars"]
                return self.notes[h]
        return None

    def chunk_of(self, ks, p, gap=50):
        rp = self.ag.replay
        wins = [rp.window(k + p["row_off"], p["body"]) for k, _ in ks]
        anc, wins = [x for x, w in zip(ks, wins, strict=True) if w is not None], [w for w in wins if w is not None]
        prs = review_pairs([k for k, _ in anc], [v for _, v in anc], self.margin, self.per, self.rng, gap=gap)
        if prs:
            fs = np.stack([w[2] for w in wins])
            fs[:, 0] = True
            ia, ib, yy = (np.array(c) for c in zip(*prs, strict=True))
            tmp = self.run / "judged" / f"t{self.chunk:04d}.npz"
            np.savez(tmp, xs=np.stack([w[0] for w in wins]), **{"as": np.stack([w[1] for w in wins])}, fs=fs, ia=ia, ib=ib, y=yy.astype(np.float32),
                     ts=np.array([k for k, _ in anc], np.int64), rs=np.array([v for _, v in anc], np.float32))
            os.replace(tmp, self.run / "judged" / f"c{self.chunk:04d}.npz")
            self.chunk += 1
            self.stats["kept"] += len(prs)
        return len(prs)

    def zoom_on(self, cands):
        for rise, p, k0, k1, r0, r1 in sorted(cands, key=lambda c: -c[0])[:self.zoom]:
            lo, hi = max(int(p["born"]), k0 - 30), min(int(p["end"]), k1 + 30)
            ks = [k for k in range(lo - lo % 3, hi + 1, 3) if k in self.zring and k >= lo]
            if len(ks) < 8:
                continue
            i, rub = int(p["body"]), self.book(self.held(int(p["body"])))
            if rub is None:
                continue
            imgs = life_sheets([cv2.imdecode(self.zring[k][i], cv2.IMREAD_COLOR)[..., ::-1] for k in ks], [f"#{n + 1}  t={(k - p['born']) / 10:.1f}s" for n, k in enumerate(ks)])
            key = f"z{self.stats['rounds']:03d}_b{i}"
            if self.stats["zoom_asked"] < 3:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            text = game_zoom_prompt(self.brief, self.held(i), len(ks), (ks[-1] - ks[0]) / 10, rub, r0, r1)
            self.pending.append({"key": key, "kind": "zoom", "body": i, "life": p["life"], "born": p["born"], "end": p["end"], "rise": round(rise, 2), "ticks": ks, "row_off": p["row_off"],
                                 "fut": self.s2.ask(text, imgs, schema=REVIEW, key=key, scale=1)})
            self.stats["zoom_asked"] += 1

    def collect(self):
        rows, rp, cands = {k: [] for k in Judged.KEYS}, self.ag.replay, []
        with open(self.run / "judge.jsonl", "a") as fh:
            for p in self.pending:
                if p.get("kind") == "zoom":
                    ans = p.pop("fut").result() or {}
                    got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
                    ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
                    kept = self.chunk_of(ks, p, gap=6) if len(ks) >= 4 else 0
                    fh.write(json.dumps({k: v for k, v in p.items() if k != "ticks"} | {"frames": len(p["ticks"]), "answered": len(got), "pairs": kept,
                                                                                         "progress": [round(v, 1) for _, v in ks]}) + "\n")
                    self.stats["zoomed"] += bool(got)
                    continue
                if p.get("kind") == "review":
                    ans = p.pop("fut").result() or {}
                    got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
                    ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
                    rel = self.hindsight(p, ks, rp)
                    if self.zoom and len(ks) >= 4:
                        v = np.array([x for _, x in ks], float)
                        sm = np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")
                        up = sm[1:] - sm[:-1]
                        if self.dense:
                            up = np.where(sm[1:] >= np.percentile(sm, 70), up, -np.inf)
                        j = int(np.argmax(up))
                        if sm[j + 1] - sm[j] >= 2.0:
                            cands.append((float(sm[j + 1] - sm[j]), p, int(ks[j][0]), int(ks[j + 1][0]), float(sm[j]), float(sm[j + 1])))
                    idx = set(np.linspace(0, len(ks) - 1, min(self.anchors, len(ks))).round().astype(int).tolist()) if ks else set()
                    if self.top:
                        idx |= set([int(j) for j in np.argsort([-v for _, v in ks], kind="stable") if int(j) not in idx][:self.top])
                    anc = [ks[q] for q in sorted(idx)]
                    wins = [rp.window(k + p["row_off"], p["body"], state=True) for k, _ in anc]
                    anc, wins = [x for x, w in zip(anc, wins, strict=True) if w is not None], [w for w in wins if w is not None]
                    prs = review_pairs([k for k, _ in anc], [v for _, v in anc], self.margin, self.per, self.rng)
                    kept = len(prs)
                    if prs:
                        fs = np.stack([w[2] for w in wins])
                        zs0 = np.stack([w[4] for w in wins])
                        if self.ag.burn_in:
                            fs[:, 0] |= (zs0 < 0).any(-1)
                        else:
                            fs[:, 0] = True
                        ia, ib, yy = (np.array(c) for c in zip(*prs, strict=True))
                        tmp = self.run / "judged" / f"t{self.chunk:04d}.npz"
                        np.savez(tmp, xs=np.stack([w[0] for w in wins]), **{"as": np.stack([w[1] for w in wins])}, fs=fs, ia=ia, ib=ib, y=yy.astype(np.float32),
                                 ts=np.array([k for k, _ in anc], np.int64), rs=np.array([v for _, v in anc], np.float32),
                                 hs0=np.stack([w[3] for w in wins]), zs0=zs0, scs=np.stack([w[5] for w in wins]))
                        os.replace(tmp, self.run / "judged" / f"c{self.chunk:04d}.npz")
                        self.chunk += 1
                        self.stats["kept"] += kept
                    fh.write(json.dumps({k: v for k, v in p.items() if k != "ticks"} | {"frames": len(p["ticks"]), "answered": len(got), "pairs": kept,
                                                                                         "progress": [round(v, 1) for _, v in ks], "relabel": rel} | (
                        {"tk": [int(k) for k, _ in ks]} if self.dense else {})) + "\n")
                    self.stats["answered"] += bool(got)
                    continue
                ans = p.pop("fut").result()
                more = (ans or {}).get("more")
                w = [rp.window(p[s][0] + p["row_off"], p[s][1]) for s in ("a", "b")]
                ok = more in LABEL and all(x is not None for x in w)
                fh.write(json.dumps({k: v for k, v in p.items()} | {"more": more, "why": (ans or {}).get("why"), "kept": ok}) + "\n")
                self.stats["answered"] += more is not None
                if ok:
                    for s, (x, a_, f_) in zip("ab", w):
                        f_ = f_.copy()
                        f_[0] = True
                        rows["x" + s].append(x)
                        rows["a" + s].append(a_)
                        rows["f" + s].append(f_)
                    rows["y"].append(LABEL[more])
        self.pending = []
        if self.zoom and cands:
            self.zoom_on(cands)
        if rows["y"]:
            tmp = self.run / "judged" / f"t{self.chunk:04d}.npz"
            np.savez(tmp, **{k: np.stack(v).astype(np.float32) if k == "y" else np.stack(v) for k, v in rows.items()})
            os.replace(tmp, self.run / "judged" / f"c{self.chunk:04d}.npz")
            self.chunk += 1
            self.stats["kept"] += len(rows["y"])

    def hindsight(self, p, ks, rp):
        if not self.relabel or len(ks) < 3 or self.prog is None:
            return None
        if self.tbar is None and self.prog.began.get((int(p["body"]), int(p["life"])), "restart") == "death":
            self.stats["after_death"] += 1
            return {"skipped": "after_death"}
        vals = np.array([v for _, v in ks], float)
        if self.shuffle:
            vals = self.rng_sh.permutation(vals)
        bar = None
        if self.tbar is not None:
            bar = self.tbar.value()
            self.tbar.add(vals)
            if bar is None:
                self.stats["warm"] = self.stats.get("warm", 0) + 1
                return {"skipped": "warm"}
        off, i = p["row_off"], int(p["body"])
        s0, s1 = self.prog.spans.get((i, int(p["life"])), (p["born"], p["end"] + 1))
        lo, hi = s0 + off, s1 + off - 1
        res = relabel(rp, i, lo, hi, [k + off for k, _ in ks], vals, bar=bar)
        if res is None:
            return {"skipped": "outside"}
        self.stats["relabelled"] += 1
        self.stats["relabel_old"] += res["old"]
        self.stats["relabel_new"] += res["new"]
        return res

    def step(self, t, off):
        if self.pending and all(p["fut"].done() for p in self.pending):
            self.collect()
        if not self.pending and time.time() >= self.t_next:
            (self.reviews if self.review else self.ask)(t, off)
            self.t_next = time.time() + self.every


class Trace:
    def __init__(self, run, agent, after=200, back=200):
        self.path, self.agent, self.after, self.back, self.rec, self.done, self.ring = Path(run) / "trace.json", agent, after, back, None, False, []

    @torch.no_grad()
    def probs(self, h, z):
        a = self.agent
        with a.amp():
            f = torch.cat([h, z], -1)
            g0, m0 = torch.zeros_like(f), torch.zeros(len(f), device=f.device)
            p, b = policy(a.actor(f, g0, m0))
            r, v = a.twohot.mean(a.rew(f)), a.value(f, g0, m0)
        return {"stick": p[0].float().cpu().numpy().round(4).tolist(), "buttons": b[0].float().cpu().numpy().round(4).tolist(), "reward_pred": round(float(r[0]), 4), "value": round(float(v[0]), 4),
                "progress": round(float(a.progress(f.float())[0]), 4)}

    def tick(self, t, frames, act):
        a = self.agent
        self.ring = (self.ring + [(t, a.h.clone(), a.z.clone(), act.copy(), np.stack([cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA) for f in frames]))])[-(self.back + 1):]
        if self.rec is not None and not self.done and a.updates >= self.rec["updates_at_event"] + self.after:
            self.rec["after"] = self.probs(self.h0, self.z0)
            self.rec["updates_after"] = a.updates
            b, c = np.array(self.rec["before"]["stick"]), np.array(self.rec["after"]["stick"])
            self.rec["stick_tv_distance"] = round(float(0.5 * np.abs(b - c).sum()), 4)
            self.rec["button_change"] = (np.array(self.rec["after"]["buttons"]) - np.array(self.rec["before"]["buttons"])).round(4).tolist()
            self.rec["value_change"] = round(self.rec["after"]["value"] - self.rec["before"]["value"], 4)
            self.path.write_text(json.dumps(self.rec, indent=1))
            self.done = True

    def event(self, e, row, value):
        a = self.agent
        if self.rec is not None or not a.learn or a.online == 0:
            return
        i = e["body"]
        old = [r for r in self.ring if r[0] <= e["a"]]
        if not old:
            return
        t0, h0, z0, a0, f0 = old[max(0, len(old) - 10)]
        slot = row % a.replay.c
        self.rec = {"body": i, "kind": e["kind"], "paid": e.get("paid"), "fade": [e["a"], e["b"]], "state_tick": int(t0), "updates_at_event": a.updates, "reward_written": value,
                    "stored_row": {"row": int(row), "slot": int(slot), "reward": float(a.replay.r[slot, i]), "first": bool(a.replay.f[slot, i]), "prev_action": a.replay.a[slot, i].tolist()},
                    "executed_pads": [r[3][i].tolist() for r in old], "before": self.probs(h0[i:i + 1], z0[i:i + 1])}
        self.h0, self.z0 = h0[i:i + 1], z0[i:i + 1]
        tiles = [r[4][i] for r in old[-12:]]
        tiles += [np.zeros_like(tiles[0])] * (12 - len(tiles))
        cv2.imwrite(str(self.path.with_suffix(".jpg")), np.concatenate([np.concatenate(tiles[j:j + 6], 1) for j in (0, 6)], 0)[..., ::-1])


@torch.no_grad()
def effect(agent, k=512):
    x, a, r, f = agent.batch()[:4]
    with agent.amp():
        h, z, _, _ = agent.observe_seq(torch.as_tensor(x[:4], device=agent.dev), onehot(torch.as_tensor(a[:4], device=agent.dev)), torch.as_tensor(f[:4], device=agent.dev))
        h, z = h[:, :-1].flatten(0, 1)[:k], z[:, :-1].flatten(0, 1)[:k]
        real = onehot(torch.as_tensor(a[:4, 1:].reshape(-1, 1 + NB)[:k], device=agent.dev))
        other = real[torch.randperm(len(real), device=agent.dev)]
        p, q = agent.rssm.prior(agent.rssm.step(h, z, real)), agent.rssm.prior(agent.rssm.step(h, z, other))
    return round(float((p * (p.log() - q.log())).sum((-2, -1)).mean()), 5)


def operate(agent, run, rng, tag):
    from couch.agent.surgery import surgery
    t0 = time.time()
    rep = {"tag": tag, "updates": agent.updates, "online_updates": agent.online} | surgery(agent, agent.stores, rng) | {"seconds": round(time.time() - t0, 1)}
    with open(Path(run) / "surgery.jsonl", "a") as fh:
        fh.write(json.dumps(rep) + "\n")
    print("SURGERY " + json.dumps(rep), flush=True)
    return rep


def knobs(a):
    return dict(seed=a.seed, shuffle=bool(a.shuffle), beta=a.beta, ratio=a.ratio, cap=a.cap, size=a.size, old=a.old, batch=a.batch, contrast=a.contrast, goal_p=a.goal_p, mc=a.mc, sil=a.sil,
                stick=a.stick, lr=a.lr)


def stores_of(a):
    return [s for s in a.stores.split(",") if s] or [str(Path("/home/yezus/agent") / x["store"]) for x in json.load(open(CLEAN))["clean"]]


def wire(agent, a, run):
    if a.pawr is not None:
        agent.pawr, agent.pawr_k = float(a.pawr), int(a.pawr_k)
    if a.pawr_warm is not None:
        agent.pawr_warm = int(a.pawr_warm)
    if getattr(a, "pain_k", None) is not None:
        agent.pain_k = int(a.pain_k)
    if getattr(a, "pain_c", None) is not None:
        agent.pain_c = float(a.pain_c)
    if getattr(a, "pain_out", None) is not None:
        agent.pain_out = bool(a.pain_out)
    if getattr(a, "learn_keep", None) is not None:
        agent.learn_keep = bool(a.learn_keep)
    if getattr(a, "signed", None) is not None:
        agent.signed = float(a.signed)
    if getattr(a, "kl_actor", None) is not None:
        agent.kl_actor = float(a.kl_actor)
    if getattr(a, "actor_slow_rate", None) is not None:
        agent.slow_rate = float(a.actor_slow_rate)
    if getattr(a, "bc", None) is not None:
        agent.bc = float(a.bc)
    for k, cast in (("use_sc", bool), ("wm_senses", bool), ("ps_wm", float), ("pain_im", float), ("cont_im", bool), ("burn_in", int), ("live_focus", float), ("sense_adv", float), ("focus_harm", bool),
                    ("focus_front", bool)):
        if getattr(a, k, None) is not None:
            setattr(agent, k, cast(getattr(a, k)))
    if getattr(a, "progress", 0):
        agent.pay_cfg = {"alpha": a.ps_alpha, "theta": a.ps_theta, "median": a.ps_median, "records": a.pay in ("records", "bar"), "cost": a.death_cost, "period": round(a.restart_every * 600)} | (
            {"bar": True} if a.pay == "bar" else {})
    if agent.replay is not None:
        agent.replay.pain_returns = not agent.pain_out
    if agent.pawr and not (a.pay in ("records", "bar") and a.death_cost > 0 and not a.shuffle and 1 <= agent.pawr_k <= agent.T - 10):
        raise SystemExit("--pawr needs --pay records with --death-cost > 0 (it reads deaths as the replay's negative rewards), no --shuffle, and 1 <= --pawr-k <= T - 10")


def publish(agent, run):
    tmp = Path(run) / "pub.tmp"
    torch.save({"model": agent.state_dict(), "updates": agent.updates, "online": agent.online}, tmp)
    os.replace(tmp, Path(run) / "pub.pt")


def learner(cfg, src, arrays):
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device(a.learn_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    agent = load(src, a.envs, dev, learn=True, replay=False, arrays=arrays, **knobs(a))
    wire(agent, a, run)
    if getattr(a, "health", ""):
        use_health(agent, a.health)
    if a.old > 0:
        agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: open(run / "stores.jsonl", "a").write(s + "\n"), focus=a.focus, blind=bool(a.shuffle), seed=a.seed)
        if agent.shuffle:
            agent.prefill()
        agent.stores.start(a.seed, agent.T, workers=12)
    rng = np.random.default_rng(54321)
    agent.ps_delta, agent.imag_ps = a.ps_huber, a.imag_ps
    judged, ps = (Judged(run / "judged", shuffle=bool(a.judged_shuffle), seed=a.seed, cap=a.judged_cap, tau=a.ps_tau, front=a.judged_front, share=a.judged_share, deter=agent.rssm.deter, by=a.judged_front_by)
                  if a.progress else None), {}
    if judged is not None and a.judged_front:
        judged.frontier()
    publish(agent, run)
    t0 = t_pub = t_log = t_op = t_keep = t_jr = t_fr = time.time()
    last = (agent.updates, agent.replay.t, t0)
    parent = torch.multiprocessing.parent_process()
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if not agent.due():
            time.sleep(0.01)
            continue
        jd = judged if judged is not None and agent.ps_wm > 0 and len(judged) and (agent.online + 1) % a.ps_every == 0 else None
        agent.train_step(log=agent.updates % 25 == 0, judged=jd)
        agent.online += 1
        if jd is not None:
            ps = dict(agent.ps_last)
        elif judged is not None and len(judged) and agent.online % a.ps_every == 0:
            ps = agent.ps_step(judged)
        now = time.time()
        if judged is not None and now - t_jr >= 30:
            judged.refresh()
            t_jr = now
        if judged is not None and a.judged_front and now - t_fr >= 300:
            judged.frontier()
            t_fr = now
        if now - t_pub >= a.pub_every:
            publish(agent, run)
            t_pub = now
        if now - t_log >= a.log_every:
            u, t, w = last
            row = {"phase": "learner", "minutes": round((now - t0) / 60, 2), "updates": agent.updates, "online_updates": agent.online, "replay_t": agent.replay.t,
                   "updates_per_s": round((agent.updates - u) / (now - w), 2), "replayed_per_new_step": round((agent.updates - u) * agent.B * agent.T / max(1, (agent.replay.t - t) * agent.n), 2)}
            row |= {k: round(v, 5) for k, v in agent.stats.items()} | ({k: round(v, 5) for k, v in (ps | agent.ps_eval(judged)).items()} | {"judged": len(judged)} if judged is not None and ps else {})
            if judged is not None and judged.reserve:
                sc = [judged.score[i] for i in judged.reserve]
                row |= {"reserve": len(judged.reserve), "reserve_score_min": round(min(sc), 4), "reserve_score_max": round(max(sc), 4), "reserve_chunks": [judged.seen[i] for i in judged.reserve]}
            with open(run / "learn.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            last, t_log = (agent.updates, agent.replay.t, now), now
        if agent.stores is not None and now - t_op >= 300:
            operate(agent, run, rng, f"learner u{agent.updates}")
            t_op = time.time()
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            agent.save(run / f"ckpt_u{agent.updates}.pt")
            t_keep = now
    agent.save(run / "learner.pt")
    publish(agent, run)


def ps_pre(agent, run, judged, updates, log_every=100):
    t0 = time.time()
    for u in range(updates):
        st = agent.ps_step(judged)
        if (u + 1) % log_every == 0:
            row = {"phase": "ps_pre", "update": u + 1, "minutes": round((time.time() - t0) / 60, 2), "judged": len(judged)} | {k: round(v, 5) for k, v in (st | agent.ps_eval(judged)).items()}
            with open(Path(run) / "log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


def offline(agent, run, updates, log_every=200, every=2000, keep=False):
    t0, last, rng = time.time(), time.time(), np.random.default_rng(12345)
    operate(agent, run, rng, "offline 0")
    for u in range(updates):
        s = agent.train_step(log=(u + 1) % log_every == 0)
        if (u + 1) % log_every == 0:
            now = time.time()
            row = {"phase": "offline", "updates": agent.updates, "minutes": round((now - t0) / 60, 2), "updates_per_s": round(log_every / (now - last), 2)} | {k: round(v, 5) for k, v in s.items()}
            if (u + 1) % (log_every * 5) == 0:
                row["action_effect_kl"] = effect(agent)
            with open(Path(run) / "log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            last = now
        if (u + 1) % every == 0:
            operate(agent, run, rng, f"offline {u + 1}")
            agent.save(Path(run) / "parent.pt")
            if keep:
                agent.save(Path(run) / f"ckpt_u{agent.updates}.pt")
        if (Path(run) / "STOP").exists():
            break
    operate(agent, run, rng, "offline end")


def loop(env, agent, senses, run, n, stop, telem=None, archive=None, trace=None, marks=(), log_every=60.0, rt=False, keep_min=0.0, pub=None, capture=None, progress=None, thinker=None,
         trace_min=0.25, pain=None, counters=None, coin_pay=0.1, star_pay=20.0, novelty=None, novelty_pay=0.0, scalars=None, death_at="b"):
    run = Path(run)
    t = agent.steps
    off = (agent.replay.t - agent.steps) if agent.learn else 0
    frames = env.step(pads(np.tile(np.array([12] + [0] * NB, np.uint8), (n, 1)), n))
    t_wall, t_log, last = time.time(), time.time(), {"t": t, "u": agent.updates, "time": time.time()}
    t_op, rng_op, t_keep = time.time(), np.random.default_rng(54321), time.time()
    fresh = lambda: {"death": 0, "arrival": 0, "paid": 0, "unread": 0, "gameover": 0, "written": 0, "late": 0, "press": np.zeros(NB), "ticks": 0, "lat": [], "age": [], "stick": np.zeros(STICK), "coin": 0, "star": 0, "novel": 0.0, "new_cells": 0, "held": 0}
    acc = fresh()
    while not stop(t, time.time() - t_wall):
        first = env.dones()
        tok, lives, dark, events = senses(t, frames, first)
        restart = np.zeros(n, bool)
        for e in events:
            acc[e["kind"]] = acc.get(e["kind"], 0) + 1
            v = -1.0 if e["kind"] == "death" else 1.0 if e["kind"] == "arrival" and e.get("paid") else 0.0
            acc["paid"] += int(bool(e.get("paid")))
            if e.get("gameover"):
                restart[e["body"]] = True
                acc["gameover"] += 1
            if novelty is not None and e["kind"] == "death":
                novelty.reset(int(e["body"]))
            if progress is not None:
                v = progress.death(e[death_at] + off, e["body"], t) if e["kind"] == "death" else 0.0
            elif v and agent.learn:
                ok = agent.replay.reward(e["b"] + off, e["body"], v)
                acc["written" if ok else "late"] += 1
                if trace is not None:
                    trace.event(e, e["b"] + off, v)
            with open(run / "events.jsonl", "a") as fh:
                fh.write(json.dumps({"kind": "fade", "tick": int(t), "reward": v} | {k: (v_ if not isinstance(v_, np.generic) else v_.item()) for k, v_ in e.items()}) + "\n")
        sensed = agent.read_health(tok) if scalars is not None and bool(agent.health_ok) else None
        sc = scalars.step(t, first, dark, sensed, lives, counters, progress) if scalars is not None else None
        row = agent.observe(tok, np.zeros(n, np.float32), first, sc=sc, sensed=sensed)
        if pain is not None:
            pain.step(row, first, dark, t)
        if novelty is not None and senses.emb is not None:
            for i in np.flatnonzero(np.asarray(first, bool)):
                novelty.reset(int(i))
            made = novelty.made
            ri, _ = novelty.step(senses.emb, ~np.asarray(dark, bool))
            for i in np.flatnonzero(ri > 0) if agent.learn else []:
                ok = agent.replay.reward(row, int(i), float(novelty_pay * ri[i]), death=False, note=0.1, counter=True)
                acc["late"] += int(not ok)
            acc["novel"] += float(ri.sum())
            acc["new_cells"] += novelty.made - made
        if counters is not None and senses.read is not None:
            rd = senses.read
            for i, tick, kind, cnt in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                v = coin_pay * cnt if kind == "coin" else star_pay
                ok = agent.replay.reward(tick + off, int(i), float(v), death=False, note=0.1, counter=True) if agent.learn else True
                acc[kind] += cnt
                acc["written" if ok else "late"] += 1
                if kind == "star":
                    with open(run / "events.jsonl", "a") as fh:
                        fh.write(json.dumps({"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(counters.star_ref[i]), "written": bool(ok)}) + "\n")
                    if progress is not None:
                        progress.end(int(i), t, "star")
                    if novelty is not None:
                        novelty.reset(int(i))
        if progress is not None:
            d, pnow = progress.step(row, first, dark, t)
            if thinker is not None:
                thinker.tick(t, frames, d, dark)
                thinker.step(t, off)
            if trace is not None and d.max() >= trace_min:
                i = int(d.argmax())
                trace.event({"body": i, "kind": "progress", "paid": True, "a": t, "b": t, "progress": float(pnow[i])}, row, float(d[i]))
        act = agent.act()
        if trace is not None:
            trace.tick(t, frames, act)
        if archive is not None:
            archive.add(t, frames, act, lives, first)
        if restart.any():
            env.restart(restart)
            with open(run / "events.jsonl", "a") as fh:
                for i in np.flatnonzero(restart):
                    fh.write(json.dumps({"kind": "reset", "env": int(i), "tick": int(t), "why": "game over (own sense)"}) + "\n")
        frames = env.step(pads(act, n))
        if telem is not None:
            telem.add(t, env.telem())
        if capture is not None:
            capture.add(t, frames)
        acc["press"] += act[:, 1:].sum(0)
        acc["held"] += int(agent.held.sum())
        acc["stick"] += np.bincount(act[:, 0], minlength=STICK)
        acc["ticks"] += n
        if rt:
            lat = env.latency_ms()
            acc["lat"] += lat[np.isfinite(lat)].tolist()
            acc["age"] += env.stats()["frame_age_ms"].tolist()
        if agent.learn and pub is None:
            agent.train()
        elif pub is not None and time.time() - pub["check"] >= 5:
            pub["check"] = time.time()
            if not pub["proc"].is_alive():
                raise RuntimeError(f"the learner process exited with code {pub['proc'].exitcode}")
            m = pub["path"].stat().st_mtime_ns if pub["path"].exists() else 0
            if m != pub["mtime"]:
                sd = torch.load(pub["path"], map_location=agent.dev, weights_only=False)
                if progress is not None:
                    progress.pre()
                agent.load_state_dict(sd["model"])
                agent.updates, agent.online, pub["mtime"] = sd["updates"], sd["online"], m
                if progress is not None:
                    progress.rebase()
        t += 1
        bh = t * n / 36000
        while marks and bh >= marks[0]:
            agent.save(run / f"ckpt_{marks.pop(0):g}h.pt")
        if time.time() - t_log >= log_every:
            now = time.time()
            p = acc["stick"] / max(acc["stick"].sum(), 1)
            row = {"tick": t, "minutes": (now - t_wall) / 60, "body_hours": round(bh, 4), "updates": agent.updates, "online_updates": agent.online,
                   "env_steps_per_s": round((t - last["t"]) * n / (now - last["time"]), 1), "updates_per_s": round((agent.updates - last["u"]) / (now - last["time"]), 2),
                   **{k: acc[k] for k in ("death", "arrival", "paid", "unread", "gameover", "written", "late", "coin", "star", "new_cells")}, "novel": round(acc["novel"], 3),
                   "cells": novelty.k if novelty is not None else None, "held": round(acc["held"] / max(acc["ticks"], 1), 4), "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())),
                   "stick_entropy": round(float(-(p[p > 0] * np.log(p[p > 0])).sum()), 3), "lives": lives.tolist()}
            if rt and acc["lat"]:
                row |= {"capture_to_pad_ms_p50": round(float(np.percentile(acc["lat"], 50)), 2), "capture_to_pad_ms_p99": round(float(np.percentile(acc["lat"], 99)), 2),
                        "frame_age_ms_p99": round(float(np.percentile(acc["age"], 99)), 2), "deadline": env.deadline_stats()}
            if progress is not None:
                row["progress"] = progress.report() | ({"judge": dict(thinker.stats) | ({"s2": thinker.s2.stats()})} if thinker is not None else {})
            if pain is not None:
                row["pain"] = pain.report()
            if agent.learn and agent.online and pub is None:
                row |= {k: round(v, 5) for k, v in agent.stats.items()} | {"action_effect_kl": effect(agent)}
            with open(run / "log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            last, t_log, acc = {"t": t, "u": agent.updates, "time": now}, now, fresh()
        if agent.learn and pub is None and agent.stores is not None and time.time() - t_op >= 300:
            operate(agent, run, rng_op, f"online tick {t}")
            t_op = time.time()
        if agent.learn and pub is None and keep_min and time.time() - t_keep >= keep_min * 60:
            agent.save(run / f"ckpt_u{agent.updates}.pt")
            t_keep = time.time()
        if (run / "STOP").exists():
            break
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this many game body-hours of online play")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this many wall minutes of online play")
    ap.add_argument("--rt", type=int, default=0, help="the real-time fleet (frozen reads); 0 = lock-step")
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--ckpt", default="", help="start from this checkpoint")
    ap.add_argument("--resume", type=int, default=1, help="continue <run>/learner.pt with its replay if present")
    ap.add_argument("--offline", type=int, default=0, help="updates on the clean own-play stores before any new play (sleep); parent.pt is saved after them")
    ap.add_argument("--stores", default="", help="comma-separated stores; default: every store in CLEAN_STORES.json")
    ap.add_argument("--old", type=float, default=0.5, help="share of each online batch drawn from the stored own play")
    ap.add_argument("--shuffle", type=int, default=0, help="the shuffled-reward twin: reward targets and imagined rewards permuted within each batch")
    ap.add_argument("--beta", type=float, default=0.05, help="curiosity weight: its normalised advantage (ensemble disagreement, own critic and scale) is added at this weight to the outcome advantage (-1 per life lost, +1 per new scene)")
    ap.add_argument("--ratio", type=float, default=64.0, help="replayed online steps per online environment step")
    ap.add_argument("--cap", type=int, default=600_000)
    ap.add_argument("--size", default="S")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gpus", default="2", help="CUDA indices the games render on")
    ap.add_argument("--marks", default="", help="online game body-hours at which ckpt_<h>h.pt is saved")
    ap.add_argument("--restart-every", type=float, default=30.0, help="lock-step: relaunch each game after this many game-minutes, keeping its save (H4 game restart)")
    ap.add_argument("--archive", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--focus", type=float, default=0.25, help="share of stored sequences sampled around a sensed death or new-scene arrival (event-prioritised replay)")
    ap.add_argument("--surgery-every", type=int, default=2000)
    ap.add_argument("--log-every", type=float, default=60.0, help="seconds between log rows")
    ap.add_argument("--sil", type=float, default=1.0, help="weight of self-imitation: each remembered press is imitated in proportion to how far its exact discounted return beat the critic's value of that moment (presses that did no better are not imitated)")
    ap.add_argument("--stick", type=float, default=None, help="each tick, the previous pad is held with this probability instead of the actor's new sample (default: the checkpoint's)")
    ap.add_argument("--learn-device", default="", help="train in a separate process on this device while the play loop runs (shared replay; weights published every --pub-every s)")
    ap.add_argument("--pub-every", type=float, default=15.0)
    ap.add_argument("--load-replay", type=int, default=1, help="when starting from a checkpoint, also load its saved replay (<stem>_replay.npz) if the body count matches")
    ap.add_argument("--mc", type=float, default=1.0, help="weight of the critic loss toward each remembered tick's exact discounted return of sensed rewards (credit along all of remembered time, gamma 0.997)")
    ap.add_argument("--lr", type=float, default=1e-4, help="actor and critic learning rate")
    ap.add_argument("--offline-beta", type=float, default=0.0, help="curiosity weight (on its normalised advantage) while learning offline from stored play")
    ap.add_argument("--fresh-heads", type=int, default=0, help="with --init: re-initialise the reward head, critic and actor (the world model is kept), so the arm learns them only from its own targets")
    ap.add_argument("--keep", type=int, default=0, help="keep a checkpoint ckpt_u<updates>.pt at every surgery point (for frozen gameplay reads during training)")
    ap.add_argument("--keep-min", type=float, default=0.0, help="live play: keep a checkpoint ckpt_u<updates>.pt every this many wall minutes")
    ap.add_argument("--contrast", type=float, default=1.0, help="weight of the own-command loss: imagined futures under the executed pads must beat swapped pads")
    ap.add_argument("--goal-p", type=float, default=0.25, help="share of imagined starts given a hindsight goal (a state the same play reached 4-48 ticks later)")
    ap.add_argument("--labels", default="", help="the own-sense label cache of the stores (default <run>/../labels)")
    ap.add_argument("--init", default="", help="initialise matching weights from this checkpoint (e.g. a world model pretrained by an earlier card), non-strict")
    ap.add_argument("--frames", type=int, default=0, help="1: save one frame per body per game-second at 256x192 (JPEG) under frames/, keyed by the tick of its telemetry row")
    ap.add_argument("--progress", type=int, default=0, help="1: the only reward is the change of the progress sense per tick (a head on the world model's state trained on the thinker's pair judgements); arrivals pay nothing; a death forfeits the life's positive progress")
    ap.add_argument("--judged-boot", default="", help="a directory of judged chunks (c*.npz) or one chunk, copied into <run>/judged/ at the start")
    ap.add_argument("--judged-shuffle", type=int, default=0, help="1: the control - the sense learns from the thinker's answers permuted across the pairs of each chunk")
    ap.add_argument("--ps-pre", type=int, default=0, help="before play, train the progress sense this many updates on the judged pairs")
    ap.add_argument("--ps-every", type=int, default=4, help="one progress-sense update every this many learner updates")
    ap.add_argument("--clear-rewards", type=int, default=0, help="1: the loaded replay keeps its observations but none of its old rewards")
    ap.add_argument("--note", type=float, default=0.1, help="progress writes at least this large are replay events (focus)")
    ap.add_argument("--ps-alpha", type=float, default=0.9, help="the paid progress follows the sense smoothed per tick with this factor (about 1 s), so its jitter is not paid")
    ap.add_argument("--ps-theta", type=float, default=0.5, help="progress is paid when the smoothed sense has moved at least this far since the last payment of the life; the payments still sum to the life's net change")
    ap.add_argument("--judge-every", type=float, default=0.0, help="seconds between the thinker's rounds: the moments the policy was paid most for, each beside a random own moment, judged and added to the sense's pairs (0 = off)")
    ap.add_argument("--judge-pairs", type=int, default=16)
    ap.add_argument("--judge-review", type=int, default=0, help="whole-life reviews per round instead of pairs: lives that just ended (half those whose smoothed sense peaked highest, half random), each shown as --judge-frames frames in time order; the thinker rates every frame's progress toward the star and pairs of the same life become the sense's labels")
    ap.add_argument("--judge-rubric", default="", help="review mode: the thinker's own milestones toward the star (JSON); written once by the thinker from the brief if absent")
    ap.add_argument("--judge-top", type=int, default=0, help="review mode: each review also stores this many extra anchors at the frames the thinker rated highest")
    ap.add_argument("--judge-frames", type=int, default=96)
    ap.add_argument("--judge-margin", type=float, default=5.0, help="review mode: two frames whose rated progress differs by at most this are labelled equal")
    ap.add_argument("--judge-per", type=int, default=64, help="review mode: labelled pairs per review, half ordered and half equal where available")
    ap.add_argument("--judge-fine", type=int, default=1, help="review mode: ask for finer ratings (the same spot the same number, nearer the way on higher inside an area, one decimal)")
    ap.add_argument("--ps-tau", type=float, default=0.0, help="review chunks with the thinker's per-anchor ratings: the sense learns from pairs of any two anchors of one review at least 5 s apart, labelled sigmoid(rating difference / tau), so its difference fits the ratings' difference / tau (0 = the stored hard pairs with the --judge-margin band)")
    ap.add_argument("--ps-huber", type=float, default=0.0, help="with --ps-tau: the sense regresses its difference on the two anchors' rating difference / tau with a Huber loss of this delta (big misses keep pulling, unlike the sigmoid labels' bounded pull); pairs without ratings keep the Bradley-Terry loss; 0 = Bradley-Terry on sigmoid(difference / tau)")
    ap.add_argument("--imag-ps", type=float, default=0.0, help="imagination's reward adds this weight x the progress sense's change along each imagined path, so imagined moves that lose progress cost what they will be paid (the reward head alone cannot predict payments delayed by the 20-s median, R247); 0 = the reward head alone")
    ap.add_argument("--judged-front", type=int, default=0, help="the frontier reserve: the review chunks whose thinker ratings rise most inside the life (top anchor minus the life's first; a review's own offset cancels), rescored every 5 minutes and kept beyond --judged-cap - the furthest the agent has got, as the thinker saw it")
    ap.add_argument("--judged-share", type=float, default=0.0, help="share of each sense batch drawn from the frontier reserve")
    ap.add_argument("--judged-cap", type=int, default=200, help="review chunks (one per reviewed life) kept in the learner's memory, newest first; older ones stay on disk")
    ap.add_argument("--judge-anchors", type=int, default=24, help="review mode: frames per review whose observation windows are stored; the labelled pairs are drawn among them")
    ap.add_argument("--judge-keep", type=int, default=900, help="review mode: game-seconds of frames kept per body for reviews (a life must still be whole in it when its review is asked)")
    ap.add_argument("--ps-median", type=int, default=0, help="ticks: the paid level is the median of the smoothed sense over this many lit ticks, so a view must last about half of them to move it; its change is paid up and down in steps of at least --ps-theta, summing to the life's net change; 0 = the smoothed sense itself (R226)")
    ap.add_argument("--death-cost", type=float, default=0.0, help="a sensed death writes minus the life's paid progress minus this")
    ap.add_argument("--repay", type=int, default=0, help="1: when starting from another run's replay, rewrite its rewards under --ps-median, --ps-theta and --death-cost from its own stored payments (within a life their running sum is the paid sense level) instead of keeping or clearing them")
    ap.add_argument("--pay", default="median", choices=("median", "records", "bar"), help="bar: records inside each life paid only above the bar - the --bar-q percentile of the last --bar-w session peaks of the paid level, pooled over bodies and re-read on the current sense from the stored states whenever new weights arrive - so what the agent already does every session (the commute) is never paid; nothing is paid until --bar-need sessions have ended; a death costs --death-cost alone. "
                    "records: pay only new highs of the paid level within a session (game restart to game restart; deaths keep the high), max(0, level - session high) in steps of at least --ps-theta, and a death costs --death-cost alone (no forfeit of the life's pay); median: the level's changes up and down (R232)")
    ap.add_argument("--relabel", type=int, default=0, help="with --pay records and review mode: when the thinker's review of a life that began at a game restart comes back, its progress payments are rewritten as records on the thinker's own ratings (3-frame smoothed, / 5) and its exact returns recomputed")
    ap.add_argument("--bar-q", type=float, default=75.0)
    ap.add_argument("--bar-w", type=int, default=128)
    ap.add_argument("--bar-need", type=int, default=16)
    ap.add_argument("--relabel-bar", type=float, default=0.0, help="> 0: the thinker's relabel pays every reviewed life (also those after a death) only its ratings' records above this percentile of the last --relabel-bar-w reviewed lives' peak ratings (3-frame smoothed), so it pays what the agent's lives do not usually reach; no relabel until 16 reviews have come back; 0 = records from the life's first rating, restart-born lives only")
    ap.add_argument("--relabel-bar-w", type=int, default=64)
    ap.add_argument("--judge-dense", type=int, default=0, help="review mode: > 0 spreads this many of the --judge-frames frames evenly over the whole life and the rest evenly over the ticks where the life's smoothed sense was in its top 30 percent, so the thinker sees the furthest part of each life densely; the frames' ticks are stored in judge.jsonl")
    ap.add_argument("--judge-rubric-fine", type=int, default=0, help="with --judge-game: the thinker's star lists name each hard step and the change it causes as its own milestone (written fresh into <run>/rubrics)")
    ap.add_argument("--judged-front-by", default="rise", choices=("rise", "peak"), help="the frontier reserve keeps the reviews whose ratings rise most inside the life (rise) or reach the highest rating (peak)")
    ap.add_argument("--relabel-from", default="", help="with --repay 1 and --pay records: also relabel the loaded replay's reviewed lives from this judge.jsonl (its row_off must match the replay)")
    ap.add_argument("--save-replay", type=int, default=1, help="0: do not write learner_replay.npz at the end (instrument runs whose replay is never resumed)")
    ap.add_argument("--pawr", type=float, default=None, help="weight of the actor's update on real decisions credited by how much more the progress sense rose over the next --pawr-k ticks than a baseline head (pot, regressed on that change) expects from the state - no bootstrap, so the potential cannot telescope away; deaths cost as in the replay (needs --pay records and --death-cost > 0); advantages scaled to unit variance and clipped at 3 (default: the checkpoint's, else 0 = off)")
    ap.add_argument("--pawr-k", type=int, default=10, help="ticks of the sense's change that credit a decision before the pot value takes over (10 = 1 s)")
    ap.add_argument("--pawr-warm", type=int, default=None, help="learner updates in which the baseline head (pot) trains before the 1-s credit reaches the actor, so the credit starts at the baseline's fixed point, not its zero initialisation (default: the checkpoint's, else 1000)")
    ap.add_argument("--health", default="", help="a fitted health sense (scripts/hurt.py fit): a head that reads the health display's units from the frame's own tokens")
    ap.add_argument("--pain", type=float, default=0.0, help="each sensed loss of health writes minus this x --death-cost x (units lost / the display's full units): with 1, losing the whole display costs one death; 0 = off")
    ap.add_argument("--pain-c", type=float, default=None, help="the decision credit counts each pain in its --pain-k window this many times (deaths and the critic's returns are unchanged; default: the checkpoint's, else 1)")
    ap.add_argument("--pain-k", type=int, default=None, help="ticks of decisions before a pain that the decision credit charges with it (0 = pain reaches decisions only through the critic and the reward head; default: the checkpoint's, else the whole --pawr-k window)")
    ap.add_argument("--judge-model", default="gpt-6.1-terra")
    ap.add_argument("--judge-effort", default="medium")
    ap.add_argument("--judge-cap", type=int, default=80)
    ap.add_argument("--judge-star", default="BIG BOB-OMB ON THE SUMMIT", help="the star name as the agent's own star-select screen showed it")
    ap.add_argument("--judge-game", type=int, default=0, help="1: the thinker rates progress toward a new star - any star the body does not hold - against its own lists of the stars open next, one list per star count (its notebook, <run>/rubrics/stars<k>.json, written by the thinker the first time that count is seen)")
    ap.add_argument("--judge-zoom", type=int, default=0, help="with --judge-game: per review round, this many stretches where a whole-life rating rose most are re-rated by the thinker at about 3 frames per second; their frames become act-level pairs for the progress sense")
    ap.add_argument("--judge-rubric-dir", default="", help="with --judge-game: copy stars<k>.json lists from here into <run>/rubrics at the start")
    ap.add_argument("--reader", default="", help="the coin and star counter reader (scripts/lean_fit.py --hud 2): with it, new coins and new stars are the agent's own sensed rewards")
    ap.add_argument("--place", default="", help="the place sense (scripts/lean_fit.py --place 1): frames close in time map close together, so it tells places apart, not views")
    ap.add_argument("--novelty-pay", type=float, default=0.0, help="reward for the first visit of a place cell in a life, times 1/sqrt(lives that ever visited it); 0 = off")
    ap.add_argument("--novelty-from", default="", help="start the novelty memory (cells and lifelong counts) from this novelty.pt")
    ap.add_argument("--coin-pay", type=float, default=0.1, help="reward per new coin of a course visit, read from the screen (counter ratchet per visit)")
    ap.add_argument("--star-pay", type=float, default=20.0, help="reward per new star, read from the screen's star counter (ratchet per save); a star also ends the life for records and reviews")
    ap.add_argument("--signed", type=float, default=None, help="weight of a signed actor update on real decisions: the exact return minus the critic's value, normalised and clipped at 3, raises better and lowers worse choices (self-imitation only raises); default: the checkpoint's, else 0")
    ap.add_argument("--kl-actor", type=float, default=None, help="weight of KL(slow actor || actor) on real decisions, the slow actor an EMA (0.99 per update) of the actor - a trust region that keeps the signed update from running away; default: the checkpoint's, else 0")
    ap.add_argument("--bc", type=float, default=None, help="weight of imitating the agent's own replayed fresh decisions on the current world-model state (no pay involved): the actor keeps doing what it recently did while its world model's state drifts under it, unless another term moves it (default: the checkpoint's, else 0)")
    ap.add_argument("--actor-slow-rate", type=float, default=None, help="the slow actor (the --kl-actor reference) moves toward the actor by 1 - this per update: 0.99 follows within about 100 updates, 0.999 within about 1,000 (default: the checkpoint's, else 0.99)")
    ap.add_argument("--learn-keep", type=int, default=None, help="1: a learned keep-pressing head decides each tick whether to hold the previous pad (replacing the fixed --stick hold); its choices are credited by self-imitation and the decision credit (default: the checkpoint's, else 0)")
    ap.add_argument("--pain-out", type=int, default=None, help="1: sensed pain stays out of the stored rewards (critic, reward head, self-imitation) and is read only by the decision credit and the danger head (default: the checkpoint's, else 0)")
    ap.add_argument("--use-sc", type=int, default=None, help="1: the agent's own sensed scalars (health, lives, coins, stars, progress level and its gap to the session record, time since restart and since the life began) enter the world model with every frame and are rebuilt from its state (default: the checkpoint's, else 0)")
    ap.add_argument("--wm-senses", type=int, default=None, help="1: pain, death, 3-s danger (pain plus deaths) and the scalars are predicted from the world model's state with gradient into it, so its state keeps what hurts and kills (default: the checkpoint's, else 0)")
    ap.add_argument("--ps-wm", type=float, default=None, help="weight of the progress sense's loss inside the world model's loss, so the thinker's ratings shape the state (0 = the sense reads a detached state; default: the checkpoint's, else 0)")
    ap.add_argument("--pain-im", type=float, default=None, help="weight of the predicted pain in imagined rewards (default: the checkpoint's, else 0)")
    ap.add_argument("--cont-im", type=int, default=None, help="1: imagined returns stop at predicted deaths (default: the checkpoint's, else 0)")
    ap.add_argument("--burn-in", type=int, default=None, help="ticks: training windows start from the player's stored memory state and run this many ticks without gradient first, so memory older than a window is learned and used (0 = windows start from zero memory; default: the checkpoint's, else 0)")
    ap.add_argument("--live-focus", type=float, default=None, help="share of live-replay windows centred on sensed events (deaths, pain, payments, coins) (default: the checkpoint's, else 0)")
    ap.add_argument("--death-at", default="b", choices=("a", "b"), help="a: a sensed death is booked at the fade's first dark frame instead of when the screen comes back, nearer the acts that caused it")
    ap.add_argument("--sense-adv", type=float, default=None, help="> 0: imagination's progress-sense change and predicted pain form their own value stream (the curiosity stream, unused when --beta 0) with this advantage weight, so the extrinsic value - self-imitation's baseline - stays the value of stored rewards (default: the checkpoint's, else 0 = mixed into the extrinsic stream)")
    ap.add_argument("--focus-front", type=int, default=None, help="1: --live-focus centres windows on positive progress payments only (under --pay bar these are the frontier), not on deaths, pain or coins (default: the checkpoint's, else 0)")
    ap.add_argument("--focus-harm", type=int, default=None, help="1: --live-focus centres windows on deaths and pain only, not on payments, so focus does not replay the commute that earns most payments (default: the checkpoint's, else 0)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    (run / "STOP_LEARN").unlink(missing_ok=True)
    own = run / "learner.pt"
    src = str(own) if a.resume and own.exists() and not a.frozen else a.ckpt
    split = bool(a.learn_device) and not a.frozen
    if split and (a.offline or a.init):
        raise SystemExit("--learn-device runs live learning only (no --offline or --init)")
    agent = load(src, a.envs, dev, learn=not a.frozen, replay=bool(a.load_replay), **knobs(a))
    if not a.frozen:
        wire(agent, a, run)
    if a.health:
        use_health(agent, a.health)
    if a.pain and not (bool(agent.health_ok) and a.death_cost > 0 and not a.frozen):
        raise SystemExit("--pain needs a fitted health sense (--health, or a checkpoint that carries one), --death-cost > 0 and a learning run")
    if a.init and not src:
        sd = torch.load(a.init, map_location=dev, weights_only=False)["model"]
        own_sd = agent.state_dict()
        keep = {k: v for k, v in sd.items() if k in own_sd and own_sd[k].shape == v.shape}
        agent.load_state_dict(keep, strict=False)
        agent.steps, agent.updates = 0, 0
        if a.fresh_heads:
            agent.fresh_heads(a.seed)
        print(json.dumps({"init": a.init, "loaded": len(keep), "skipped": sorted(set(own_sd) - set(keep))[:40], "fresh_heads": a.fresh_heads}), flush=True)
    prog = thinker = s2 = None
    if a.progress and not a.frozen:
        jd = run / "judged"
        jd.mkdir(parents=True, exist_ok=True)
        if a.judged_boot and not any(jd.glob("c*.npz")):
            boot = Path(a.judged_boot)
            for p in sorted(list(boot.glob("c*.npz")) + list(boot.glob("r*.npz"))) if boot.is_dir() else [boot]:
                os.link(p, jd / (p.name if boot.is_dir() else "c0000.npz"))
        if a.clear_rewards and agent.replay is not None and src != str(own):
            agent.replay.clear_rewards()
        if a.repay and agent.replay is not None and src != str(own):
            rep = (repay_bar(agent.replay, a.death_cost) if a.pay == "bar" else repay(agent.replay, a.ps_median, a.ps_theta, a.death_cost, a.note) if a.pay != "records" else
                   repay_records(agent.replay, a.ps_theta, a.death_cost, a.note))
            if a.pay == "records" and a.relabel_from:
                rep["relabel_from"] = relabel_from(agent.replay, a.relabel_from, shuffle=bool(a.judged_shuffle), seed=a.seed)
            print(json.dumps({"repay": rep}), flush=True)
            open(run / "repay.json", "w").write(json.dumps(rep))
        if a.ps_pre and src != str(own):
            agent.ps_delta = a.ps_huber
            jp = Judged(jd, shuffle=bool(a.judged_shuffle), seed=a.seed, cap=a.judged_cap, tau=a.ps_tau, front=a.judged_front, share=a.judged_share, deter=agent.rssm.deter, by=a.judged_front_by)
            if a.judged_front:
                jp.frontier()
                print(json.dumps({"reserve": [jp.seen[i] for i in jp.reserve], "scores": [round(jp.score[i], 3) for i in jp.reserve]}), flush=True)
            ps_pre(agent, run, jp, a.ps_pre)
            del jp
            agent.save(run / "ps0.pt")
            src = str(run / "ps0.pt")
        prog = Progress(run, agent, a.envs, note=a.note, alpha=a.ps_alpha, theta=a.ps_theta, median=a.ps_median, cost=a.death_cost, records=a.pay in ("records", "bar"),
                        bar=Bar(a.bar_q, a.bar_w, a.bar_need) if a.pay == "bar" else None)
    scal = None
    if agent.use_sc:
        pc = agent.pay_cfg or {}
        if prog is None and pc:
            prog = Progress(run, agent, a.envs, alpha=pc["alpha"], theta=pc["theta"], median=pc["median"], cost=pc["cost"], records=pc["records"], bar=Bar() if pc.get("bar") else None)
        scal = Scalars(a.envs, pc.get("period", round(a.restart_every * 600)))
    json.dump(vars(a) | {"source": src, "params": sum(p.numel() for p in agent.parameters()), "steps0": agent.steps, "updates0": agent.updates}, open(run / "config.json", "a"), indent=1)
    if not a.frozen and not split and (a.offline or a.old > 0):
        agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: (print(s, flush=True), open(run / "stores.jsonl", "a").write(s + "\n")), focus=a.focus,
                              blind=bool(a.shuffle), seed=a.seed)
        if agent.shuffle:
            agent.prefill()
        agent.stores.start(a.seed, agent.T, workers=12)
    if not a.frozen and a.offline and not (a.resume and own.exists()):
        agent.save(run / "birth.pt")
        agent.beta = a.offline_beta
        offline(agent, run, a.offline, every=a.surgery_every, keep=bool(a.keep))
        agent.beta = a.beta
        agent.save(run / "parent.pt")
    if a.hours <= 0 and a.minutes <= 0:
        return
    from couch.adapter.fleet import make
    from couch.adapter.sm64_rt import RtFleet
    gpus = tuple(int(g) for g in a.gpus.split(","))
    env = RtFleet(a.envs, run / "sims", a.seed, tick_hz=HZ, buttons=BUTTONS, gpus=gpus) if a.rt else make(a.envs, run / "sims", a.seed, shards=min(8, a.envs), buttons=BUTTONS, gpus=gpus,
                                                                                                restart_every=round(a.restart_every * 600))
    marks = sorted(float(m) for m in a.marks.split(",") if m and float(m) * 36000 / a.envs > agent.steps)
    telem, archive, capture = Telem(run), Archive(run) if a.archive else None, Frames(run) if a.frames else None
    trace = Trace(run, agent) if not a.frozen else None
    pub = None
    if split:
        (run / "pub.pt").unlink(missing_ok=True)
        arrays = agent.replay.share()
        proc = torch.multiprocessing.get_context("spawn").Process(target=learner, args=(vars(a), src, arrays), daemon=True)
        proc.start()
        pub = {"proc": proc, "path": run / "pub.pt", "mtime": 0, "check": 0.0}
    t0 = agent.steps
    stop = lambda t, wall: bool((a.hours and (t - t0) * a.envs / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    try:
        from couch.agent.hud import Ledger
        counters = Ledger(a.envs) if a.reader else None
        novelty = None
        if a.novelty_pay > 0 and not a.frozen:
            from couch.agent.place import Novelty
            th = float(torch.load(a.place, map_location="cpu", weights_only=False)["theta"])
            novelty = Novelty(a.envs, theta=th, device=dev)
            if (run / "novelty.pt").exists():
                novelty.load(torch.load(run / "novelty.pt", map_location="cpu", weights_only=False))
            elif a.novelty_from:
                novelty.load(torch.load(a.novelty_from, map_location="cpu", weights_only=False))
        if prog is not None and a.judge_every > 0:
            from couch.agent.s2 import S2
            from couch.configs import load as game_config
            brief = game_config("sm64")["brief"]
            if a.judge_review:
                s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=8)
                rubric = None
                if a.judge_game:
                    (run / "rubrics").mkdir(parents=True, exist_ok=True)
                    for q in sorted(Path(a.judge_rubric_dir).glob("stars*.json")) if a.judge_rubric_dir else []:
                        if not (run / "rubrics" / q.name).exists():
                            (run / "rubrics" / q.name).write_text(q.read_text())
                    if not (run / "rubrics" / "stars0.json").exists():
                        json.dump(s2.ask(game_rubric_prompt(brief, 0, fine=bool(a.judge_rubric_fine)), [], schema=GAME_RUBRIC, key="rubric0").result(), open(run / "rubrics" / "stars0.json", "w"), indent=1)
                else:
                    rp_ = Path(a.judge_rubric) if a.judge_rubric else run / "rubric.json"
                    if not rp_.exists():
                        json.dump(s2.ask(rubric_prompt(brief, a.judge_star), [], schema=RUBRIC, key="rubric").result(), open(run / "rubric.json", "w"), indent=1)
                        rp_ = run / "rubric.json"
                    rubric = json.load(open(rp_))["milestones"]
                thinker = Thinker(run, agent, a.envs, a.judge_every, a.judge_pairs, s2, "", seed=a.seed, keep=a.judge_keep, prog=prog, review=a.judge_review, brief=brief,
                                  star=a.judge_star, rubric=rubric, frames=a.judge_frames, margin=a.judge_margin, per=a.judge_per, fine=bool(a.judge_fine), anchors=a.judge_anchors,
                                  top=a.judge_top, relabel=bool(a.relabel) and a.pay in ("records", "bar"), shuffle=bool(a.judged_shuffle), game=bool(a.judge_game),
                                  held=counters.held if counters is not None else None, zoom=a.judge_zoom if a.judge_game else 0,
                                  tbar=TerraBar(a.relabel_bar, a.relabel_bar_w) if a.relabel_bar > 0 else None, dense=a.judge_dense, fine_rubric=bool(a.judge_rubric_fine))
            else:
                s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap)
                thinker = Thinker(run, agent, a.envs, a.judge_every, a.judge_pairs, s2, prompt(brief, a.judge_star, 3), seed=a.seed, prog=prog)
        pain = Hurt(agent, a.envs, a.pain * a.death_cost / agent.health.units, run) if a.pain else None
        t = loop(env, agent, Senses(a.envs, dev, a.reader, a.place if (a.novelty_pay > 0 and not a.frozen) else ""), run, a.envs, stop, telem, archive, trace, marks, rt=bool(a.rt), keep_min=a.keep_min, log_every=a.log_every, pub=pub, capture=capture,
                 progress=prog, thinker=thinker, pain=pain, counters=counters, coin_pay=a.coin_pay, star_pay=a.star_pay, novelty=novelty, novelty_pay=a.novelty_pay, scalars=scal,
                 death_at=a.death_at)
        if novelty is not None:
            torch.save(novelty.state(), run / "novelty.pt")
    finally:
        if pub is not None:
            (run / "STOP_LEARN").touch()
        telem.flush()
        if archive is not None:
            archive.close()
        if capture is not None:
            capture.close()
        if s2 is not None:
            s2.close()
        if prog is not None:
            prog.flush()
        env.close()
        if pub is not None:
            pub["proc"].join(900)
    if split:
        if a.save_replay:
            agent.replay.save(run / "learner_replay.npz")
        agent.updates = torch.load(run / "pub.pt", map_location="cpu", weights_only=False)["updates"]
    elif not a.frozen:
        agent.save(own, replay=bool(a.save_replay))
    res = {"ticks": t - t0, "body_hours": round((t - t0) * a.envs / 36000, 4), "steps": agent.steps, "updates": agent.updates, "online_updates": agent.online} | ({"deadline": env.deadline_stats()} if a.rt else {})
    json.dump(res, open(run / "meta.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
