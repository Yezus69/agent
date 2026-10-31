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
    LABEL,
    REVIEW,
    RUBRIC,
    life_sheets,
    prompt,
    review_pairs,
    review_prompt,
    rubric_prompt,
    sheet,
)
from couch.agent.practice import Practice
from couch.agent.squirrel import NB, SCENE_C, STICK, WIN, Judged, Stores, load, onehot, policy

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
LIVES = "/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt"
TOKENS = "/home/yezus/agent/runs/n5/start.pt"
CLEAN = "/home/yezus/agent/runs/s5/learner/CLEAN_STORES.json"
HZ = 10


class Senses:
    def __init__(self, n, device):
        from couch.agent.climb import Sense
        from couch.agent.hud import Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n, self.dev = n, torch.device(device)
        self.eyes = Eyes(self.dev, batch_size=n)
        self.tokens = Tokens().to(self.dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(TOKENS, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives = Reader(LIVES, self.dev)
        self.sense = Sense(n, SCENE_C)

    @torch.no_grad()
    def __call__(self, t, frames, first):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        lives = np.where(dark, -1, self.lives(frames)["lives"])
        mt = tok.float().mean((1, 2)).cpu().numpy()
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


class Progress:
    def __init__(self, run, agent, n, note=0.1, alpha=0.9, theta=0.5, median=0, cost=0.0, records=False):
        self.run, self.ag, self.n, self.note, self.alpha, self.theta, self.median, self.cost, self.records = Path(run), agent, n, note, alpha, theta, median, cost, bool(records)
        self.sm, self.ref = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
        self.ring, self.pos = np.full((max(median, 1), n), np.nan, np.float32), np.zeros(n, int)
        self.life, self.start, self.lid = np.zeros(n, np.float32), np.zeros(n, int), np.zeros(n, int)
        self.began, self.spans = {(i, 0): "restart" for i in range(n)}, {}
        self.lastf, self.rows, self.old = None, [], None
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
        keep = self.records and why == "death"
        self.spans[(int(i), int(self.lid[i]))] = (int(self.start[i]), int(t))
        self.life[i], self.sm[i], self.start[i] = 0.0, np.nan, t
        self.ref[i] = self.ref[i] if keep else np.nan
        self.ring[:, i], self.pos[i] = np.nan, 0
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
            self.pos[on] += 1
            lv = np.where(self.pos >= self.median, np.median(self.ring, 0), np.nan).astype(np.float32)
        ok = lit & np.isfinite(lv)
        self.ref = np.where(ok & np.isnan(self.ref), lv, self.ref).astype(np.float32)
        gap = lv - self.ref
        d = np.where(ok & ((gap >= self.theta) if self.records else (np.abs(gap) >= self.theta)), gap, 0.0).astype(np.float32)
        self.ref = np.where(d != 0, lv, self.ref).astype(np.float32)
        self.lastf = f.clone() if self.lastf is None else torch.where(torch.as_tensor(lit, device=f.device)[:, None], f, self.lastf)
        self.life += d
        for i in np.flatnonzero(np.abs(d) > 1e-4):
            ok = self.ag.replay.reward(row, int(i), float(d[i]), death=False, note=self.note) if self.ag.learn else True
            self.acc["writes" if ok else "late"] += 1
        self.acc["paid_pos"] += float(d[d > 0].sum())
        self.acc["paid_neg"] += float(d[d < 0].sum())
        if (t - 1) % 10 == 0:
            self.rows.append((t - 1, np.where(dark, np.nan, p).astype(np.float32)))
            if len(self.rows) >= 60:
                self.flush()
        return d, p

    def pre(self):
        self.old = self.ag.progress(self.lastf).cpu().numpy() if self.lastf is not None else None

    def rebase(self):
        if self.old is not None:
            shift = np.nan_to_num(self.ag.progress(self.lastf).cpu().numpy() - self.old)
            self.sm, self.ref, self.old = (self.sm + shift).astype(np.float32), (self.ref + shift).astype(np.float32), None
            self.ring = (self.ring + shift).astype(np.float32)

    def report(self):
        out, self.acc = {k: round(v, 4) if isinstance(v, float) else v for k, v in self.acc.items()}, self.fresh()
        return out | {"life_paid_mean": round(float(self.life.mean()), 4), "p_mean": round(float(np.nanmean(self.sm)), 4) if np.isfinite(self.sm).any() else None}


def repay(rp, median, theta, cost, note=0.1):
    lo, t = max(0, rp.t - rp.c), rp.t
    k = np.arange(lo, t) % rp.c
    r, f, dead = rp.r[k].copy(), rp.f[k].copy(), rp.dead[k].copy()
    rp.clear_rewards()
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
    r, f, dead = rp.r[k].copy(), rp.f[k].copy(), rp.dead[k].copy()
    rp.clear_rewards()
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


def relabel(rp, i, lo, hi, rows, vals, theta=0.1, scale=5.0, note=0.1):
    if not (max(0, rp.t - rp.c) <= lo and hi < rp.t) or len(vals) < 3:
        return None
    s = np.arange(lo, hi + 1)
    sl = s % rp.c
    old = rp.r[sl, i].copy()
    dead = rp.dead[sl, i].copy()
    for j in np.flatnonzero((old != 0) & ~dead):
        rp.reward(int(s[j]), i, -float(old[j]), death=False, note=np.inf)
    v = np.asarray(vals, np.float64)
    sm = np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    top, paid, writes = sm[0], 0.0, 0
    for k in range(1, len(sm)):
        g = (sm[k] - top) / scale
        if g >= theta:
            row = int(rows[k])
            if lo <= row <= hi and not rp.dead[row % rp.c, i]:
                rp.reward(row, i, float(g), death=False, note=note)
                paid, writes = paid + g, writes + 1
            top = sm[k]
    return {"old": round(float(old[(old != 0) & ~dead].sum()), 4), "new": round(paid, 4), "writes": writes, "peak": round(float(sm.max()), 2), "peak_k": int(np.argmax(sm))}


def keep_windows(rp, i, lo, hi, peak_row, out, back=400, after=40, T=64, min_w=1):
    a, b = max(lo, peak_row - back), min(peak_row + after, hi, rp.t - 1)
    d = np.flatnonzero(rp.dead[np.arange(peak_row, b + 1) % rp.c, i])
    b = peak_row + int(d[0]) if len(d) else b
    if b - a + 1 < T or not (max(0, rp.t - rp.c) <= a):
        return 0
    starts = list(range(b - T + 1, a - 1, -T))[::-1]
    if len(starts) < min_w:
        return 0
    ws = []
    for s0 in starts:
        k = np.arange(s0, s0 + T) % rp.c
        ws.append((rp.x[k, i].copy(), rp.a[k, i].copy(), rp.r[k, i].copy(), rp.f[k, i].copy(), rp.G[k, i].copy(), rp.h[k, i].copy()))
    tmp = out.with_name("t" + out.name[1:])
    np.savez(tmp, **{key: np.stack([w[j] for w in ws]) for j, key in enumerate(("x", "a", "r", "f", "G", "h"))})
    os.replace(tmp, out)
    return len(ws)


def relabel_from(rp, path, shuffle=False, seed=0, theta=0.1, cands=None):
    out = {"reviews": 0, "relabelled": 0, "skipped_after_death": 0, "outside": 0, "partial": 0, "no_life": 0, "old": 0.0, "new": 0.0}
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
        kk = review_ticks(p["born"], p["end"], p.get("frames", 96))
        vals = np.array(p["progress"], float)
        if len(vals) != len(kk):
            continue
        if shuffle:
            vals = np.random.default_rng([seed, out["reviews"]]).permutation(vals)
        off, i = p["row_off"], p["body"]
        L = next((L for L in lives.get(i, []) if p["born"] - 10 <= L["start"] <= p["born"]), None)
        if L is None:
            out["no_life"] += 1
            continue
        lo, hi = L["start"] + off, L["end"] + off - 1
        if not (max(0, rp.t - rp.c) <= lo and hi < rp.t):
            out["outside"] += 1
            if cands is not None and hi < rp.t and prev[(i, L["start"])] == "restart":
                sm = np.convolve(np.pad(vals, 1, mode="edge"), np.ones(3) / 3, mode="valid")
                pr = kk[int(np.argmax(sm))] + off
                if pr - 64 >= max(0, rp.t - rp.c):
                    cands.append((round(float(sm.max()), 2), i, max(0, rp.t - rp.c), hi, pr))
                    out["partial"] += 1
            continue
        if prev[(i, L["start"])] != "restart":
            out["skipped_after_death"] += 1
            continue
        res = relabel(rp, i, lo, hi, [k + off for k in kk], vals, theta)
        if res:
            out["relabelled"] += 1
            out["old"] += res["old"]
            out["new"] += res["new"]
            if cands is not None:
                cands.append((res["peak"], i, lo, hi, kk[res["peak_k"]] + off))
    return {k_: round(v, 3) if isinstance(v, float) else v for k_, v in out.items()}


def seed_memory(rp, cands, memory, top=0.9, shuffle=False, seed=0, back=400, after=40, best=False, min_w=1):
    memory.mkdir(parents=True, exist_ok=True)
    if not cands:
        return {"lives": 0, "windows": 0}
    rng = np.random.default_rng([seed, 37])
    score = rng.random(len(cands)) if shuffle else np.array([c[0] for c in cands])
    k, lives, wins = 1 + max([int(q.stem[1:]) for q in memory.glob("k*.npz")], default=0), 0, 0
    if best:
        for j in np.argsort(-score, kind="stable"):
            _, i, lo, hi, pr = cands[j]
            nw = keep_windows(rp, i, lo, hi, pr, memory / f"k{k:05d}.npz", back, after, min_w=min_w)
            if nw:
                return {"lives": 1, "windows": nw, "of": len(cands), "picked": [[cands[j][0], i, pr]], "best": round(float(score[j]), 4)}
        return {"lives": 0, "windows": 0, "of": len(cands), "best": round(float(score.max()), 4)}
    pick = [c for c, s_ in zip(cands, score, strict=True) if s_ >= np.quantile(score, top)]
    for _, i, lo, hi, pr in pick:
        nw = keep_windows(rp, i, lo, hi, pr, memory / f"k{k:05d}.npz", back, after)
        if nw:
            k, lives, wins = k + 1, lives + 1, wins + nw
    return {"lives": lives, "windows": wins, "of": len(cands), "picked": [[c[0], c[1], c[4]] for c in pick]}


class Thinker:
    def __init__(self, run, agent, n, every, k, s2, text, seed=0, keep=420, lo=30, hi=300, prog=None, review=0, brief="", star="", rubric=None, frames=96, margin=5.0, per=64, fine=True, anchors=24, top=0,
                 relabel=False, memory=None, mem_top=0.9, mem_back=400, mem_after=40, shuffle=False, mem_best=False):
        self.run, self.ag, self.n, self.every, self.k, self.s2, self.text, self.top = Path(run), agent, n, every, k, s2, text, top
        self.mem_best, self.best = bool(mem_best), None
        self.relabel, self.memory, self.mem_top, self.mem_back, self.mem_after, self.shuffle = bool(relabel), (Path(memory) if memory else None), mem_top, mem_back, mem_after, bool(shuffle)
        if self.memory is not None:
            self.memory.mkdir(parents=True, exist_ok=True)
        self.rng_sh, self.peaks, self.mchunk = np.random.default_rng([seed, 31]), [], 1 + max([int(p.stem[1:]) for p in Path(memory).glob("k*.npz")], default=0) if memory else 0
        for d in ("judged", "judge_sheets"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.rng, self.keep, self.lo, self.hi, self.prog = np.random.default_rng([seed, 7]), keep, lo, hi, prog
        self.review, self.brief, self.star, self.rubric, self.frames, self.margin, self.per, self.fine, self.anchors = review, brief, star, rubric, frames, margin, per, fine, anchors
        self.ring, self.paid, self.lit, self.lid, self.val, self.sum = {}, {}, {}, {}, {}, np.zeros(n, np.float32)
        self.cur, self.born, self.queue = np.full(n, -1), np.zeros(n, int), []
        self.t_next, self.pending, self.chunk = time.time() + every, [], 1 + max([int(p.stem[1:]) for p in (self.run / "judged").glob("c*.npz")], default=0)
        self.stats = {"rounds": 0, "asked": 0, "answered": 0, "kept": 0, "relabelled": 0, "relabel_old": 0.0, "relabel_new": 0.0, "after_death": 0, "memory_lives": 0, "memory_windows": 0}

    def tick(self, t, frames, d, dark):
        self.sum += d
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
            kk = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, min(self.frames, len(ks))).round().astype(int).tolist()))]
            imgs = life_sheets([self.frame(k, i, life) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            key = f"v{self.stats['rounds']:03d}_{len(self.pending):02d}_b{i}"
            if self.stats["rounds"] < 3:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            text = review_prompt(self.brief, self.star, len(kk), (end - born) // 10, self.rubric, self.fine)
            self.pending.append({"key": key, "kind": "review", "body": i, "life": life, "born": born, "end": end, "peak": round(peak[q], 3), "why": "peak" if q in top else "random", "ticks": kk, "row_off": off,
                                 "fut": self.s2.ask(text, imgs, schema=REVIEW, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += len(pick)

    def collect(self):
        rows, rp = {k: [] for k in Judged.KEYS}, self.ag.replay
        with open(self.run / "judge.jsonl", "a") as fh:
            for p in self.pending:
                if p.get("kind") == "review":
                    ans = p.pop("fut").result() or {}
                    got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
                    ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
                    rel, nw = self.hindsight(p, ks, rp), 0
                    if rel is not None and rel.get("memory"):
                        nw = rel["memory"]
                    idx = set(np.linspace(0, len(ks) - 1, min(self.anchors, len(ks))).round().astype(int).tolist()) if ks else set()
                    if self.top:
                        idx |= set([int(j) for j in np.argsort([-v for _, v in ks], kind="stable") if int(j) not in idx][:self.top])
                    anc = [ks[q] for q in sorted(idx)]
                    wins = [rp.window(k + p["row_off"], p["body"]) for k, _ in anc]
                    anc, wins = [x for x, w in zip(anc, wins, strict=True) if w is not None], [w for w in wins if w is not None]
                    prs = review_pairs([k for k, _ in anc], [v for _, v in anc], self.margin, self.per, self.rng)
                    kept = len(prs)
                    if prs:
                        fs = np.stack([w[2] for w in wins])
                        fs[:, 0] = True
                        ia, ib, yy = (np.array(c) for c in zip(*prs, strict=True))
                        tmp = self.run / "judged" / f"t{self.chunk:04d}.npz"
                        np.savez(tmp, xs=np.stack([w[0] for w in wins]), **{"as": np.stack([w[1] for w in wins])}, fs=fs, ia=ia, ib=ib, y=yy.astype(np.float32),
                                 ts=np.array([k for k, _ in anc], np.int64), rs=np.array([v for _, v in anc], np.float32))
                        os.replace(tmp, self.run / "judged" / f"c{self.chunk:04d}.npz")
                        self.chunk += 1
                        self.stats["kept"] += kept
                    fh.write(json.dumps({k: v for k, v in p.items() if k != "ticks"} | {"frames": len(p["ticks"]), "answered": len(got), "pairs": kept,
                                                                                         "progress": [round(v, 1) for _, v in ks], "relabel": rel, "memory": nw}) + "\n")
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
        if rows["y"]:
            tmp = self.run / "judged" / f"t{self.chunk:04d}.npz"
            np.savez(tmp, **{k: np.stack(v).astype(np.float32) if k == "y" else np.stack(v) for k, v in rows.items()})
            os.replace(tmp, self.run / "judged" / f"c{self.chunk:04d}.npz")
            self.chunk += 1
            self.stats["kept"] += len(rows["y"])

    def hindsight(self, p, ks, rp):
        if not self.relabel or len(ks) < 3 or self.prog is None:
            return None
        if self.prog.began.get((int(p["body"]), int(p["life"])), "restart") != "restart":
            self.stats["after_death"] += 1
            return {"skipped": "after_death"}
        vals = np.array([v for _, v in ks], float)
        if self.shuffle:
            vals = self.rng_sh.permutation(vals)
        off, i = p["row_off"], int(p["body"])
        s0, s1 = self.prog.spans.get((i, int(p["life"])), (p["born"], p["end"] + 1))
        lo, hi = s0 + off, s1 + off - 1
        res = relabel(rp, i, lo, hi, [k + off for k, _ in ks], vals)
        if res is None:
            return {"skipped": "outside"}
        self.stats["relabelled"] += 1
        self.stats["relabel_old"] += res["old"]
        self.stats["relabel_new"] += res["new"]
        if self.memory is not None:
            score = float(self.rng_sh.random()) if self.shuffle else res["peak"]
            self.peaks = (self.peaks + [score])[-100:]
            admit = (self.best is None or score > self.best) if self.mem_best else (len(self.peaks) >= 20 and score >= np.quantile(self.peaks, self.mem_top))
            if admit:
                nw = keep_windows(rp, i, lo, hi, ks[res["peak_k"]][0] + off, self.memory / f"k{self.mchunk:05d}.npz", self.mem_back, self.mem_after)
                if nw:
                    self.mchunk += 1
                    self.stats["memory_lives"] += 1
                    self.stats["memory_windows"] += nw
                    if self.mem_best:
                        self.best = score
                res["memory"] = nw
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


ROUTE, STRIDE, AHEAD, NEAR, EVERY = 1200, 16, 3, 6.0, 5


class Goals:
    def __init__(self, agent, n, stores=None, per_depth=200, retry=150, seed=0):
        self.ag, self.n, self.retry_t, self.rng, self.stores = agent, n, retry, np.random.default_rng(seed), stores
        self.lib, self.depth, self.goal = [], np.zeros(n, int), np.full(n, -1)
        self.since, self.retry, self.budget, self.anchor, self.prog = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, -1)
        self.route = [None] * n
        self.stats = {"set": 0, "reached": 0, "timeout": 0, "none": 0, "added": 0, "lost": 0}
        if stores is not None:
            by = {}
            for j, row, i, d in stores.arrivals():
                by.setdefault(d, []).append((j, row, i))
            for d, lst in sorted(by.items()):
                for k in self.rng.permutation(len(lst))[:per_depth]:
                    j, row, i = lst[k]
                    it, lo = stores.items[j], max(0, row - ROUTE)
                    back = np.flatnonzero(it["first"][lo:row, i] | (it["r"][lo:row, i] != 0))
                    self.lib.append({"depth": int(d), "src": "store", "ref": (j, lo + int(back[-1]) if len(back) else lo, row, i)})

    def feats(self, e):
        if e["src"] == "store":
            j, s, row, i = e["ref"]
            x, a, _, f = self.stores.seq(j, s, i, row - s + 1)[:4]
        else:
            rp, (s, row, i) = self.ag.replay, e["ref"]
            if not (rp.t - rp.c <= s and row < rp.t):
                return None
            k = np.arange(s, row + 1) % rp.c
            x, a, f = rp.x[k, i], rp.a[k, i], rp.f[k, i]
        f = f.copy()
        f[0] = True
        w = self.ag.window_feat(x[None], a[None], f[None]) if len(x) <= WIN else None
        if w is None:
            with torch.no_grad(), self.ag.amp():
                h, z, _, _ = self.ag.observe_seq(torch.as_tensor(x[None], device=self.ag.dev), onehot(torch.as_tensor(a[None], device=self.ag.dev)), torch.as_tensor(f[None], device=self.ag.dev))
            fe = torch.cat([h[0], z[0]], -1).float()
            idx = sorted(set(range(0, len(fe), STRIDE)) | {len(fe) - 1})
            return fe[idx]
        return w

    def choose(self, i, t):
        c = [k for k, e in enumerate(self.lib) if e["depth"] == self.depth[i] + 1]
        for k in self.rng.permutation(c)[:4] if c else []:
            fe = self.feats(self.lib[k])
            if fe is not None:
                self.route[i], self.goal[i], self.since[i], self.prog[i] = fe, k, 0, -1
                self.budget[i] = 2 * STRIDE * len(fe) + 300
                self.steer(i)
                self.stats["set"] += 1
                return
        self.goal[i], self.route[i], self.retry[i] = -1, None, t + 3 * self.retry_t
        self.ag.clear_goal(i)
        self.stats["none"] += 1

    @torch.no_grad()
    def steer(self, i):
        fe = self.route[i]
        s = torch.cat([self.ag.h[i], self.ag.z[i]], -1).float().expand(len(fe), -1)
        with self.ag.amp():
            d = self.ag.dist(s, fe).float().cpu().numpy()
        near = np.flatnonzero(d <= NEAR)
        p = int(near.max()) if len(near) else int(d.argmin())
        self.stats["lost"] += int(not len(near))
        self.prog[i] = p
        self.ag.set_goal(i, fe[min(p + AHEAD, len(fe) - 1)])

    def life(self, i, t, row):
        self.depth[i], self.anchor[i] = 0, row
        self.choose(i, t)

    def arrival(self, i, row, t):
        self.depth[i] += 1
        if self.ag.learn:
            self.lib.append({"depth": int(self.depth[i]), "src": "live", "ref": (max(int(self.anchor[i]), row - ROUTE), row, i)})
            self.stats["added"] += 1
        self.anchor[i] = row
        self.stats["reached"] += int(self.goal[i] >= 0)
        self.choose(i, t)

    def tick(self, t, first, row):
        for i in np.flatnonzero(first):
            self.life(i, t, row)
        self.since += 1
        for i in np.flatnonzero((self.goal >= 0) & (self.since > self.budget)):
            self.goal[i], self.route[i], self.retry[i] = -1, None, t + self.retry_t
            self.ag.clear_goal(i)
            self.stats["timeout"] += 1
        for i in np.flatnonzero((self.goal < 0) & (self.retry == t)):
            self.choose(i, t)
        if t % EVERY == 0:
            for i in np.flatnonzero(self.goal >= 0):
                self.steer(i)

    def report(self):
        on = [i for i in range(self.n) if self.route[i] is not None]
        out = dict(self.stats) | {"depth_max": int(self.depth.max()), "depth_mean": round(float(self.depth.mean()), 3), "with_goal": len(on),
                                  "route_progress": round(float(np.mean([(self.prog[i] + 1) / len(self.route[i]) for i in on])), 3) if on else None,
                                  "library": {int(d): sum(e["depth"] == d for e in self.lib) for d in sorted({e["depth"] for e in self.lib})}}
        self.stats = {k: 0 for k in self.stats}
        return out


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
    return dict(seed=a.seed, shuffle=bool(a.shuffle), beta=a.beta, ratio=a.ratio, cap=a.cap, size=a.size, old=a.old, batch=a.batch, plan=a.plan, plan_h=a.plan_h, explore=a.explore,
                contrast=a.contrast, goal_p=a.goal_p, kappa=a.kappa, mc=a.mc, sil=a.sil, stick=a.stick, lr=a.lr, plan_q=a.plan_q, plan_prior=a.plan_prior, plan_m=a.plan_m, nav=a.nav)


def stores_of(a):
    return [s for s in a.stores.split(",") if s] or [str(Path("/home/yezus/agent") / x["store"]) for x in json.load(open(CLEAN))["clean"]]


def wire(agent, a, run):
    from couch.agent.squirrel import Keep
    agent.keep_share, agent.keep_min = float(a.mem_share), int(a.mem_min)
    if a.pawr is not None:
        agent.pawr, agent.pawr_k = float(a.pawr), int(a.pawr_k)
    if a.pawr_warm is not None:
        agent.pawr_warm = int(a.pawr_warm)
    if agent.pawr and not (a.pay == "records" and a.death_cost > 0 and not a.shuffle and 1 <= agent.pawr_k <= agent.T - 10):
        raise SystemExit("--pawr needs --pay records with --death-cost > 0 (it reads deaths as the replay's negative rewards), no --shuffle, and 1 <= --pawr-k <= T - 10")
    if a.mem_share > 0:
        agent.keep = Keep(Path(run) / "memory", cap=a.mem_cap)


def publish(agent, run):
    tmp = Path(run) / "pub.tmp"
    torch.save({"model": agent.state_dict(), "updates": agent.updates, "online": agent.online, "goal_f": agent.goal_f.cpu()}, tmp)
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
    if a.old > 0:
        agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: open(run / "stores.jsonl", "a").write(s + "\n"), focus=a.focus, blind=bool(a.shuffle), seed=a.seed)
        if agent.shuffle:
            agent.prefill()
        agent.stores.start(a.seed, agent.T, workers=12)
    rng = np.random.default_rng(54321)
    agent.ps_delta, agent.imag_ps = a.ps_huber, a.imag_ps
    judged, ps = (Judged(run / "judged", shuffle=bool(a.judged_shuffle), seed=a.seed, cap=a.judged_cap, tau=a.ps_tau, front=a.judged_front, share=a.judged_share) if a.progress else None), {}
    if judged is not None and a.judged_front:
        judged.frontier(agent.novelty(judged))
    set_goals(agent)
    publish(agent, run)
    t0 = t_pub = t_log = t_op = t_keep = t_jr = t_fr = time.time()
    last = (agent.updates, agent.replay.t, t0)
    parent = torch.multiprocessing.parent_process()
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if not agent.due():
            time.sleep(0.01)
            continue
        agent.train_step(log=agent.updates % 25 == 0)
        agent.online += 1
        if judged is not None and len(judged) and agent.online % a.ps_every == 0:
            ps = agent.ps_step(judged)
        if agent.online % 1000 == 0:
            set_goals(agent)
        now = time.time()
        if judged is not None and now - t_jr >= 30:
            judged.refresh()
            t_jr = now
        if judged is not None and a.judged_front and now - t_fr >= 300:
            judged.frontier(agent.novelty(judged))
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


@torch.no_grad()
def set_goals(agent, k=512, back=30, T=32, seed=3):
    st = agent.stores
    if st is None or agent.nav <= 0:
        return
    rng = np.random.default_rng(seed)
    if agent.shuffle:
        picks = []
        while len(picks) < k:
            j = int(rng.choice(len(st.items), p=st.w))
            picks.append((j, int(rng.integers(T + back, st.items[j]["R"])), int(rng.integers(st.items[j]["n"]))))
    else:
        arr = [(j, row, i) for j, row, i, d in st.arrivals() if d == 1 and row >= T + back]
        picks = [arr[q] for q in rng.permutation(len(arr))[:k]]
    feats = []
    for c in range(0, len(picks), 64):
        rows = [st.seq(j, row - back - T + 1, i, T) for j, row, i in picks[c:c + 64]]
        x, a, f = (np.stack([r[q] for r in rows]) for q in (0, 1, 3))
        f[:, 0] = True
        with agent.amp():
            h, z, _, _ = agent.observe_seq(torch.as_tensor(x, device=agent.dev), onehot(torch.as_tensor(a, device=agent.dev)), torch.as_tensor(f, device=agent.dev))
        feats.append(torch.cat([h[:, -1], z[:, -1]], -1).float())
    agent.goal_f = torch.cat(feats)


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
    set_goals(agent)
    operate(agent, run, rng, "offline 0")
    for u in range(updates):
        if u and u % 1000 == 0:
            set_goals(agent)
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


class Elig:
    def __init__(self, path, thresh, device):
        z = np.load(path)
        self.W, self.b = torch.as_tensor(z["W"], device=device).float(), torch.as_tensor(z["b"], device=device).float()
        self.mu, self.sd = torch.as_tensor(z["mu"], device=device).float(), torch.as_tensor(z["sd"], device=device).float()
        self.front, self.linear = torch.as_tensor(z["frontier"], device=device).long(), bool(z["linear"][0]) if "linear" in z else False
        self.thresh = float(z["thresh"][0]) if thresh is None else float(thresh)
        self.ema = None

    @torch.no_grad()
    def __call__(self, agent, first):
        s = ((torch.cat([agent.h, agent.z], -1).float() - self.mu) / self.sd) @ self.W + self.b
        p = (s[:, 0] if self.linear else s.softmax(-1)[:, self.front].sum(-1)).cpu().numpy()
        first = np.asarray(first, bool)
        self.ema = p.copy() if self.ema is None else np.where(first, p, 0.9 * self.ema + 0.1 * p)
        return self.ema > self.thresh, self.ema


def loop(env, agent, senses, run, n, stop, telem=None, archive=None, trace=None, marks=(), log_every=60.0, rt=False, goals=None, keep_min=0.0, pub=None, capture=None, progress=None, thinker=None,
         trace_min=0.25, drill=None, elig=None):
    run = Path(run)
    t = agent.steps
    off = (agent.replay.t - agent.steps) if agent.learn else 0
    frames = env.step(pads(np.tile(np.array([12] + [0] * NB, np.uint8), (n, 1)), n))
    t_wall, t_log, last = time.time(), time.time(), {"t": t, "u": agent.updates, "time": time.time()}
    t_op, rng_op, t_keep = time.time(), np.random.default_rng(54321), time.time()
    fresh = lambda: {"death": 0, "arrival": 0, "paid": 0, "unread": 0, "gameover": 0, "written": 0, "late": 0, "press": np.zeros(NB), "ticks": 0, "lat": [], "age": [], "stick": np.zeros(STICK)}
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
            if progress is not None:
                v = progress.death(e["b"] + off, e["body"], t) if e["kind"] == "death" else 0.0
            elif v and agent.learn:
                ok = agent.replay.reward(e["b"] + off, e["body"], v)
                acc["written" if ok else "late"] += 1
                if trace is not None:
                    trace.event(e, e["b"] + off, v)
            if e["kind"] == "death":
                agent.depth[e["body"]] = 0
                if drill is not None:
                    drill.death(e["body"], t)
            elif e["kind"] == "arrival" and e.get("paid"):
                agent.depth[e["body"]] += 1
            if goals is not None:
                if e["kind"] == "death":
                    goals.life(e["body"], t, e["b"] + off)
                elif e["kind"] == "arrival" and e.get("paid"):
                    goals.arrival(e["body"], e["b"] + off, t)
            with open(run / "events.jsonl", "a") as fh:
                fh.write(json.dumps({"kind": "fade", "tick": int(t), "reward": v} | {k: (v_ if not isinstance(v_, np.generic) else v_.item()) for k, v_ in e.items()}) + "\n")
        agent.depth[np.asarray(first, bool)] = 0
        row = agent.observe(tok, np.zeros(n, np.float32), first)
        if drill is not None:
            for i in np.flatnonzero(np.asarray(first, bool)):
                drill.stop(i, t)
        if progress is not None:
            d, pnow = progress.step(row, first, dark, t)
            if thinker is not None:
                thinker.tick(t, frames, d, dark)
                thinker.step(t, off)
            if trace is not None and d.max() >= trace_min:
                i = int(d.argmax())
                trace.event({"body": i, "kind": "progress", "paid": True, "a": t, "b": t, "progress": float(pnow[i])}, row, float(d[i]))
            if drill is not None:
                drill.track(progress.sm)
                drill.settle(t)
        if goals is not None:
            goals.tick(t, first, t + off)
        act = agent.act()
        if drill is not None:
            ok, ep = elig(agent, first)
            act, src = drill.step(t, t + off, act, agent.sampled, ok & ~np.asarray(dark, bool), ep, np.asarray(dark, bool))
            agent.prev, agent.held = act.copy(), np.where(src == 1, False, agent.held)
            acc["drill_ticks"] = acc.get("drill_ticks", 0) + int((src == 1).sum())
            acc["elig_ticks"] = acc.get("elig_ticks", 0) + int(ok.sum())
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
                agent.goal_f = sd.get("goal_f", agent.goal_f).to(agent.dev)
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
                   **{k: acc[k] for k in ("death", "arrival", "paid", "unread", "gameover", "written", "late")}, "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())),
                   "stick_entropy": round(float(-(p[p > 0] * np.log(p[p > 0])).sum()), 3), "lives": lives.tolist()}
            if rt and acc["lat"]:
                row |= {"capture_to_pad_ms_p50": round(float(np.percentile(acc["lat"], 50)), 2), "capture_to_pad_ms_p99": round(float(np.percentile(acc["lat"], 99)), 2),
                        "frame_age_ms_p99": round(float(np.percentile(acc["age"], 99)), 2), "deadline": env.deadline_stats()}
            if goals is not None:
                row["goals"] = goals.report()
                gd = agent.goal_dist()
                row["goal_dist_mean"] = round(float(gd[goals.goal >= 0].mean()), 3) if (goals.goal >= 0).any() else None
            row |= {k: round(v, 4) for k, v in (agent.plan_stats | agent.nav_stats).items()} | {"depth_mean": round(float(agent.depth.mean()), 3)}
            if progress is not None:
                row["progress"] = progress.report() | ({"judge": dict(thinker.stats) | ({"s2": thinker.s2.stats()})} if thinker is not None else {})
            if drill is not None:
                row["drill"] = drill.report() | {"drill_ticks": acc.get("drill_ticks", 0), "elig_ticks": acc.get("elig_ticks", 0)}
                drill.save(run / "practice" / "state.json")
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
    ap.add_argument("--plan", type=int, default=32, help="candidate futures imagined per body per tick; the best first press is taken (1 = act from the actor alone)")
    ap.add_argument("--plan-h", type=int, default=10)
    ap.add_argument("--plan-prior", type=float, default=0.02, help="search adds this weight x the actor's log-probability of each candidate press (presses the agent rarely makes need a larger imagined value gain; R164: camera exploit)")
    ap.add_argument("--log-every", type=float, default=60.0, help="seconds between log rows")
    ap.add_argument("--plan-m", type=int, default=8, help="sampled imagined rollouts averaged per search candidate (the critic is trained on sampled latent states only)")
    ap.add_argument("--plan-q", type=float, default=0.0, help="search ranks end states by this quantile of the outcome head's predicted distribution of real returns (0 = the critic's mean)")
    ap.add_argument("--explore", type=float, default=0.2, help="share of ticks that take the actor's own sample instead of the plan's best")
    ap.add_argument("--sil", type=float, default=1.0, help="weight of self-imitation: each remembered press is imitated in proportion to how far its exact discounted return beat the critic's value of that moment (presses that did no better are not imitated)")
    ap.add_argument("--stick", type=float, default=None, help="each tick, the previous pad is held with this probability instead of the actor's new sample (default: the checkpoint's)")
    ap.add_argument("--learn-device", default="", help="train in a separate process on this device while the play loop runs (shared replay; weights published every --pub-every s)")
    ap.add_argument("--pub-every", type=float, default=15.0)
    ap.add_argument("--nav", type=float, default=None, help="share of ticks on which the map navigator picks the press (the candidate press its progress critic predicts brings the body fastest toward the nearest remembered first-arrival state on its learned place map); 0 = the actor alone; also turns on the map's training (default: the checkpoint's)")
    ap.add_argument("--load-replay", type=int, default=1, help="when starting from a checkpoint, also load its saved replay (<stem>_replay.npz) if the body count matches")
    ap.add_argument("--mc", type=float, default=1.0, help="weight of the critic loss toward each remembered tick's exact discounted return of sensed rewards (credit along all of remembered time, gamma 0.997)")
    ap.add_argument("--lr", type=float, default=1e-4, help="actor and critic learning rate")
    ap.add_argument("--offline-beta", type=float, default=0.0, help="curiosity weight (on its normalised advantage) while learning offline from stored play")
    ap.add_argument("--fresh-heads", type=int, default=0, help="with --init: re-initialise the reward head, critic and actor (the world model is kept), so the arm learns them only from its own targets")
    ap.add_argument("--keep", type=int, default=0, help="keep a checkpoint ckpt_u<updates>.pt at every surgery point (for frozen gameplay reads during training)")
    ap.add_argument("--keep-min", type=float, default=0.0, help="live play: keep a checkpoint ckpt_u<updates>.pt every this many wall minutes")
    ap.add_argument("--kappa", type=float, default=0.05, help="planner penalty per unit of normalised world-model disagreement (pessimism toward imagined futures the model is unsure of)")
    ap.add_argument("--contrast", type=float, default=1.0, help="weight of the own-command loss: imagined futures under the executed pads must beat swapped pads")
    ap.add_argument("--goal-p", type=float, default=0.25, help="share of imagined starts given a hindsight goal (a state the same play reached 4-48 ticks later)")
    ap.add_argument("--goals", type=int, default=1, help="real play pursues remembered arrival states one scene deeper than the body's own life so far")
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
    ap.add_argument("--judged-front", type=int, default=0, help="the frontier reserve: review chunks whose top-rated anchors are newest to the world model (mean distance to the 10 nearest anchors of other reviews, in its state with the posterior mode; only reviews whose top rating is at least the pool median), rescored every 5 minutes and kept beyond --judged-cap")
    ap.add_argument("--judged-share", type=float, default=0.0, help="share of each sense batch drawn from the frontier reserve")
    ap.add_argument("--judged-cap", type=int, default=200, help="review chunks (one per reviewed life) kept in the learner's memory, newest first; older ones stay on disk")
    ap.add_argument("--judge-anchors", type=int, default=24, help="review mode: frames per review whose observation windows are stored; the labelled pairs are drawn among them")
    ap.add_argument("--judge-keep", type=int, default=900, help="review mode: game-seconds of frames kept per body for reviews (a life must still be whole in it when its review is asked)")
    ap.add_argument("--ps-median", type=int, default=0, help="ticks: the paid level is the median of the smoothed sense over this many lit ticks, so a view must last about half of them to move it; its change is paid up and down in steps of at least --ps-theta, summing to the life's net change; 0 = the smoothed sense itself (R226)")
    ap.add_argument("--death-cost", type=float, default=0.0, help="a sensed death writes minus the life's paid progress minus this")
    ap.add_argument("--repay", type=int, default=0, help="1: when starting from another run's replay, rewrite its rewards under --ps-median, --ps-theta and --death-cost from its own stored payments (within a life their running sum is the paid sense level) instead of keeping or clearing them")
    ap.add_argument("--pay", default="median", choices=("median", "records"), help="records: pay only new highs of the paid level within a session (game restart to game restart; deaths keep the high), max(0, level - session high) in steps of at least --ps-theta, and a death costs --death-cost alone (no forfeit of the life's pay); median: the level's changes up and down (R232)")
    ap.add_argument("--relabel", type=int, default=0, help="with --pay records and review mode: when the thinker's review of a life that began at a game restart comes back, its progress payments are rewritten as records on the thinker's own ratings (3-frame smoothed, / 5) and its exact returns recomputed")
    ap.add_argument("--relabel-from", default="", help="with --repay 1 and --pay records: also relabel the loaded replay's reviewed lives from this judge.jsonl (its row_off must match the replay)")
    ap.add_argument("--mem-share", type=float, default=0.0, help="the frontier memory: share of each learner batch drawn from protected 64-tick windows of the lives whose thinker-rated peak is in the top --mem-top of recent reviews (the 40 s up to the peak), kept beyond the replay's eviction; these windows train the world model, the critic's exact returns and self-imitation, never imagination; 0 = off")
    ap.add_argument("--mem-min", type=int, default=16, help="windows the memory must hold before it is mixed into batches")
    ap.add_argument("--mem-cap", type=int, default=1024)
    ap.add_argument("--mem-top", type=float, default=0.9, help="a reviewed life enters the memory when its peak rating is at least this quantile of the last 100 relabelled reviews' peaks (the control: a random tenth)")
    ap.add_argument("--mem-back", type=int, default=400, help="ticks before the peak copied into the memory")
    ap.add_argument("--mem-after", type=int, default=40)
    ap.add_argument("--save-replay", type=int, default=1, help="0: do not write learner_replay.npz at the end (instrument runs whose replay is never resumed)")
    ap.add_argument("--mem-best", type=int, default=0, help="1: the memory keeps personal bests only - a reviewed life enters when its thinker-rated peak beats every life admitted before, seeded with the single best life whose peak window is in the loaded replay (the control: random scores)")
    ap.add_argument("--pawr", type=float, default=None, help="weight of the actor's update on real decisions credited by how much more the progress sense rose over the next --pawr-k ticks than a baseline head (pot, regressed on that change) expects from the state - no bootstrap, so the potential cannot telescope away; deaths cost as in the replay (needs --pay records and --death-cost > 0); advantages scaled to unit variance and clipped at 3 (default: the checkpoint's, else 0 = off)")
    ap.add_argument("--pawr-k", type=int, default=10, help="ticks of the sense's change that credit a decision before the pot value takes over (10 = 1 s)")
    ap.add_argument("--pawr-warm", type=int, default=None, help="learner updates in which the baseline head (pot) trains before the 1-s credit reaches the actor, so the credit starts at the baseline's fixed point, not its zero initialisation (default: the checkpoint's, else 1000)")
    ap.add_argument("--judge-model", default="gpt-6.1-terra")
    ap.add_argument("--judge-effort", default="medium")
    ap.add_argument("--judge-cap", type=int, default=80)
    ap.add_argument("--judge-star", default="BIG BOB-OMB ON THE SUMMIT", help="the star name as the agent's own star-select screen showed it")
    ap.add_argument("--drill", type=int, default=0, help="1: practice at the frontier - where the eligibility readout fires, a logged coin starts either a practice segment (a generic motor variation of the habit: committed or rotated stick, A rhythm, B/Z/C off) or a control segment (the habit as is); each is scored by the smoothed progress sense's best rise over --drill-window ticks minus a death cost, and the variations are tuned by CEM")
    ap.add_argument("--drill-elig", default="", help="eligibility readout (npz W, b, mu, sd, frontier): softmax over place classes on the world-model state; eligible when the frontier classes' probability exceeds --drill-thresh")
    ap.add_argument("--drill-thresh", type=float, default=None, help="default: the readout file's own threshold")
    ap.add_argument("--drill-rho", type=float, default=0.5, help="probability that an eligible start is a practice segment (else a control segment)")
    ap.add_argument("--drill-window", type=int, default=50, help="ticks over which a segment's outcome (the best rise of the smoothed sense) is read from its start")
    ap.add_argument("--drill-cool", type=int, default=30, help="ticks between the end of one segment and the start of the next on a body")
    ap.add_argument("--drill-families", default="commit,follow,runup,hop")
    ap.add_argument("--drill-batch", type=int, default=24)
    ap.add_argument("--drill-elite", type=int, default=6)
    ap.add_argument("--drill-shuffle", type=int, default=0, help="1: the control - CEM and the family choice see outcome-free scores")
    ap.add_argument("--drill-state", default="", help="start CEM and the family posteriors from this state.json")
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
    if split and (a.offline or a.init or a.goals):
        raise SystemExit("--learn-device runs live learning only (no --offline, --init or --goals)")
    agent = load(src, a.envs, dev, learn=not a.frozen, replay=bool(a.load_replay), **knobs(a))
    if not a.frozen:
        wire(agent, a, run)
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
    cands, seed_best = [], None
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
            rep = repay(agent.replay, a.ps_median, a.ps_theta, a.death_cost, a.note) if a.pay != "records" else repay_records(agent.replay, a.ps_theta, a.death_cost, a.note)
            if a.pay == "records" and a.relabel_from:
                rep["relabel_from"] = relabel_from(agent.replay, a.relabel_from, shuffle=bool(a.judged_shuffle), seed=a.seed, cands=cands)
                if a.mem_share > 0:
                    rep["memory_seed"] = seed_memory(agent.replay, cands, run / "memory", a.mem_top, bool(a.judged_shuffle), a.seed, a.mem_back, a.mem_after, best=bool(a.mem_best), min_w=a.mem_min)
                    seed_best = rep["memory_seed"].get("best")
            print(json.dumps({"repay": rep}), flush=True)
            open(run / "repay.json", "w").write(json.dumps(rep))
        if a.ps_pre and src != str(own):
            agent.ps_delta = a.ps_huber
            jp = Judged(jd, shuffle=bool(a.judged_shuffle), seed=a.seed, cap=a.judged_cap, tau=a.ps_tau, front=a.judged_front, share=a.judged_share)
            if a.judged_front:
                jp.frontier(agent.novelty(jp))
                print(json.dumps({"reserve": [jp.seen[i] for i in jp.reserve], "scores": [round(jp.score[i], 3) for i in jp.reserve]}), flush=True)
            ps_pre(agent, run, jp, a.ps_pre)
            del jp
            agent.save(run / "ps0.pt")
            src = str(run / "ps0.pt")
        prog = Progress(run, agent, a.envs, note=a.note, alpha=a.ps_alpha, theta=a.ps_theta, median=a.ps_median, cost=a.death_cost, records=a.pay == "records")
    drill = elig = None
    if a.drill:
        if not a.drill_elig:
            raise SystemExit("--drill needs --drill-elig")
        if prog is None:
            prog = Progress(run, agent, a.envs, note=a.note, alpha=a.ps_alpha, theta=a.ps_theta, median=0, cost=0.0, records=False)
        drill = Practice(a.envs, run, rho=a.drill_rho, window=a.drill_window, death_cost=1.0, cool=a.drill_cool, families=a.drill_families.split(","), seed=a.seed,
                         shuffle=bool(a.drill_shuffle), batch=a.drill_batch, elite=a.drill_elite)
        if a.drill_state:
            drill.load(a.drill_state)
        elig = Elig(a.drill_elig, a.drill_thresh, dev)
    json.dump(vars(a) | {"source": src, "params": sum(p.numel() for p in agent.parameters()), "steps0": agent.steps, "updates0": agent.updates}, open(run / "config.json", "a"), indent=1)
    if not a.frozen and not split and (a.offline or a.old > 0):
        agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: (print(s, flush=True), open(run / "stores.jsonl", "a").write(s + "\n")), focus=a.focus,
                              blind=bool(a.shuffle), seed=a.seed)
        if agent.shuffle:
            agent.prefill()
        agent.stores.start(a.seed, agent.T, workers=12)
        set_goals(agent)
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
    goals = None
    if a.goals:
        if agent.stores is None:
            agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: None, focus=a.focus)
        goals = Goals(agent, a.envs, agent.stores, seed=a.seed)
        print(json.dumps({"goal_library": goals.report()["library"]}), flush=True)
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
        if prog is not None and a.judge_every > 0:
            from couch.agent.s2 import S2
            from couch.configs import load as game_config
            brief = game_config("sm64")["brief"]
            if a.judge_review:
                s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=8)
                rp_ = Path(a.judge_rubric) if a.judge_rubric else run / "rubric.json"
                if not rp_.exists():
                    json.dump(s2.ask(rubric_prompt(brief, a.judge_star), [], schema=RUBRIC, key="rubric").result(), open(run / "rubric.json", "w"), indent=1)
                    rp_ = run / "rubric.json"
                rubric = json.load(open(rp_))["milestones"]
                thinker = Thinker(run, agent, a.envs, a.judge_every, a.judge_pairs, s2, "", seed=a.seed, keep=a.judge_keep, prog=prog, review=a.judge_review, brief=brief,
                                  star=a.judge_star, rubric=rubric, frames=a.judge_frames, margin=a.judge_margin, per=a.judge_per, fine=bool(a.judge_fine), anchors=a.judge_anchors,
                                  top=a.judge_top, relabel=bool(a.relabel) and a.pay == "records", memory=(run / "memory") if a.mem_share > 0 else None, mem_top=a.mem_top,
                                  mem_back=a.mem_back, mem_after=a.mem_after, shuffle=bool(a.judged_shuffle), mem_best=bool(a.mem_best))
                thinker.peaks = [float(c[0]) if not a.judged_shuffle else float(thinker.rng_sh.random()) for c in cands][-100:]
                thinker.best = seed_best
            else:
                s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap)
                thinker = Thinker(run, agent, a.envs, a.judge_every, a.judge_pairs, s2, prompt(brief, a.judge_star, 3), seed=a.seed, prog=prog)
        t = loop(env, agent, Senses(a.envs, dev), run, a.envs, stop, telem, archive, trace, marks, rt=bool(a.rt), goals=goals, keep_min=a.keep_min, log_every=a.log_every, pub=pub, capture=capture,
                 progress=prog, thinker=thinker, drill=drill, elig=elig)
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
        if drill is not None:
            drill.save(run / "practice" / "state.json")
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
