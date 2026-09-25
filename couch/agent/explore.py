import itertools
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import stick_dir

SXY = np.array([stick_dir(c)[:2] for c in range(25)])
RING = np.array([stick_dir(c)[2] for c in range(25)])
FULL = np.flatnonzero(RING == 2)
CONVS = [np.diag(s) @ np.eye(2)[::-1 if swap else 1] for swap in (False, True) for s in itertools.product((1, -1), repeat=2)]
IDENT = (((1, 0), (0, 1)), 0.0)
NEUTRAL = 12
MOTION = 0.267


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def flat(v, up):
    v = v - (v @ up)[..., None] * up
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def world_R(cam, foc):
    f = (foc - cam) / np.linalg.norm(foc - cam)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    return np.stack([r, -np.cross(r, f), f], 0)


def angles(conv, cells=FULL):
    ab = SXY[cells] @ np.asarray(conv[0], float).T
    return np.arctan2(ab[:, 0], ab[:, 1]) + conv[1]


def steer(pose, target, up, conv):
    f, r = flat(pose["R"][2], up), flat(pose["R"][0], up)
    d = np.asarray(target, float) - pose["mario"]
    return int(FULL[np.argmin(np.abs(wrap(angles(conv) - math.atan2(d @ r, d @ f))))])


def fit(e):
    if not len(e):
        return 0.0, 0.0
    h = np.bincount((np.degrees(e) + 180).astype(int) % 360, minlength=360)
    c = np.radians(np.argmax(np.convolve(np.r_[h[-45:], h, h[:45]], np.ones(91), "valid")) - 179.5)
    near = np.abs(wrap(e - c)) <= np.pi / 4
    off = float(wrap(c + math.atan2(np.sin(e[near] - c).mean(), np.cos(e[near] - c).mean())))
    return off, float((np.abs(wrap(e - off)) <= np.pi / 4).mean())


def calibrate(tracks, up, step, win=5):
    res = [[] for _ in CONVS]
    for tr in tracks:
        cell, R, m, ok = np.asarray(tr["cell"], int), np.asarray(tr["R"], float), np.asarray(tr["mario"], float), np.asarray(tr["ok"], bool)
        if len(cell) <= win:
            continue
        f, r, t = flat(R[:, 2], up), flat(R[:, 0], up), np.arange(len(cell) - win)
        bad, loose = np.r_[0, np.cumsum(~ok)], np.r_[0, np.cumsum(RING[cell] != 2)]
        d = m[t + win] - m[t]
        d -= (d @ up)[:, None] * up
        good = (bad[t + win + 1] == bad[t]) & (loose[t + win] == loose[t]) & (np.linalg.norm(d, axis=1) >= 0.1 * step)
        am = np.arctan2((d * r[t]).sum(1), (d * f[t]).sum(1))
        for k, M in enumerate(CONVS):
            ab = SXY[cell] @ M.T
            cu = np.cumsum(np.r_[np.zeros((1, 3)), ab[:, :1] * r + ab[:, 1:] * f], 0)
            ub = (cu[t + win] - cu[t]) / win
            keep = good & (np.linalg.norm(ub, axis=1) >= 0.92)
            res[k].append(wrap(am - np.arctan2((ub * r[t]).sum(1), (ub * f[t]).sum(1)))[keep])
    table = [(M.astype(int).tolist(), *fit(np.concatenate(e) if e else np.zeros(0)), int(sum(map(len, e)))) for M, e in zip(CONVS, res)]
    best = max(table, key=lambda x: (round(x[2], 6), -abs(x[1])))
    return (tuple(map(tuple, best[0])), best[1]), table


class Archive:
    def __init__(self, up, step, source, hcell=1.5, vcell=0.6):
        self.up, self.step, self.source, self.hcell, self.vcell = np.asarray(up, float), float(step), source, hcell, vcell
        self.e1 = flat(np.eye(3)[np.argmin(np.abs(self.up))], self.up)
        self.e2 = np.cross(self.up, self.e1)
        self.cells, self.origin, self.conv, self.fit = {}, None, IDENT, None

    def key(self, p):
        q = np.asarray(p, float) / self.step
        return (math.floor(q @ self.e1 / self.hcell), math.floor(q @ self.e2 / self.hcell), math.floor(q @ self.up / self.vcell))

    def height(self, p):
        return float((np.asarray(p, float) - self.origin) @ self.up / self.step)

    def visit(self, p, path, t):
        k = self.key(p)
        c = self.cells.get(k)
        if c is None:
            self.cells[k] = {"visits": 1, "chosen": 0, "fails": 0, "path": np.array(path, np.float32), "dur": len(path) / 2, "t": t}
            return True
        c["visits"] += 1
        if len(path) < 0.8 * len(c["path"]):
            c["path"], c["dur"] = np.array(path, np.float32), len(path) / 2
        return False

    def select(self, rng, H, skip=None, decay=0.7):
        keys = [k for k in self.cells if k != skip]
        if not keys:
            return None
        c = [self.cells[k] for k in keys]
        w = np.array([(1 / math.sqrt(1 + x["chosen"]) + 1 / math.sqrt(1 + x["visits"])) * math.exp(np.clip(self.height(x["path"][-1]) / H, -20, 20)) * decay ** x["fails"] for x in c])
        k = keys[rng.choice(len(keys), p=w / w.sum())]
        self.cells[k]["chosen"] += 1
        return k

    def save(self, path):
        tmp = Path(str(path) + ".tmp")
        torch.save({k: getattr(self, k) for k in ("source", "up", "step", "hcell", "vcell", "cells", "origin", "conv", "fit")}, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, source):
        d = torch.load(path, weights_only=False)
        if d["source"] != source:
            raise ValueError(f"archive {path} was built with {d['source']} poses, not {source}")
        a = cls(d["up"], d["step"], d["source"], d["hcell"], d["vcell"])
        a.cells, a.origin, a.conv, a.fit = d["cells"], d["origin"], d["conv"], d["fit"]
        return a


class Oracle:
    name = "oracle"

    def __init__(self, telem, diagnostic=False):
        if diagnostic is not True or "cam" not in telem().dtype.names:
            raise ValueError("oracle poses are an evaluation diagnostic: pass diagnostic=True and a fleet with camera telemetry")
        self.telem, self.up, self.step = telem, np.array([0.0, 1.0, 0.0]), 350.0

    def __call__(self, frames, patches, idx):
        out = []
        for r in self.telem()[idx]:
            cam, foc = r["cam"].astype(float), r["focus"].astype(float)
            ok = bool(r["level"] == 9) and np.linalg.norm(foc - cam) > 1
            out.append({"C": cam, "R": world_R(cam, foc) if ok else np.eye(3), "mario": np.array([r["x"], r["y"], r["z"]], float), "ok": ok})
        return out


class Located:
    name = "locator"

    def __init__(self, path, avatar, device="cuda"):
        from couch.agent.avatar import Avatar
        from couch.agent.locate import Locator

        self.loc, self.avatar = Locator.load(path, device), Avatar(avatar, device)
        self.up, self.step = np.asarray(self.loc.up, float), float(getattr(self.loc, "step", self.loc.scale / 10))

    def __call__(self, frames, patches, idx):
        p = patches[idx]
        out = self.loc(p)
        feet, found = self.avatar.feet(p)
        m = self.loc.mario(out, feet.cpu().numpy(), found.cpu().numpy())
        return [{"C": out["C"][j], "R": out["R"][j], "mario": m[j], "ok": bool(out["ok"][j]) and bool(np.isfinite(m[j]).all())} for j in range(len(idx))]


class Explorer:
    def __init__(self, n, source, archive, buttons=("A", "B", "Z"), seed=0, height=4.0, uphill=0.5, still=MOTION, hw=(240, 320), every=1800):
        self.n, self.src, self.file, self.height, self.uphill, self.still, self.every = n, source, Path(archive), height, uphill, still, every
        self.grid = (hw[0] // 16, hw[1] // 16)
        self.arc = Archive.load(self.file, source.name) if self.file.exists() else Archive(source.up, source.step, source.name)
        self.width, self.a = 1 + len(buttons), 1 + list(buttons).index("A")
        self.tags = {"explore": source.name, "oracle": source.name == "oracle"}
        self.rng = np.random.default_rng([seed, 11])
        self.count = {"lives": 0, "returns": 0, "arrived": 0, "abandoned": 0, "new": 0}
        self.tracks, self.calls = [], 0
        self.t, self.seen, self.until, self.hold_end, self.best_t, self.stall, self.wp, self.anchor_t, self.jump = (np.zeros(n, int) for _ in range(9))
        self.best, self.stick, self.dir, self.hold_from, self.hop = np.zeros(n), np.full(n, NEUTRAL), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, bool)
        self.life, self.low, self.pose, self.mode, self.target, self.fresh, self.wps, self.track, self.anchor = ([None] * n for _ in range(9))
        for i in range(n):
            self.reset(i)

    def reset(self, i):
        self.t[i], self.seen[i], self.stall[i], self.jump[i], self.life[i], self.low[i], self.pose[i] = 0, -99, -1, 0, [], [], None
        self.mode[i], self.target[i], self.fresh[i], self.wps[i], self.hop[i] = "", None, False, None, False
        self.track[i] = {"cell": [], "R": [], "mario": [], "ok": []}

    def settle(self, i):
        c = self.arc.cells.get(self.target[i])
        if c is not None and not self.fresh[i]:
            c["fails"] += 1
        self.target[i], self.fresh[i] = None, False

    def land(self, i):
        self.settle(i)
        if len(self.track[i]["cell"]) > 10:
            self.tracks.append(self.track[i])
            while sum(len(x["cell"]) for x in self.tracks) > 100_000:
                self.tracks.pop(0)
        self.reset(i)
        self.count["lives"] += 1
        self.choose(i, 0)

    def restart(self, i, t, hop=True):
        self.best[i], self.best_t[i], self.stall[i], self.anchor_t[i], self.hop[i] = -np.inf, t, -1, -1, self.hop[i] and hop

    def wander(self, i, t):
        self.mode[i], self.until[i], self.hold_end[i] = "explore", t + self.rng.integers(300, 601), t
        self.restart(i, t, False)

    def choose(self, i, t):
        self.settle(i)
        k = self.arc.select(self.rng, self.height, self.arc.key(self.life[i][-1]) if self.life[i] else None)
        if k is None:
            return self.wander(i, t)
        c = self.arc.cells[k]
        self.mode[i], self.target[i], self.wps[i], self.wp[i] = "return", k, c["path"].astype(float), -1
        self.until[i] = t + int(10 * (10 + 2 * c["dur"]))
        self.count["returns"] += 1
        self.restart(i, t, False)

    def pick(self, i, t, p):
        k = self.arc.key(p)
        nb = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        w = []
        for dx, dy in nb:
            col = [(k[0] + dx, k[1] + dy, h) for h in range(k[2] - 1, k[2] + 4)]
            seen = [(c[2] - k[2], self.arc.cells[c]["visits"]) for c in col if c in self.arc.cells]
            w.append(math.exp(self.uphill * max([h for h, _ in seen], default=0)) / math.sqrt(1 + sum(v for h, v in seen if h <= 2)))
        dx, dy = nb[self.rng.choice(8, p=np.array(w) / sum(w))]
        a = math.atan2(dy, dx) + self.rng.uniform(-np.pi / 8, np.pi / 8)
        self.dir[i], self.hold_from[i], self.hold_end[i] = math.cos(a) * self.arc.e1 + math.sin(a) * self.arc.e2, p, t + self.rng.integers(15, 41)
        self.restart(i, t)

    def remember(self, i, p, t):
        life, s = self.life[i], self.arc.step
        if life and np.linalg.norm(p - life[-1]) > 4 * s and self.jump[i] < 4:
            self.jump[i] += 1
            return
        self.jump[i] = 0
        if self.arc.origin is None:
            self.arc.origin = p
        near = np.flatnonzero(np.linalg.norm(np.array(life[:-1]).reshape(-1, 3) - p, axis=1) < 0.7 * s)
        del life[near[0] if len(near) else len(life):]
        life.append(p)
        if self.arc.visit(p, life, t / 10):
            self.fresh[i] = True
            self.count["new"] += 1

    def near(self, p, q):
        d = p - q
        v = d @ self.arc.up
        return np.linalg.norm(d - v * self.arc.up) < 0.7 * self.arc.step and abs(v) < 1.2 * self.arc.step

    def tick(self, i, pose, g):
        arc, t = self.arc, self.t[i]
        up, s = arc.up, arc.step
        self.t[i] += 1
        ground = None
        if pose is not None and pose["ok"]:
            m = np.asarray(pose["mario"], float)
            self.low[i] = (self.low[i] + [m @ up])[-8:]
            ground = m - (m @ up - min(self.low[i])) * up
            self.pose[i], self.seen[i] = pose, t
            if t % 5 == 0 and max(self.low[i]) - min(self.low[i]) < s:
                self.remember(i, ground, t)
        if g is not None and self.anchor_t[i] < 0:
            self.anchor[i], self.anchor_t[i] = g, t
        blocked = g is not None and t - self.anchor_t[i] >= 6 and float((g - self.anchor[i]).norm() / self.anchor[i].norm().clamp(min=1e-6)) < 0.6 * self.still
        if self.mode[i] == "return" and t >= self.until[i]:
            self.count["abandoned"] += 1
            self.wander(i, t)
        elif self.mode[i] == "explore" and t >= self.until[i]:
            self.choose(i, t)
        if ground is None:
            if t - self.seen[i] > 10 and (t >= self.hold_end[i] or (self.stall[i] >= 0 and t - self.stall[i] >= 30)):
                self.stick[i], self.hold_end[i] = self.rng.choice(FULL), t + self.rng.integers(15, 41)
                self.restart(i, t, False)
            if blocked and self.stall[i] < 0:
                self.stall[i] = t
            return self.pad(i, t, pose)
        if self.mode[i] == "return":
            P = self.wps[i]
            if self.wp[i] < 0:
                self.wp[i] = int(np.argmin(np.linalg.norm(P - ground, axis=1)))
            while self.wp[i] < len(P) and self.near(ground, P[self.wp[i]]):
                self.wp[i] += 1
                self.restart(i, t)
            if self.wp[i] >= len(P) or arc.key(ground) == self.target[i]:
                self.count["arrived"] += 1
                self.wander(i, t)
            elif self.stall[i] >= 0 and t - self.stall[i] >= 30:
                self.wp[i] += 1
                self.restart(i, t)
                if self.wp[i] >= len(P):
                    self.count["abandoned"] += 1
                    self.wander(i, t)
        if self.mode[i] == "explore":
            if t >= self.hold_end[i] or (self.stall[i] >= 0 and t - self.stall[i] >= 30):
                self.pick(i, t, ground)
            goal = ground + 2 * s * self.dir[i]
            d = ground - self.hold_from[i]
            score = float(np.linalg.norm(d - (d @ up) * up))
        else:
            goal = self.wps[i][self.wp[i]]
            score = -float(np.linalg.norm(goal - ground))
        if score > self.best[i] + 0.1 * s:
            self.hop[i] |= self.stall[i] >= 0
            self.best[i], self.best_t[i], self.stall[i], self.anchor_t[i] = score, t, -1, -1
        if self.stall[i] < 0 and (t - self.best_t[i] >= 20 or blocked):
            self.stall[i] = t
        self.stick[i] = steer(pose, goal, up, arc.conv)
        return self.pad(i, t, pose)

    def pad(self, i, t, pose):
        p = np.zeros(self.width, np.int64)
        p[0], p[self.a] = self.stick[i], (self.stall[i] >= 0 and (t - self.stall[i]) % 6 < 2) or (self.hop[i] and t % 6 < 2)
        ok = pose is not None and pose["ok"]
        for k, v in (("cell", p[0]), ("R", pose["R"] if ok else np.eye(3)), ("mario", pose["mario"] if ok else np.zeros(3)), ("ok", ok)):
            self.track[i][k].append(v)
        return p

    def __call__(self, frames, patches, on, landed):
        self.calls += 1
        for i in np.flatnonzero(landed | (on & np.array([not m for m in self.mode]))):
            self.land(i)
        pads = np.zeros((self.n, self.width), np.int64)
        pads[:, 0] = NEUTRAL
        idx = np.flatnonzero(on)
        if len(idx):
            poses = self.src(frames, patches, idx)
            g = None if patches is None else F.adaptive_avg_pool2d(patches[idx].float().unflatten(1, self.grid).permute(0, 3, 1, 2), (3, 4)).flatten(1)
            for j, i in enumerate(idx):
                pads[i] = self.tick(i, poses[j], None if g is None else g[j])
        if self.calls % self.every == 0:
            self.save()
        return pads

    def label(self, i):
        return "lost" if self.t[i] - 1 - self.seen[i] > 10 else "stall" if self.stall[i] >= 0 else self.mode[i] + "+hop" * bool(self.hop[i])

    def info(self, i, on=True):
        p, k = self.pose[i] if on else None, self.target[i] if on else None
        dist = np.nan if p is None or k is None else float(np.linalg.norm(self.arc.cells[k]["path"][-1] - p["mario"]) / self.arc.step)
        nan = np.full(3, np.nan)
        return {"x_mode": self.label(i) if on else "", "x_cell": ",".join(map(str, k)) if k else "", "x_dist": dist,
                "x_C": nan if p is None else np.asarray(p["C"], float), "x_mario": nan if p is None else np.asarray(p["mario"], float), "x_ok": bool(on and self.seen[i] == self.t[i] - 1)}

    def stats(self):
        return {"explore": self.count | {"cells": len(self.arc.cells), "conv": self.arc.conv, "fit": self.arc.fit, "oracle": self.tags["oracle"]}}

    def save(self):
        tr = self.tracks + [x for x in self.track if len(x["cell"]) > 10]
        if sum(len(x["cell"]) for x in tr) >= 3000:
            conv, table = calibrate(tr, self.arc.up, self.arc.step)
            best = max(table, key=lambda x: x[2])
            if best[3] >= 500:
                self.arc.conv, self.arc.fit = (conv[0], float(conv[1])), {"share45": best[2], "n": best[3]}
        self.arc.save(self.file)
