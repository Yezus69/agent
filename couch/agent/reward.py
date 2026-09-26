import json
from pathlib import Path

import numpy as np
import torch

from couch.agent.avatar import Avatar
from couch.agent.hud import STAR_BOX, mark
from couch.agent.locate import dilate


class Course:
    def __init__(self, n, dark=20, blackout=3, arm=1):
        self.dark, self.blackout, self.arm = dark, blackout, arm
        self.on, self.run, self.okrun = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)

    def __call__(self, frames, ok, d):
        self.run = np.where(frames[:, ::8, ::8].mean((1, 2, 3)) < self.dark, self.run + 1, 0)
        self.okrun = np.where(ok & ~d & (self.run == 0), self.okrun + 1, 0)
        end = self.on & ((self.run >= self.blackout) | d)
        self.on &= ~end
        start = ~self.on & (self.okrun >= self.arm)
        self.on |= start
        return start, end, self.on & ~d & (self.run == 0)


class Senses:
    def __init__(self, n, loc, avatar, step, log, entry=5.0, climb=1.0, record=2.0, novel=0.05, cell=2.0, dark=20, blackout=3):
        self.loc, self.avatar, self.step, self.log = loc, avatar, step, log
        self.entry, self.climb, self.record, self.novel, self.cell = entry, climb, record, novel, cell
        self.course, self.t = Course(n, dark, blackout), np.zeros(n, int)
        self.hbest, self.last, self.since = np.full(n, -np.inf), np.full((n, 3), np.nan), np.zeros(n, int)
        self.cells, self.h, self.ok = [set() for _ in range(n)], np.full(n, np.nan), np.zeros(n, bool)
        self.top, self.window = -np.inf, []

    def __call__(self, env, frames, patches, d):
        out = self.loc(patches, dilate(self.avatar.prob(patches)))
        feet, found = self.avatar.feet(patches)
        G = self.loc.mario(out, feet.cpu().numpy(), found.cpu().numpy())
        ok = out["ok"] & np.isfinite(G).all(1)
        gap = np.linalg.norm(G - self.last, axis=1)
        fresh = ~np.isfinite(self.last).all(1)
        ok &= fresh | (gap <= self.step * (1.0 * self.since + 3))
        start, end, seen = self.course(frames, ok, d)
        r = np.zeros(len(frames), np.float32)
        h = G @ self.loc.up / self.step
        for i in np.flatnonzero(end):
            self.window.append((float(self.hbest[i]), int(self.t[i]), len(self.cells[i])))
            with open(self.log, "a") as f:
                f.write(json.dumps({"env": int(i), "best": float(self.hbest[i]), "ticks": int(self.t[i]), "cells": len(self.cells[i])}) + "\n")
            self.last[i], self.since[i] = np.nan, 0
        for i in np.flatnonzero(seen):
            if start[i]:
                self.hbest[i], self.t[i], self.cells[i] = h[i], 0, set()
                r[i] += self.entry
            self.t[i] += 1
            if not ok[i]:
                self.since[i] += 1
                continue
            self.last[i], self.since[i] = G[i], 0
            if self.t[i] < 40:
                self.hbest[i] = h[i]
                continue
            if h[i] > self.hbest[i]:
                r[i] += self.climb * min(h[i] - self.hbest[i], 1.0)
                self.hbest[i] = h[i]
            if h[i] > self.top:
                r[i] += self.record * min(h[i] - self.top, 1.0) * np.isfinite(self.top)
                self.top = h[i]
            c = tuple(np.floor(np.r_[G[i] / (self.cell * self.step)]).astype(int))
            if c not in self.cells[i]:
                self.cells[i].add(c)
                r[i] += self.novel
        self.h, self.ok = np.where(ok, h, np.nan), ok
        return r, end, self.course.on.copy()

    def active(self):
        return self.course.on

    def label(self, i):
        return ("course" if self.course.on[i] else "net"), ("" if np.isnan(self.h[i]) else f"h{self.h[i]:.1f}")

    def stats(self):
        w, self.window = self.window, []
        return {"visits": len(w), "best_med": float(np.median([x[0] for x in w])) if w else None, "best_max": float(max(x[0] for x in w)) if w else None, "top": float(self.top), "cells_med": float(np.median([x[2] for x in w])) if w else None, "ok": float(self.ok.mean())}


class Change:
    def __init__(self, n, box=STAR_BOX, gate=4, ref=20, keep=0.9, thr=0.4, hold=5, least=10):
        self.box, self.gate, self.K, self.keep, self.thr, self.hold, self.least = box, gate, ref, keep, thr, hold, least
        self.ref, self.refn, self.run = np.zeros((n, (box[2] - box[0]) * (box[3] - box[1]))), np.zeros(n, int), np.zeros(n, int)
        self.rate = np.full(n, np.nan)

    def reset(self, i):
        self.ref[i], self.refn[i], self.run[i] = 0, 0, 0

    def __call__(self, frames, seen):
        g = np.stack([mark(f, self.box) for f in frames])
        lit = seen & (g.sum(1) >= self.gate)
        fill = lit & (self.refn < self.K)
        self.ref[fill] += g[fill]
        self.refn += fill
        st = self.ref >= self.keep * self.K
        n = st.sum(1)
        ready = lit & ~fill & (self.refn >= self.K) & (n >= self.least)
        self.rate = np.where(ready, (g * st).sum(1) / np.maximum(n, 1), np.nan)
        self.run = np.where(ready & (self.rate < self.thr), self.run + 1, 0)
        return self.run >= self.hold


def mass(prob, thr=0.5):
    return (prob * (prob > thr)).sum((1, 2))


class Checker:
    def __init__(self, fn, workers=4, queue=8, cap=3000):
        from concurrent.futures import ThreadPoolExecutor

        self.fn, self.pool, self.pending, self.queue, self.cap, self.calls = fn, ThreadPoolExecutor(workers), {}, queue, cap, 0

    def submit(self, i, frame):
        if i in self.pending or len(self.pending) >= self.queue or self.calls >= self.cap:
            return False
        self.pending[i], self.calls = self.pool.submit(self.fn, frame.copy()), self.calls + 1
        return True

    def poll(self):
        out = {}
        for i, f in list(self.pending.items()):
            if f.done():
                del self.pending[i]
                try:
                    out[i] = f.result() or {}
                except Exception:
                    out[i] = {}
        return out


def probes(specs, device):
    out = []
    for s in specs:
        p, v = Avatar(s["probe"], device), torch.load(s["probe"], map_location="cpu", weights_only=False)
        p.near, p.text, p.weight, p.macro, p.floor = s.get("near", v.get("near")), v.get("text", ""), float(s.get("weight", 1.0)), bool(s.get("macro", False)), float(s.get("floor", 0.0))
        assert p.near is not None and np.isfinite(p.near) and p.near > 0, (s["probe"], p.near)
        p.near = float(p.near)
        out.append(p)
    return out


class Quest:
    def __init__(self, n, targets, loc, avatar, hud, log, buttons, entry=5.0, approach=2.0, near_bonus=5.0, death=3.0, star=50.0, macro=("A", "A", "", "Z", "Z", "Z"), p_macro=0.1,
                 seed=0, hold=3, dark=20, blackout=3, delay=20, skip=None, arm=3, window=1, check=None, check_rewards=None, check_after=3, check_gap=30, check_cap=3):
        assert targets, "a quest needs at least one target probe"
        self.check, self.crew, self.cafter, self.cgap, self.ccap = check, check_rewards or {}, check_after, check_gap, check_cap
        self.due, self.last_chk, self.nchk, self.hits, self.chks, self.sent = np.full(n, -1), np.full(n, -10**9), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), {}
        self.targets, self.loc, self.avatar, self.hud, self.log = targets, loc, avatar, hud, log
        self.entry, self.approach, self.near_bonus, self.death, self.star, self.p_macro, self.hold, self.D = entry, approach, near_bonus, death, star, p_macro, hold, delay
        k = len(targets)
        self.w, self.thr, self.floor = np.array([t.weight for t in targets]), np.array([t.near for t in targets]), np.array([t.floor for t in targets])
        self.mk = np.array([t.macro for t in targets])
        self.macro = np.array([[b in s.split("+") for b in buttons] for s in macro], np.int64)
        self.skip = None if skip is None else torch.as_tensor(np.asarray(skip).reshape(15, 16, 20, 16).mean((1, 3)) > 0.25)
        self.course, self.digit, self.rng = Course(n, dark, blackout, arm), Change(n), np.random.default_rng([seed, 11])
        self.ring, self.nring, self.mring = np.zeros((n, max(delay, 1))), np.zeros((n, max(delay, 1), k), bool), np.zeros((n, max(delay, 1), k))
        self.W, self.raw = window, np.zeros((n, max(window, 1), k))
        self.mass, self.phi, self.mmax = np.zeros((n, k)), np.zeros((n, k)), np.zeros((n, k))
        self.near, self.got, self.nrun, self.nt = np.zeros((n, k), bool), np.zeros((n, k), bool), np.zeros((n, k), int), np.zeros((n, k), int)
        self.t, self.at, self.macros, self.clock = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, -1)
        self.step, self.going, self.starred, self.ok = np.full(n, -1), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        self.lost, self.window = 0, []

    def __call__(self, env, frames, patches, d):
        n = len(frames)
        self.clock = np.where(d, 0, self.clock + 1)
        drop = dilate(self.avatar.prob(patches))
        out = self.loc(patches, drop)
        self.ok = out["ok"]
        start, end, seen = self.course(frames, self.ok, d)
        keep = (~drop).view(len(frames), 15, 20)
        if self.skip is not None:
            keep = keep & ~self.skip.to(keep.device)
        keep = keep.float()
        gate = torch.stack([t.gate(patches) > 0.5 if hasattr(t, "gate") else torch.ones(n, dtype=torch.bool, device=patches.device) for t in self.targets], 1)
        raw = np.maximum(torch.stack([mass(t.prob(patches).float() * keep) for t in self.targets], 1).mul(gate).cpu().numpy() - self.floor, 0)
        self.raw[np.arange(n), self.clock % self.raw.shape[1]] = raw
        self.raw[start] = raw[start][:, None]
        self.mass = self.raw.min(1) if self.W > 1 else raw
        phi = np.minimum(self.mass, 2 * self.thr) / self.thr
        for i in range(n):
            if d[i]:
                self.hud.reset(i)
            self.lost += self.hud(i, frames[i])
        for i in np.flatnonzero(start):
            self.phi[i], self.mmax[i], self.got[i], self.nt[i] = phi[i], 0, False, 0
            self.t[i], self.at[i], self.macros[i], self.starred[i] = 0, self.clock[i], 0, False
            self.ring[i], self.nring[i], self.mring[i], self.nchk[i], self.hits[i], self.chks[i] = 0, False, 0, 0, 0, 0
            self.digit.reset(i)
        dark = end & ~d
        r = self.entry * start.astype(np.float32) - self.death * (dark & ~self.starred)
        for i in np.flatnonzero(end):
            self.close(i, dark[i])
        self.step[~self.course.on] = -1
        gain = self.approach * (np.maximum(phi - self.phi, 0) * seen[:, None] * self.w).sum(1)
        self.phi = np.where(seen[:, None], np.maximum(self.phi, phi), self.phi)
        self.near = seen[:, None] & (self.mass >= self.thr)
        self.nrun = np.where(self.near, self.nrun + 1, 0)
        bonus = (self.nrun >= self.hold) & ~self.got
        self.got |= bonus
        gain += self.near_bonus * (bonus * self.w).sum(1)
        rows, slot = np.arange(n), self.t % self.ring.shape[1]
        due = seen & (self.t >= self.D)
        r += np.where(due, self.ring[rows, slot], 0)
        self.nt += self.nring[rows, slot] & due[:, None]
        self.mmax = np.where(due[:, None], np.maximum(self.mmax, self.mring[rows, slot]), self.mmax)
        if self.D == 0:
            r += gain
            self.nt += self.near
            self.mmax = np.where(seen[:, None], np.maximum(self.mmax, self.mass), self.mmax)
        else:
            self.ring[rows, slot], self.nring[rows, slot], self.mring[rows, slot] = gain, self.near, self.mass * seen[:, None]
        self.t += seen
        new = self.digit(frames, seen) & ~self.starred
        self.starred |= new
        r += self.star * new
        if self.check is not None:
            for i in np.flatnonzero(seen & (self.due == self.clock) & (self.clock - self.last_chk >= self.cgap)):
                if self.check.submit(int(i), frames[i]):
                    self.sent[int(i)], self.last_chk[i], self.chks[i] = int(self.at[i]), self.clock[i], self.chks[i] + 1
            for i, ans in self.check.poll().items():
                if seen[i] and self.sent.get(i) == self.at[i] and self.nchk[i] < self.ccap:
                    got = sum(v for k, v in self.crew.items() if ans.get(k))
                    if got:
                        r[i] += got
                        self.nchk[i] += 1
                        self.hits[i] += 1
        return r.astype(np.float32), end, self.course.on.copy()

    def hint(self, act):
        go = (self.step < 0) & (self.near & self.mk).any(1) & (self.rng.random(len(self.step)) < self.p_macro)
        self.step[go] = 0
        self.going = self.step >= 0
        if not self.going.any():
            return act
        act = act.clone()
        act[torch.as_tensor(self.going, device=act.device), 1:] = torch.as_tensor(self.macro[self.step[self.going]], device=act.device)
        self.macros += self.going
        self.step = np.where(self.going & (self.step + 1 < len(self.macro)), self.step + 1, -1)
        self.due = np.where(self.going & (self.step < 0), self.clock + self.cafter, self.due)
        return act

    def close(self, i, dark):
        k = range(len(self.targets))
        row = {"env": int(i), "entry": int(self.at[i]), "ticks": int(self.t[i]), **{f"m{j}": round(float(self.mmax[i, j]), 2) for j in k}, **{f"n{j}": int(self.nt[i, j]) for j in k},
               "macros": int(self.macros[i]), "dark": bool(dark), "star": bool(self.starred[i]), "checks": int(self.chks[i]), "hits": int(self.hits[i])}
        self.window.append(row)
        with open(self.log, "a") as f:
            f.write(json.dumps(row) + "\n")

    def active(self):
        return self.course.on

    def label(self, i):
        return ("course" if self.course.on[i] else "net"), "m" + "/".join(f"{m:.0f}" for m in self.mass[i]) + ("N" if self.near[i].any() else "") + ("M" if self.going[i] else "")

    def stats(self):
        w, self.window, lost, self.lost = self.window, [], self.lost, 0
        out = {"visits": len(w), "macros": sum(x["macros"] for x in w), "dark_ends": sum(x["dark"] for x in w), "hud_deaths": lost, "stars": sum(x["star"] for x in w), "ok": float(self.ok.mean()),
               "checks": sum(x["checks"] for x in w), "hits": sum(x["hits"] for x in w), "calls": self.check.calls if self.check else 0}
        for j in range(len(self.targets)):
            out[f"m{j}"] = float(np.median([x[f"m{j}"] for x in w])) if w else None
            out[f"near{j}"] = float(np.mean([x[f"n{j}"] > 0 for x in w])) if w else None
        return out
