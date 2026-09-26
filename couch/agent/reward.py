import json

import numpy as np

from couch.agent.locate import dilate


class Senses:
    def __init__(self, n, loc, avatar, step, log, entry=5.0, climb=1.0, record=2.0, novel=0.05, cell=2.0, dark=20, blackout=3):
        self.loc, self.avatar, self.step, self.log = loc, avatar, step, log
        self.entry, self.climb, self.record, self.novel, self.cell, self.dark, self.blackout = entry, climb, record, novel, cell, dark, blackout
        self.course, self.run, self.t = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
        self.hbest, self.last, self.since = np.full(n, -np.inf), np.full((n, 3), np.nan), np.zeros(n, int)
        self.cells, self.h, self.ok = [set() for _ in range(n)], np.full(n, np.nan), np.zeros(n, bool)
        self.top, self.window = -np.inf, []

    def __call__(self, env, frames, patches, d):
        n = len(frames)
        bright = frames[:, ::8, ::8].mean((1, 2, 3))
        out = self.loc(patches, dilate(self.avatar.prob(patches)))
        feet, found = self.avatar.feet(patches)
        G = self.loc.mario(out, feet.cpu().numpy(), found.cpu().numpy())
        ok = out["ok"] & np.isfinite(G).all(1)
        gap = np.linalg.norm(G - self.last, axis=1)
        fresh = ~np.isfinite(self.last).all(1)
        ok &= fresh | (gap <= self.step * (1.0 * self.since + 3))
        self.run = np.where(bright < self.dark, self.run + 1, 0)
        r, end = np.zeros(n, np.float32), np.zeros(n, bool)
        h = G @ self.loc.up / self.step
        for i in range(n):
            if self.course[i] and (self.run[i] >= self.blackout or d[i]):
                end[i], self.course[i] = True, False
                self.window.append((float(self.hbest[i]), int(self.t[i]), len(self.cells[i])))
                with open(self.log, "a") as f:
                    f.write(json.dumps({"env": i, "best": float(self.hbest[i]), "ticks": int(self.t[i]), "cells": len(self.cells[i])}) + "\n")
                self.last[i], self.since[i] = np.nan, 0
            if d[i] or self.run[i]:
                continue
            if not self.course[i] and ok[i]:
                self.course[i], self.hbest[i], self.t[i], self.cells[i] = True, h[i], 0, set()
                r[i] += self.entry
            if not self.course[i]:
                continue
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
        return r, end, self.course.copy()

    def active(self):
        return self.course

    def label(self, i):
        return ("course" if self.course[i] else "net"), ("" if np.isnan(self.h[i]) else f"h{self.h[i]:.1f}")

    def stats(self):
        w, self.window = self.window, []
        return {"visits": len(w), "best_med": float(np.median([x[0] for x in w])) if w else None, "best_max": float(max(x[0] for x in w)) if w else None, "top": float(self.top), "cells_med": float(np.median([x[2] for x in w])) if w else None, "ok": float(self.ok.mean())}
