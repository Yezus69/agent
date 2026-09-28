import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from couch.agent.spot import GRID, Spot

VERBS = ("go", "jump", "pound")
W, H, TOP = 320, 240, 40


class Track:
    def __init__(self, n, win=12, workers=8, keep=60):
        self.n, self.win = n, win
        self.dis = [cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST) for _ in range(n)]
        self.prev = [None] * n
        self.hist = [deque(maxlen=keep) for _ in range(n)]
        self.pool = ThreadPoolExecutor(workers)
        self.solo = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def reset(self, i):
        self.prev[i] = None
        self.hist[i].clear()

    def move(self, i, gray, pt, feet):
        p, self.prev[i] = self.prev[i], gray
        if p is None or pt is None:
            return pt
        return self.shift(self.dis[i].calc(p, gray, None), pt, feet)

    def carry(self, i, pt, tick):
        h = list(self.hist[i])
        k = next((j for j, x in enumerate(h) if x[0] == tick), None)
        if k is None:
            return None
        for (_, a, _), (_, b, feet) in zip(h[k:], h[k + 1:]):
            pt = self.shift(self.solo.calc(a, b, None), pt, feet)
            if pt is None or not (0 <= pt[0] < W and TOP <= pt[1] < H):
                return None
        return pt

    def shift(self, fl, pt, feet):
        x, y = int(round(pt[0])), int(round(pt[1]))
        x1, x2, y1, y2 = max(x - self.win, 0), min(x + self.win + 1, W), max(y - self.win, 0), min(y + self.win + 1, H)
        if x1 >= x2 or y1 >= y2:
            return None
        f = fl[y1:y2, x1:x2].reshape(-1, 2)
        if feet is not None:
            yy, xx = np.mgrid[y1:y2, x1:x2]
            keep = ~((np.abs(xx - feet[0]) <= 14) & (yy >= feet[1] - 40) & (yy <= feet[1] + 4)).ravel()
            f = f[keep] if keep.sum() >= 20 else fl[max(y - 3 * self.win, 0):y + 3 * self.win + 1, max(x - 3 * self.win, 0):x + 3 * self.win + 1].reshape(-1, 2)
        return pt + np.median(f, 0)

    def __call__(self, frames, goals, feet, alive, clock=None):
        gray = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) if a else None for f, a in zip(frames, alive)]
        out = list(self.pool.map(lambda i: self.move(i, gray[i], goals[i], feet[i]) if alive[i] else None, range(self.n)))
        for i in range(self.n):
            if not alive[i]:
                self.reset(i)
            elif clock is not None:
                self.hist[i].append((int(clock[i]), gray[i], feet[i]))
        return out


class Drill:
    def __init__(self, n, feet, gate, log, seed=0, verbs=VERBS, p=(0.5, 0.3, 0.2), buttons=("A", "B", "Z"), radius=(15, 110), timeout=50, reach=12.0, hold=2, recent=25,
                 shaping=0.1, bonus=10.0, cost=0.02, pause=0.2, shuffle=False, dark=20, explore=0.2, director=None, self_goals=True, s2_timeout=80):
        self.n, self.gate, self.log, self.verbs, self.p = n, gate, log, verbs, np.asarray(p) / np.sum(p)
        self.feet = Spot(feet) if isinstance(feet, str) else feet
        self.a, self.z = buttons.index("A"), buttons.index("Z")
        self.radius, self.timeout, self.reach, self.hold, self.recent = radius, timeout, reach, hold, recent
        self.shaping, self.bonus, self.cost, self.pause, self.shuffle, self.dark, self.explore = shaping, bonus, cost, pause, shuffle, dark, explore
        self.director, self.self_goals, self.s2_timeout = director, self_goals, s2_timeout
        self.src, self.what = np.zeros(n, bool), [None] * n
        self.rng = np.random.default_rng([seed, 11])
        self.track = Track(n)
        self.goal, self.verb, self.age, self.near, self.dist = [None] * n, np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, np.nan)
        self.wait, self.start, self.best, self.at, self.dist0 = np.zeros(n, int), [None] * n, np.full(n, np.inf), np.zeros(n, int), np.full(n, np.nan)
        self.fu, self.fv, self.seen = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
        self.lastA, self.lastZ, self.pounded, self.clock, self.ep = np.full(n, -999), np.full(n, -999), np.full(n, -999), np.full(n, -1), np.zeros(n, int)
        self.on, self.window = np.zeros(n, bool), []

    def acted(self, act):
        a = np.asarray(act.cpu() if hasattr(act, "cpu") else act).copy()
        since = self.clock - self.lastA
        pound = np.array([g is not None and self.verbs[v] == "pound" for g, v in zip(self.goal, self.verb)]) & self.on
        push = pound & (since >= 3) & (since <= 10) & (self.lastZ < self.lastA) & (self.rng.random(self.n) < self.explore)
        a[push, 1 + self.z] = 1
        A, Z = a[:, 1 + self.a] > 0, a[:, 1 + self.z] > 0
        self.pounded = np.where(Z & (self.clock - self.lastA <= 15) & (self.lastZ < self.lastA), self.clock, self.pounded)
        self.lastA, self.lastZ = np.where(A, self.clock, self.lastA), np.where(Z, self.clock, self.lastZ)
        return torch.as_tensor(a, device=act.device) if hasattr(act, "device") else a

    def close(self, i, how):
        g = self.goal[i]
        row = {"env": int(i), "ep": int(self.ep[i]), "tick": int(self.at[i]), "verb": self.verbs[self.verb[i]], "start": [round(float(x), 1) for x in self.start[i]], "r0": round(float(self.dist0[i]), 1),
               "how": how, "ticks": int(self.age[i]), "best": round(float(self.best[i]), 1), "end": [round(float(x), 1) for x in g] if g is not None else None,
               "feet": [round(float(self.fu[i]), 1), round(float(self.fv[i]), 1)] if self.seen[i] else None, "src": "s2" if self.src[i] else "self", "what": self.what[i]}
        self.window.append(row)
        with open(self.log, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.goal[i], self.age[i], self.near[i], self.dist[i], self.best[i] = None, 0, 0, np.nan, np.inf
        if self.rng.random() < self.pause:
            self.wait[i] = int(self.rng.integers(20, 50))

    def propose(self, i):
        for _ in range(8):
            r, th = self.rng.uniform(*self.radius), self.rng.uniform(0, 2 * np.pi)
            u, v = self.fu[i] + r * np.cos(th), self.fv[i] + 0.6 * r * np.sin(th)
            if 8 <= u <= W - 8 and TOP + 8 <= v <= H - 8:
                return np.array([u, v])
        return None

    def __call__(self, env, frames, patches, d):
        n = self.n
        self.ep += d & (self.clock >= 0)
        self.clock = np.where(d, 0, self.clock + 1)
        course = np.asarray(self.gate(env, frames, patches, d), bool)
        black = frames[:, ::8, ::8].mean((1, 2, 3)) < self.dark
        p, base, _ = self.feet(patches)
        p, base = p.float().cpu().numpy(), base.float().cpu().numpy()
        self.seen = p >= self.feet.thr
        self.fu, self.fv = np.where(self.seen, base[:, 0], self.fu), np.where(self.seen, base[:, 1], self.fv)
        feet = [np.array([self.fu[i], self.fv[i]]) if self.seen[i] else None for i in range(n)]
        live = course & ~black & ~d
        moved = self.track(frames, self.goal, feet, live, self.clock)
        r, end = np.zeros(n, np.float32), np.zeros(n, bool)
        for i in range(n):
            if d[i]:
                self.goal[i], self.wait[i], self.age[i], self.near[i], self.best[i] = None, 0, 0, 0, np.inf
                if self.director:
                    self.director.reset(i)
                self.lastA[i] = self.lastZ[i] = self.pounded[i] = -999
                continue
            if self.goal[i] is None:
                continue
            g = moved[i]
            self.age[i] += 1
            if not live[i] or g is None or not (0 <= g[0] < W and TOP <= g[1] < H):
                end[i] = True
                r[i] -= self.cost * max(self.timeout - self.age[i], 0) * live[i]
                self.goal[i] = g if g is not None and live[i] else self.goal[i]
                self.close(i, "lost")
                continue
            self.goal[i] = g
            r[i] -= self.cost
            if self.seen[i]:
                dist = float(np.hypot(g[0] - self.fu[i], g[1] - self.fv[i]))
                if np.isfinite(self.dist[i]):
                    r[i] += self.shaping * np.clip((self.dist[i] - dist) / 10, -1, 1)
                self.dist[i], self.best[i] = dist, min(self.best[i], dist)
                self.near[i] = self.near[i] + 1 if dist < self.reach else 0
            verb = self.verbs[self.verb[i]]
            ok = self.near[i] >= self.hold and (verb == "go" or (verb == "jump" and self.clock[i] - self.lastA[i] <= self.recent) or (verb == "pound" and self.clock[i] - self.pounded[i] <= self.recent))
            if ok:
                r[i] += self.bonus
                end[i] = True
                self.close(i, "hit")
            elif self.age[i] >= (self.s2_timeout if self.src[i] else self.timeout):
                end[i] = True
                self.close(i, "timeout")
        self.wait = np.maximum(self.wait - live, 0)
        if self.director:
            for i, t0, pt, verb, what in self.director.ready():
                pt = self.track.carry(i, pt, t0) if pt is not None and live[i] and self.seen[i] else None
                if pt is None:
                    continue
                if self.goal[i] is not None:
                    end[i] = True
                    self.close(i, "replaced")
                self.goal[i], self.verb[i], self.age[i], self.near[i], self.at[i], self.wait[i] = pt, self.verbs.index(verb) if verb in self.verbs else 0, 0, 0, self.clock[i], 0
                self.start[i], self.dist[i], self.best[i], self.src[i], self.what[i] = pt.copy(), float(np.hypot(pt[0] - self.fu[i], pt[1] - self.fv[i])), np.inf, True, what
                self.dist0[i] = self.dist[i]
            for i in np.flatnonzero(live & self.seen):
                if (self.goal[i] is None or not self.src[i]) and self.director.want(i, self.clock[i]):
                    self.director.ask(i, frames[i], self.clock[i])
        for i in np.flatnonzero(live & self.seen & (self.wait == 0) & self.self_goals):
            if self.goal[i] is None:
                g = self.propose(i)
                if g is not None:
                    self.goal[i], self.verb[i], self.age[i], self.near[i], self.at[i], self.src[i], self.what[i] = g, self.rng.choice(len(self.verbs), p=self.p), 0, 0, self.clock[i], False, None
                    self.start[i], self.dist[i], self.best[i] = g.copy(), float(np.hypot(g[0] - self.fu[i], g[1] - self.fv[i])), np.inf
                    self.dist0[i] = self.dist[i]
        self.on = np.array([g is not None for g in self.goal]) & live
        return r, end, self.on.copy()

    def inputs(self):
        n = self.n
        vec, heat = np.zeros((n, 16), np.float32), np.zeros((n,) + GRID, np.float32)
        rr, cc = np.mgrid[:GRID[0], :GRID[1]]
        for i in np.flatnonzero(self.on):
            g = self.goal[i]
            vec[i, 0], vec[i, 1 + self.verb[i]] = 1.0, 1.0
            if np.isfinite(self.fu[i]):
                vec[i, 5], vec[i, 6] = np.clip((g[0] - self.fu[i]) / 80, -3, 3), np.clip((g[1] - self.fv[i]) / 80, -3, 3)
            vec[i, 7], vec[i, 8], vec[i, 9], vec[i, 10] = float(self.seen[i]), self.age[i] / 50, g[0] / W, g[1] / H
            heat[i] = np.exp(-((rr + 0.5 - g[1] / 16) ** 2 + (cc + 0.5 - g[0] / 16) ** 2) / (2 * 0.7 ** 2))
        if self.shuffle:
            vec, heat = np.roll(vec, 1, 0), np.roll(heat, 1, 0)
        return vec, heat

    def active(self):
        return self.on

    def label(self, i):
        g = self.goal[i]
        return ("drill" if self.on[i] else "net"), (f"{self.verbs[self.verb[i]]}:{g[0]:.0f},{g[1]:.0f}" if g is not None else "")

    def extra(self, i):
        g = self.goal[i]
        return {"goal_u": float(g[0]) if g is not None else -1.0, "goal_v": float(g[1]) if g is not None else -1.0, "verb": int(self.verb[i]) if g is not None else -1,
                "feet_u": float(self.fu[i]) if self.seen[i] else -1.0, "feet_v": float(self.fv[i]) if self.seen[i] else -1.0}

    def stats(self):
        w, self.window = self.window, []
        out = {"goals": len(w), "hits": sum(x["how"] == "hit" for x in w), "lost": sum(x["how"] == "lost" for x in w), "s2_goals": sum(x["src"] == "s2" for x in w), "s2_hits": sum(x["src"] == "s2" and x["how"] == "hit" for x in w)}
        out |= self.director.stats() if self.director else {}
        for v in self.verbs:
            k = [x for x in w if x["verb"] == v]
            out[f"hit_{v}"] = round(sum(x["how"] == "hit" for x in k) / max(len(k), 1), 3)
        return out
