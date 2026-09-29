import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.agent.spot import GRID, Spot

VERBS = ("go", "jump", "pound", "touch")
W, H, TOP = 320, 240, 40


def inside(pt):
    return pt is not None and 0 <= pt[0] < W and TOP <= pt[1] < H


class Track:
    def __init__(self, n, win=20, workers=8, keep=400, preset=cv2.DISOPTICAL_FLOW_PRESET_FAST):
        self.n, self.win, self.preset = n, win, preset
        self.dis = [cv2.DISOpticalFlow_create(preset) for _ in range(n)]
        self.prev, self.pfeet = [None] * n, [None] * n
        self.hist = [deque(maxlen=keep) for _ in range(n)]
        self.pool, self.side = ThreadPoolExecutor(workers), ThreadPoolExecutor(2)

    def reset(self, i):
        self.prev[i], self.pfeet[i] = None, None
        self.hist[i].clear()

    def move(self, i, gray, pts, feet):
        p, pf, self.prev[i], self.pfeet[i] = self.prev[i], self.pfeet[i], gray, feet
        if p is None or not any(x is not None for x in pts):
            return pts
        fl = self.dis[i].calc(p, gray, None)
        return [None if x is None else self.shift(fl, x, (pf, feet)) for x in pts]

    def carry(self, h, pts, tick):
        k = next((j for j, x in enumerate(h) if x[0] == tick), None)
        if k is None:
            return None, None
        dis = cv2.DISOpticalFlow_create(self.preset)
        for (_, a, fa), (_, b, fb) in zip(h[k:], h[k + 1:]):
            fl = dis.calc(a, b, None)
            pts = [None if p is None else self.shift(fl, p, (fa, fb)) for p in pts]
            if not inside(pts[0]):
                return None, None
        return pts, h[-1][0]

    def later(self, i, pts, tick):
        return self.side.submit(self.carry, list(self.hist[i]), pts, tick)

    def shift(self, fl, pt, feet):
        x, y = int(round(pt[0])), int(round(pt[1]))
        w = self.win
        x1, x2, y1, y2 = max(x - w, 0), min(x + w + 1, W), max(y - w, 0), min(y + w + 1, H)
        if x1 >= x2 or y1 >= y2:
            return None
        f = fl[y1:y2, x1:x2].reshape(-1, 2)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        keep = np.ones(xx.shape, bool)
        for ft in feet:
            if ft is not None:
                keep &= ~((np.abs(xx - ft[0]) <= 14) & (yy >= ft[1] - 40) & (yy <= ft[1] + 4))
        f = f[keep.ravel()] if keep.sum() >= 20 else fl[max(y - 3 * w, 0):y + 3 * w + 1, max(x - 3 * w, 0):x + 3 * w + 1].reshape(-1, 2)
        return pt + np.median(f, 0)

    def __call__(self, frames, pts, feet, alive, clock=None):
        gray = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) if a else None for f, a in zip(frames, alive)]
        out = list(self.pool.map(lambda i: self.move(i, gray[i], pts[i], feet[i]) if alive[i] else [None] * len(pts[i]), range(self.n)))
        for i in range(self.n):
            if not alive[i]:
                self.reset(i)
            elif clock is not None:
                self.hist[i].append((int(clock[i]), gray[i], feet[i]))
        return out


def centre(P):
    return P - P.mean((-3, -2), keepdim=True)


def prototype(P, pt):
    c = centre(P.float())
    r, q = float(np.clip(pt[1] / 16 - 0.5, 0, GRID[0] - 1)), float(np.clip(pt[0] / 16 - 0.5, 0, GRID[1] - 1))
    r0, q0 = int(r), int(q)
    r1, q1, a, b = min(r0 + 1, GRID[0] - 1), min(q0 + 1, GRID[1] - 1), r - r0, q - q0
    v = (1 - a) * (1 - b) * c[r0, q0] + (1 - a) * b * c[r0, q1] + a * (1 - b) * c[r1, q0] + a * b * c[r1, q1]
    return v / v.norm().clamp(min=1e-6)


def find(P, V):
    c = centre(P.float())
    s = torch.einsum("bhwd,bd->bhw", c / c.norm(dim=-1, keepdim=True).clamp(min=1e-6), V)
    s[:, : TOP // 16 + 1] = -1
    m, k = s.flatten(1).max(1)
    s, m, k = s.cpu().numpy(), m.cpu().numpy(), k.cpu().numpy()
    out = []
    for b in range(len(k)):
        r, q = divmod(int(k[b]), GRID[1])
        r0, q0 = max(r - 1, 0), max(q - 1, 0)
        w = np.clip(s[b, r0:r + 2, q0:q + 2] - m[b] + 0.05, 0, None)
        rr, cc = np.mgrid[r0:r0 + w.shape[0], q0:q0 + w.shape[1]]
        out.append(np.array([((cc + 0.5) * w).sum() / w.sum() * 16, ((rr + 0.5) * w).sum() / w.sum() * 16]))
    return m, out


class Sight:
    def __init__(self, spec, n, verbs):
        spec = json.loads(Path(spec).read_text()) if isinstance(spec, (str, Path)) else spec
        self.items = [(Spot(s["head"]), verbs.index(s["verb"]), float(s.get("at", 1.0)), int(s.get("k", 3)), s.get("name", Path(s["head"]).stem), s.get("thr"), s.get("pick") == "far") for s in spec]
        self.run = np.zeros((len(self.items), n), int)

    def __call__(self, patches, d):
        best = [None] * len(d)
        for j, (head, verb, at, k, name, thr, far) in enumerate(self.items):
            t = head.thr if thr is None else thr
            p, base, hgt = (x.float().cpu().numpy() for x in (head.top(patches, t) if far else head(patches)))
            self.run[j] = np.where((p >= t) & ~d, self.run[j] + 1, 0)
            for i in np.flatnonzero(self.run[j] >= k):
                if best[i] is None:
                    best[i] = (float(p[i]), np.array([base[i, 0], base[i, 1] - at * hgt[i]]), verb, name, base[i].copy())
        return best


class Drill:
    def __init__(self, n, feet, gate, log, seed=0, verbs=VERBS, p=(0.5, 0.3, 0.2), buttons=("A", "B", "Z"), lateral=110, rise=40, drop=15, least=15, ahead=0.8, timeout=50, reach=12.0, depth=2.0,
                 hold=2, air=10, land=8, recent=30, shaping=0.1, bonus=10.0, cost=0.02, pause=0.2, shuffle=False, dark=20, explore=0.0, director=None, self_goals=True, s2_timeout=80,
                 memory=0, match=0.6, drift=24.0, rest=10, sight=None, bridge=8):
        self.n, self.gate, self.log, self.verbs, self.p = n, gate, log, verbs, np.asarray(p) / np.sum(p)
        self.feet = Spot(feet) if isinstance(feet, str) else feet
        self.a, self.z = buttons.index("A"), buttons.index("Z")
        self.lateral, self.rise, self.drop, self.least, self.ahead, self.timeout, self.reach, self.depth = lateral, rise, drop, least, ahead, timeout, reach, depth
        self.hold, self.air, self.land, self.recent = hold, air, land, recent
        self.shaping, self.bonus, self.cost, self.pause, self.shuffle, self.dark, self.explore = shaping, bonus, cost, pause, shuffle, dark, explore
        self.director, self.self_goals, self.s2_timeout = director, self_goals, s2_timeout
        self.rng, self.rd = np.random.default_rng([seed, 11]), np.random.default_rng([seed, 13])
        self.track = Track(n)
        self.goal, self.decoy, self.start, self.what, self.ground = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
        self.verb, self.age, self.near, self.at, self.wait, self.forced = (np.zeros(n, int) for _ in range(6))
        self.dist, self.best, self.dist0 = np.full(n, np.nan), np.full(n, np.inf), np.full(n, np.nan)
        self.src, self.seen = np.zeros(n, bool), np.zeros(n, bool)
        self.fu, self.fv = np.full(n, np.nan), np.full(n, np.nan)
        self.lastA, self.lastZ, self.pounded, self.clock, self.ep = np.full(n, -999), np.full(n, -999), np.full(n, -999), np.full(n, -1), np.zeros(n, int)
        self.held = np.zeros((n, 2), bool)
        self.on, self.live, self.window = np.zeros(n, bool), np.zeros(n, bool), []
        self.memory, self.match, self.drift, self.rest = memory, match, drift, rest
        self.mem, self.mpt, self.asked, self.mscore, self.kind = [None] * n, [None] * n, {}, np.full(n, -1.0), ["self"] * n
        self.sight, self.snext, self.saw, self.bridge = Sight(sight, n, verbs) if sight else None, np.zeros(n, int), np.zeros(n, int), bridge
        self.mcount = {"reacq": 0, "reanchor": 0, "forgot": 0, "remembered": 0}
        self.carrying, self.carried = {}, {"started": 0, "lost": 0, "goals": 0}

    def acted(self, act):
        a = np.asarray(act.cpu() if hasattr(act, "cpu") else act).copy()
        since = self.clock - self.lastA
        pound = np.array([g is not None and self.verbs[v] == "pound" for g, v in zip(self.goal, self.verb)]) & self.on
        push = pound & (since >= 3) & (since <= 10) & (self.lastZ < self.lastA) & (a[:, 1 + self.z] == 0) & (self.rng.random(self.n) < self.explore)
        a[push, 1 + self.z] = 1
        self.forced += push
        A, Z = a[:, 1 + self.a] > 0, a[:, 1 + self.z] > 0
        Ae, Ze = A & ~self.held[:, 0], Z & ~self.held[:, 1]
        self.held = np.stack([A, Z], 1)
        self.pounded = np.where(Ze & (self.clock - self.lastA >= 2) & (self.clock - self.lastA <= 12) & (self.lastZ < self.lastA), self.clock, self.pounded)
        self.lastA, self.lastZ = np.where(Ae, self.clock, self.lastA), np.where(Ze, self.clock, self.lastZ)
        return torch.as_tensor(a, device=act.device) if hasattr(act, "device") else a

    def close(self, i, how):
        g = self.goal[i]
        row = {"env": int(i), "ep": int(self.ep[i]), "tick": int(self.at[i]), "verb": self.verbs[self.verb[i]], "start": [round(float(x), 1) for x in self.start[i]], "r0": round(float(self.dist0[i]), 1),
               "how": how, "ticks": int(self.age[i]), "best": round(float(self.best[i]), 1), "end": [round(float(x), 1) for x in g] if g is not None else None,
               "feet": [round(float(self.fu[i]), 1), round(float(self.fv[i]), 1)] if self.seen[i] else None, "src": self.kind[i], "what": self.what[i], "forced": int(self.forced[i])}
        self.window.append(row)
        with open(self.log, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.goal[i], self.decoy[i], self.ground[i], self.age[i], self.near[i], self.dist[i], self.best[i], self.forced[i] = None, None, None, 0, 0, np.nan, np.inf, 0
        if self.mem[i] is not None:
            self.mem[i]["next"] = self.clock[i] + self.rest
        if self.src[i]:
            self.snext[i] = self.clock[i] + self.rest
        if self.rng.random() < self.pause:
            self.wait[i] = int(self.rng.integers(20, 50))

    def metric(self, i, pt):
        return float(np.hypot(pt[0] - self.fu[i], self.depth * (pt[1] - self.fv[i])))

    def propose(self, i, rng=None):
        rng = rng or self.rng
        for _ in range(16):
            du, dv = rng.uniform(-self.lateral, self.lateral), (-rng.uniform(0, self.rise) if rng.random() < self.ahead else rng.uniform(-self.rise, self.drop))
            pt = np.array([self.fu[i] + du, self.fv[i] + dv])
            if 8 <= pt[0] <= W - 8 and TOP + 8 <= pt[1] <= H - 8 and self.metric(i, pt) >= self.least:
                return pt
        return None

    def begin(self, i, pt, verb, src, what=None, ground=None):
        self.goal[i], self.verb[i], self.age[i], self.near[i], self.at[i], self.wait[i], self.forced[i] = pt, verb, 0, 0, self.clock[i], 0, 0
        self.ground[i] = (pt if ground is None else ground).copy()
        self.start[i], self.src[i], self.what[i], self.best[i], self.kind[i] = pt.copy(), src, what, np.inf, "s2" if src else "self"
        self.dist[i] = self.dist0[i] = self.metric(i, pt)
        self.decoy[i] = self.propose(i, self.rd) if self.shuffle else None

    def __call__(self, env, frames, patches, d):
        n = self.n
        self.ep += d & (self.clock >= 0)
        self.clock = np.where(d, 0, self.clock + 1)
        course = np.asarray(self.gate(env, frames, patches, d), bool)
        black = frames[:, ::8, ::8].mean((1, 2, 3)) < self.dark
        p, base, _ = self.feet(patches)
        p, base = p.float().cpu().numpy(), base.float().cpu().numpy()
        self.seen, self.conf = p >= self.feet.thr, p
        self.fu, self.fv = np.where(self.seen, base[:, 0], self.fu), np.where(self.seen, base[:, 1], self.fv)
        feet = [np.array([self.fu[i], self.fv[i]]) if self.seen[i] else None for i in range(n)]
        live = course & ~black & ~d
        moved = self.track(frames, [[self.goal[i], self.decoy[i], self.ground[i]] for i in range(n)], feet, live, self.clock)
        spied = self.sight(patches, d) if self.sight else [None] * n
        for i in range(n):
            if self.goal[i] is not None and self.kind[i] == "sight" and spied[i] is not None and spied[i][3] == self.what[i]:
                moved[i][0], moved[i][2], self.saw[i] = spied[i][1].copy(), spied[i][4].copy(), self.clock[i]
        r, end = np.zeros(n, np.float32), np.zeros(n, bool)
        mi = [i for i in range(n) if self.mem[i] is not None and live[i]]
        self.mscore[:] = -1.0
        if mi:
            m, pts = find(patches[mi].view(len(mi), *GRID, -1), torch.stack([self.mem[i]["v"] for i in mi]))
            for j, i in enumerate(mi):
                self.mscore[i], self.mpt[i] = m[j], pts[j]
        for i in range(n):
            if d[i]:
                self.goal[i], self.decoy[i], self.ground[i], self.wait[i], self.age[i], self.near[i], self.best[i], self.mem[i] = None, None, None, 0, 0, 0, np.inf, None
                if self.director:
                    self.director.reset(i)
                self.lastA[i] = self.lastZ[i] = self.pounded[i] = -999
                self.snext[i] = 0
                continue
            if self.goal[i] is None:
                continue
            g, self.decoy[i], gr = moved[i]
            self.ground[i] = gr if gr is not None else g
            self.age[i] += 1
            unseen = self.kind[i] == "sight" and self.clock[i] - self.saw[i] > self.bridge and not (self.seen[i] and g is not None and self.metric(i, g) < 3 * self.reach)
            if not live[i] or not inside(g) or unseen:
                end[i] = True
                r[i] -= self.cost * max(self.timeout - self.age[i], 0)
                self.goal[i] = g if g is not None and live[i] else self.goal[i]
                self.close(i, "lost")
                continue
            self.goal[i] = g
            if self.shuffle and not inside(self.decoy[i]):
                self.decoy[i] = self.propose(i, self.rd)
            r[i] -= self.cost
            grounded = self.clock[i] - self.lastA[i] >= self.air and self.clock[i] - self.lastZ[i] >= self.land
            if self.seen[i]:
                dist = self.metric(i, g)
                if np.isfinite(self.dist[i]) and grounded:
                    r[i] += self.shaping * np.clip((self.dist[i] - dist) / 10, -1, 1)
                if grounded:
                    self.dist[i], self.best[i] = dist, min(self.best[i], dist)
                self.near[i] = self.near[i] + 1 if dist < self.reach and (grounded or self.verbs[self.verb[i]] == "touch") else 0
            verb = self.verbs[self.verb[i]]
            did = verb in ("go", "touch") or (verb == "jump" and self.lastA[i] >= self.at[i] and self.clock[i] - self.lastA[i] <= self.recent) or (verb == "pound" and self.pounded[i] >= self.at[i] and self.clock[i] - self.pounded[i] <= self.recent)
            if self.near[i] >= self.hold and did:
                r[i] += self.bonus
                end[i] = True
                self.close(i, "hit")
            elif self.age[i] >= (self.s2_timeout if self.src[i] else self.timeout):
                end[i] = True
                self.close(i, "timeout")
        self.wait = np.maximum(self.wait - live, 0)
        if self.director:
            for i, t0, pt, verb, what, base, feats in self.director.ready():
                vi = self.verbs.index(verb) if verb in self.verbs else 0
                if pt is None:
                    if self.mem[i] is not None and self.asked.get(i, (None, -1.0))[0] == t0 and self.asked[i][1] >= self.match:
                        self.mem[i] = None
                        self.mcount["forgot"] += 1
                    continue
                if self.memory and feats is not None:
                    self.mem[i] = {"v": prototype(feats, pt), "verb": vi, "what": what, "until": self.clock[i] + self.memory, "next": 0}
                    self.mscore[i] = -1.0
                    self.mcount["remembered"] += 1
                if live[i] and self.seen[i]:
                    self.carrying[i] = (self.track.later(i, [pt, base], t0), vi, what, 0)
                    self.carried["started"] += 1
            for i, (f, vi, what, hops) in list(self.carrying.items()):
                if not f.done():
                    continue
                del self.carrying[i]
                pts, tick = f.result()
                if pts is None or not live[i]:
                    self.carried["lost"] += 1
                    continue
                if 0 < self.clock[i] - tick <= 8:
                    pts, tick = self.track.carry(list(self.track.hist[i]), pts, tick)
                elif tick != self.clock[i] and hops < 6:
                    self.carrying[i] = (self.track.later(i, pts, tick), vi, what, hops + 1)
                    continue
                if pts is None or tick != self.clock[i] or (self.goal[i] is not None and self.kind[i] == "sight"):
                    self.carried["lost"] += 1
                    continue
                if self.goal[i] is not None:
                    end[i] = True
                    self.close(i, "replaced")
                self.begin(i, pts[0], vi, True, what, pts[1])
                self.carried["goals"] += 1
            for i in range(n):
                k = self.mem[i]
                if k is None:
                    continue
                if self.clock[i] > k["until"]:
                    self.mem[i] = None
                    continue
                if not (live[i] and self.seen[i]) or self.mscore[i] < self.match or self.clock[i] < k["next"]:
                    continue
                if self.goal[i] is None or not self.src[i]:
                    if self.goal[i] is not None:
                        end[i] = True
                        self.close(i, "replaced")
                    self.begin(i, self.mpt[i].copy(), k["verb"], True, k["what"])
                    self.kind[i] = "mem"
                    self.mcount["reacq"] += 1
                elif self.kind[i] != "sight" and self.what[i] == k["what"] and np.hypot(*(self.goal[i] - self.mpt[i])) > self.drift:
                    self.goal[i], self.ground[i] = self.mpt[i].copy(), self.mpt[i].copy()
                    self.mcount["reanchor"] += 1
            for i in np.flatnonzero(live & self.seen):
                if (self.memory or self.sight or self.goal[i] is None or not self.src[i]) and self.director.want(i, self.clock[i]):
                    self.asked[i] = (int(self.clock[i]), float(self.mscore[i]))
                    self.director.ask(i, frames[i], self.clock[i], patches[i].view(*GRID, -1).clone() if self.memory else None)
        for i in np.flatnonzero(live & self.seen):
            s = spied[i]
            if s is None or self.clock[i] < self.snext[i] or (self.goal[i] is not None and self.kind[i] == "sight"):
                continue
            if self.goal[i] is not None:
                end[i] = True
                self.close(i, "replaced")
            self.begin(i, s[1].copy(), s[2], True, s[3], s[4])
            self.kind[i], self.saw[i] = "sight", self.clock[i]
        for i in np.flatnonzero(live & self.seen & (self.wait == 0) & self.self_goals):
            if self.goal[i] is None:
                g = self.propose(i)
                if g is not None:
                    self.begin(i, g, self.rng.choice(len(self.p), p=self.p), False)
        self.on, self.live = np.array([g is not None for g in self.goal]) & live, live
        return r, end, self.on.copy()

    def inputs(self):
        n = self.n
        vec, heat = np.zeros((n, 16), np.float32), np.zeros((n,) + GRID, np.float32)
        rr, cc = np.mgrid[:GRID[0], :GRID[1]]
        for i in np.flatnonzero(self.on):
            g = self.decoy[i] if self.shuffle and self.decoy[i] is not None else self.goal[i]
            vec[i, 0], vec[i, 1 + self.verb[i]] = 1.0, 1.0
            if np.isfinite(self.fu[i]):
                vec[i, 5], vec[i, 6] = np.clip((g[0] - self.fu[i]) / 80, -3, 3), np.clip((g[1] - self.fv[i]) / 80, -3, 3)
            vec[i, 7], vec[i, 8], vec[i, 9], vec[i, 10] = float(self.seen[i]), self.age[i] / 50, g[0] / W, g[1] / H
            heat[i] = np.exp(-((rr + 0.5 - g[1] / 16) ** 2 + (cc + 0.5 - g[0] / 16) ** 2) / (2 * 0.7 ** 2))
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
        out |= self.director.stats() | {f"carry_{k}": v for k, v in self.carried.items()} if self.director else {}
        if self.memory:
            out |= {f"mem_{k}": v for k, v in self.mcount.items()} | {"mem_active": sum(k is not None for k in self.mem)}
        for k in ("mem", "sight"):
            g = [x for x in w if x["src"] == k]
            if g:
                out |= {f"{k}_goals": len(g), f"{k}_hits": sum(x["how"] == "hit" for x in g)}
        for v in self.verbs:
            k = [x for x in w if x["verb"] == v]
            out[f"hit_{v}"] = round(sum(x["how"] == "hit" for x in k) / max(len(k), 1), 3)
        return out
