import json

import numpy as np
import torch

from couch.agent.explore import FULL, NEUTRAL, RING, SXY, wrap
from couch.agent.reward import mass

HALF = np.flatnonzero(RING == 1)
FPX = 120 / np.tan(np.radians(22.5))
FEET = np.array([200.0, 156.4])


def ground(uv, pitch, height):
    a, b = (uv[..., 0] - 160) / FPX, (uv[..., 1] - 120) / FPX
    t = height / np.maximum(b * np.cos(pitch) + np.sin(pitch), 1e-2)
    return np.stack([t * a, t * (np.cos(pitch) - b * np.sin(pitch))], -1)


def cell(vec, ring=2):
    cells = FULL if ring == 2 else HALF
    return int(cells[np.argmin(np.abs(wrap(np.arctan2(SXY[cells, 0], SXY[cells, 1]) - np.arctan2(vec[0], vec[1]))))])


class Mount:
    def __init__(self, n, spot, mario, buttons, log, pitch=7.7, height=264.0, far=1600.0, near=400.0, touch=150.0, see=3, lost=10, cap=200, rest=50,
                 pounds=3, cycle=18, mount=(3, 6, 12), stall=4, gain=12.0, context=None, window=200, least=3.0, sightings=3):
        self.spot, self.mario, self.log, self.context, self.window, self.least, self.sightings = spot, mario, log, context, window, least, sightings
        self.a, self.z = buttons.index("A") + 1, buttons.index("Z") + 1
        self.pitch, self.height, self.far, self.near, self.touch = np.radians(pitch), height, far, near, touch
        self.see, self.lost, self.cap, self.rest0, self.pounds, self.cycle, self.mnt, self.stall, self.gain = see, lost, cap, rest, pounds, cycle, mount, stall, gain
        self.mode, self.t, self.seen, self.miss, self.rest = (np.zeros(n, int) for _ in range(5))
        self.dir, self.hist = np.full(n, NEUTRAL), [[] for _ in range(n)]
        self.sights, self.fu = [[] for _ in range(n)], np.full(n, FEET[0])
        self.going, self.clock, self.ep, self.count = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int), {"approach": 0, "mount": 0, "pound": 0, "lost": 0, "timeout": 0}

    def event(self, i, what, **kw):
        self.count[what] = self.count.get(what, 0) + 1
        with open(self.log, "a") as f:
            f.write(json.dumps({"env": int(i), "ep": int(self.ep[i]), "tick": int(self.clock[i]), "event": what} | kw) + "\n")

    def sense(self, patches):
        p, base, _ = self.spot(patches)
        pm, feet, _ = self.mario(patches)
        p, base, pm, feet = p.cpu().numpy(), base.cpu().numpy(), pm.cpu().numpy(), feet.cpu().numpy()
        self.fu = np.where(pm >= self.mario.thr, feet[:, 0], self.fu)
        feet = np.stack([self.fu, np.full(len(p), FEET[1])], 1)
        ctx = np.ones(len(p), bool)
        if self.context is not None:
            seen = ((self.context.gate(patches) > 0.5) & (mass(self.context.prob(patches).float()) > self.least)).cpu().numpy()
            for i in range(len(seen)):
                self.sights[i] = [t for t in self.sights[i] if self.clock[i] - t <= self.window] + ([int(self.clock[i])] if seen[i] else [])
            ctx = np.array([len(x) >= self.sightings for x in self.sights])
        return p >= self.spot.thr, ground(base, self.pitch, self.height) - ground(feet, self.pitch, self.height), ctx

    def __call__(self, act, patches, d):
        self.clock = np.where(d, 0, self.clock + 1)
        for i in np.flatnonzero(d):
            self.sights[i] = []
        det, vec, ctx = self.sense(patches)
        dist = np.linalg.norm(vec, axis=1)
        out = act.clone()
        cmd = np.zeros((len(det), out.shape[1]), np.int64)
        cmd[:, 0] = NEUTRAL
        for i in range(len(det)):
            if d[i]:
                self.mode[i], self.seen[i], self.rest[i], self.hist[i], self.ep[i] = 0, 0, 0, [], self.ep[i] + 1
            self.seen[i] = self.seen[i] + 1 if det[i] else 0
            self.t[i] += 1
            m = self.mode[i]
            if m == 0:
                self.rest[i] = max(self.rest[i] - 1, 0)
                if self.rest[i] == 0 and self.seen[i] >= self.see and dist[i] < self.far and ctx[i]:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = 1, 0, 0, []
                    self.event(i, "approach", dist=round(float(dist[i])))
            elif m == 1:
                if det[i]:
                    self.miss[i], self.dir[i] = 0, cell(vec[i], 2 if dist[i] > self.near else 1)
                    self.hist[i].append(dist[i])
                else:
                    self.miss[i] += 1
                h = self.hist[i]
                blocked = det[i] and len(h) > self.stall and h[-1] < 2 * self.touch and h[-1 - self.stall] - h[-1] < self.gain
                if det[i] and (dist[i] < self.touch or blocked):
                    self.mode[i], self.t[i] = 2, 0
                    self.dir[i] = cell(vec[i], 2)
                    self.event(i, "mount", dist=round(float(dist[i])), blocked=bool(blocked))
                elif self.miss[i] > self.lost or self.t[i] > self.cap:
                    self.event(i, "lost" if self.miss[i] > self.lost else "timeout")
                    self.mode[i], self.rest[i] = 0, self.rest0
            elif m == 2:
                if self.t[i] >= self.mnt[2]:
                    self.mode[i], self.t[i] = 3, 0
                    self.event(i, "pound")
            elif m == 3 and self.t[i] >= self.pounds * self.cycle:
                self.mode[i], self.rest[i] = 0, self.rest0
            m, t = self.mode[i], self.t[i]
            if m == 1:
                cmd[i, 0] = self.dir[i]
            elif m == 2:
                cmd[i, 0] = self.dir[i] if t < self.mnt[1] else NEUTRAL
                cmd[i, self.a] = int(t < self.mnt[0])
            elif m == 3:
                k = t % self.cycle
                cmd[i, self.a] = int(k < 3)
                cmd[i, self.z] = int(k == 3)
        self.going = self.mode > 0
        if self.going.any():
            g = torch.as_tensor(self.going, device=out.device)
            out[g] = torch.as_tensor(cmd, device=out.device)[g]
        return out

    def label(self, i):
        return "PAMX"[self.mode[i]]

    def stats(self):
        c, self.count = self.count, {k: 0 for k in self.count}
        return {"skill_" + k: v for k, v in c.items()} | {"skill_on": int(self.going.sum())}


class Feet:
    def __init__(self, avatar, lift=14.0):
        self.avatar, self.lift, self.thr = avatar, lift, 0.5

    def __call__(self, patches):
        feet, found = self.avatar.feet(patches)
        return found.float(), feet - torch.tensor([0.0, self.lift], device=feet.device), None
