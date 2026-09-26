import json
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.explore import FULL, NEUTRAL, RING, SXY, wrap
from couch.agent.reward import mass

HALF = np.flatnonzero(RING == 1)
FPX = 120 / np.tan(np.radians(22.5))
FEET = np.array([200.0, 156.4])
STAR = ("This is one 640x480 frame from Super Mario 64 (Bob-omb Battlefield). Is the yellow Power Star (a large five-pointed star with eyes, not a coin and not the "
        "star icon of the counter at the top) visible? Answer JSON only: {\"star\": [x1, y1, x2, y2] or null} in pixels of this image. Be strict.")


def plane(uv, pitch, dh):
    a, b = (uv[..., 0] - 160) / FPX, (uv[..., 1] - 120) / FPX
    den = b * np.cos(pitch) + np.sin(pitch)
    ok = (np.sign(den) == np.sign(dh)) & (np.abs(den) > 1e-2)
    t = np.where(ok, dh / np.where(ok, den, 1.0), 0.0)
    return np.stack([t * a, t * (np.cos(pitch) - b * np.sin(pitch))], -1), ok


def ground(uv, pitch, height):
    a, b = (uv[..., 0] - 160) / FPX, (uv[..., 1] - 120) / FPX
    t = height / np.maximum(b * np.cos(pitch) + np.sin(pitch), 1e-2)
    return np.stack([t * a, t * (np.cos(pitch) - b * np.sin(pitch))], -1)


def cell(vec, ring=2):
    cells = FULL if ring == 2 else HALF
    return int(cells[np.argmin(np.abs(wrap(np.arctan2(SXY[cells, 0], SXY[cells, 1]) - np.arctan2(vec[0], vec[1]))))])


def prototype(tokens, box):
    tok = F.normalize(tokens.float(), dim=-1).view(15, 20, -1)
    cy, cx = (box[1] + box[3]) / 2, (box[0] + box[2]) / 2
    r, c = int(np.clip(cy // 16, 0, 14)), int(np.clip(cx // 16, 0, 19))
    r0, r1 = int(np.clip(box[1] // 16, r - 1, r)), int(np.clip(box[3] // 16, r, r + 1)) + 1
    c0, c1 = int(np.clip(box[0] // 16, c - 1, c)), int(np.clip(box[2] // 16, c, c + 1)) + 1
    return F.normalize(tok[max(r0, 0):min(r1, 15), max(c0, 0):min(c1, 20)].reshape(-1, tok.shape[-1]).mean(0), dim=0)


class Pointer:
    def __init__(self, prompt=STAR, key="star", workers=4, cap=800):
        from couch.agent.label import ask

        self.ask, self.prompt, self.key, self.cap = ask, prompt, key, cap
        self.pool, self.pending, self.calls, self.dir = ThreadPoolExecutor(workers), {}, 0, Path(tempfile.mkdtemp(prefix="point_"))

    def one(self, frame):
        from PIL import Image

        p = self.dir / f"{uuid.uuid4().hex}.png"
        Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2), Image.NEAREST).save(p)
        a = self.ask(p, self.prompt, tag="point", timeout=2)
        p.unlink(missing_ok=True)
        b = a.get(self.key) if isinstance(a, dict) else None
        return [float(v) / 2 for v in b] if isinstance(b, list) and len(b) == 4 else None

    def submit(self, i, frame):
        if i in self.pending or self.calls >= self.cap:
            return False
        self.pending[i], self.calls = self.pool.submit(self.one, frame.copy()), self.calls + 1
        return True

    def poll(self):
        out = {}
        for i, f in list(self.pending.items()):
            if f.done():
                del self.pending[i]
                try:
                    out[i] = f.result()
                except Exception:
                    out[i] = None
        return out


class Mount:
    def __init__(self, n, spot, mario, buttons, log, pitch=7.7, height=264.0, far=1600.0, near=500.0, touch=70.0, see=3, lost=10, cap=200, rest=50,
                 pounds=5, cycle=13, mount=(3, 3, 12), lead=3, margin=20.0, stall=4, gain=12.0, context=None, window=200, least=3.0, sightings=3,
                 tall=12.0, check=20, again=5, pointer=None, star_h=457.0, sim=0.55, ask=15, refresh=80, star_cap=1500, turn=12, jump=4):
        self.spot, self.mario, self.log, self.context, self.window, self.least, self.sightings = spot, mario, log, context, window, least, sightings
        self.a, self.z = buttons.index("A") + 1, buttons.index("Z") + 1
        self.pitch, self.height, self.far, self.near, self.touch = np.radians(pitch), height, far, near, touch
        self.see, self.lost, self.cap, self.rest0, self.pounds, self.cycle, self.mnt, self.stall, self.gain, self.lead, self.margin = see, lost, cap, rest, pounds, cycle, mount, stall, gain, lead, margin
        self.tall, self.check, self.again, self.pointer, self.star_h, self.sim = tall, check, again, pointer, star_h, sim
        self.ask_every, self.refresh, self.star_cap, self.turn, self.jump = ask, refresh, star_cap, turn, jump
        self.mode, self.t, self.seen, self.miss, self.rest, self.hits = (np.zeros(n, int) for _ in range(6))
        self.dir, self.hist = np.full(n, NEUTRAL), [[] for _ in range(n)]
        self.sights, self.fu, self.feet = [[] for _ in range(n)], np.full(n, FEET[0]), np.tile(FEET, (n, 1))
        self.proto, self.held, self.shist = [None] * n, [None] * n, [[] for _ in range(n)]
        self.asked, self.found, self.leap = np.full(n, -10**9), np.full(n, -10**9), np.full(n, -10**9)
        self.going, self.clock, self.ep = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
        self.count = {k: 0 for k in ("approach", "mount", "pound", "knocked", "again", "lost", "timeout", "star", "pointed", "star_jump", "star_timeout")}

    def event(self, i, what, **kw):
        self.count[what] = self.count.get(what, 0) + 1
        with open(self.log, "a") as f:
            f.write(json.dumps({"env": int(i), "ep": int(self.ep[i]), "tick": int(self.clock[i]), "event": what} | kw) + "\n")

    def sense(self, patches):
        p, base, h = self.spot(patches)
        pm, feet, _ = self.mario(patches)
        p, base, h, pm, feet = p.cpu().numpy(), base.cpu().numpy(), h.cpu().numpy(), pm.cpu().numpy(), feet.cpu().numpy()
        self.fu = np.where(pm >= self.mario.thr, feet[:, 0], self.fu)
        self.feet = np.stack([self.fu, np.full(len(p), FEET[1])], 1)
        ctx = np.ones(len(p), bool)
        if self.context is not None:
            seen = ((self.context.gate(patches) > 0.5) & (mass(self.context.prob(patches).float()) > self.least)).cpu().numpy()
            for i in range(len(seen)):
                self.sights[i] = [t for t in self.sights[i] if self.clock[i] - t <= self.window] + ([int(self.clock[i])] if seen[i] else [])
            ctx = np.array([len(x) >= self.sightings for x in self.sights])
        det = p >= self.spot.thr
        return det, det & (h >= self.tall), ground(base, self.pitch, self.height) - ground(self.feet, self.pitch, self.height), ctx

    def star(self, i, patches, frames, answers, cmd):
        t = self.t[i]
        if i in answers:
            b = answers[i]
            if b is not None and b[3] > 40 and self.held[i] is not None:
                self.proto[i] = prototype(self.held[i], b)
                self.event(i, "pointed", box=[round(v) for v in b])
            self.held[i] = None
        if self.pointer is not None and i not in self.pointer.pending and t - self.asked[i] >= (self.refresh if self.proto[i] is not None else self.ask_every):
            if self.pointer.submit(i, frames[i]):
                self.asked[i], self.held[i] = t, patches[i].detach().clone()
        if self.proto[i] is not None:
            s = F.normalize(patches[i].float(), dim=-1) @ self.proto[i]
            best = float(s.max())
            if best >= self.sim:
                k = int(s.argmax())
                uv = np.array([(k % 20 + 0.5) * 16, (k // 20 + 0.5) * 16])
                g, ok = plane(uv, self.pitch, self.height - self.star_h)
                vec = g - ground(self.feet[i], self.pitch, self.height) if ok else np.array([(uv[0] - self.feet[i, 0]) / FPX * 1000, 1000.0])
                dist = float(np.linalg.norm(vec))
                self.found[i], self.dir[i] = t, cell(vec, 2)
                self.shist[i].append(dist)
                h = self.shist[i]
                s3 = min(3, len(h) - 1)
                v = float(np.clip((h[-1 - s3] - h[-1]) / s3, 0, 120)) if s3 > 0 else 0.0
                if t - self.leap[i] > 25 and ok and dist < max(250.0, self.jump * v):
                    self.leap[i] = t
                    self.event(i, "star_jump", dist=round(dist), speed=round(v), sim=round(best, 2))
        cmd[i, 0] = self.dir[i] if t - self.found[i] <= 10 else (14 if (t // self.turn) % 3 == 0 else NEUTRAL)
        cmd[i, self.a] = int(t - self.leap[i] < 3)

    def __call__(self, act, patches, d, frames=None):
        self.clock = np.where(d, 0, self.clock + 1)
        for i in np.flatnonzero(d):
            self.sights[i], self.proto[i], self.held[i], self.shist[i] = [], None, None, []
        det, tall, vec, ctx = self.sense(patches)
        dist = np.linalg.norm(vec, axis=1)
        answers = self.pointer.poll() if self.pointer is not None else {}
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
                blocked = det[i] and len(h) > self.stall and h[-1] < 200 and h[-1 - self.stall] - h[-1] < self.gain
                s = min(3, len(h) - 1)
                v = float(np.clip((h[-1 - s] - h[-1]) / s, 0, 120)) if s > 0 else 0.0
                if det[i] and (dist[i] < max(self.touch, self.lead * v + self.margin) or blocked):
                    self.mode[i], self.t[i] = 2, 0
                    self.dir[i] = cell(vec[i], 2)
                    self.event(i, "mount", dist=round(float(dist[i])), speed=round(v), blocked=bool(blocked))
                elif self.miss[i] > self.lost or self.t[i] > self.cap:
                    self.event(i, "lost" if self.miss[i] > self.lost else "timeout")
                    self.mode[i], self.rest[i] = 0, self.rest0
            elif m == 2:
                if self.t[i] >= self.mnt[2]:
                    self.mode[i], self.t[i] = 3, 0
                    self.event(i, "pound")
            elif m == 3:
                if self.t[i] % self.cycle >= self.cycle - 4 and tall[i] and dist[i] > 180:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = 1, 0, 0, []
                    self.event(i, "knocked", dist=round(float(dist[i])))
                elif self.t[i] >= self.pounds * self.cycle:
                    self.mode[i], self.t[i], self.hits[i] = 4, 0, 0
            elif m == 4:
                self.hits[i] += int(tall[i])
                if self.hits[i] >= self.again:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = 1, 0, 0, []
                    self.event(i, "again")
                elif self.t[i] >= self.check:
                    self.mode[i], self.t[i], self.hits[i] = 5, 0, 0
                    self.asked[i], self.found[i], self.leap[i], self.shist[i], self.proto[i] = -10**9, -10**9, -10**9, [], None
                    self.event(i, "star")
            elif m == 5:
                self.hits[i] = self.hits[i] + 1 if tall[i] else 0
                if self.proto[i] is None and self.hits[i] >= self.again:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = 1, 0, 0, []
                    self.event(i, "again")
                elif self.t[i] >= self.star_cap:
                    self.mode[i], self.rest[i] = 0, 10 * self.rest0
                    self.event(i, "star_timeout")
            m, t = self.mode[i], self.t[i]
            if m == 1:
                cmd[i, 0] = self.dir[i]
            elif m == 2:
                cmd[i, 0] = self.dir[i] if t < self.mnt[1] else NEUTRAL
                cmd[i, self.a] = int(t < self.mnt[0])
                cmd[i, self.z] = int(t == self.mnt[0])
            elif m == 3:
                k = t % self.cycle
                cmd[i, self.a] = int(k < 3)
                cmd[i, self.z] = int(k in (3, 4))
            elif m == 5 and frames is not None:
                self.star(i, patches, frames, answers, cmd)
        self.going = self.mode > 0
        if self.going.any():
            g = torch.as_tensor(self.going, device=out.device)
            out[g] = torch.as_tensor(cmd, device=out.device)[g]
        return out

    def label(self, i):
        return "PAMXCS"[self.mode[i]]

    def stats(self):
        c, self.count = self.count, {k: 0 for k in self.count}
        return {"skill_" + k: v for k, v in c.items()} | {"skill_on": int(self.going.sum()), "skill_calls": self.pointer.calls if self.pointer is not None else 0}


class Feet:
    def __init__(self, avatar, lift=14.0):
        self.avatar, self.lift, self.thr = avatar, lift, 0.5

    def __call__(self, patches):
        feet, found = self.avatar.feet(patches)
        return found.float(), feet - torch.tensor([0.0, self.lift], device=feet.device), None
