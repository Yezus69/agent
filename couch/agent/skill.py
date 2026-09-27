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


def cell(vec, ring=2, rng=None):
    cells = FULL if ring == 2 else HALF
    err = wrap(np.arctan2(SXY[cells, 0], SXY[cells, 1]) - np.arctan2(vec[0], vec[1]))
    a, b = np.argsort(np.abs(err))[:2]
    if rng is None or abs(err[a]) + abs(err[b]) < 1e-9:
        return int(cells[a])
    return int(cells[b] if rng.random() < abs(err[a]) / (abs(err[a]) + abs(err[b])) else cells[a])


def turn(v, a):
    return np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)])


def centred(tokens):
    x = tokens.float()
    return F.normalize(x - x.mean(0, keepdim=True), dim=-1)


def prototype(tokens, box):
    tok = centred(tokens).view(15, 20, -1)
    cy, cx = (box[1] + box[3]) / 2, (box[0] + box[2]) / 2
    r, c = int(np.clip(cy // 16, 0, 14)), int(np.clip(cx // 16, 0, 19))
    r0, r1 = int(np.clip(box[1] // 16, r - 1, r)), int(np.clip(box[3] // 16, r, r + 1)) + 1
    c0, c1 = int(np.clip(box[0] // 16, c - 1, c)), int(np.clip(box[2] // 16, c, c + 1)) + 1
    return F.normalize(tok[max(r0, 0):min(r1, 15), max(c0, 0):min(c1, 20)].reshape(-1, tok.shape[-1]).mean(0), dim=0)


class Pointer:
    def __init__(self, prompt=STAR, key="star", workers=4, cap=4000):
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
    def __init__(self, n, spot, mario, buttons, log, pitch=7.7, height=264.0, far=1600.0, near=0.0, touch=70.0, see=3, lost=10, cap=200, rest=50,
                 pounds=5, cycle=13, mount=(3, 3, 12), lead=3, margin=-10.0, stall=4, gain=12.0, context=None, window=200, least=3.0, sightings=3,
                 tall=12.0, check=20, again=5, pointer=None, star_h=457.0, sim=0.7, margin_sim=0.3, ask=15, refresh=30, star_cap=600, max_stints=4, turn=30, sweep=5, hop_v=999.0, align=30.0, gain_px=150.0, blind=12, back=8, hop_d=500.0, near_v=60.0, nulls=8, rounds=2, knock=180.0, mirror=False, star=None, runup=0, fast=60.0, close=220.0, back_d=600.0, back_t=30, swing=100.0, gone=0, dj=False, adapt=False, search=False, size=0.0, arms=()):
        self.spot, self.mario, self.log, self.context, self.window, self.least, self.sightings, self.mirror = spot, mario, log, context, window, least, sightings, mirror
        self.a, self.z = buttons.index("A") + 1, buttons.index("Z") + 1
        self.pitch, self.height, self.far, self.near, self.touch = np.radians(pitch), height, far, near, touch
        self.see, self.lost, self.cap, self.rest0, self.pounds, self.cycle, self.mnt, self.stall, self.gain, self.lead, self.margin = see, lost, cap, rest, pounds, cycle, mount, stall, gain, lead, margin
        self.tall, self.check, self.again, self.pointer, self.star_h, self.sim, self.knock, self.stardet = tall, check, again, pointer, star_h, sim, knock, star
        self.sweep, self.max_stints, self.ask_every, self.refresh, self.star_cap, self.turn, self.hop_v, self.align, self.gain_px, self.nulls, self.rounds, self.msim, self.blind, self.back, self.hop_d, self.near_v = sweep, max_stints, ask, refresh, star_cap, turn, hop_v, align, gain_px, nulls, rounds, margin_sim, blind, back, hop_d, near_v
        self.mode, self.t, self.seen, self.miss, self.rest, self.hits, self.onc, self.low, self.round, self.null, self.stints = (np.zeros(n, int) for _ in range(11))
        self.pounded, self.runs, self.oncyc = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
        self.runup, self.fast, self.close, self.back_d, self.back_t, self.gone, self.dj = runup, fast, close, back_d, back_t, gone, dj
        self.jp, self.swing, self.last = np.full(n, -1), np.radians(swing), np.zeros((n, 2))
        self.arms, self.pick, self.pend = np.array(arms, float), np.full(n, -1), np.full(n, -1)
        self.ab = np.ones((len(self.arms), 2))
        self.adapt, self.extra, self.search, self.djn, self.jdir, self.size = adapt, np.zeros(n), search, np.zeros(n, int), np.full(n, -1), size
        self.hud = torch.zeros(15, 20, dtype=torch.bool)
        self.hud[:2], self.hud[13:, 16:] = True, True
        self.track = [[] for _ in range(n)]
        self.dir, self.hist, self.rng = np.full(n, NEUTRAL), [[] for _ in range(n)], np.random.default_rng(0)
        self.sights, self.fu, self.fv, self.feet = [[] for _ in range(n)], np.full(n, FEET[0]), np.full(n, FEET[1]), np.tile(FEET, (n, 1))
        self.proto, self.held, self.shist = [None] * n, [None] * n, [[] for _ in range(n)]
        self.asked, self.found, self.leap, self.vstar, self.ustar, self.sdist = np.full(n, -10**9), np.full(n, -10**9), np.full(n, -10**9), np.full(n, 999.0), np.full(n, 999.0), np.full(n, 9999.0)
        self.going, self.clock, self.ep = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
        self.count = {k: 0 for k in ("approach", "mount", "pound", "knocked", "again", "remount", "unsure", "lost", "timeout", "star", "pointed", "star_jump", "star_timeout", "star_giveup", "noctx", "track", "runup", "reapproach", "double_jump", "cycle", "arm")}

    def event(self, i, what, **kw):
        self.count[what] = self.count.get(what, 0) + 1
        with open(self.log, "a") as f:
            f.write(json.dumps({"env": int(i), "ep": int(self.ep[i]), "tick": int(self.clock[i]), "event": what} | kw) + "\n")

    def sense(self, patches):
        p, base, h = self.spot(patches)
        pm, feet, _ = self.mario(patches)
        p, base, h, pm, feet = p.cpu().numpy(), base.cpu().numpy(), h.cpu().numpy(), pm.cpu().numpy(), feet.cpu().numpy()
        if self.mirror:
            base = np.roll(base, 1, axis=0)
        self.fu = np.where(pm >= self.mario.thr, feet[:, 0], self.fu)
        self.fv = np.where(pm >= self.mario.thr, feet[:, 1], self.fv)
        self.feet = np.stack([self.fu, np.full(len(p), FEET[1])], 1)
        ctx = np.ones(len(p), bool)
        self.away = ~ctx
        if self.context is not None:
            seen = ((self.context.gate(patches) > 0.5) & (mass(self.context.prob(patches).float()) > self.least)).cpu().numpy()
            for i in range(len(seen)):
                self.sights[i] = [t for t in self.sights[i] if self.clock[i] - t <= self.window] + ([int(self.clock[i])] if seen[i] else [])
            ctx = np.array([len(x) >= self.sightings for x in self.sights])
            self.away = np.array([not x or self.clock[i] - x[-1] > self.gone for i, x in enumerate(self.sights)]) if self.gone else ~ctx
        det = p >= self.spot.thr
        tall = det & (h >= self.tall)
        top = base - np.stack([np.zeros(len(h)), h], 1)
        onp = tall & (np.linalg.norm(ground(top, self.pitch, self.height) - ground(self.feet, self.pitch, self.height), axis=1) < 120) & (np.abs(base[:, 0] - self.feet[:, 0]) < 30)
        onp |= det & (np.abs(base[:, 0] - self.fu) < 20) & (base[:, 1] - self.fv > 12)
        return det, tall, onp, ground(base, self.pitch, self.height) - ground(self.feet, self.pitch, self.height), ctx

    def side(self, v):
        return turn(v, self.swing if v[0] > 0 else -self.swing)

    def seeker(self):
        return self.stardet is not None or (self.pointer is not None and self.pointer.calls < self.pointer.cap)

    def star(self, i, patches, frames, answers, cmd):
        t = self.t[i]
        if i in answers:
            b = answers[i]
            if b is not None and b[3] > 40 and self.held[i] is not None:
                q = prototype(self.held[i], b)[None]
                self.proto[i], self.null[i] = (q if self.proto[i] is None else torch.cat([self.proto[i][-5:], q])), 0
                self.event(i, "pointed", box=[round(v) for v in b])
            elif b is None:
                self.null[i] += 1
            self.held[i] = None
        if self.pointer is not None and i not in self.pointer.pending and t - self.asked[i] >= (self.refresh if self.proto[i] is not None and t - self.found[i] <= 10 else self.ask_every):
            if self.pointer.submit(i, frames[i]):
                self.asked[i], self.held[i] = t, patches[i].detach().clone()
        seen, uv, best, h = False, None, 0.0, 0.0
        if self.sd is not None and self.sd[0][i] >= self.stardet.thr:
            uv, best, h = np.array([self.sd[1][i, 0], self.sd[1][i, 1] - self.sd[2][i] / 2]), float(self.sd[0][i]), float(self.sd[2][i])
        elif self.proto[i] is not None:
            s = (centred(patches[i]) @ self.proto[i].T).amax(1).view(15, 20).masked_fill(self.hud.to(patches.device), -1.0)
            best, med = float(s.max()), float(s.median())
            if best >= self.sim and best - med >= self.msim:
                k = int(s.argmax())
                r, c = k // 20, k % 20
                win = s[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
                w = (win - (best - 0.15)).clamp(min=0).cpu().numpy()
                rr, cc = np.mgrid[max(r - 1, 0):min(r + 2, 15), max(c - 1, 0):min(c + 2, 20)]
                uv = np.array([((cc + 0.5) * w).sum() / w.sum() * 16, ((rr + 0.5) * w).sum() / w.sum() * 16])
        if uv is not None:
            g, ok = plane(uv, self.pitch, self.height - self.star_h)
            vec = g - ground(self.feet[i], self.pitch, self.height)
            ang = float(np.arctan2(vec[0], vec[1])) if ok else float(np.arctan2(uv[0] - self.feet[i, 0], self.gain_px))
            self.sdist[i] = max(0.0, self.size / max(h, 1.0) - 900.0) if self.size and h > 0 else float(np.linalg.norm(vec)) if ok else 9999.0
            du = np.degrees(ang)
            self.found[i], self.dir[i], self.vstar[i], self.ustar[i], seen = t, cell(np.array([np.sin(ang), np.cos(ang)]), 2, self.rng), uv[1], du, True
            if self.vstar[i] < self.hop_v and abs(du) < self.align and t - self.leap[i] > 20:
                self.leap[i] = t
                self.event(i, "star_jump", v=round(float(uv[1])), du=round(float(du)), sim=round(best, 2))
        if seen:
            self.track[i] = [x for x in self.track[i] if x >= t - 6] + [t]
            if self.sdist[i] > self.hop_d + 200:
                self.djn[i] = 0
        close = self.sdist[i] < self.hop_d and abs(self.ustar[i]) < self.align
        if self.dj and self.jp[i] < 0 and ((t - self.found[i] <= 1 and close) or (self.sdist[i] < self.hop_d + 200 and abs(self.ustar[i]) < self.align and t - self.found[i] <= self.blind)):
            self.jp[i], self.djn[i] = 0, self.djn[i] + 1
            self.jdir[i] = cell(turn(SXY[self.dir[i]], np.radians((90, -90, 150, -150)[(self.djn[i] - 3) % 4])), 2) if self.search and self.djn[i] > 2 else -1
            self.event(i, "double_jump", d=round(float(min(self.sdist[i], 9999))), n=int(self.djn[i]), search=int(self.jdir[i]))
        if self.jp[i] >= 0:
            cmd[i, 0] = NEUTRAL if 7 <= self.jp[i] <= 9 else self.jdir[i] if self.jdir[i] >= 0 else self.dir[i]
            cmd[i, self.a] = int(1 <= self.jp[i] <= 3 or 10 <= self.jp[i] <= 14)
            self.jp[i] = self.jp[i] + 1 if self.jp[i] < 20 else -1
        elif t - self.found[i] <= 1:
            cmd[i, 0] = self.dir[i]
            cmd[i, self.a] = int(close)
        elif self.sdist[i] < self.hop_d + 200 and abs(self.ustar[i]) < self.align and t - self.found[i] <= self.blind:
            cmd[i, 0] = self.dir[i]
            cmd[i, self.a] = 1
        elif t - self.found[i] <= self.blind + self.back and self.sdist[i] < self.hop_d + 200 and abs(self.ustar[i]) < self.align:
            cmd[i, 0] = 2
            cmd[i, self.a] = 1
        elif t - self.found[i] <= 90 and abs(self.ustar[i]) < self.align:
            k = t % 16
            cmd[i, 0] = 2 if k < 3 else NEUTRAL
            cmd[i, self.a] = int(k >= 3)
        elif t - self.found[i] <= 60:
            cmd[i, 0] = 14 if self.ustar[i] > 0 else 10
        else:
            cmd[i, 0] = 14 if t % self.turn < self.sweep else NEUTRAL
            cmd[i, self.a] = int(self.proto[i] is None and t % 20 == 0)
        if self.found[i] > -10**8 and t % 3 == 0:
            self.event(i, "track", seen=bool(seen), v=round(float(self.vstar[i])), du=round(float(self.ustar[i])), d=round(float(min(self.sdist[i], 9999))), stick=int(cmd[i, 0]), a=int(cmd[i, self.a]))

    def __call__(self, act, patches, d, frames=None):
        self.clock = np.where(d, 0, self.clock + 1)
        self.jp[d], self.pend[d], self.pick[d] = -1, -1, -1
        for i in np.flatnonzero(d):
            self.sights[i], self.proto[i], self.held[i], self.shist[i], self.track[i], self.vstar[i], self.ustar[i], self.sdist[i] = [], None, None, [], [], 999.0, 999.0, 9999.0
        det, tall, onp, vec, ctx = self.sense(patches)
        self.sd = None
        if self.stardet is not None and (self.mode == 5).any():
            sp, sb, sh = self.stardet(patches)
            self.sd = (sp.cpu().numpy(), sb.cpu().numpy(), sh.cpu().numpy())
        dist = np.linalg.norm(vec, axis=1)
        answers = self.pointer.poll() if self.pointer is not None else {}
        out = act.clone()
        cmd = np.zeros((len(det), out.shape[1]), np.int64)
        cmd[:, 0] = NEUTRAL
        for i in range(len(det)):
            if d[i]:
                self.mode[i], self.seen[i], self.rest[i], self.hist[i], self.ep[i], self.stints[i], self.pounded[i], self.runs[i] = 0, 0, 0, [], self.ep[i] + 1, 0, False, 0
            self.seen[i] = self.seen[i] + 1 if det[i] else 0
            self.t[i] += 1
            m = self.mode[i]
            if m == 0:
                self.rest[i] = max(self.rest[i] - 1, 0)
                if self.rest[i] == 0 and self.pounded[i] and (self.away[i] or not ctx[i]) and self.seeker() and self.stints[i] < self.max_stints:
                    self.mode[i], self.t[i], self.hits[i], self.null[i], self.pounded[i] = 5, 0, 0, 0, False
                    self.asked[i], self.found[i], self.leap[i], self.proto[i], self.track[i], self.vstar[i], self.ustar[i], self.sdist[i] = -10**9, -10**9, -10**9, None, [], 999.0, 999.0, 9999.0
                    self.event(i, "star", why="chomp gone")
                elif self.rest[i] == 0 and self.seen[i] >= self.see and dist[i] < self.far and ctx[i]:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = 1, 0, 0, []
                    self.event(i, "approach", dist=round(float(dist[i])))
            elif m == 1:
                if det[i]:
                    self.miss[i], self.dir[i] = 0, cell(vec[i], 2 if dist[i] > self.near else 1, self.rng)
                    self.hist[i].append(vec[i].copy())
                else:
                    self.miss[i] += 1
                h = [float(np.linalg.norm(x)) for x in self.hist[i]]
                blocked = det[i] and len(h) > self.stall and h[-1] < 200 and h[-1 - self.stall] - h[-1] < self.gain
                s = min(3, len(h) - 1)
                v = float(np.clip((h[-1 - s] - h[-1]) / s, 0, 120)) if s > 0 else 0.0
                if len(self.arms) and self.pick[i] < 0:
                    self.pick[i] = int(np.argmax(self.rng.beta(self.ab[:, 0], self.ab[:, 1])))
                lead = (self.arms[self.pick[i]] if len(self.arms) else self.lead) + self.extra[i]
                if det[i] and (dist[i] < max(self.touch, lead * v + self.margin) or blocked) and v < self.fast and dist[i] < self.close and self.runs[i] < self.runup:
                    self.mode[i], self.t[i], self.runs[i], self.last[i] = 6, 0, self.runs[i] + 1, vec[i]
                    self.dir[i] = cell(self.side(vec[i]), 2, self.rng)
                    self.event(i, "runup", dist=round(float(dist[i])), speed=round(v), blocked=bool(blocked))
                elif det[i] and (dist[i] < max(self.touch, lead * v + self.margin) or blocked):
                    self.mode[i], self.t[i], self.round[i], self.runs[i], self.pend[i], self.pick[i] = 2, 0, 0, 0, self.pick[i], -1
                    self.dir[i] = cell(vec[i], 2, self.rng)
                    g = self.hist[i][-3] - self.hist[i][-1] if len(self.hist[i]) >= 3 else np.zeros(2)
                    herr = float(np.degrees(np.arctan2(g[1] * vec[i][0] - g[0] * vec[i][1], g @ vec[i]))) if np.linalg.norm(g) > 1 else None
                    self.event(i, "mount", dist=round(float(dist[i])), speed=round(v), blocked=bool(blocked), herr=herr and round(herr), lead=round(lead, 2))
                elif self.miss[i] > self.lost or self.t[i] > self.cap:
                    self.pick[i] = -1
                    self.event(i, "lost" if self.miss[i] > self.lost else "timeout")
                    self.mode[i], self.rest[i] = 0, 0 if self.gone and self.pounded[i] else self.rest0
            elif m == 2:
                if det[i] and self.t[i] < self.mnt[1] and dist[i] > 40:
                    self.dir[i] = cell(vec[i], 2, self.rng)
                if self.t[i] >= self.mnt[2]:
                    self.mode[i], self.t[i] = 3, 0
                    self.event(i, "pound")
            elif m == 3:
                self.pounded[i] |= bool(onp[i])
                self.oncyc[i] += int(onp[i])
                if self.t[i] % self.cycle == self.cycle - 1:
                    self.settle(i)
                    self.event(i, "cycle", on=int(self.oncyc[i]))
                    self.oncyc[i] = 0
                if self.t[i] % self.cycle >= self.cycle - 2 and det[i] and not onp[i] and dist[i] > self.knock:
                    self.settle(i)
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = (1, 0, 0, []) if ctx[i] else (0, 0, 0, [])
                    self.rest[i] = 0 if ctx[i] or (self.gone and self.pounded[i]) else self.rest0
                    self.event(i, "knocked" if ctx[i] else "noctx", dist=round(float(dist[i])))
                elif self.t[i] >= self.pounds * self.cycle:
                    self.mode[i], self.t[i], self.hits[i], self.onc[i], self.low[i] = 4, 0, 0, 0, 0
            elif m == 4:
                self.hits[i] += int(tall[i] and not onp[i])
                self.onc[i] += int(onp[i])
                self.pounded[i] |= bool(onp[i])
                self.low[i] += int(det[i] and not tall[i])
                if self.onc[i] >= 10 and self.round[i] < self.rounds:
                    self.mode[i], self.t[i], self.round[i] = 3, 0, self.round[i] + 1
                    self.event(i, "remount")
                elif self.hits[i] >= self.again:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = (1, 0, 0, []) if ctx[i] else (0, 0, 0, [])
                    self.rest[i] = 0 if ctx[i] else self.rest0
                    self.event(i, "again" if ctx[i] else "noctx")
                elif self.t[i] >= self.check:
                    if self.seeker() and (self.low[i] >= 2 or self.hits[i] == 0 or not ctx[i]):
                        self.mode[i], self.t[i], self.hits[i], self.null[i], self.pounded[i] = 5, 0, 0, 0, False
                        self.asked[i], self.found[i], self.leap[i], self.proto[i], self.track[i], self.vstar[i] = -10**9, -10**9, -10**9, None, [], 999.0
                        self.ustar[i], self.sdist[i] = 999.0, 9999.0
                        self.event(i, "star", low=int(self.low[i]))
                    else:
                        self.mode[i], self.rest[i] = 0, 0 if self.gone and self.pounded[i] else 10
                        self.event(i, "unsure", low=int(self.low[i]), hits=int(self.hits[i]))
            elif m == 6:
                if det[i]:
                    self.last[i], self.dir[i] = vec[i], cell(self.side(vec[i]), 2, self.rng)
                if (det[i] and dist[i] > self.back_d) or self.t[i] >= self.back_t:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = 1, 0, -self.lost, []
                    self.dir[i] = cell(self.last[i], 2, self.rng)
                    self.event(i, "reapproach", dist=round(float(dist[i])) if det[i] else None)
            elif m == 5:
                self.hits[i] = self.hits[i] + 1 if tall[i] and not onp[i] else 0
                if self.proto[i] is None and self.hits[i] >= self.again:
                    self.mode[i], self.t[i], self.miss[i], self.hist[i] = 1, 0, 0, []
                    self.event(i, "again")
                elif self.proto[i] is None and self.t[i] - self.found[i] > 60 and (self.null[i] >= self.nulls or (self.pointer is not None and self.pointer.calls >= self.pointer.cap)):
                    self.stints[i] += 1
                    self.mode[i], self.rest[i], self.pounded[i] = 0, self.rest0, not ctx[i]
                    self.event(i, "star_giveup", stint=int(self.stints[i]))
                elif self.t[i] >= self.star_cap:
                    self.stints[i] += 1
                    if self.stints[i] < self.max_stints:
                        self.mode[i], self.t[i], self.null[i] = 5, 0, 0
                        self.asked[i], self.found[i], self.leap[i], self.proto[i], self.track[i], self.vstar[i], self.ustar[i], self.sdist[i] = -10**9, -10**9, -10**9, None, [], 999.0, 999.0, 9999.0
                    else:
                        self.mode[i], self.rest[i] = 0, 10 * self.rest0
                    self.event(i, "star_timeout", stint=int(self.stints[i]))
            m, t = self.mode[i], self.t[i]
            if m in (1, 6):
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
        self.jp[self.mode != 5] = -1
        self.going = self.mode > 0
        if self.going.any():
            g = torch.as_tensor(self.going, device=out.device)
            out[g] = torch.as_tensor(cmd, device=out.device)[g]
        return out

    def settle(self, i):
        if self.pend[i] >= 0:
            ok = int(self.oncyc[i] >= 3)
            self.ab[self.pend[i]] += (ok, 1 - ok)
            self.event(i, "arm", lead=float(self.arms[self.pend[i]]), ok=ok)
            self.pend[i] = -1

    def dropped(self, late, lat=None):
        if self.adapt and lat is not None:
            self.extra = 0.95 * self.extra + 0.05 * np.where(np.isfinite(lat), np.clip((lat - 16.0) / 100.0, 0.0, 2.0), self.extra)
        for i in np.flatnonzero(late):
            if self.mode[i] in (2, 3, 6):
                self.t[i] -= 1
            if self.jp[i] > 0:
                self.jp[i] -= 1

    def label(self, i):
        return "PAMXCSR"[self.mode[i]]

    def stats(self):
        c, self.count = self.count, {k: 0 for k in self.count}
        return {"skill_" + k: v for k, v in c.items()} | ({"arms": {f"{a:g}": [int(x) for x in ab] for a, ab in zip(self.arms, self.ab - 1)}} if len(self.arms) else {}) | {"skill_on": int(self.going.sum()), "skill_calls": self.pointer.calls if self.pointer is not None else 0}


class Feet:
    def __init__(self, avatar, lift=14.0):
        self.avatar, self.lift, self.thr = avatar, lift, 0.5

    def __call__(self, patches):
        feet, found = self.avatar.feet(patches)
        return found.float(), feet - torch.tensor([0.0, self.lift], device=feet.device), None
