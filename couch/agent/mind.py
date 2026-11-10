import collections

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import median_filter

from couch.agent.hands import GX, GY, NEUTRAL, Controls, Reach, dilate, ground, pad_of
from couch.agent.hud import Reader
from couch.agent.me import Self
from couch.agent.see import CELL, GH, GW, D, Sight

WORTH = {"new": 5.0, "moved": 0.3, "coin": 1.0, "star": 20.0, "hurt": -1.0, "life": -5.0}
CALIB = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]
RISE = np.array([-0.5, 0.5, 1.2, 2.5])
OUTCOME = {"arrived": 1.0, "under": 0.6, "bump": 0.6, "lost": 0.3, "blocked": 0.0, "timeout": 0.0, "hazard": 0.2, "fixed": 0.0}


def kern(sim):
    return ((sim - 0.5) / 0.5).clamp(min=0.0) ** 2


class Counters:
    def __init__(self, path, device, hold=3):
        self.reader, self.hold = Reader(path, device), hold
        self.hist = collections.deque(maxlen=5)
        self.ref = {"lives": -1, "coins": -1, "stars": -1, "health": -1}
        self.off = 0

    def step(self, rgb, dark):
        out = self.reader(rgb[None])
        if dark:
            return []
        shown = out["shown"][0]
        self.hist.append({"lives": int(out["lives"][0]), "coins": int(out["coins"][0]) if shown[1] else -1, "stars": int(out["stars"][0]), "health": int(out["health"][0])})
        self.off = 0 if shown[1] else self.off + 1
        if self.off >= 30:
            self.ref["coins"] = -1
        ev = []
        for k, need in (("lives", self.hold), ("coins", self.hold), ("stars", 5), ("health", self.hold)):
            last = [h[k] for h in list(self.hist)[-need:]]
            if len(last) < need or last[0] < 0 or any(v != last[0] for v in last):
                continue
            v, r = last[0], self.ref[k]
            if r < 0:
                self.ref[k] = v
            elif k == "lives" and v != r:
                ev.append(("life", v - r))
                self.ref[k] = v
            elif k == "coins" and 1 <= v - r <= 5:
                ev.append(("coin", v - r))
                self.ref[k] = v
            elif k == "stars" and v == r + 1:
                ev.append(("star", 1))
                self.ref[k] = v
            elif k == "health" and v != r:
                if v < r:
                    ev.append(("hurt", r - v))
                self.ref[k] = v
        return ev


class Memory:
    def __init__(self, device, lam=1.0, seen=0.02):
        self.dev, self.lam, self.w = torch.device(device), lam, seen
        z = lambda *s: torch.zeros(*s, device=self.dev)
        self.As, self.Ac, self.Ar, self.Af = z(D, D), z(D, D), z(D, D), z(D, D)
        self.Pf = torch.eye(64, device=self.dev)
        self.bv, self.bs, self.br = z(D), z(D), z(D)
        self.E, self.P, self.tv, self.ts, self.tr = torch.eye(D, device=self.dev)[:, :64], torch.eye(64, device=self.dev) / lam, z(D), z(D), z(D)
        self.ns = self.age = 0
        self.dirs = np.array([[2.0, 1.0]] * 8)
        self.rise = np.array([[2.0, 1.0], [4.0, 1.0], [4.0, 1.0], [4.0, 1.0], [3.0, 1.0]])
        self.scenes = z(0, D)
        self.dirty, self.nc = False, 0

    def look(self, tok):
        self.Af *= 0.995
        self.As += tok.T @ tok
        self.ns += len(tok)
        self.dirty = True

    def add(self, f, v, s):
        self.Ac += f.T @ f
        self.Af += f.T @ f
        self.bv += f.sum(0) * float(v)
        self.bs += f.sum(0) * float(s)
        self.nc += len(f)
        self.dirty = True

    def tried(self, q, outcome, r, rise):
        self.Ar += torch.outer(q, q)
        self.br += q * (float(outcome) - 0.7)
        self.dirs[self.bin(r)] += (outcome, 1.0 - outcome)
        self.rise[int(np.searchsorted(RISE, rise))] += (outcome, 1.0 - outcome)
        self.dirty = True

    def refresh(self):
        if not self.dirty:
            return
        if self.age % 20 == 0 and self.ns >= 300:
            self.E = torch.linalg.eigh(self.As / self.ns)[1].flip(1)[:, :64].contiguous()
        self.age += 1
        E, eye = self.E, torch.eye(64, device=self.dev)
        Ac = E.T @ self.Ac @ E
        self.P = torch.linalg.inv(self.lam * eye + self.w * (E.T @ self.As @ E) + Ac)
        Pc = torch.linalg.inv(self.lam * eye + Ac)
        self.Pf = torch.linalg.inv(self.lam * eye + E.T @ self.Af @ E)
        self.tv, self.ts = E @ (Pc @ (E.T @ self.bv)), E @ (Pc @ (E.T @ self.bs))
        self.tr = E @ torch.linalg.solve(eye + E.T @ self.Ar @ E, E.T @ self.br)
        self.dirty = False

    def value(self, tok):
        z = tok @ self.E
        inside = (z * z).sum(-1)
        z = z / inside.sqrt().clamp(min=1e-6)[:, None]
        unc = (((z @ self.P) * z).sum(-1).clamp(min=0.0) + ((0.85 - inside) / 0.5).clamp(0.0, 1.0)).sqrt()
        return tok @ self.tv, unc, (1.0 + tok @ self.ts).clamp(0.05, 1.0), ((z @ self.Pf) * z).sum(-1).clamp(min=0.0)

    def reach(self, tok):
        return (0.7 + tok @ self.tr).clamp(0.05, 1.0)

    @staticmethod
    def bin(r):
        return int(np.round(np.arctan2(r[0], -r[1]) / (np.pi / 4))) % 8

    def scene(self, s):
        if len(self.scenes) and float((self.scenes @ s).max()) > 0.80:
            return False
        self.scenes = torch.cat([self.scenes, s[None]])
        return True

    def state(self):
        return {k: getattr(self, k) for k in ("As", "Ac", "Ar", "Af", "bv", "bs", "br", "dirs", "rise", "scenes", "nc", "ns")}

    def load(self, s):
        for k, v in s.items():
            setattr(self, k, v.to(self.dev) if torch.is_tensor(v) else v)
        self.dirty = True
        self.refresh()


class Poke:
    def __init__(self, obs, buttons, stick):
        self.buttons, self.stick, self.i, self.k, self.t0 = buttons, stick, 0, 0, obs.t
        self.ref = obs.rgb.astype(np.int16)
        self.alive = 0

    def step(self, obs, responsive):
        self.alive = self.alive + 1 if responsive else 0
        if self.alive >= 4 or obs.t - self.t0 > 400:
            return None
        self.k += 1
        if self.k >= 7:
            changed = float(np.abs(obs.rgb.astype(np.int16) - self.ref).mean()) > 2.5
            self.ref, self.k = obs.rgb.astype(np.int16), 0
            if not changed:
                self.i = (self.i + 1) % len(self.buttons)
        return (self.stick, [self.buttons[self.i]] if self.k < 2 else [])


class Mind:
    def __init__(self, device, buttons, reader, seed=0):
        self.dev = torch.device(device)
        self.buttons = list(buttons)
        self.see, self.me, self.ctl, self.mem = Sight(device), Self(device, self.buttons[:3]), Controls(device), Memory(device)
        self.counters = Counters(reader, device)
        self.rng = np.random.default_rng(seed)
        self.mode, self.calib = "discover", [k for k in CALIB for _ in range(6)]
        self.body = self.opt = self.poke = self.mobmap = self.dbg = None
        self.khist = collections.deque([NEUTRAL] * 8, maxlen=8)
        self.pending, self.events, self.dark0, self.post = collections.deque(), [], None, None
        self.dead = self.blind = self.rest = 0
        self.log, self.info = [], {}
        self.recent = collections.deque(maxlen=12)
        self.sc_hist = collections.deque(maxlen=8)
        self.mob = 1.0
        self.died = -1000

    def pad(self, k):
        stick, a = pad_of(k)
        return stick, [self.buttons[0]] if a else []

    def sense(self, obs, hud_tok):
        ev = [(k, n, WORTH[k] * abs(n) if k != "life" else (WORTH["life"] * -n if n < 0 else 0.0)) for k, n in self.counters.step(obs.rgb, obs.dark)]
        sc = F.normalize(obs.tok[torch.from_numpy(~hud_tok).to(self.dev)].mean(0), dim=0)
        if obs.dark:
            self.dark0, self.post = obs.t if self.dark0 is None else self.dark0, None
        elif self.dark0 is not None:
            self.post = [] if self.post is None else self.post
            self.post.append(sc)
            if len(self.post) >= 8:
                if obs.t - 8 - self.dark0 >= 3:
                    new = self.mem.scene(F.normalize(torch.stack(self.post[3:]).mean(0), dim=0))
                    ev.append(("new" if new else "moved", 1, WORTH["new" if new else "moved"]))
                self.dark0 = self.post = None
        else:
            self.sc_hist.append(sc)
            if obs.t % 50 == 0 and len(self.sc_hist) == 8:
                self.mem.scene(F.normalize(torch.stack(list(self.sc_hist)).mean(0), dim=0))
        if any(k == "life" and n < 0 for k, n, _ in ev):
            self.died = obs.t
            self.events = [e for e in self.events if e[1] not in ("new", "moved") or obs.t - e[0] > 100]
        ev = [e for e in ev if e[0] not in ("new", "moved") or obs.t - self.died > 100]
        for k, n, v in ev:
            self.events.append((obs.t, k, v))
            self.log.append({"t": obs.t, "event": k, "n": int(n), "worth": v})
        return ev

    def contact(self, obs, body, hud_tok):
        if not obs.dark and obs.t % 5 == 0:
            keep = torch.from_numpy(np.flatnonzero(~(hud_tok | body.mask).ravel())).to(self.dev)
            self.mem.look(obs.tok.view(-1, D)[keep[torch.randint(len(keep), (30,), device=self.dev)]])
        if body.seen and not obs.dark and obs.t % 3 == 0:
            rows, cols = np.flatnonzero(body.mask.any(1)), np.flatnonzero(body.mask.any(0))
            near = np.zeros((GH, GW), bool)
            near[max(0, rows.max() - 1):rows.max() + 3, max(0, cols.min() - 1):cols.max() + 2] = True
            near &= ~body.mask & ~hud_tok & (np.abs(np.log(np.maximum(obs.dtok, 1e-4) / max(body.disp, 1e-4))) < 0.3)
            if near.any():
                trying = len(set(list(self.khist)[-4:])) == 1 and 0 <= self.khist[-1] != NEUTRAL
                self.pending.append((obs.t, obs.tok[torch.from_numpy(near).to(self.dev)], -float(np.clip(1.0 - self.mob / 0.7, 0.0, 1.0)) if trying else 0.0))
        while self.pending and obs.t - self.pending[0][0] > 20:
            t, f, slow = self.pending.popleft()
            self.mem.add(f, sum(val * (1.0 - (te - t) / 25.0) for te, _, val in self.events if 0 <= te - t <= 20), slow)
        self.events = [e for e in self.events if obs.t - e[0] <= 45]

    def survey(self, obs, body, hud_tok):
        k = ground(obs, body, hud_tok)
        if k is None:
            return None
        tok = obs.tok.view(-1, D)
        self.mem.refresh()
        val, unc, mob, fresh = self.mem.value(tok)
        self.mobmap = mob.cpu().numpy().reshape(GH, GW)
        return k, tok, val.cpu().numpy().reshape(GH, GW), unc.cpu().numpy().reshape(GH, GW), fresh.cpu().numpy().reshape(GH, GW)

    def choose(self, obs, body, hud_tok):
        sv = self.survey(obs, body, hud_tok)
        if sv is None:
            return None
        k, tok, val, unc, fresh = sv
        unc, fresh = median_filter(unc, 3), median_filter(fresh, 3)
        vopt = val + unc ** 2 + 0.3 * fresh
        mob = self.mobmap
        by = body.feet[1] + (obs.dtok - body.disp) / k
        px, py = GX * CELL + CELL / 2, GY * CELL + CELL / 2
        r = np.stack([px - body.feet[0], by - body.feet[1]], -1)
        dist, far = np.hypot(r[..., 0], r[..., 1]), self.ctl.far(r)
        R = max(10.0, 0.3 * body.h)
        ok = ~hud_tok & ~dilate(body.mask, 2) & (obs.dtok > 0.04 * obs.dtok.max()) & (dist > 4 * R) & (by < 236) & (GX > 0) & (GX < GW - 1) & (GY > 1)
        if not ok.any():
            return None
        rise = (by - py) / body.h
        slow, drop = np.zeros((GH, GW)), np.zeros((GH, GW), bool)
        for s in np.linspace(0.1, 0.9, 8):
            yy = np.clip(((body.feet[1] + s * r[..., 1]) // CELL).astype(int), 0, GH - 1)
            xx = np.clip(((body.feet[0] + s * r[..., 0]) // CELL).astype(int), 0, GW - 1)
            slow += np.where(body.mask[yy, xx], 1.0, 1.0 / mob[yy, xx]) / 8
            drop |= (rise[yy, xx] < -0.7) & ~body.mask[yy, xx] & ~hud_tok[yy, xx]
        yb, xb = np.clip((by // CELL).astype(int), 0, GH - 1), GX
        end = mob[yb, xb]
        geom = (self.mem.rise[:, 0] / self.mem.rise.sum(1))[np.searchsorted(RISE, rise)]
        dirs = (self.mem.dirs[:, 0] / self.mem.dirs.sum(1))[(np.round(np.arctan2(r[..., 0], -r[..., 1]) / (np.pi / 4)).astype(int)) % 8]
        p = self.mem.reach(tok).cpu().numpy().reshape(GH, GW) * geom * dirs * np.where(drop, 0.3, 1.0)
        fy, fx = int(np.clip((body.feet[1] + 4) // CELL, 0, GH - 1)), int(np.clip(body.feet[0] // CELL, 0, GW - 1))
        now = float(np.median(mob[max(0, fy - 1):fy + 2, max(0, fx - 2):fx + 3]))
        score = (p * vopt * (0.1 if now < 0.6 else 1.0) + 1.5 * p * (end - now)) / (150.0 + far * slow) * 150.0
        if self.recent:
            cq, qq = torch.stack([c for c, _ in self.recent]), torch.stack([q for _, q in self.recent])
            same = ((cq @ obs.cls) > 0.85).float()[None] * ((tok @ qq.T) > 0.75).float()
            score = score - 0.3 * same.sum(1).cpu().numpy().reshape(GH, GW)
        sm = score + self.rng.normal(0, 0.005, score.shape)
        sm[~ok] = -np.inf
        i, j = np.unravel_index(int(sm.argmax()), sm.shape)
        self.dbg = {"score": sm, "mob": mob, "unc": unc, "p": p, "pick": (i, j), "rise": float(rise[i, j]), "fresh": fresh, "parts": [float(p[i, j]), float(val[i, j]), float(unc[i, j]), float(fresh[i, j]), float(far[i, j] * slow[i, j])]}
        self.info["score"] = float(sm[i, j])
        way = [((body.feet[1] + s * r[i, j, 1]) // CELL, (body.feet[0] + s * r[i, j, 0]) // CELL) for s in np.linspace(0.15, 0.9, 8)]
        seg = torch.stack([obs.tok[int(np.clip(a, 0, GH - 1)), int(np.clip(b, 0, GW - 1))] for a, b in way if not body.mask[int(np.clip(a, 0, GH - 1)), int(np.clip(b, 0, GW - 1))]] or [obs.tok[i, j]])
        return np.array([px[i, j], py[i, j]]), r[i, j], float(rise[i, j]), seg

    def finish(self, obs, status):
        o = self.opt
        if status != "cut":
            self.mem.tried(o.q0, OUTCOME[status], o.r0, o.rise0)
        if status in ("arrived", "under", "bump"):
            self.pending.append((obs.t, torch.stack([o.q, o.q0]), 0.0))
            self.mem.add(o.seg, 0.0, -float(np.clip(1.0 - np.mean(o.mobs) / 0.7, 0.0, 1.0))) if o.mobs else None
        self.log.append({"t": obs.t, "option": status, "ticks": obs.t - o.t0, "p0": o.p0.tolist(), "score": round(o.score, 3), "rise": round(o.rise0, 2), "mob": round(self.mob, 2), "parts": [round(x, 2) for x in o.parts]})
        self.opt, self.rest = None, 3

    def act(self, rgb):
        obs = self.see(rgb)
        hud_tok = self.see.hud_tok(obs)
        self.info = {"mode": self.mode, "t": obs.t}
        if self.mode == "discover":
            q = self.me.discover(obs)
            if q is not None:
                return 12, [q[0]] if q[1] else []
            if not self.me.known:
                self.me.__init__(self.dev, self.buttons[:3])
                self.mode = "wake"
                self.poke = Poke(obs, self.buttons[:1] + self.buttons[-1:], 12)
                return 12, []
            self.mode = "calibrate"
        if self.mode == "wake":
            p = self.poke.step(obs, False) if obs.t - self.poke.t0 < 60 else None
            if p is None:
                self.mode, self.poke = "discover", None
                return 12, []
            return p
        prev, body = self.body, self.me.locate(obs, hud_tok)
        self.body = body
        self.ctl.measure(obs, prev, hud_tok)
        if len(set(list(self.khist)[-4:])) == 1 and self.khist[-1] != NEUTRAL and self.khist[-1] >= 0:
            self.ctl.update(self.khist[-1])
            m = self.ctl.mobility()
            if m is not None:
                self.mob += 0.25 * (m - self.mob)
                if self.opt is not None:
                    self.opt.mobs.append(self.mob)
        self.ctl.context(obs, body, hud_tok)
        if obs.t % 10 == 0:
            self.me.learn(obs, body, hud_tok, self.rng)
        if obs.t % 300 == 0:
            self.me.fit()
        ev = self.sense(obs, hud_tok)
        self.info |= {"body": body, "events": ev, "mob": round(self.mob, 2)}
        if self.mode == "calibrate":
            if self.calib and (body.seen or len(self.calib) < 96):
                k = self.calib.pop(0)
                self.khist.append(k)
                return self.pad(k)
            self.mode = "play"
            self.see.centre()
            return 12, []
        self.contact(obs, body, hud_tok)
        moving = self.khist[-1] != NEUTRAL
        responsive = obs.moved > 0.5 or (body.seen and float(np.linalg.norm(body.v)) > 0.7)
        self.dead = 0 if (responsive or not moving or obs.dark) else self.dead + 1
        self.blind = 0 if (body.seen or obs.dark) else self.blind + 1
        if obs.dark:
            self.khist.append(NEUTRAL)
            return 12, []
        if any(k in ("new", "moved", "life") for k, _, _ in ev) and self.opt is not None:
            self.finish(obs, "cut")
        if self.poke is None and ((self.dead >= 15 and (not body.seen or (self.opt is not None and self.opt.tries >= 2))) or self.blind >= 30):
            self.poke = Poke(obs, self.buttons[:3] + self.buttons[-1:], pad_of(self.khist[-1])[0] if moving and self.khist[-1] >= 0 else 22)
            self.log.append({"t": obs.t, "poke": True})
        if self.poke is not None:
            p = self.poke.step(obs, responsive and body.seen)
            if p is not None:
                self.info["mode"] = "poke"
                self.khist.append(-1)
                return p
            self.poke, self.dead, self.blind = None, 0, 0
        if self.rest > 0 or not body.seen:
            self.rest -= 1
            self.khist.append(NEUTRAL)
            return 12, []
        if self.opt is None:
            c = self.choose(obs, body, hud_tok)
            if c is None:
                k = int(self.rng.integers(16))
                self.khist.append(k)
                return self.pad(k)
            self.opt = Reach(obs, c[0])
            self.opt.p0, self.opt.r0, self.opt.rise0, self.opt.seg, self.opt.mobs, self.opt.score, self.opt.parts = c[0].copy(), c[1].copy(), c[2], c[3], [], self.info["score"], self.dbg["parts"]
            self.recent.append((obs.cls, self.opt.q0))
            self.info["chose"] = True
        elif obs.t % 5 == 0:
            self.survey(obs, body, hud_tok)
        fy, fx = int(np.clip((body.feet[1] + 4) // CELL, 0, GH - 1)), int(np.clip(body.feet[0] // CELL, 0, GW - 1))
        k, status = self.opt.step(obs, body, self.ctl, hud_tok, self.rng, self.mobmap, float(self.mobmap[fy, fx]) if self.mobmap is not None else 1.0)
        self.info |= {"p": self.opt.p.copy(), "base": self.opt.base.copy(), "pad": k, "tries": self.opt.tries, "conf": self.opt.conf}
        if status is not None:
            self.info["status"] = status
            self.finish(obs, status)
        self.khist.append(k)
        return self.pad(k)

    def state(self):
        return {"me": {"w": self.me.w, "mu": self.me.mu, "b": self.me.b, "known": self.me.known}, "ctl": self.ctl.state(), "mem": self.mem.state(), "m0": self.see.m0}

    def load(self, s):
        self.me.w, self.me.mu, self.me.b, self.me.known = s["me"]["w"], s["me"]["mu"], s["me"]["b"], s["me"]["known"]
        self.ctl.load(s["ctl"])
        self.mem.load(s["mem"])
        self.see.m0 = s["m0"]
        self.mode = "play" if self.me.known else "discover"
