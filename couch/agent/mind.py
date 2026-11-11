import collections
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import median_filter

from couch.adapter.base import stick_dir
from couch.agent.hands import GX, GY, NEUTRAL, SV, Controls, Reach, dilate, ground, pad_of
from couch.agent.hud import Reader
from couch.agent.me import Self
from couch.agent.see import CELL, GH, GW, D, Sight
from couch.agent.words import Words
from couch.agent.choose import Chooser, describe

WORTH = {"new": 5.0, "moved": 0.0, "coin": 1.0, "star": 100.0, "hurt": -3.0, "heal": 0.0, "life": -30.0}
CALIB = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]
RING_UP = {0: pad_of(0)[0], 8: pad_of(8)[0]}
RISE = np.array([-0.5, 0.5, 1.2, 2.5])
ROUTE = os.environ.get("TOUCH_ROUTE", "none")
MOVES, TRY, BACK = os.environ.get("TOUCH_MOVES", "0") == "1", os.environ.get("TOUCH_TRY", "0") == "1", os.environ.get("TOUCH_BACK", "0") == "1"
LEARNED, PRESS = os.environ.get("TOUCH_CHOOSE", "vp"), os.environ.get("TOUCH_PRESS", "0") == "1"
NA = 4  # ways to act on a thing that stops me or hangs above me: lean on it, or lean on it and press one of my first three buttons
OUTCOME = {"arrived": 1.0, "under": 0.6, "bump": 0.6, "lost": 0.3, "blocked": 0.0, "timeout": 0.0, "hazard": 0.2, "fixed": 0.0}


def recess(dtok):
    ld = np.log(np.maximum(dtok, 1e-3))
    pad = np.pad(ld, ((6, 0), (6, 6)), mode="edge")
    side = lambda ks: np.max([pad[6:, 6 + k:6 + k + GW] for k in ks], 0)
    top = np.max([pad[6 - k:6 - k + GH, 6:6 + GW] for k in (3, 4, 5)], 0)
    rec = np.minimum(side((3, 4, 5, 6)) - ld, side((-3, -4, -5, -6)) - ld)
    rec = np.clip(np.minimum(rec, np.maximum(top - ld, 0.0) + 0.3), 0.0, 1.0)
    rec[dtok < 0.04 * dtok.max()] = 0.0
    return rec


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
                ev.append(("hurt", r - v) if v < r else ("heal", v - r))
                self.ref[k] = v
        return ev


class Memory:
    def __init__(self, device, lam=1.0, seen=0.003):
        self.dev, self.lam, self.w = torch.device(device), lam, seen
        z = lambda *s: torch.zeros(*s, device=self.dev)
        self.As, self.Ac, self.Ar, self.Af, self.Am = z(D, D), z(D, D), z(2, D, D), z(D, D), z(D, D)
        self.Pf, self.Pc = torch.eye(64, device=self.dev), torch.eye(64, device=self.dev)
        self.bv, self.bn, self.bs, self.br, self.bq, self.bh = z(D), z(D), z(D), z(2, D), z(D), z(D)
        self.E, self.P, self.ts, self.tr = torch.eye(D, device=self.dev)[:, :64], torch.eye(64, device=self.dev) / lam, z(D), z(2, D)
        self.tv, self.tn, self.tq, self.th = z(D), z(D), z(D), z(D)
        self.ns = self.age = 0
        self.dirs = np.array([[[2.0, 1.0]] * 8] * 2)
        self.rise = np.array([[[2.0, 1.0], [4.0, 1.0], [4.0, 1.0], [4.0, 1.0], [3.0, 1.0]]] * 2)
        self.scenes = z(0, D)
        self.dirty, self.nc = False, 0
        self.VS, self.VP = z(0, D), z(0, 2)
        self.LQ, self.LV = z(0, D), z(0)
        self.RS, self.RQ, self.RP, self.RV = z(0, D), z(0, D), z(0, 2), z(0)
        self.Ae, self.be, self.te, self.Pe = z(NA, D, D), z(NA, D), z(NA, D), torch.eye(64, device=self.dev).repeat(NA, 1, 1)
        self.XS, self.XQ, self.XP, self.XV = z(0, D), z(0, D), z(0, 2), z(0)

    def look(self, tok):
        self.Af *= 0.995
        self.As += tok.T @ tok
        self.ns += len(tok)
        self.dirty = True

    def add(self, f, v, s):
        self.Ac += f.T @ f
        self.Af += f.T @ f
        self.credit(f.sum(0), float(v))
        if s is not None:
            self.Am += f.T @ f
            self.bs += f.T @ s
        self.nc += len(f)
        self.dirty = True

    def credit(self, fs, v):
        if v > 0:
            self.bv += fs * v
        elif v < 0:
            self.bn -= fs * v
        self.dirty = True

    def chose(self, q, v):
        if v > 0:
            self.bq += q * v
        elif v < 0:
            self.bh -= q * v
        self.dirty = True

    def tried(self, q, outcome, r, rise, m=0):
        self.Ar[m] += torch.outer(q, q)
        self.br[m] += q * (float(outcome) - 0.7)
        self.dirs[m][self.bin(r)] += (outcome, 1.0 - outcome)
        self.rise[m][int(np.searchsorted(RISE, rise))] += (outcome, 1.0 - outcome)
        self.dirty = True

    def did(self, q, a, y):
        # at a thing that looks like q I did a, and the world answered (1), did not (0), or I came to harm soon after (-1)
        self.Ae[a] += 4.0 * torch.outer(q, q)
        self.be[a] += 4.0 * q * float(y)
        self.dirty = True

    def does(self, tok):
        # what I expect each of my actions to do at things that look like this, and how little I know about it
        z = tok @ self.E
        z = z / z.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.stack([tok @ self.te[a] for a in range(NA)], -1), torch.stack([((z @ self.Pe[a]) * z).sum(-1) for a in range(NA)], -1).clamp(0.0, 1.0)

    def refresh(self):
        if not self.dirty:
            return
        if self.age % 20 == 0 and self.ns >= 300:
            self.E = torch.linalg.eigh(self.As / self.ns)[1].flip(1)[:, :64].contiguous()
        self.age += 1
        E, eye = self.E, torch.eye(64, device=self.dev)
        Ac = E.T @ self.Ac @ E
        self.P = torch.linalg.inv(self.lam * eye + self.w * (E.T @ self.As @ E) + Ac)
        Pc = self.Pc = torch.linalg.inv(self.lam * eye + Ac)
        self.Pf = torch.linalg.inv(self.lam * eye + E.T @ self.Af @ E)
        self.tv, self.tn = E @ (Pc @ (E.T @ self.bv)), E @ (Pc @ (E.T @ self.bn))
        self.ts = E @ torch.linalg.solve(self.lam * eye + E.T @ self.Am @ E, E.T @ self.bs)
        self.tr = torch.stack([E @ torch.linalg.solve(eye + E.T @ self.Ar[m] @ E, E.T @ self.br[m]) for m in (0, 1)])
        Pr = torch.linalg.inv(eye + E.T @ self.Ar.sum(0) @ E)
        self.tq, self.th = E @ (Pr @ (E.T @ self.bq)), E @ (Pr @ (E.T @ self.bh))
        self.Pe = torch.stack([torch.linalg.inv(eye + E.T @ self.Ae[a] @ E) for a in range(NA)])
        self.te = torch.stack([E @ (self.Pe[a] @ (E.T @ self.be[a])) for a in range(NA)])
        self.dirty = False

    def value(self, tok):
        z = tok @ self.E
        inside = (z * z).sum(-1)
        z = z / inside.sqrt().clamp(min=1e-6)[:, None]
        unc = (((z @ self.P) * z).sum(-1).clamp(min=0.0) + ((0.85 - inside) / 0.5).clamp(0.0, 1.0)).sqrt()
        good = (tok @ self.tv).clamp(min=0.0) + (tok @ self.tq).clamp(min=0.0)
        if len(self.LQ) and ROUTE in ("marks", "both"):
            good = good + (((tok @ self.LQ.T - 0.55) / 0.45).clamp(min=0.0) * self.LV).amax(1)
        bad, harm = (tok @ self.th).clamp(min=0.0), (tok @ self.tn).clamp(min=0.0)
        return good, unc, (1.0 + tok @ self.ts).clamp(0.05, 1.0), ((z @ self.Pf) * z).sum(-1).clamp(min=0.0), bad + harm, ((z @ self.Pc) * z).sum(-1).clamp(0.0, 1.0).sqrt()

    def landmark(self, q, v):
        self.LQ, self.LV = torch.cat([self.LQ, q[None]]), torch.cat([self.LV, torch.tensor([float(v)], device=self.dev)])

    def step_of_route(self, sc, q, p, v):
        row = lambda a, b: torch.cat([a, b[None]])
        self.RS, self.RQ = row(self.RS, sc), row(self.RQ, q)
        self.RP, self.RV = row(self.RP, torch.tensor([float(p[0]), float(p[1])], device=self.dev)), row(self.RV, torch.tensor(float(v), device=self.dev))

    def route(self, sc, tok, px, py):
        # what I chose from views like this one on a trip that paid, at the place in the picture where I chose it
        if not len(self.RS) or ROUTE not in ("views", "both"):
            return np.zeros(px.shape)
        w = ((self.RS @ sc - 0.75) / 0.25).clamp(min=0.0)
        keep = torch.nonzero(w > 0)[:, 0]
        if not len(keep):
            return np.zeros(px.shape)
        like = (tok @ self.RQ[keep].T).clamp(min=0.0).cpu().numpy().reshape(*px.shape, -1)
        P, wv = self.RP[keep].cpu().numpy(), (w[keep] * self.RV[keep]).cpu().numpy()
        near = np.exp(-((px[..., None] - P[:, 0]) ** 2 + (py[..., None] - P[:, 1]) ** 2) / (2 * 40.0 ** 2))
        return (near * like * wv).max(-1)

    def led_back(self, sc, q, p, v):
        # from a view like sc, the thing that looked like q at p took me to a place where I had already spent my time
        row = lambda a, b: torch.cat([a, b[None]])
        self.XS, self.XQ = row(self.XS, sc), row(self.XQ, q)
        self.XP, self.XV = row(self.XP, torch.tensor([float(p[0]), float(p[1])], device=self.dev)), row(self.XV, torch.tensor(float(v), device=self.dev))

    def back(self, sc, tok, px, py):
        if not len(self.XS):
            return np.zeros(px.shape)
        w = ((self.XS @ sc - 0.75) / 0.25).clamp(min=0.0)
        keep = torch.nonzero(w > 0)[:, 0]
        if not len(keep):
            return np.zeros(px.shape)
        like = (tok @ self.XQ[keep].T).clamp(min=0.0).cpu().numpy().reshape(*px.shape, -1)
        P, wv = self.XP[keep].cpu().numpy(), (w[keep] * self.XV[keep]).cpu().numpy()
        near = np.exp(-((px[..., None] - P[:, 0]) ** 2 + (py[..., None] - P[:, 1]) ** 2) / (2 * 40.0 ** 2))
        return np.clip((near * like * wv).sum(-1), -3.0, 0.0)

    def reach(self, tok, m=0):
        return (0.7 + tok @ self.tr[m]).clamp(0.05, 1.0)

    @staticmethod
    def bin(r):
        return int(np.round(np.arctan2(r[0], -r[1]) / (np.pi / 4))) % 8

    def went(self, sc, p):
        self.VS, self.VP = torch.cat([self.VS, sc[None]]), torch.cat([self.VP, torch.tensor([[float(p[0]), float(p[1])]], device=self.dev)])

    def been(self, sc, px, py):
        if not len(self.VS):
            return np.zeros(px.shape)
        w = ((self.VS @ sc - 0.75) / 0.25).clamp(min=0.0)
        keep = w > 0
        if not keep.any():
            return np.zeros(px.shape)
        P, w = self.VP[keep].cpu().numpy(), w[keep].cpu().numpy()
        d2 = (px[..., None] - P[:, 0]) ** 2 + (py[..., None] - P[:, 1]) ** 2
        return (np.exp(-d2 / (2 * 45.0 ** 2)) * w).sum(-1)

    def scene(self, s):
        if len(self.scenes) and float((self.scenes @ s).max()) > 0.80:
            return False
        self.scenes = torch.cat([self.scenes, s[None]])
        return True

    def state(self):
        return {k: getattr(self, k) for k in ("VS", "VP", "LQ", "LV", "RS", "RQ", "RP", "RV", "As", "Ac", "Ar", "Af", "Am", "bv", "bn", "bs", "br", "bq", "bh", "dirs", "rise", "scenes", "nc", "ns", "Ae", "be", "XS", "XQ", "XP", "XV")}

    def load(self, s):
        for k, v in s.items():
            setattr(self, k, v.to(self.dev) if torch.is_tensor(v) else v)
        self.dirty = True
        self.refresh()


class Poke:
    def __init__(self, obs, buttons):
        self.buttons, self.i, self.k, self.t0 = buttons, 0, 0, obs.t
        self.ref, self.live, self.taps = None, 0, 0

    def step(self, obs, ctl):
        k, self.k = self.k, self.k + 1
        g = cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
        if 16 <= k < 24:
            self.live += obs.moved > 0.5
        if k < 2:
            return 12, [self.buttons[self.i]]
        if k < 16:
            if k == 2:
                self.ref = g
            return 12, []
        if k < 24:
            return (11 if k < 20 else 13), []
        if self.live >= 3 or obs.t - self.t0 > 900:
            return None
        if float(np.abs(g - self.ref).mean()) < 2.5:
            self.i = (self.i + 1) % len(self.buttons)
        self.k, self.live = 0, 0
        self.taps += 1
        return 12, []


class Tap:
    def __init__(self, button, sig=None, settle=2, n=6):
        self.b, self.sig, self.settle, self.n, self.k, self.ref, self.traj, self.ok, self.wait = button, sig, settle, n, 0, None, [], True, 0

    def step(self, body, still=True):
        # press only from a standstill: a press while still moving carries the body over edges
        if self.k == self.settle and not still and self.wait < 10:
            self.wait += 1
            return 12, []
        k, self.k = self.k, self.k + 1
        self.ok &= body.seen or k < self.settle
        if k == self.settle:
            self.ref = (body.xy.copy(), body.h)
        elif k > self.settle:
            self.traj.append((body.xy - self.ref[0]) / self.ref[1])
        if k >= self.settle + self.n:
            return None
        return 12, [self.b] if self.settle <= k < self.settle + 2 else []

    def answer(self):
        if not self.ok or len(self.traj) < self.n:
            return None
        traj = np.array(self.traj[:self.n])
        if np.abs(np.diff(np.concatenate([np.zeros((1, 2)), traj]), axis=0)).max() > 1.2:
            return None
        if self.sig is None:
            return traj
        top = self.sig[int(np.abs(self.sig).sum(1).argmax())]
        return float((traj @ top).max() / (top @ top))


class Swing:
    # in doubt: lean the stick left, right, right, left; if the picture swings with it the controls are alive but other
    def __init__(self, sign):
        self.sign, self.k, self.fx, self.live, self.d = sign, 0, [], False, None

    def step(self, obs):
        j, self.k = self.k, self.k + 1
        if j >= 1:
            self.fx.append(float(np.median(obs.flow[::8, ::8, 0])) if obs.flow is not None else 0.0)
        if j >= 32:
            m = [float(np.mean(self.fx[a + 4:a + 8])) for a in (0, 8, 16, 24)]
            self.d = (self.sign * (m[0] - m[1]), self.sign * (m[3] - m[2]))
            self.live = min(self.d) > 1.5
            return None
        return 11 if j < 8 or j >= 24 else 13, []


class Try:
    # at a thing that stops me or hangs above me: lean on it, with or without a button, and see whether the world answers
    def __init__(self, obs, body, o, a, buttons):
        self.o, self.q, self.k, self.a = o, o.q.clone(), o.k if 0 <= o.k < NEUTRAL else NEUTRAL, a
        self.held, self.n, self.t0 = [] if a == 0 else [buttons[a - 1]], 0, obs.t
        self.tok0, self.mask0, self.gone, self.conf0 = obs.tok.clone(), dilate(body.mask, 1), 0, o.conf

    def step(self, obs, body, ctl):
        n, self.n = self.n, self.n + 1
        self.gone = 0 if body.seen else self.gone + 1
        self.o.track(obs, body, ctl)
        if n >= 16:
            return None
        return pad_of(self.k)[0] if n < 6 else 12, self.held if n < 3 else []

    def effect(self, obs, body, hud_tok):
        # the picture slides as I lean: compare at the slide that explains most, then ask how much still differs
        t0, t1, best = self.tok0, obs.tok, -1.0
        free = torch.from_numpy(~(self.mask0 | dilate(body.mask, 1) | hud_tok)).to(t0.device)
        for dy in range(-2, 3):
            for dx in range(-3, 4):
                i0, i1, j0, j1 = max(0, -dy), GH - max(0, dy), max(0, -dx), GW - max(0, dx)
                keep = free[i0:i1, j0:j1] & free[i0 + dy:i1 + dy, j0 + dx:j1 + dx]
                if keep.any():
                    c = (t0[i0:i1, j0:j1] * t1[i0 + dy:i1 + dy, j0 + dx:j1 + dx]).sum(-1)[keep]
                    best = max(best, 1.0 - float((c < 0.5).float().mean()))
        o, pic = self.o, 1.0 - best
        i, j = int(np.clip(o.p[1] // CELL, 0, GH - 1)), int(np.clip(o.p[0] // CELL, 0, GW - 1))
        there = 0 <= o.p[0] < 320 and 0 <= o.p[1] < 240 and not (body.seen and dilate(body.mask, 1)[i, j])
        seen = float((obs.tok @ self.q).max())
        # the thing is gone only if nothing in view looks like it any more while the rest of the picture stayed
        return {"pic": pic, "conf": o.conf, "thing": bool(there and self.conf0 >= 0.6 and seen < 0.45 and pic < 0.5), "gone": bool(self.gone >= 4 and pic < 0.5)}


class Move:
    # one short button program, tried from standing, from a run or in the air: what it does to my own body is a move I then own
    def __init__(self, name, frames, posture, k, lift, again=0):
        self.name, self.frames, self.posture, self.k, self.lift, self.again = name, [list(f) for f in frames], posture, k, lift, again
        self.pre = {"stand": 4, "run": 8, "air": 4}[posture]
        self.n, self.ref, self.traj, self.travel, self.seen, self.up, self.t0 = 0, None, [], np.zeros(2), 0, False, None

    def step(self, obs, body, ctl):
        n, self.n = self.n, self.n + 1
        if n == 0:
            self.ref, self.t0 = (body.xy.copy(), max(body.h, 1.0)), obs.t
        elif body.seen:
            self.traj.append((body.xy - self.ref[0]) / self.ref[1])
            self.seen += 1
            if ctl.last is not None:
                self.travel += ctl.last[0] / self.ref[1]
        stick = RING_UP[self.k] if self.posture == "run" else 12
        if n < self.pre:
            return stick, [self.lift] if self.posture == "air" and n < 2 else []
        j = n - self.pre
        if self.again and j >= len(self.frames) and self.traj:
            # "again on landing": press once more when I am back down after having been up
            rise = -self.traj[-1][1]
            self.up = self.up or rise > 0.3
            if self.up and rise < 0.12:
                self.frames, self.up, self.again = self.frames + [[]] * (j - len(self.frames)) + [self.frames[0]] * 2, False, self.again - 1
        if j >= len(self.frames) + 14:
            return None
        return stick, self.frames[j] if j < len(self.frames) else []

    def answer(self):
        if self.seen < 0.7 * (self.n - 1) or not self.traj:
            return None
        tr = np.array(self.traj)
        up, arc, run = -tr[:, 1] > 0.15, 0, 0
        for u in up:
            run = run + 1 if u else 0
            arc = max(arc, run)
        # rise: how far my body went up the picture; arc: the longest stretch off the ground (a camera that follows hides height, time in the air does not)
        return {"rise": float((-tr[:, 1]).max()), "air": int(up.sum()), "arc": arc, "travel": float(np.linalg.norm(self.travel)), "end": float(np.linalg.norm(tr[-1])), "ticks": self.n}


class Turn:
    def __init__(self, button, goal, match=None):
        self.b, self.goal, self.k, self.n, self.best, self.match = button, goal, 0, 0, -np.inf, match

    def step(self, score):
        if self.k == 0:
            if score is not None:
                if self.n >= 12 and score >= 0.85 * self.best:
                    return None
                if (self.n > 0 or self.match is not None) and self.n < 12 and score >= self.goal:
                    return None
                if self.n < 12:
                    self.best = max(self.best, score)
            if self.n >= 24:
                return None
        k, self.k = self.k, (self.k + 1) % 12
        self.n += k == 11
        return 12, [self.b] if k < 2 else []


class Mind:
    def __init__(self, device, buttons, reader, seed=0, brief=None, chooser=None):
        self.dev = torch.device(device)
        self.chooser, self.desc, self.decs, self.life, self.arrivals = Chooser(chooser, device) if chooser else None, None, [], [0, 1], collections.Counter()
        self.words = Words(brief, device) if brief else None
        self.buttons = list(buttons)
        self.see, self.me, self.ctl, self.mem = Sight(device), Self(device, self.buttons[:3]), Controls(device), Memory(device)
        self.counters = Counters(reader, device)
        self.rng = np.random.default_rng(seed)
        self.mode, self.calib = "discover", [k for k in CALIB for _ in range(6)]
        self.body = self.opt = self.poke = self.mobmap = self.dbg = None
        self.khist = collections.deque([NEUTRAL] * 8, maxlen=8)
        self.pending, self.events, self.dark0, self.post = collections.deque(), [], None, None
        self.trace = collections.deque(maxlen=160)
        self.chosen = collections.deque()
        self.stuck = self.blind = self.rest = self.calm = self.idle = 0
        self.grays = collections.deque(maxlen=5)
        self.log, self.info = [], {}
        self.recent = collections.deque(maxlen=12)
        self.sc_hist = collections.deque(maxlen=8)
        self.mob = 1.0
        self.died = -1000
        self.look, self.lookq, self.lk, self.lsum = None, list(self.buttons[3:-1]), 0, np.zeros(2)
        self.turn, self.t_turn, self.goal, self.done, self.retreat = None, -1000, None, collections.deque(maxlen=12), []
        self.tap, self.ask, self.sig, self.t_ask, self.stall, self.nope, self.swing = None, None, None, -1000, False, 0, None
        self.hist, self.hq = collections.deque(maxlen=400), collections.deque()
        self.press, self.a_was = None, False
        self.Ha, self.hb, self.hth = torch.zeros(2 * D, 2 * D, device=self.dev), torch.zeros(2 * D, device=self.dev), torch.zeros(2 * D, device=self.dev)
        self.hnew, self.hsA, self.hsb, self.hstick, self.peril = False, np.zeros((2, 2)), np.zeros(2), np.zeros(2), 0.0
        self.flee, self.fled, self.pads = None, np.ones((34, 2)), collections.deque([NEUTRAL] * 20, maxlen=20)
        self.errs = []
        self.moves, self.move, self.mq = {}, None, None
        self.trial, self.todo, self.last_o, self.waits = None, [], None, None
        self.regions, self.region, self.t_region, self.came = [], None, 0, 0
        self.tried, self.fell = collections.deque(maxlen=12), False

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
                    # the places a fade takes me to, and how long I have spent in each
                    d = F.normalize(torch.stack(self.post[3:]).mean(0), dim=0)
                    if self.region is not None:
                        self.regions[self.region][1] += obs.t - self.t_region
                    sims = [float(r[0] @ d) for r in self.regions]
                    self.region = int(np.argmax(sims)) if sims and max(sims) > 0.8 else len(self.regions)
                    self.log.append({"t": obs.t, "place": int(self.region), "fresh": self.region == len(self.regions), "died": obs.t - self.died <= 100})
                    self.arrivals[self.region] += 1
                    self.life[1] = self.arrivals[self.region]
                    if self.region == len(self.regions):
                        self.regions.append([d, 0])
                    self.t_region, self.came = obs.t, self.regions[self.region][1]
                    new = self.mem.scene(F.normalize(torch.stack(self.post[3:]).mean(0), dim=0))
                    ev.append(("new" if new else "moved", 1, WORTH["new" if new else "moved"]))
                self.dark0 = self.post = None
        else:
            self.sc_hist.append(sc)
            if self.region is None and self.mode == "play" and len(self.sc_hist) == 8:
                # where I begin is a place too
                self.regions.append([F.normalize(torch.stack(list(self.sc_hist)).mean(0), dim=0), 0])
                self.region, self.t_region = 0, obs.t
                self.log.append({"t": obs.t, "place": 0, "fresh": False, "died": False})
                self.arrivals[0] = 1
            if obs.t % 50 == 0 and len(self.sc_hist) == 8:
                self.mem.scene(F.normalize(torch.stack(list(self.sc_hist)).mean(0), dim=0))
        if any(k == "life" and n < 0 for k, n, _ in ev):
            self.died = obs.t
            self.events = [e for e in self.events if e[1] not in ("new", "moved") or obs.t - e[0] > 100]
        ev = [e for e in ev if e[0] not in ("new", "moved") or obs.t - self.died > 100]
        for k, n, v in ev:
            self.life[0] += k == "new"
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
                low = torch.from_numpy((GY >= rows.max())[near]).to(self.dev)
                self.pending.append((obs.t, obs.tok[torch.from_numpy(near).to(self.dev)], self.ground(obs.t, low)))
        while self.pending and obs.t - self.pending[0][0] > 20:
            t, f, slow = self.pending.popleft()
            self.mem.add(f, 0.0, slow)
            for te, _, val in self.events:
                if 0 <= te - t <= 20:
                    self.mem.credit(f.sum(0), val * (1.0 - (te - t) / 25.0))
            self.trace.append((t, f.sum(0)))
        for te, kind, val in self.events:
            if te == obs.t - 21:
                rate = 0.97
                for t, fs in self.trace:
                    if 20 < te - t <= 400:
                        self.mem.credit(fs, val * rate ** (te - t))
        while self.chosen and obs.t - self.chosen[0][0] > 30:
            t1, t0, q = self.chosen.popleft()
            self.mem.chose(q, sum(val for te, _, val in self.events if t0 <= te <= t1 + 30 and val < 0) + sum(val for te, _, val in self.events if t1 - 20 <= te <= t1 + 30 and val > 0))
        self.events = [e for e in self.events if obs.t - e[0] <= 520]

    def danger(self, obs):
        c = self.ctl
        if c.f is None or obs.dark:
            return
        self.hist.append((obs.t, c.f, self.khist[-1], c.dead))
        if obs.t % 3 == 0:
            self.hq.append((obs.t, c.f))
        while self.hq and obs.t - self.hq[0][0] >= 60:
            t0, f = self.hq.popleft()
            y = sum(-v / 3.0 * 0.98 ** (te - t0) for te, kind, v in self.events if v < 0 and kind in ("hurt", "life") and t0 < te <= t0 + 60)
            self.Ha += torch.outer(f, f)
            self.hb += f * y
            self.hnew |= y > 0
        if (self.hnew and obs.t % 10 == 0) or (c.dead and obs.t % 100 == 0):
            if self.hnew:
                self.hth = torch.linalg.solve(self.Ha + torch.eye(2 * D, device=self.dev), self.hb)
            self.hnew = False
            L = list(self.hist)
            H = (torch.stack([x[1] for x in L]) @ self.hth).cpu().numpy()
            rows = [(SV[L[i + 1][2]][:2], H[i + 3] - H[i]) for i in range(len(L) - 3) if L[i][3] and L[i + 1][2] > NEUTRAL and L[i + 2][2] == L[i + 1][2] == L[i + 3][2] and L[i + 3][0] == L[i][0] + 3]
            if len(rows) >= 6:
                S, dl = np.array([x[0] for x in rows]), np.array([x[1] for x in rows])
                self.hsA, self.hsb = 0.5 * self.hsA + S.T @ S, 0.5 * self.hsb + S.T @ dl
                self.hstick = np.linalg.solve(self.hsA + 0.5 * np.eye(2), self.hsb)
                self.log.append({"t": obs.t, "peril_stick": np.round(self.hstick, 3).tolist(), "n": len(rows)})
        self.peril = float(c.f @ self.hth)
        pen = 5.0 * (SV[:, :2] @ self.hstick)
        c.hpen = (pen if self.peril > 0.3 else np.maximum(pen, 0.0)) if c.dead else np.zeros(len(pen))
        self.info["peril"] = round(self.peril, 2)

    def ground(self, t, low):
        pushing = len(set(list(self.khist)[-6:])) == 1 and 0 <= self.khist[-1] < NEUTRAL
        if self.ctl.dead:
            return -torch.ones(len(low), device=self.dev) if self.ctl.reg < 0.0 else None
        return torch.zeros(len(low), device=self.dev) if pushing and self.mob > 0.6 and self.ctl.reg > 0.0 else None

    def survey(self, obs, body, hud_tok):
        k = ground(obs, body, hud_tok)
        if k is None:
            return None
        tok = obs.tok.view(-1, D)
        self.mem.refresh()
        out = [x.cpu().numpy().reshape(GH, GW) for x in self.mem.value(tok)]
        self.mobmap = out[2]
        return k, tok, out[0], out[1], out[3], out[4], out[5]

    def marks(self, obs, hud_tok):
        m, v = self.mem, np.zeros((GH, GW))
        if len(m.LQ) and ROUTE in ("marks", "both"):
            v = (((obs.tok.view(-1, D) @ m.LQ.T - 0.55) / 0.45).clamp(min=0.0) * m.LV).amax(1).view(GH, GW).cpu().numpy()
        v = np.maximum(v, m.route(self.view(obs, hud_tok), obs.tok.view(-1, D), GX * CELL + CELL / 2, GY * CELL + CELL / 2))
        v[hud_tok] = 0.0
        return float(v.max())

    def judge(self, obs, tr, y, e):
        # what the world answered to what I did at a thing of this look
        self.mem.did(tr.q, tr.a, y)
        self.tried.append((obs.t, tr.q, tr.a))
        self.log.append({"t": obs.t, "try": tr.a, "y": y, "pic": round(e["pic"], 2), "conf": round(e["conf"], 2), "thing": e["thing"], "gone": e["gone"]})
        if y:
            self.todo = []

    def sight(self, obs, body, hud_tok):
        sim = (obs.tok @ self.goal["q"]).cpu().numpy()
        sim[hud_tok | dilate(body.mask, 2)] = -1.0
        sim[:2], sim[:, 0], sim[:, -1] = -1.0, -1.0, -1.0
        i, j = np.unravel_index(int(sim.argmax()), sim.shape)
        return float(sim[i, j]), (int(i), int(j))

    def resume(self, obs, body, hud_tok):
        g = self.goal
        if g is None or self.ctl.dead:
            return None
        if obs.t - g["t"] > 900 or g["tries"] >= 3:
            self.goal = None
            return None
        s, at = self.sight(obs, body, hud_tok)
        if s >= 0.6:
            g["tries"], g["miss"] = g["tries"] + 1, None
            return at
        g["miss"] = obs.t if g["miss"] is None else g["miss"]
        if obs.t - g["miss"] > 150:
            self.goal = None
        return None

    def view(self, obs, hud_tok):
        return F.normalize(obs.tok[torch.from_numpy(~hud_tok).to(self.dev)].mean(0), dim=0)

    def choose(self, obs, body, hud_tok, commit=True, force=None):
        sv = self.survey(obs, body, hud_tok)
        if sv is None:
            return None
        k, tok, val, unc, fresh, bad, cu = sv
        hurt = np.zeros_like(unc)
        unc, fresh = median_filter(unc, 3), median_filter(fresh, 3)
        rec = recess(obs.dtok)
        said = self.words(obs.rgb, hud_tok, dilate(body.mask, 1)) if self.words is not None and commit else np.zeros_like(unc)
        named = said * cu
        sc = F.normalize(obs.tok[torch.from_numpy(~hud_tok).to(self.dev)].mean(0), dim=0)
        been = self.mem.been(sc, GX * CELL + CELL / 2, GY * CELL + CELL / 2)
        val = val + self.mem.route(sc, tok, GX * CELL + CELL / 2, GY * CELL + CELL / 2) + self.mem.back(sc, tok, GX * CELL + CELL / 2, GY * CELL + CELL / 2)
        vopt = val + (unc ** 2 + 0.3 * fresh + 1.0 * rec * np.minimum(unc, 1.0) + 4.0 * named + 0.15) / (1.0 + been)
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
        vopt = vopt - 4.0 * named * (rise < 0.3) / (1.0 + been)
        desc = describe(obs.raw, body, hud_tok, r, rise, far, obs.dtok, self.ctl.dead, self.mob, been, self.life)
        know, act, rare = self.chooser(*desc) if self.chooser is not None else None, np.zeros((GH, GW), int), None
        if know is not None:
            # a button at the thing only where the record says it pays more than walking into it does, beyond what the networks disagree about
            low = know["ok"][1:] * (know["g1"][1:] - know["sd"][1:])
            act = np.where(low.max(0) > know["ok"][0] * (know["g1"][0] + know["sd"][0]), 1 + low.argmax(0), 0) * (not self.ctl.dead)
            # or, now and then, where that button has not been tried on things of this look, and only where walking is not forecast
            # to cost me my controls anyway (a jump beside water ends in it)
            rare = 0.5 * know["new"] * (know["ok"] >= know["ok"][:1] - 0.15) * np.clip(1.0 - know["wet"][:1] / 0.1, 0.0, 1.0) * (not self.ctl.dead) * PRESS
            act = act * PRESS
            know = {k: np.take_along_axis(v, act[None], 0)[0] for k, v in know.items()}
        if know is not None and "v" in LEARNED:
            # the pay that followed choices like this one, and how far the networks disagree about it
            lv = know["g1"] + know["sd"]
            val, vopt = lv, vopt - val + lv
        slow, drop, harm, gate = np.zeros((GH, GW)), np.zeros((GH, GW), bool), np.zeros((GH, GW)), np.ones((GH, GW))
        for s in np.linspace(0.1, 0.9, 8):
            yy = np.clip(((body.feet[1] + s * r[..., 1]) // CELL).astype(int), 0, GH - 1)
            xx = np.clip(((body.feet[0] + s * r[..., 0]) // CELL).astype(int), 0, GW - 1)
            slow += np.where(body.mask[yy, xx], 1.0, np.minimum(1.0 / mob[yy, xx], 3.0)) / 8
            harm -= np.where(body.mask[yy, xx], 0.0, hurt[yy, xx]) / 8
            gate = np.minimum(gate, np.where(body.mask[yy, xx], 1.0, np.clip(mob[yy, xx] / 0.5, 0.1, 1.0)))
            drop |= (rise[yy, xx] < -0.7) & ~body.mask[yy, xx] & ~hud_tok[yy, xx]
        yb, xb = np.clip((by // CELL).astype(int), 0, GH - 1), GX
        end = mob[yb, xb]
        m = int(self.ctl.dead)
        geom = (self.mem.rise[m][:, 0] / self.mem.rise[m].sum(1))[np.searchsorted(RISE, rise)]
        dirs = (self.mem.dirs[m][:, 0] / self.mem.dirs[m].sum(1))[(np.round(np.arctan2(r[..., 0], -r[..., 1]) / (np.pi / 4)).astype(int)) % 8]
        fy, fx = int(np.clip((body.feet[1] + 4) // CELL, 0, GH - 1)), int(np.clip(body.feet[0] // CELL, 0, GW - 1))
        now = min(float(np.median(mob[max(0, fy - 1):fy + 2, max(0, fx - 2):fx + 3])), 0.3) if self.ctl.dead else 1.0
        p = self.mem.reach(tok, m).cpu().numpy().reshape(GH, GW) * geom * dirs * (gate if now >= 0.6 else 1.0)
        if know is not None and "p" in LEARNED:
            p = know["ok"]
        score = (p * vopt * (0.1 if now < 0.6 else 1.0) + 1.5 * p * (end - now)) / (150.0 + far * slow) * 150.0
        sm = score + self.rng.normal(0, 0.005, score.shape)
        sm[~ok] = -np.inf
        if force is not None and (not ok[force] or p[force] < 0.08):
            force = None
        i, j = np.unravel_index(int(sm.argmax()), sm.shape) if force is None else force
        if not commit:
            return float(sm[i, j])
        a = int(act[i, j])
        if rare is not None and a == 0:
            a = int(next((b for b in self.rng.permutation(np.arange(1, len(rare))) if self.rng.random() < rare[b, i, j]), 0))
        self.desc = (desc, know, a)
        self.dbg = {"forced": force is not None, "nm": float(said[i, j]), "want": vopt - val, "named": named, "said": list(self.words.last[:4]) if self.words is not None else [], "score": sm, "mob": mob, "unc": unc, "p": p, "pick": (i, j), "rise": float(rise[i, j]), "fresh": fresh, "rec": rec, "been": been, "parts": [float(p[i, j]), float(val[i, j]), float(unc[i, j]), float(been[i, j]), float(harm[i, j] - bad[i, j])]}
        self.info["score"] = float(sm[i, j])
        way = [((body.feet[1] + s * r[i, j, 1]) // CELL, (body.feet[0] + s * r[i, j, 0]) // CELL) for s in np.linspace(0.15, 0.9, 8)]
        seg = torch.stack([obs.tok[int(np.clip(a, 0, GH - 1)), int(np.clip(b, 0, GW - 1))] for a, b in way if not body.mask[int(np.clip(a, 0, GH - 1)), int(np.clip(b, 0, GW - 1))]] or [obs.tok[i, j]])
        self.mem.went(sc, (px[i, j], py[i, j]))
        return np.array([px[i, j], py[i, j]]), r[i, j], float(rise[i, j]), seg

    def finish(self, obs, status):
        o = self.opt
        if self.nope and status != "scene":
            status = "cut"
        if o.dead0 and status not in ("cut", "hurt", "scene"):
            self.mem.tried(o.q0, 0.0 if self.ctl.dead else 1.0, o.r0, o.rise0, 1)
        elif status not in ("cut", "hurt", "blocked", "hazard", "sunk", "scene", "out"):
            self.mem.tried(o.q0, OUTCOME[status], o.r0, o.rise0)
        if not o.dead0 and self.goal is not None and o.mine:
            if status in ("arrived", "under", "bump"):
                self.goal = None
            elif o.conf > 0.5:
                self.goal["q"] = o.q.clone()
        self.chosen.append((obs.t, o.t0, o.q0))
        if getattr(o, "dec", None) is not None:
            o.dec |= {"status": status, "t1": obs.t}
            if o.act and not self.ctl.dead and status in ("arrived", "under", "bump"):
                self.todo, self.last_o = [o.act], o
        if not o.dead0 and status in ("arrived", "under", "bump", "scene", "cut"):
            self.done.append((o.q0.clone(), o.q.clone(), float(o.parts[2]), o.sc0, o.p0.copy()))

        if status in ("arrived", "under", "bump") or (status == "cut" and not o.dead0 and o.dist < 8.0):
            self.pending.append((obs.t, torch.stack([o.q, o.q0]), None))
        if status in ("arrived", "under", "bump"):
            self.mem.add(o.seg, 0.0, None)
            if self.ctl.dead and self.ctl.reg < 0.0:
                far = torch.cat([o.seg[-3:], o.q0[None]])
                self.mem.add(far, 0.0, -torch.ones(len(far), device=self.dev))
        self.stuck = self.stuck + 1 if status in ("blocked", "bump", "fixed") else 0
        if TRY and not o.dead0 and not self.ctl.dead and status in ("bump", "under", "arrived") and o.nm >= 0.2:
            # a thing the brief speaks of, reached, and walking into it was all I did: try on it what I have not tried on things of
            # its look, and do again what the world answered (not yet done to death)
            mean, var = (x[0].cpu().numpy() for x in self.mem.does(o.q[None]))
            acts = [a for a in range(NA) if (a > 0 or status == "bump") and (var[a] > 0.55 or (mean[a] > 0.3 and var[a] > 0.15))]
            self.todo, self.last_o = sorted(acts, key=lambda a: -(mean[a] + var[a] ** 0.5)), o
        if status == "hazard" and 0 <= o.k < NEUTRAL:
            self.retreat = [(o.k + 8) % 16] * 3
        self.stall = self.stall or status in ("blocked", "bump")
        self.log.append({"t": obs.t, "option": status, "ticks": obs.t - o.t0, "p0": o.p0.tolist(), "score": round(o.score, 3), "rise": round(o.rise0, 2), "mob": round(self.mob, 2), "parts": [round(x, 2) for x in o.parts], "again": bool(o.again)})
        self.opt, self.rest = None, 3

    def act(self, rgb):
        stick, held = self.step(rgb)
        b, t, a = self.body, self.see.t - 1, self.buttons[0]
        if self.mode == "play" and self.sig is not None and b is not None:
            if self.press is not None and t - self.press[0] > 4:
                self.press = None
            if self.press is not None and b.seen and self.ctl.dead:
                top = self.sig[int(np.abs(self.sig).sum(1).argmax())]
                if float(((b.xy - self.press[1]) / self.press[2]) @ top / (top @ top)) > 0.5:
                    self.ctl.evidence(self.press[3], 1.0)
                    self.ctl.reg, self.ctl.dead = max(self.ctl.reg, 0.3), False
                    self.log.append({"t": t, "leapt": True})
                    self.press = None
            if self.ctl.dead and self.ask is None and self.poke is None and a in held and t % 12 == 0:
                held = [h for h in held if h != a]
            if a in held and not self.a_was and b.seen and self.ask is None and self.poke is None and self.ctl.f is not None:
                self.press = (t, b.xy.copy(), b.h, self.ctl.f)
        self.a_was = a in held
        return stick, held

    def step(self, rgb):
        obs = self.see(rgb)
        hud_tok = self.see.hud_tok(obs)
        self.info = {"mode": self.mode, "t": obs.t, "moved": obs.moved}
        if self.mode == "discover":
            q = self.me.discover(obs)
            if q is not None:
                return 12, [q[0]] if q[1] else []
            if not self.me.known:
                self.me.__init__(self.dev, self.buttons[:3])
                self.mode, self.wake = "wake", obs.t
                return 12, []
            self.mode = "calibrate"
        if self.mode == "wake":
            if obs.t - self.wake >= 60:
                self.mode = "discover"
                return 12, []
            return 12, [self.buttons[0 if (obs.t - self.wake) % 20 < 10 else -1]] if (obs.t - self.wake) % 10 < 2 else []
        prev, body = self.body, self.me.locate(obs, hud_tok)
        self.body = body
        self.ctl.measure(obs, prev, hud_tok)
        if len(set(list(self.khist)[-4:])) == 1 and self.khist[-1] != NEUTRAL and self.khist[-1] >= 0:
            run = 1
            while run < len(self.khist) and self.khist[-1 - run] == self.khist[-1]:
                run += 1
            self.ctl.update(self.khist[-1], obs.t, run)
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
            self.mode = "looks"
            self.see.centre()
            return 12, []
        if self.mode == "looks":
            if self.lk and obs.flow is not None:
                self.lsum += [float(np.median(obs.flow[::8, :160:8, 0])), float(np.median(obs.flow[::8, 160::8, 0]))]
            if self.lk >= 12:
                a, b = self.lsum
                if a * b > 0 and min(abs(a), abs(b)) > 15 and body.seen:
                    self.look = self.lookq[0]
                self.lookq, self.lk, self.lsum = self.lookq[1:], 0, np.zeros(2)
            if self.look is None and self.lookq:
                self.lk += 1
                self.khist.append(NEUTRAL)
                return 12, [self.lookq[0]] if self.lk <= 2 else []
            self.mode = "sign"
            self.log.append({"t": obs.t, "look": self.look})
        if self.mode == "sign":
            if self.tap is None:
                self.tap = Tap(self.buttons[0], settle=4)
            p = self.tap.step(body)
            if p is not None:
                self.khist.append(NEUTRAL)
                return p
            sig = self.tap.answer()
            self.sig = sig if sig is not None and float(np.abs(sig).sum(1).max()) > 0.4 else None
            if self.sig is not None and self.ctl.f is not None:
                self.ctl.evidence(self.ctl.f, 1.0)
            self.log.append({"t": obs.t, "sign": None if sig is None else np.round(sig, 2).tolist()})
            self.tap, self.t_ask, self.mode = None, obs.t, "moves" if MOVES and self.sig is not None else "play"
        if self.mode == "moves":
            b = self.buttons[:3]
            if self.mq is None:
                # every short program of my first three buttons: a tap, a hold, one then another, one held with another, again on landing
                progs = [("none", [], 0)] + [(x, [[x]] * 2, 0) for x in b] + [(x + "_", [[x]] * 6, 0) for x in b]
                progs += [(x + ">" + y, [[x]] * 2 + [[]] + [[y]] * 2, 0) for x in b for y in b]
                progs += [(x + "+" + y, [[x]] * 2 + [[x, y]] * 2 + [[x]] * 2, 0) for x in b for y in b if x != y]
                progs += [(b[0] + "~" * n, [[b[0]]] * 2, n) for n in (1, 2)]
                self.mq = [(name, fr, again, pos) for pos in ("stand", "run", "air") for name, fr, again in progs if pos == "run" or not again]
            if self.move is None and self.mq and body.seen and (self.ctl.mobility() or 0.0) < 0.2:
                name, fr, again, pos = self.mq.pop(0)
                # runs go out and back, so that I stay about where I am
                self.move = Move(name, fr, pos, 0 if len(self.mq) % 2 else 8, b[0], again)
            if self.move is not None:
                p = self.move.step(obs, body, self.ctl)
                if p is not None:
                    self.info["mode"] = "move"
                    self.khist.append(-1)
                    return p
                a, m = self.move.answer(), self.move
                if a is not None:
                    self.moves[(m.name, m.posture)] = a
                self.log.append({"t": obs.t, "move": m.name, "posture": m.posture, "t0": m.t0} | ({k: round(v, 2) for k, v in a.items()} if a else {"lost": True}))
                self.move = None
            if self.mq or self.move is not None:
                self.khist.append(NEUTRAL)
                return 12, []
            self.t_ask, self.mode = obs.t, "play"

        self.contact(obs, body, hud_tok)
        self.danger(obs)
        self.blind = 0 if (body.seen or obs.dark) else self.blind + 1
        self.calm = self.calm + 1 if obs.moved < 0.5 and not obs.dark and (self.khist[-1] != NEUTRAL or self.nope) else (self.calm if self.khist[-1] == NEUTRAL else 0)
        # a picture that has not changed for ten seconds, whatever I thought I was doing: something waits for a button
        self.idle = self.idle + 1 if obs.moved < 0.5 and not obs.dark else 0
        if obs.dark:
            self.khist.append(NEUTRAL)
            return 12, []
        if any(k in ("new", "moved", "life") for k, _, _ in ev):
            tr = self.trial or (self.waits[0] if self.waits is not None else None)
            if tr is not None and not any(k == "life" for k, _, _ in ev):
                self.mem.did(tr.q, tr.a, 1.0)
                self.log.append({"t": obs.t, "try": tr.a, "y": 1.0, "scene": True})
            self.trial, self.todo, self.waits = None, [], None
            if BACK and self.opt is not None and self.came > 0 and any(k == "moved" for k, _, _ in ev):
                # what I touched took me back to a place I know: the longer I have been there, the less it is worth doing again
                self.mem.led_back(self.opt.sc0, self.opt.q0, self.opt.p0, -min(3.0, self.came / 600.0))
                self.log.append({"t": obs.t, "led_back": round(min(3.0, self.came / 600.0), 2)})
            self.goal = None
            if self.opt is not None:
                self.finish(obs, "scene")
            pay = sum(v for k, _, v in ev if k in ("new", "star") and v > 0)
            if pay >= 5.0:
                marks = [(i, q0, q1, u) for i, (q0, q1, u, _, _) in enumerate(reversed(self.done)) if u >= 0.5]
                for i, q0, q1, u in marks:
                    self.mem.landmark(q0, pay * 0.8 ** i * min(u, 1.0))
                    self.mem.landmark(q1, pay * 0.8 ** i * min(u, 1.0))
                for i, (q0, _, _, sc0, p0) in enumerate(reversed(self.done)):
                    self.mem.step_of_route(sc0, q0, p0, pay * 0.85 ** i)
                self.log.append({"t": obs.t, "route": len(marks), "of": len(self.done), "pay": pay})
            self.done.clear()
        if any(k == "hurt" for k, _, _ in ev) and self.opt is not None:
            self.finish(obs, "hurt")
        if (self.ctl.dead and not self.fell) or any(k == "hurt" or (k == "life" and n < 0) for k, n, _ in ev):
            # harm, or the loss of my usual controls, soon after a trial counts against it
            for t0, q, a in self.tried:
                if obs.t - t0 <= 120:
                    self.mem.did(q, a, -1.0)
                    self.log.append({"t": obs.t, "try": a, "y": -1.0, "blamed": obs.t - t0})
            self.tried.clear()
        if self.ctl.dead != self.fell:
            self.log.append({"t": obs.t, "regime": bool(self.ctl.dead)})
        self.fell = self.ctl.dead
        if self.opt is not None and self.opt.dead0 != self.ctl.dead:
            self.finish(obs, "out" if self.opt.dead0 else "sunk")
        if self.flee is not None and any(k == "heal" for k, _, _ in ev):
            self.fled[self.flee[0]] += (1.0, 0.0)
            self.log.append({"t": obs.t, "fled": int(self.flee[0]), "ticks": obs.t - self.flee[1]})
            self.flee = None
        if self.ctl.dead and any(k == "hurt" for k, _, _ in ev):
            if self.flee is not None:
                self.fled[self.flee[0]] += (0.0, 1.0)
            was = np.mean([stick_dir(pad_of(k)[0])[:2] for k in self.pads if k >= 0], 0) if any(k >= 0 for k in self.pads) else np.zeros(2)
            away = np.array([-(np.array(stick_dir(pad_of(k)[0])[:2]) @ was) for k in range(NEUTRAL + 1, 34)])
            rate = self.fled[NEUTRAL + 1:, 0] / self.fled[NEUTRAL + 1:].sum(1)
            self.flee = (NEUTRAL + 1 + int((rate + 0.3 * away + self.rng.normal(0, 0.02, len(rate))).argmax()), obs.t)
        if self.flee is not None:
            if obs.t - self.flee[1] > 45:
                self.fled[self.flee[0]] += (0.0, 1.0)
                self.flee = None
            else:
                self.info["mode"] = "flee"
                self.khist.append(self.flee[0])
                self.pads.append(self.flee[0])
                return self.pad(self.flee[0])
        if self.poke is None and (self.calm >= 45 or self.blind >= 30 or self.idle >= 100):
            self.idle = 0
            self.poke = Poke(obs, self.buttons[:3] + self.buttons[-1:])
            if self.opt is not None:
                self.finish(obs, "cut")
        if self.poke is not None:
            p = self.poke.step(obs, self.ctl)
            if p is not None:
                self.info["mode"] = "poke"
                self.khist.append(-1)
                return p
            self.log.append({"t": obs.t, "poke_ticks": obs.t - self.poke.t0, "taps": self.poke.taps})
            self.poke, self.stuck, self.blind, self.calm = None, 0, 0, 0
        if self.retreat and not self.ctl.dead:
            k = self.retreat.pop(0)
            self.khist.append(k)
            return self.pad(k)
        if self.trial is None and self.todo and body.seen and not self.ctl.dead and not self.nope and self.ask is None and self.waits is None:
            self.trial, self.waits = Try(obs, body, self.last_o, self.todo.pop(0), self.buttons), None
        if self.trial is not None:
            p = self.trial.step(obs, body, self.ctl)
            if p is not None:
                self.info["mode"] = f"try{self.trial.a}"
                self.khist.append(-1)
                return p
            e, tr = self.trial.effect(obs, body, hud_tok), self.trial
            took = any(k in ("coin", "star") and te >= tr.t0 for te, k, _ in self.events)
            if e["thing"] or e["gone"] or took:
                self.judge(obs, tr, 1.0, e)
            elif e["pic"] > 0.15 and self.sig is not None:
                # the picture changed some: is it still me at the controls? (a message or a scene takes them away)
                self.ask, self.askf, self.waits = Tap(self.buttons[0], self.sig), self.ctl.f, (tr, e)
            else:
                self.judge(obs, tr, 0.0, e)
            self.trial, self.t_ask = None, obs.t
        if self.rest > 0 or not body.seen:
            self.rest -= 1
            self.khist.append(NEUTRAL)
            return 12, []
        c = self.ctl
        if self.ask is None and self.swing is None and self.sig is not None and self.turn is None and self.calm < 10:
            since = obs.t - self.t_ask
            if (self.nope and since > 12) or (c.dead and (since > 100 or (c.reg > 0.15 and since > 20))) or (not c.dead and not self.nope and ((c.reg < -0.15 and since > 10) or (c.strange() > 0.6 and since > 30) or (self.stall and since > 10))):
                self.ask, self.askf = Tap(self.buttons[0], self.sig), c.f
        if self.ask is not None:
            m = c.mobility()
            p = self.ask.step(body, m is not None and m < 0.2 and float(np.linalg.norm(body.v)) < 1.5)
            if p is not None:
                if self.opt is not None:
                    self.opt.track(obs, body, c)
                    self.opt.t_best += 1
                    self.opt.t0 += 1
                self.info["mode"] = "tap"
                self.khist.append(-1)
                return p
            e, out = self.ask.answer(), None
            if e is not None and e > 0.4:
                out, c.dead, self.nope = "home", False, 0
                c.evidence(self.askf, 1.0)
            elif e is not None and e < 0.25:
                if c.dead or self.nope >= 7 or c.reg < 0.0:
                    out, c.dead, self.nope = "other", True, 0
                    c.evidence(self.askf, -1.0)
                else:
                    out, self.nope = "doubt", self.nope + 1
                    self.swing = Swing(float(np.sign(c.fast[12, 0] - c.fast[4, 0])) or 1.0)
            self.log.append({"t": obs.t, "ask": out, "e": None if e is None else round(e, 2), "reg": round(c.reg, 2), "strange": round(c.strange(), 2)})
            if self.waits is not None:
                self.judge(obs, self.waits[0], 1.0 if e is not None and e < 0.25 else 0.0, self.waits[1])
                self.waits = None
            self.ask, self.t_ask, self.stall = None, obs.t, False
        if self.swing is not None:
            p = self.swing.step(obs)
            if p is not None:
                self.info["mode"] = "tap"
                self.khist.append(-1)
                return p
            if self.swing.live and self.calm < 10:
                c.evidence(self.askf, -1.0)
                c.dead, self.nope = True, 0
            self.log.append({"t": obs.t, "swing": [round(x, 1) for x in self.swing.d], "live": bool(self.swing.live)})
            self.swing, self.t_ask = None, obs.t
        if self.nope:
            if self.opt is not None:
                self.finish(obs, "cut")
            self.khist.append(NEUTRAL)
            return 12, []
        if self.turn is not None and self.opt is None:
            p = self.turn.step(None if self.turn.k else self.marks(obs, hud_tok))
            if p is not None:
                self.info["mode"] = "turn"
                self.khist.append(NEUTRAL)
                return p
            self.log.append({"t": obs.t, "turned": self.turn.n, "best": round(float(self.turn.best), 2)})
            self.turn, self.t_turn = None, obs.t
        if self.opt is None:
            top = max([float(x.max()) for x in (self.mem.LV, self.mem.RV) if len(x)] or [0.0]) if ROUTE != "none" else 0.0
            if self.look and top > 0 and not c.dead and obs.t - self.t_turn > 200 and self.marks(obs, hud_tok) < 0.3 * top:
                self.turn = Turn(self.look, 0.5 * top, True)
                self.khist.append(NEUTRAL)
                return 12, []
            force = self.resume(obs, body, hud_tok)
            c = self.choose(obs, body, hud_tok, force=force)
            if c is None:
                k = int(self.rng.integers(16))
                self.khist.append(k)
                return self.pad(k)
            self.opt = Reach(obs, c[0])
            self.opt.dead0, self.opt.again, self.opt.sc0 = self.ctl.dead, self.dbg["forced"], self.view(obs, hud_tok)
            self.opt.mine = self.opt.again
            if not self.opt.dead0 and self.goal is None:
                self.goal, self.opt.mine = {"q": self.opt.q0.clone(), "t": obs.t, "tries": 0, "miss": None}, True
            self.opt.nm = self.dbg["nm"]
            self.opt.p0, self.opt.r0, self.opt.rise0, self.opt.seg, self.opt.mobs, self.opt.score, self.opt.parts = c[0].copy(), c[1].copy(), c[2], c[3], [], self.info["score"], self.dbg["parts"]
            self.recent.append((obs.cls, self.opt.q0))
            fy, fx = int(np.clip((body.feet[1] + 4) // CELL, 0, GH - 1)), int(np.clip(body.feet[0] // CELL, 1, GW - 2))
            self.opt.under = obs.tok[fy, fx - 1:fx + 2].reshape(-1, D)
            self.info["chose"] = True
            (T, here, scene, sc_), know, self.opt.act = self.desc
            n = self.dbg["pick"][0] * GW + self.dbg["pick"][1]
            self.opt.dec = {"t": obs.t, "cell": [int(x) for x in self.dbg["pick"]], "x": torch.cat([T[n], here[None], scene[None]]).half().cpu().numpy(), "s": sc_[n].cpu().numpy(), "dead": bool(self.ctl.dead),
                            "forced": bool(self.dbg["forced"]), "act": self.opt.act, "p": float(self.dbg["parts"][0]), "val": float(self.dbg["parts"][1]), "nm": float(self.dbg["nm"]), "rgb": obs.rgb.copy(),
                            "know": None if know is None else [float(know[k][self.dbg["pick"]]) for k in ("ok", "wet", "hurt", "g0", "g1", "sd")]}
            self.decs.append(self.opt.dec)
        elif obs.t % 5 == 0:
            self.survey(obs, body, hud_tok)
        fy, fx = int(np.clip((body.feet[1] + 4) // CELL, 0, GH - 1)), int(np.clip(body.feet[0] // CELL, 0, GW - 1))
        k, status = self.opt.step(obs, body, self.ctl, hud_tok, self.rng, self.mobmap, float(self.mobmap[fy, fx]) if self.mobmap is not None else 1.0)
        self.info |= {"p": self.opt.p.copy(), "base": self.opt.base.copy(), "pad": k, "tries": self.opt.tries, "conf": self.opt.conf}
        if status is not None:
            self.info["status"] = status
            self.finish(obs, status)
        self.khist.append(k)
        self.pads.append(k)
        return self.pad(k)

    def state(self):
        return {"me": {"w": self.me.w, "mu": self.me.mu, "b": self.me.b, "known": self.me.known}, "ctl": self.ctl.state(), "mem": self.mem.state(), "m0": self.see.m0,
                "own": {"sig": self.sig, "look": self.look, "fled": self.fled, "hstick": self.hstick, "hsA": self.hsA, "hsb": self.hsb, "Ha": self.Ha.cpu(), "hb": self.hb.cpu()}}

    def load(self, s):
        self.me.w, self.me.mu, self.me.b, self.me.known = s["me"]["w"], s["me"]["mu"], s["me"]["b"], s["me"]["known"]
        self.ctl.load(s["ctl"])
        self.mem.load(s["mem"])
        self.see.m0 = s["m0"]
        o = s.get("own", {})
        self.sig, self.look, self.fled, self.hstick, self.hsA, self.hsb = o.get("sig"), o.get("look"), o.get("fled", self.fled), o.get("hstick", self.hstick), o.get("hsA", self.hsA), o.get("hsb", self.hsb)
        if "Ha" in o:
            self.Ha, self.hb = o["Ha"].to(self.dev), o["hb"].to(self.dev)
            self.hth = torch.linalg.solve(self.Ha + torch.eye(2 * D, device=self.dev), self.hb)
        self.mode = "play" if self.me.known else "discover"
