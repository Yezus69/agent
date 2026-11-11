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

WORTH = {"new": 5.0, "moved": 0.0, "coin": 1.0, "star": 100.0, "hurt": -3.0, "heal": 0.0, "life": -30.0}
CALIB = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]
RISE = np.array([-0.5, 0.5, 1.2, 2.5])
ROUTE = os.environ.get("TOUCH_ROUTE", "none")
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
        return {k: getattr(self, k) for k in ("VS", "VP", "LQ", "LV", "RS", "RQ", "RP", "RV", "As", "Ac", "Ar", "Af", "Am", "bv", "bn", "bs", "br", "bq", "bh", "dirs", "rise", "scenes", "nc", "ns")}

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
    def __init__(self, device, buttons, reader, seed=0, brief=None):
        self.dev = torch.device(device)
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
        self.stuck = self.blind = self.rest = self.calm = 0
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
        named = self.words(obs.rgb, hud_tok, dilate(body.mask, 1)) * cu if self.words is not None and commit else np.zeros_like(unc)
        sc = F.normalize(obs.tok[torch.from_numpy(~hud_tok).to(self.dev)].mean(0), dim=0)
        been = self.mem.been(sc, GX * CELL + CELL / 2, GY * CELL + CELL / 2)
        val = val + self.mem.route(sc, tok, GX * CELL + CELL / 2, GY * CELL + CELL / 2)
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
        score = (p * vopt * (0.1 if now < 0.6 else 1.0) + 1.5 * p * (end - now)) / (150.0 + far * slow) * 150.0
        sm = score + self.rng.normal(0, 0.005, score.shape)
        sm[~ok] = -np.inf
        if force is not None and (not ok[force] or p[force] < 0.08):
            force = None
        i, j = np.unravel_index(int(sm.argmax()), sm.shape) if force is None else force
        if not commit:
            return float(sm[i, j])
        self.dbg = {"forced": force is not None, "want": vopt - val, "named": named, "said": list(self.words.last[:4]) if self.words is not None else [], "score": sm, "mob": mob, "unc": unc, "p": p, "pick": (i, j), "rise": float(rise[i, j]), "fresh": fresh, "rec": rec, "been": been, "parts": [float(p[i, j]), float(val[i, j]), float(unc[i, j]), float(been[i, j]), float(harm[i, j] - bad[i, j])]}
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
            self.tap, self.t_ask, self.mode = None, obs.t, "play"

        self.contact(obs, body, hud_tok)
        self.danger(obs)
        self.blind = 0 if (body.seen or obs.dark) else self.blind + 1
        self.calm = self.calm + 1 if obs.moved < 0.5 and not obs.dark and (self.khist[-1] != NEUTRAL or self.nope) else (self.calm if self.khist[-1] == NEUTRAL else 0)
        if obs.dark:
            self.khist.append(NEUTRAL)
            return 12, []
        if any(k in ("new", "moved", "life") for k, _, _ in ev):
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
        if self.poke is None and (self.calm >= 45 or self.blind >= 30):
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
            self.opt.p0, self.opt.r0, self.opt.rise0, self.opt.seg, self.opt.mobs, self.opt.score, self.opt.parts = c[0].copy(), c[1].copy(), c[2], c[3], [], self.info["score"], self.dbg["parts"]
            self.recent.append((obs.cls, self.opt.q0))
            fy, fx = int(np.clip((body.feet[1] + 4) // CELL, 0, GH - 1)), int(np.clip(body.feet[0] // CELL, 1, GW - 2))
            self.opt.under = obs.tok[fy, fx - 1:fx + 2].reshape(-1, D)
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
