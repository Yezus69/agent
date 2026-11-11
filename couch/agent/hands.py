import numpy as np
import torch

from couch.adapter.base import stick_dir
from couch.agent.see import CELL, GH, GW, cell

RING = [22, 23, 24, 19, 14, 9, 4, 3, 2, 1, 0, 5, 10, 15, 20, 21]
NEUTRAL = 16
NP = 34
GY, GX = np.mgrid[0:GH, 0:GW]
PTS = np.stack([GX.ravel() * CELL + CELL / 2, GY.ravel() * CELL + CELL / 2], 1)


def pad_of(k):
    return (12 if k in (NEUTRAL, 33) else RING[k] if k < NEUTRAL else RING[k - 17], k > NEUTRAL)


SV = np.array([[*stick_dir(pad_of(k)[0])[:2], 1.0] for k in range(NP)])


def dilate(mask, n):
    out = mask.copy()
    for _ in range(n):
        m = out.copy()
        m[1:] |= out[:-1]
        m[:-1] |= out[1:]
        m[:, 1:] |= out[:, :-1]
        m[:, :-1] |= out[:, 1:]
        out = m
    return out


def ground(obs, body, hud_tok):
    ok = ~hud_tok & ~dilate(body.mask, 1) & (GY * CELL > body.feet[1] - 60) & (obs.dtok > 1e-3)
    if ok.sum() < 30:
        return None
    y, d = (GY[ok] * CELL + CELL / 2).astype(np.float64), obs.dtok[ok].astype(np.float64)
    w = np.ones(len(y))
    for _ in range(4):
        A = np.stack([y, np.ones(len(y))], 1) * w[:, None]
        (k, c), *_ = np.linalg.lstsq(A, d * w, rcond=None)
        w = 1.0 / np.maximum(np.abs(k * y + c - d), 0.02 * d.max())
    return float(k) if k > 1e-6 else None


def spot(obs, p, body):
    x, y = int(np.clip(p[0], 2, 317)), int(np.clip(p[1], 2, 237))
    return float(np.median(obs.disp[y - 2:y + 3, x - 2:x + 3]))


class Controls:
    def __init__(self, device, cap=30000):
        self.dev = torch.device(device)
        self.F, self.P = torch.zeros(cap, 2 * 768, device=self.dev), torch.zeros(cap, NP, device=self.dev)
        self.M = torch.zeros(cap, 6, device=self.dev)
        self.N, self.cap = 0, cap
        self.g, self.gn = np.zeros((NP, 6)), np.zeros(NP)
        self.Ms, self.Mb, self.nd, self.hpen = np.zeros((3, 3)), np.zeros((3, 2)), 0, np.zeros(NP)
        self.Ra, self.rb, self.rth = torch.zeros(2 * 768, 2 * 768, device=self.dev), torch.zeros(2 * 768, device=self.dev), torch.zeros(2 * 768, device=self.dev)
        self.reg, self.rn, self.Ri = 0.0, 0, None
        self.fast, self.fn = np.zeros((16, 2)), np.zeros(16)
        self.G = np.eye(2) / 100.0
        self.f = self.fp = self.last = None
        self.B, self.C, self.n, self.local = np.zeros((NP, 2)), np.zeros((NP, 2, 2)), np.zeros(NP), np.zeros(NP)
        self.dead = False

    def context(self, obs, body, hud_tok):
        self.fp = self.f
        if not body.seen:
            return
        rows, cols = np.flatnonzero(body.mask.any(1)), np.flatnonzero(body.mask.any(0))
        near = np.zeros((GH, GW), bool)
        near[max(0, rows.max() - 1):rows.max() + 3, max(0, cols.min() - 2):cols.max() + 3] = True
        near &= ~body.mask & ~hud_tok
        if near.sum() < 3:
            return
        a, b = obs.tok[torch.from_numpy(near).to(self.dev)].mean(0), obs.tok[torch.from_numpy(body.mask).to(self.dev)].mean(0)
        self.f = torch.cat([a / a.norm(), b / b.norm()]) / 2 ** 0.5
        self.reg += 0.5 * (float(self.f @ self.rth) - self.reg)
        if self.dead:
            self.B, self.C = SV @ np.linalg.solve(self.Ms + 0.1 * np.eye(3), self.Mb), np.zeros((NP, 2, 2))
            return
        n = min(self.N, self.cap)
        prior = (self.gn > 0).astype(np.float64) * 0.5
        loc, sw = np.zeros((NP, 6)), np.zeros(NP)
        if n:
            sim = self.F[:n] @ self.f
            W = torch.exp((sim - sim.max()) / 0.07)[:, None] * self.P[:n]
            sw = W.sum(0).cpu().numpy().astype(np.float64)
            loc = (W.T @ self.M[:n]).cpu().numpy() / np.maximum(sw, 1e-6)[:, None]
        m = (sw[:, None] * loc + prior[:, None] * self.g) / np.maximum(sw + prior, 1e-6)[:, None]
        self.B, self.C, self.n, self.local = m[:, :2], m[:, 2:].reshape(NP, 2, 2), sw + prior, sw

    def measure(self, obs, prev, hud_tok):
        self.last = None
        if obs.flow is None or prev is None or not prev.seen or obs.dark:
            return None
        r = PTS - prev.feet
        ok = (~hud_tok & ~dilate(prev.mask, 1) & (obs.dtok > 1e-3)).ravel() & (np.hypot(r[:, 0], r[:, 1]) < 150)
        if ok.sum() < 40:
            return None
        u = obs.flow[PTS[:, 1].astype(int), PTS[:, 0].astype(int)].astype(np.float64) - prev.v
        tex = np.minimum(obs.tex.ravel()[ok], 1.0) + 0.05
        A, y, w = np.concatenate([np.ones((int(ok.sum()), 1)), r[ok]], 1), u[ok], tex.copy()
        for _ in range(4):
            sol, *_ = np.linalg.lstsq(A * w[:, None], y * w[:, None], rcond=None)
            e = np.linalg.norm(A @ sol - y, axis=1)
            w = tex / np.maximum(e, 1.5)
        self.last = (sol[0], sol[1:].T, float(np.median(e)))
        return self.last

    def update(self, k, t, steady=8):
        if self.last is None or self.fp is None:
            return
        m = np.concatenate([self.last[0], self.last[1].ravel()])
        speed = self.mobility()
        if self.dead:
            if k > NEUTRAL:
                self.Ms, self.Mb, self.nd = self.Ms + np.outer(SV[k], SV[k]), self.Mb + np.outer(SV[k], m[:2]), self.nd + 1
            return
        i = self.N % self.cap
        self.F[i], self.M[i] = self.fp, torch.from_numpy(m).to(self.dev).float()
        self.P[i] = 0
        self.P[i, k] = 1
        self.N += 1
        self.gn[k] += 1
        self.g[k] += (m - self.g[k]) / min(self.gn[k], 200.0)
        if k < 16 and (self.fn[k] < 3 or np.linalg.norm(m[:2]) >= 0.6 * np.linalg.norm(self.fast[k])):
            self.fn[k] += 1
            self.fast[k] += (m[:2] - self.fast[k]) / min(self.fn[k], 50.0)
        known = self.fn >= 3
        if known.sum() >= 8 and self.N % 20 == 0:
            b = self.fast[known]
            self.G = np.linalg.inv(b.T @ b / len(b) * 2.0 + 1e-3 * np.eye(2))

    def evidence(self, f, e, w=3.0):
        self.Ra += w * torch.outer(f, f)
        self.rb += w * e * f
        self.rn += 1
        self.Ri = torch.linalg.inv(self.Ra + torch.eye(len(f), device=self.dev))
        self.rth = self.Ri @ self.rb

    def strange(self):
        return 1.0 if self.f is None or self.Ri is None else float(self.f @ (self.Ri @ self.f))

    def mobility(self):
        if self.last is None or (self.fn >= 3).sum() < 8:
            return None
        return float(min(self.far(self.last[0]), 1.5))

    def alive(self):
        return not self.dead

    def far(self, r):
        return np.sqrt(np.einsum("...i,ij,...j->...", r, self.G, r))

    def toward(self, r, rng):
        d, now = self.far(r + self.B + np.clip(self.C @ r, -6.0, 6.0)), float(self.far(r))
        if not self.dead:
            d[self.n < 0.4] = np.inf
            k = int(d[:NEUTRAL].argmin())
            return k, (now - float(d[k]) if np.isfinite(d[k]) else 0.0), False
        if self.nd < 40 or rng.random() < 0.05:
            return NEUTRAL + 1 + int(rng.integers(17)), 0.0, True
        k = NEUTRAL + 1 + int((d + self.hpen)[NEUTRAL + 1:].argmin())
        return k, now - float(d[k]), False

    def state(self):
        n = min(self.N, self.cap)
        return {"F": self.F[:n].cpu(), "P": self.P[:n].cpu(), "M": self.M[:n].cpu(), "g": self.g, "gn": self.gn, "G": self.G, "fast": self.fast, "fn": self.fn, "Ms": self.Ms, "Mb": self.Mb, "nd": self.nd, "Ra": self.Ra.cpu(), "rb": self.rb.cpu(), "rn": self.rn}

    def load(self, s):
        n = len(s["F"])
        self.F[:n], self.P[:n], self.M[:n], self.N = s["F"].to(self.dev), s["P"].to(self.dev), s["M"].to(self.dev), n
        self.g, self.gn, self.G, self.fast, self.fn = s["g"], s["gn"], s["G"], s["fast"], s["fn"]
        if "Ms" in s:
            self.Ms, self.Mb, self.nd = s["Ms"], s["Mb"], s["nd"]
        if "Ra" in s:
            self.Ra, self.rb, self.rn = s["Ra"].to(self.dev), s["rb"].to(self.dev), s["rn"]
            self.Ri = torch.linalg.inv(self.Ra + torch.eye(len(self.rb), device=self.dev))
            self.rth = self.Ri @ self.rb


class Reach:
    def __init__(self, obs, p, tmax=450):
        self.p = np.array(p, np.float64)
        i, j = cell(self.p)
        self.q = obs.tok[i, j].clone()
        self.q0 = self.q.clone()
        self.t0, self.tmax = obs.t, tmax
        self.best, self.t_best = np.inf, obs.t
        self.off = self.blind = 0
        self.conf = 1.0
        self.plan = []
        self.tries = 0
        self.base = self.p.copy()
        self.k = NEUTRAL
        self.slope = None
        self.dist = np.inf
        self.hid = 0
        self.own, self.scene, self.wiggled, self.probe = [], [], False, obs.t
        self.clean = None
        self.d = spot(obs, self.p, None)

    def track(self, obs, body, ctl):
        if obs.flow is None:
            return
        x, y = int(round(self.p[0])), int(round(self.p[1]))
        scene = (lambda: body.v + ctl.last[0] + ctl.last[1] @ (self.p - body.feet)) if ctl.last is not None and body.seen else None
        before = self.p.copy()
        if scene:
            self.scene = (self.scene + [scene()])[-12:]
        if not (0 <= x < 320 and 0 <= y < 240):
            if scene:
                self.p += scene()
            return
        x0, x1, y0, y1 = max(0, x - 4), min(320, x + 5), max(0, y - 4), min(240, y + 5)
        f = obs.flow[y0:y1, x0:x1].reshape(-1, 2)
        mine = np.kron(dilate(body.mask, 1), np.ones((CELL, CELL), bool))[y0:y1, x0:x1].ravel() if body.seen else np.zeros(len(f), bool)
        if (~mine).sum() >= 20:
            self.p += np.median(f[~mine], 0)
        elif scene:
            self.p += scene()
        if scene:
            self.own = (self.own + [self.p - before])[-12:]
        if not (0 <= self.p[0] < 320 and 0 <= self.p[1] < 240):
            return
        i, j = cell(self.p)
        if body.seen and dilate(body.mask, 1)[i, j]:
            return
        i0, i1, j0, j1 = max(0, i - 2), min(GH, i + 3), max(0, j - 2), min(GW, j + 3)
        s = (obs.tok[i0:i1, j0:j1] @ self.q).cpu().numpy()
        bi, bj = np.unravel_index(int(s.argmax()), s.shape)
        self.conf = float(s.max())
        here = float(s[i - i0, j - j0])
        if self.conf > 0.5 and self.conf - here > 0.08:
            self.p += 0.5 * CELL * np.array([bj + j0 - j, bi + i0 - i])
        elif here > 0.6:
            self.q = self.q * 0.97 + obs.tok[i, j] * 0.03
            self.q = self.q / self.q.norm()

    def step(self, obs, body, ctl, hud_tok, rng, mobmap=None, mob=1.0):
        self.track(obs, body, ctl)
        t = obs.t - self.t0
        inside = 0 <= self.p[0] < 320 and 0 <= self.p[1] < 240
        self.off = 0 if inside else self.off + 1
        self.blind = 0 if body.seen else self.blind + 1
        if self.off > 15 or self.blind > 25:
            return NEUTRAL, "lost"
        if len(self.own) == 12 and np.linalg.norm(np.sum(self.own, 0)) < 2.5 and np.linalg.norm(np.sum(self.scene, 0)) > 20.0:
            return NEUTRAL, "fixed"
        if t > self.tmax:
            return NEUTRAL, "timeout"
        if not body.seen:
            return self.k, None
        g = ground(obs, body, hud_tok)
        if g is not None:
            self.slope = g if self.slope is None else 0.8 * self.slope + 0.2 * g
        if self.slope is None:
            return self.k, None
        i, j = cell(self.p) if inside else (0, 0)
        hidden = inside and dilate(body.mask, 1)[i, j]
        self.hid = self.hid + 1 if hidden else 0
        if inside and not hidden:
            self.d = spot(obs, self.p, body)
        self.base = np.array([self.p[0], body.feet[1] + (self.d - body.disp) / self.slope])
        r = self.base - body.feet
        dist = float(np.linalg.norm(r))
        self.dist = far = float(ctl.far(r))
        rho = self.d / max(body.disp, 1e-4)
        R = max(10.0, 0.3 * body.h)
        if (abs(r[0]) < max(10.0, 0.5 * body.h) and 0.85 <= rho <= 1.3) or self.hid > 10:
            return NEUTRAL, "arrived" if body.feet[1] - self.p[1] < 2.2 * body.h else "under"
        if far < self.best - 0.3:
            self.best, self.t_best = far, obs.t
        if self.plan:
            self.k = self.plan.pop(0)
            return self.k, None
        if mobmap is not None and ctl.alive() and mob > 0.7:
            # bad ground right where I am heading: stop before it (the way to the target, and the way I am moving)
            bad = lambda q: mobmap[cell(np.clip(q, (0, 0), (319, 239)))] < 0.5 and not body.mask[cell(np.clip(q, (0, 0), (319, 239)))]
            way = sum(bad(body.feet + r / dist * d) for d in (16.0, 32.0, 48.0) if d < dist - R) if dist > 3 * R else 0
            go = -ctl.B[self.k] if self.k < NEUTRAL else np.zeros(2)
            fan = 0
            if np.linalg.norm(go) > 2.0:
                go = go / np.linalg.norm(go)
                side = np.array([-go[1], go[0]])
                fan = sum(bad(body.feet + go * d + side * o) for d in (12.0, 24.0, 36.0) for o in (-8.0, 0.0, 8.0))
            if way >= 2 or fan >= 4:
                return NEUTRAL, "hazard"
        if obs.t - self.t_best > 22:
            if not self.wiggled and ctl.alive() and self.k < NEUTRAL:
                self.wiggled, self.t_best = True, obs.t - 10
                self.plan = [(self.k + j) % 16 for j in (4, 8, 12) for _ in range(10)]
                self.k = self.plan.pop(0)
                return self.k, None
            if ctl.alive() or self.tries >= 6:
                return NEUTRAL, "bump" if dist < 3.5 * R else "blocked"
            self.tries += 1
            self.t_best = obs.t
        self.k, _, new = ctl.toward(r, rng)
        if new:
            self.plan = [self.k] * 3
        return self.k, None
