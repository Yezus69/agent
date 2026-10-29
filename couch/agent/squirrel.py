import copy
import json
import math
import os
import queue
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.practice import DESC, describe

GRID, K = (15, 20), 64
STICK, NB = 25, 7
NA = STICK + NB
BUTTONS7 = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
BINS = 255
GD = 256
WIN = 32
DCENT = (0.0, 1.0, 2.5, 5.5, 11.5, 23.5, 47.5, 96.0)
SIZES = {"S": dict(deter=512, units=512, c1=128, c2=256), "M": dict(deter=1024, units=768, c1=192, c2=384)}
SCENE_C = 0.1252
GAMMA, MC_H, BURN, NS = 0.997, 1500, 8, 3
BACK, EVCAP = 600, 1 << 16


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bins", torch.linspace(-20.0, 20.0, BINS))

    def mean(self, logits):
        return symexp((logits.float().softmax(-1) * self.bins).sum(-1))

    def quantile(self, logits, q):
        cdf = logits.float().softmax(-1).cumsum(-1)
        return symexp(self.bins[(cdf < q).sum(-1).clamp(max=BINS - 1)])

    def loss(self, logits, x):
        x = symlog(x.float()).clamp(-20.0, 20.0)
        i = torch.bucketize(x, self.bins).clamp(1, BINS - 1)
        lo, hi = self.bins[i - 1], self.bins[i]
        w = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
        t = torch.zeros(*x.shape, BINS, device=x.device)
        t.scatter_(-1, (i - 1).unsqueeze(-1), (1 - w).unsqueeze(-1))
        t.scatter_add_(-1, i.unsqueeze(-1), w.unsqueeze(-1))
        return -(t * logits.float().log_softmax(-1)).sum(-1)


def mlp(i, o, h, n=2, zero=False):
    layers = []
    for _ in range(n):
        layers += [nn.Linear(i, h, bias=False), nn.LayerNorm(h), nn.SiLU()]
        i = h
    out = nn.Linear(i, o)
    if zero:
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class ChNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def block(i, o, k, s=1, p=0):
    return [nn.Conv2d(i, o, k, s, p, bias=False), ChNorm(o), nn.SiLU()]


def tokens(x):
    return x.float() / 127.0


class Encoder(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.net = nn.Sequential(*block(K, c1, 3, 1, 1), *block(c1, c1, 3, 1, 1), *block(c1, c2, 5, 5))
        self.out = c2 * (GRID[0] // 5) * (GRID[1] // 5)

    def forward(self, x):
        s = x.shape[:-3]
        x = tokens(x).reshape(-1, *GRID, K).permute(0, 3, 1, 2)
        return self.net(x).flatten(1).reshape(*s, self.out)


class Decoder(nn.Module):
    def __init__(self, feat, c1, c2):
        super().__init__()
        self.c2, self.lin = c2, nn.Linear(feat, c2 * (GRID[0] // 5) * (GRID[1] // 5))
        self.net = nn.Sequential(ChNorm(c2), nn.SiLU(), nn.ConvTranspose2d(c2, c1, 5, 5, bias=False), ChNorm(c1), nn.SiLU(), *block(c1, c1, 3, 1, 1), nn.Conv2d(c1, K, 1))

    def forward(self, f):
        s = f.shape[:-1]
        x = self.lin(f.reshape(-1, f.shape[-1])).reshape(-1, self.c2, GRID[0] // 5, GRID[1] // 5)
        return self.net(x).permute(0, 2, 3, 1).reshape(*s, *GRID, K)


class RSSM(nn.Module):
    def __init__(self, embed, deter, units, stoch=32, classes=32):
        super().__init__()
        self.deter, self.stoch, self.classes = deter, stoch, classes
        z = stoch * classes
        self.inp_z = nn.Sequential(nn.Linear(z, units, bias=False), nn.LayerNorm(units), nn.SiLU())
        self.inp_a = nn.Sequential(nn.Linear(NA, units, bias=False), nn.LayerNorm(units), nn.SiLU())
        self.gru = nn.Linear(units + deter, 3 * deter, bias=False)
        self.norm = nn.LayerNorm(3 * deter)
        self.prior_net = nn.Sequential(nn.Linear(deter, units, bias=False), nn.LayerNorm(units), nn.SiLU(), nn.Linear(units, z))
        self.post_net = nn.Sequential(nn.Linear(deter + embed, units, bias=False), nn.LayerNorm(units), nn.SiLU(), nn.Linear(units, z))

    def probs(self, logits):
        p = logits.float().reshape(*logits.shape[:-1], self.stoch, self.classes).softmax(-1)
        return 0.99 * p + 0.01 / self.classes

    def sample(self, p, uniform=None):
        i = torch.multinomial(p.reshape(-1, self.classes), 1).squeeze(-1) if uniform is None else (uniform > p.cumsum(-1)).sum(-1).clamp(max=self.classes - 1)
        one = F.one_hot(i, self.classes).float().reshape(p.shape)
        return (one + p - p.detach()).flatten(-2)

    def step(self, h, z, a):
        x = self.inp_z(z) + self.inp_a(a)
        r, c, u = self.norm(self.gru(torch.cat([x, h], -1))).float().chunk(3, -1)
        r, u = torch.sigmoid(r), torch.sigmoid(u - 1.0)
        return u * torch.tanh(r * c) + (1 - u) * h.float()

    def prior(self, h):
        return self.probs(self.prior_net(h))

    def post(self, h, e):
        return self.probs(self.post_net(torch.cat([h, e], -1)))


def kl(p, q):
    return (p * (p.log() - q.log())).sum((-2, -1))


class Ensemble(nn.Module):
    def __init__(self, i, o, k=8, h=512):
        super().__init__()

        def w(a, b):
            return nn.Parameter(torch.randn(k, a, b) / math.sqrt(a))
        self.w1, self.w2, self.w3 = w(i, h), w(h, h), w(h, o)
        self.b1, self.b2, self.b3 = (nn.Parameter(torch.zeros(k, 1, n)) for n in (h, h, o))

    def forward(self, x):
        x = x.reshape(1, -1, x.shape[-1])
        x = F.silu(torch.baddbmm(self.b1, x.expand(len(self.w1), -1, -1), self.w1))
        x = F.silu(torch.baddbmm(self.b2, x, self.w2))
        return torch.baddbmm(self.b3, x, self.w3)

    def disag(self, x, chunk=4096):
        s, x = x.shape[:-1], x.reshape(-1, x.shape[-1])
        return torch.cat([self(x[i:i + chunk]).float().var(0).mean(-1) for i in range(0, len(x), chunk)]).reshape(s)


PD = 32


class Place(nn.Module):
    def __init__(self, c1=64, c2=128, units=256):
        super().__init__()
        self.net = nn.Sequential(*block(K, c1, 3, 1, 1), *block(c1, c2, 5, 5), nn.Flatten(), nn.Linear(c2 * (GRID[0] // 5) * (GRID[1] // 5), units, bias=False),
                                 nn.LayerNorm(units), nn.SiLU(), nn.Linear(units, PD))

    def forward(self, x):
        s = x.shape[:-3]
        y = tokens(x).reshape(-1, *GRID, K).permute(0, 3, 1, 2)
        return F.normalize(self.net(y).float(), dim=-1).reshape(*s, PD)


def place_loss(place, x, f, n=512, kmax=20, lag=10, tau=0.1):
    B, T = f.shape
    dev = f.device
    phi = place(x)
    bi = torch.randint(B, (n,), device=dev)
    t1 = torch.randint(0, T - 1, (n,), device=dev)
    k = torch.exp(torch.rand(n, device=dev) * math.log(kmax + 1)).long().clamp(1, kmax)
    t2 = (t1 + k).clamp(max=T - 1)
    fc = f.float().cumsum(1)
    ok = ((fc[bi, t2] - fc[bi, t1]) == 0) & (t2 > t1)
    bi, t1, t2 = bi[ok], t1[ok], t2[ok]
    logits = phi[bi, t1] @ phi[bi, t2].T / tau
    eye = torch.eye(len(bi), dtype=torch.bool, device=dev)
    near = (bi[:, None] == bi[None]) & ((t1[:, None] - t2[None]).abs() <= 2 * kmax)
    logits = logits.masked_fill(near & ~eye, -1e4)
    y = torch.arange(len(bi), device=dev)
    loss = 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
    with torch.no_grad():
        acc = float((logits.argmax(1) == y).float().mean())
        bl, tl = torch.randint(B, (n,), device=dev), torch.randint(0, T - lag, (n,), device=dev)
        okl = (fc[bl, tl + lag] - fc[bl, tl]) == 0
        d = (phi[bl, tl] - phi[bl, tl + lag]).norm(dim=-1)[okl]
        far = (phi[bl, tl] - phi[(bl + 1 + torch.randint(max(B - 1, 1), (n,), device=dev)) % B, torch.randint(0, T, (n,), device=dev)]).norm(dim=-1)
        q = torch.quantile(d.float(), 0.75) if len(d) >= 16 else None
    return loss, q, {"place": float(loss.detach()), "place_acc": acc, "place_d_lag": float(d.mean()) if len(d) else 0.0, "place_d_far": float(far.mean())}


class Novelty:
    def __init__(self, n, agent, unit=0.1, floor=0.0, habit=30.0, cap=65536, ep=512, keep=True, shape="exp"):
        self.n, self.ag, self.dev = n, agent, agent.dev
        self.unit, self.floor, self.habit, self.cap, self.ep, self.keep, self.shape = float(unit), float(floor), float(habit), int(cap), int(ep), bool(keep), shape
        self.P = torch.zeros(cap, PD, device=self.dev)
        self.Pt = torch.zeros((cap, *GRID, K) if keep else (1,), dtype=torch.int8, device=self.dev)
        self.c = torch.zeros(cap, device=self.dev)
        self.E = torch.zeros(n, ep, PD, device=self.dev)
        self.Et = torch.zeros((n, ep, *GRID, K) if keep else (1,), dtype=torch.int8, device=self.dev)
        self.m = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.N, self.full = 0, 0
        self.acc = {"pays": 0, "frontier": 0, "pay_sum": 0.0, "new_protos": 0, "ticks": 0}

    def rho(self):
        return float(self.ag.place_rho)

    @torch.no_grad()
    def refresh(self):
        if not self.keep:
            return
        for i in range(0, self.N, 4096):
            self.P[i:i + 4096] = self.ag.place(self.Pt[i:i + 4096])
        idx = torch.nonzero(torch.arange(self.ep, device=self.dev)[None] < self.m[:, None])
        for k in range(0, len(idx), 4096):
            b, j = idx[k:k + 4096, 0], idx[k:k + 4096, 1]
            self.E[b, j] = self.ag.place(self.Et[b, j])

    @torch.no_grad()
    def step(self, tok, first, dark, phi=None):
        tok = None if tok is None else torch.as_tensor(tok, device=self.dev)
        first = torch.as_tensor(np.asarray(first, bool), device=self.dev)
        self.m[first] = 0
        phi = self.ag.place(tok) if phi is None else phi
        rho = self.rho()
        live = ~torch.as_tensor(np.asarray(dark, bool), device=self.dev)
        N0 = self.N
        if N0:
            dl, jl = torch.cdist(phi, self.P[:N0]).min(1)
        else:
            dl, jl = torch.full((self.n,), float("inf"), device=self.dev), torch.zeros(self.n, dtype=torch.long, device=self.dev)
        seen = live & (dl <= rho)
        d = (phi[:, None] - self.E).norm(dim=-1)
        d = d.masked_fill(torch.arange(self.ep, device=self.dev)[None] >= self.m[:, None], float("inf")).min(1).values
        new = (d > rho) & live & (self.m < self.ep)
        pay = np.zeros(self.n, np.float32)
        info = []
        ids = torch.nonzero(new).flatten()
        self.acc["ticks"] += self.n
        if len(ids):
            self.E[ids, self.m[ids]] = phi[ids]
            if self.keep:
                self.Et[ids, self.m[ids]] = tok[ids]
            self.m[ids] += 1
            dmin, jmin, sn = dl[ids].cpu().numpy(), jl[ids].cpu().numpy(), seen[ids].cpu().numpy()
            for q, i in enumerate(ids.cpu().numpy()):
                j, dq = int(jmin[q]), float(dmin[q])
                if self.N > N0:
                    dn = (self.P[N0:self.N] - phi[i]).norm(dim=-1)
                    k = int(dn.argmin())
                    if float(dn[k]) < dq:
                        dq, j = float(dn[k]), N0 + k
                if dq <= rho or self.N >= self.cap:
                    c0 = float(self.c[j])
                    self.full += int(dq > rho)
                else:
                    c0, j = 0.0, self.N
                    self.P[j], self.c[j] = phi[i], 0.0
                    if self.keep:
                        self.Pt[j] = tok[i]
                    self.N += 1
                    self.acc["new_protos"] += 1
                if not sn[q]:
                    self.c[j] += 1.0
                v = self.unit * max(self.floor, math.exp(-c0 / self.habit) if self.shape == "exp" else (1.0 + c0 / self.habit) ** -0.5)
                if v < 1e-3 * self.unit:
                    continue
                pay[i] = v
                info.append((int(i), v, c0, j))
                self.acc["pays"] += 1
                self.acc["frontier"] += int(v >= 0.5 * self.unit)
                self.acc["pay_sum"] += v
        if N0:
            self.c.index_add_(0, jl[seen], torch.ones_like(dl[seen]))
        return pay, info

    def report(self):
        a, m = self.acc, self.m.float()
        bm = max(a["ticks"], 1) / 600.0
        out = {"pays_per_body_min": round(a["pays"] / bm, 3), "frontier_per_body_min": round(a["frontier"] / bm, 3), "pay_mean": round(a["pay_sum"] / max(a["pays"], 1), 4),
               "new_protos": a["new_protos"], "protos": self.N, "full": self.full, "episodic_mean": round(float(m.mean()), 1), "rho": round(self.rho(), 4),
               "count_q": [round(float(x), 1) for x in torch.quantile(self.c[:self.N], torch.tensor([0.5, 0.9, 0.99], device=self.dev)).tolist()] if self.N else None}
        self.acc = {k: 0 for k in self.acc} | {"pay_sum": 0.0}
        return out

    def save(self, path):
        torch.save({"P": self.P[:self.N].cpu(), "Pt": self.Pt[:self.N].cpu() if self.keep else None, "c": self.c[:self.N].cpu(), "N": self.N, "unit": self.unit, "floor": self.floor, "habit": self.habit}, path)

    def load(self, path):
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.N = int(s["N"])
        self.P[:self.N], self.c[:self.N] = s["P"].to(self.dev), s["c"].to(self.dev)
        if self.keep and s["Pt"] is not None:
            self.Pt[:self.N] = s["Pt"].to(self.dev)
        self.refresh()


class Head(nn.Module):
    def __init__(self, feat, out, units, zero=False):
        super().__init__()
        self.goal = nn.Sequential(nn.Linear(feat, GD), nn.LayerNorm(GD))
        self.net = mlp(feat + GD + 1, out, units, zero=zero)

    def forward(self, f, g, m):
        m = m.float().unsqueeze(-1)
        return self.net(torch.cat([f, self.goal(g) * m, m], -1))


def onehot(a):
    a = torch.as_tensor(a)
    return torch.cat([F.one_hot(a[..., 0].long(), STICK).float(), a[..., 1:].float()], -1)


def policy(logits):
    p = 0.99 * logits[..., :STICK].float().softmax(-1) + 0.01 / STICK
    b = 0.98 * torch.sigmoid(logits[..., STICK:].float()) + 0.01
    return p, b


def sample(logits):
    p, b = policy(logits)
    s = torch.multinomial(p.reshape(-1, STICK), 1).reshape(p.shape[:-1])
    return torch.cat([s.unsqueeze(-1).float(), torch.bernoulli(b)], -1)


def logp_ent(logits, a):
    p, b = policy(logits)
    s, bits = a[..., 0].long(), a[..., 1:]
    lp = p.log().gather(-1, s.unsqueeze(-1)).squeeze(-1) + (bits * b.log() + (1 - bits) * (1 - b).log()).sum(-1)
    ent = -(p * p.log()).sum(-1) - (b * b.log() + (1 - b) * (1 - b).log()).sum(-1)
    return lp, ent


def lambda_return(r, v, g, lam):
    out, last = torch.zeros_like(r), v[-1]
    for k in reversed(range(len(r))):
        last = r[k] + g * ((1 - lam) * v[k + 1] + lam * last)
        out[k] = last
    return out


def mc_returns(r, first, gamma=GAMMA, tail=MC_H):
    R, n = r.shape
    G, g = np.zeros((R, n), np.float32), np.zeros(n, np.float32)
    for t in range(R - 2, -1, -1):
        g = np.where(first[t + 1], 0.0, r[t + 1] + gamma * g * (r[t + 1] >= 0)).astype(np.float32)
        G[t] = g
    last = np.array([np.flatnonzero(first[:, i]).max(initial=0) for i in range(n)])
    rows = np.arange(R)[:, None]
    G[(rows >= last[None]) & (rows > R - 1 - tail)] = np.nan
    return G


def dclass(k):
    k = k.long()
    return torch.where(k <= 0, torch.zeros_like(k), (torch.floor(torch.log2(k.clamp(min=1).float())).long() + 1).clamp(max=len(DCENT) - 1))


SPEC = {"x": ((GRID[0], GRID[1], K), torch.int8), "a": ((1 + NB,), torch.uint8), "r": ((), torch.float32), "f": ((), torch.bool), "G": ((), torch.float32), "dead": ((), torch.bool), "h": ((), torch.bool),
        "el": ((), torch.int32), "d": ((), torch.float32), "Gd": ((), torch.float32)}
DSEC, DBIN, TICK_S = 1200.0, 241, 0.1


def elapsed(f, el0=None):
    R, n = f.shape
    el, run = np.zeros((R, n), np.int32), np.full(n, -1, np.int64) if el0 is None else el0.astype(np.int64)
    for t in range(R):
        run = np.where(f[t], 0, np.where(run >= 0, run + 1, -1))
        el[t] = run
    return el


class Replay:
    def __init__(self, cap, n, arrays=None):
        self.n, self.c = n, cap // n
        if arrays is None:
            arrays = {k: (torch.empty if k in ("x", "a") else torch.zeros)((self.c, n, *s), dtype=d) for k, (s, d) in SPEC.items()}
            arrays |= {"ev": torch.zeros((EVCAP, 2), dtype=torch.int64), "meta": torch.zeros(2, dtype=torch.int64)}
        self.bind(arrays)

    def bind(self, arrays):
        self.arrays = arrays
        for k, v in arrays.items():
            setattr(self, k, v.numpy())

    def share(self):
        self.bind({k: v.share_memory_() for k, v in self.arrays.items()})
        return self.arrays

    @property
    def t(self):
        return int(self.meta[0])

    @t.setter
    def t(self, v):
        self.meta[0] = v

    def note(self, row, i):
        k = int(self.meta[1])
        self.ev[k % EVCAP] = (row, i)
        self.meta[1] = k + 1

    def events(self, lo):
        e = self.ev[:min(int(self.meta[1]), EVCAP)]
        return e[e[:, 0] >= lo]

    def add(self, x, a, r, f, h=False):
        k, f = self.t % self.c, np.asarray(f, bool)
        prev = self.el[(self.t - 1) % self.c] if self.t > 0 else np.full(self.n, -1, np.int32)
        self.el[k] = np.where(f, 0, np.where(prev >= 0, prev + 1, -1))
        self.x[k], self.a[k], self.r[k], self.f[k], self.G[k], self.dead[k], self.h[k], self.d[k], self.Gd[k] = x, a, 0.0, f, 0.0, False, h, 0.0, 0.0
        self.t += 1
        for i in np.flatnonzero(np.asarray(r) != 0):
            self.reward(self.t - 1, int(i), float(np.asarray(r)[i]))
        return self.t - 1

    def _back(self, arr, row, i, v, tol):
        L = min(row - max(0, self.t - self.c), 4096)
        if L <= 0 or abs(v) <= tol:
            return
        w = v * GAMMA ** np.arange(L)
        L = min(L, int(np.count_nonzero(np.abs(w) > tol)))
        js = np.arange(row - 1, row - 1 - L, -1)
        nxt = (js + 1) % self.c
        stop = self.f[nxt, i] | (self.dead[nxt, i] & (js + 1 != row))
        if stop.any():
            L = int(np.argmax(stop))
        arr[js[:L] % self.c, i] += w[:L].astype(np.float32)

    def reward(self, row, i, v):
        t = self.t
        if not (max(0, t - self.c) <= row < t):
            return False
        s = row % self.c
        death = v < 0 and not self.dead[s, i]
        correction = v - (GAMMA * self.G[s, i] if death else 0.0)
        self.r[s, i] += v
        if v < 0:
            self.dead[s, i] = True
        if abs(v) >= 0.05:
            self.note(row, i)
        if abs(v) > 1e-4:
            self._back(self.G, row, i, correction, 1e-4)
        if death:
            self._back(self.Gd, row, i, -GAMMA * float(self.Gd[s, i]), 1e-5)
        return True

    def depth(self, row, i, v):
        t = self.t
        if not (max(0, t - self.c) <= row < t):
            return False
        self.d[row % self.c, i] += v
        self._back(self.Gd, row, i, v, 1e-5)
        return True

    def drop_arrivals(self):
        k = np.arange(max(0, self.t - self.c), self.t) % self.c
        self.r[:] = np.minimum(self.r, 0.0)
        self.G[k] = np.nan_to_num(mc_returns(self.r[k], self.f[k], tail=0))
        e = self.ev[:min(int(self.meta[1]), EVCAP)].copy()
        keep = e[self.r[e[:, 0] % self.c, e[:, 1]] < 0] if len(e) else e
        self.ev[:] = 0
        self.ev[:len(keep)] = keep
        self.meta[1] = len(keep)

    def window(self, row, i, T=WIN):
        if not (max(0, self.t - self.c) <= row - T + 1 and row < self.t):
            return None
        k = np.arange(row - T + 1, row + 1) % self.c
        return self.x[k, i].copy(), self.a[k, i].copy(), self.f[k, i].copy()

    def ready(self, T):
        return self.t >= T + 1

    def sample(self, rng, B, T, focus=0.0, blind=False, back=None):
        t = self.t
        lo = max(0, t - self.c)
        s = rng.integers(lo, t - T + 1, B)
        e = rng.integers(0, self.n, B)
        ev = self.events(lo + T) if focus > 0 else self.ev[:0]
        for b in np.flatnonzero(rng.random(B) < focus) if len(ev) else []:
            row, i = (int(v) for v in ev[int(rng.integers(len(ev)))])
            if blind:
                row, i = int(rng.integers(lo + T, t)), int(rng.integers(self.n))
            reach = back if back and not blind and self.r[row % self.c, i] > 0 and rng.random() < 0.5 else T
            s[b], e[b] = min(max(lo, row - int(rng.integers(T // 4, max(T // 4 + 1, reach)))), t - T), i
        e = e[:, None]
        rows = s[:, None] + np.arange(T)
        k = rows % self.c
        self.last_sample = (s.copy(), e[:, 0].copy())
        G = np.where(rows < t - MC_H, self.G[k, e] + self.Gd[k, e], np.nan).astype(np.float32)
        return self.x[k, e], self.a[k, e], self.r[k, e] + self.d[k, e], self.f[k, e], G, self.h[k, e], self.el[k, e], self.dead[k, e]

    def save(self, path):
        np.savez(path, x=self.x, a=self.a, r=self.r, f=self.f, G=self.G, dead=self.dead, h=self.h, t=self.t, ev=self.ev, meta=self.meta, el=self.el, d=self.d, Gd=self.Gd)

    def order(self):
        lo = max(0, self.t - self.c)
        return np.arange(lo, self.t) % self.c

    def load(self, path):
        with np.load(path) as z:
            if z["x"].shape != self.x.shape:
                raise ValueError(f"replay shape {z['x'].shape} != {self.x.shape}")
            self.x[:], self.a[:], self.r[:], self.f[:] = z["x"], z["a"], z["r"], z["f"]
            self.t = int(z["t"])
            self.dead[:] = z["dead"] if "dead" in z else self.r < 0
            self.h[:] = z["h"] if "h" in z else False
            if "el" in z:
                self.el[:], self.d[:], self.Gd[:] = z["el"], z["d"], z["Gd"]
            else:
                k = self.order()
                self.el[:] = -1
                self.el[k] = elapsed(self.f[k])
                self.d[:], self.Gd[:] = 0.0, 0.0
            if "G" in z:
                self.G[:] = z["G"]
            else:
                k = np.arange(max(0, self.t - self.c), self.t) % self.c
                self.G[k] = np.nan_to_num(mc_returns(self.r[k], self.f[k], tail=0))
            if "ev" in z and "meta" in z:
                self.ev[:], self.meta[:] = z["ev"], z["meta"]
            else:
                self.ev[:] = 0
                self.meta[1] = 0
                rows = np.arange(max(0, self.t - self.c), self.t)
                for j, i in np.argwhere(np.abs(self.r[rows % self.c]) >= 0.05)[-EVCAP:]:
                    self.note(int(rows[j]), int(i))


def label(store, cache=None):
    import senses
    n, count, tick, flag, tok, dark = senses.store(store)
    R = len(count)
    r = np.zeros((R, n), np.float32)
    ev = {"deaths": 0, "arrivals": 0, "paid": 0, "unread": 0}
    for i in range(n):
        es, _, _ = senses.own(count, flag, tok, i, SCENE_C, None, dark)
        for e in es:
            if e["end"] >= R:
                continue
            if e["kind"] == "death":
                r[e["end"], i] -= 1.0
                ev["deaths"] += 1
            elif e["kind"] == "arrival":
                ev["arrivals"] += 1
                if e.get("paid"):
                    r[e["end"], i] += 1.0
                    ev["paid"] += 1
            else:
                ev["unread"] += 1
    first = (flag & 1).astype(bool)
    first[0] = True
    if cache is not None:
        np.savez(cache, r=r, first=first, **{k: np.int64(v) for k, v in ev.items()})
    return r, first, ev


def depths(r, first):
    out = np.zeros(r.shape, np.int16)
    d = np.zeros(r.shape[1], int)
    for t in range(len(r)):
        d = np.where(first[t] | (r[t] < 0), 0, d)
        up = r[t] > 0
        d = d + up
        out[t] = np.where(up, d, 0)
    return out


class Stores:
    ROW = GRID[0] * GRID[1] * K

    def __init__(self, stores, cache_dir, log=print, focus=0.25, hold=5, blind=False, seed=0, arrivals=True):
        self.items, self.cache, self.q, self.focus, self.hold, self.blind = [], Path(cache_dir), None, float(focus), int(hold), bool(blind)
        srng = np.random.default_rng([seed, 7])
        self.cache.mkdir(parents=True, exist_ok=True)
        for s in stores:
            s = Path(s)
            meta = json.load(open(s / "meta.json"))
            n = meta["n"]
            pad = np.fromfile(s / "pad.bin", np.int8)
            flag = np.fromfile(s / "flag.bin", np.uint8)
            R = min(len(pad) // (n * len(meta["factors"])), (s / "tok.bin").stat().st_size // (n * self.ROW), len(flag) // n)
            c = self.cache / (str(s).strip("/").replace("/", "_") + ".npz")
            if c.exists():
                with np.load(c) as z:
                    r, ev = z["r"], {k: int(z[k]) for k in ("deaths", "arrivals", "paid", "unread")}
            else:
                r, _, ev = label(s, c)
            if not arrivals:
                r = np.minimum(r, 0.0)
            R = min(R, len(r))
            pad = pad[:R * n * len(meta["factors"])].reshape(R, n, -1)
            act = np.zeros((R, n, 1 + NB), np.uint8)
            act[..., 0] = pad[..., 0]
            act[..., 1:] = pad[..., 1:1 + NB] > 0
            prev = np.zeros_like(act)
            prev[1:] = act[:-1]
            prev[0, :, 0] = 12
            first = (flag[:R * n].reshape(R, n) & 3).astype(bool)
            first[0] = True
            j = len(self.items)
            held = np.array([self.held(j, i) for i in range(n)])
            ev_rows = np.argwhere(r[:R] != 0)
            ev_rows = ev_rows[(ev_rows[:, 0] >= WIN) & (ev_rows[:, 0] < R - 8)]
            focus_rows = ev_rows.copy()
            if blind:
                focus_rows[:, 0] = WIN + (focus_rows[:, 0] - WIN + srng.integers(0, R - 8 - WIN, n)[focus_rows[:, 1]]) % (R - 8 - WIN)
            self.items.append({"store": str(s), "n": n, "R": R, "fd": os.open(s / "tok.bin", os.O_RDONLY), "prev": prev, "r": r[:R], "first": first, "heldmask": held,
                               "events": focus_rows[~held[focus_rows[:, 1]]], "held_events": ev_rows[held[ev_rows[:, 1]]], "depth": depths(r[:R], first), "G": mc_returns(r[:R], first)})
            log(json.dumps({"store": str(s), "bodies": n, "held_bodies": int(held.sum()), "rows": R, "body_hours": round(R * n / 36000, 1)} | ev))
        w = np.array([it["R"] * (it["n"] - it["heldmask"].sum()) for it in self.items], float)
        self.w = w / w.sum()
        self.steps = int(w.sum())
        self.ev = [(j, int(a), int(b)) for j, it in enumerate(self.items) for a, b in it["events"]]
        self.hev = [(j, int(a), int(b)) for j, it in enumerate(self.items) for a, b in it["held_events"]]

    def held(self, j, i):
        return self.hold > 0 and (7 * j + i) % self.hold == 0

    def arrivals(self):
        return [(j, int(a), int(b), int(it["depth"][a, b])) for j, it in enumerate(self.items) for a, b in it["events"] if it["r"][a, b] > 0]

    def seq(self, j, s, i, T):
        it, out = self.items[j], np.empty((T, *GRID, K), np.int8)
        for k in range(T):
            out[k] = np.frombuffer(os.pread(it["fd"], self.ROW, ((s + k) * it["n"] + i) * self.ROW), np.int8).reshape(*GRID, K)
        r = it["r"][s:s + T, i]
        return out, it["prev"][s:s + T, i], r, it["first"][s:s + T, i], it["G"][s:s + T, i], np.zeros(T, bool), np.full(T, -1, np.int32), r < 0

    def pick(self, rng, T, held=False, focus=None, back=None):
        focus = self.focus if focus is None else focus
        evs = self.hev if held else self.ev
        if evs and rng.random() < focus:
            j, row, i = evs[int(rng.integers(len(evs)))]
            reach = back if back and not self.blind and self.items[j]["r"][row, i] > 0 and rng.random() < 0.5 else T
            s = int(np.clip(row - rng.integers(T // 4, max(T // 4 + 1, reach)), 0, self.items[j]["R"] - T))
            return j, s, i
        while True:
            j = int(rng.choice(len(self.items), p=self.w))
            i = int(rng.integers(0, self.items[j]["n"]))
            if bool(self.items[j]["heldmask"][i]) == held:
                return j, int(rng.integers(0, self.items[j]["R"] - T)), i

    def start(self, seed, T, workers=8, depth=512):
        q = queue.Queue(depth)
        self.q, self.T = q, T

        def work(k):
            rng = np.random.default_rng([seed, k, T])
            while True:
                q.put(self.seq(*self.pick(rng, T, back=BACK), T))
        for k in range(workers):
            threading.Thread(target=work, args=(k,), daemon=True).start()

    def sample(self, rng, B, T, held=False, focus=None):
        if self.q is not None and T == self.T and not held and focus is None:
            rows = [self.q.get() for _ in range(B)]
        else:
            rows = [self.seq(*self.pick(rng, T, held, focus), T) for _ in range(B)]
        return tuple(np.stack([r[j] for r in rows]) for j in range(8))


class Squirrel(nn.Module):
    def __init__(self, n, device="cuda", seed=0, shuffle=False, beta=0.05, ratio=64, cap=600_000, size="S", batch=16, seq=64, horizon=15,
                 gamma=GAMMA, lam=0.95, eta=3e-4, learn=True, warm=2048, old=0.5, contrast=1.0, goal_p=0.25, plan=32, plan_h=10, explore=0.2, kappa=0.05, mc=1.0, sil=1.0, stick=0.0, lr=1e-4, plan_q=0.0, plan_prior=0.02, plan_m=8, place=0.0, arrays=None, contrast_mode="legacy", imagine_hold=True, place_kind="v1", lp=0, lp_lag=2000, lp_every=250, lp_k=8, lp_pay=0.0, anchor=0.0, actor_wait=0, no_camera=0, depth=0.0, depth_q=0.1, hs=0.0, dgoal=0, hs_shuffle=0, wm_freeze=0):
        super().__init__()
        torch.manual_seed(seed)
        z = SIZES[size]
        self.n, self.dev, self.shuffle, self.beta, self.ratio, self.learn, self.old = n, torch.device(device), bool(shuffle), float(beta), float(ratio), bool(learn), float(old)
        self.B, self.T, self.Hz, self.gamma, self.lam, self.eta, self.warm, self.size = batch, seq, horizon, gamma, lam, eta, warm, size
        self.contrast_w, self.goal_p, self.plan, self.plan_h, self.explore, self.kappa, self.mc, self.sil, self.stick, self.lr = float(contrast), float(goal_p), int(plan), int(plan_h), float(explore), float(kappa), float(mc), float(sil), float(stick), float(lr)
        self.plan_q, self.plan_prior, self.plan_m, self.place_w = float(plan_q), float(plan_prior), int(plan_m), float(place)
        if contrast_mode not in ("visual", "visual_shuffled", "legacy"):
            raise ValueError(contrast_mode)
        self.contrast_mode = contrast_mode
        self.imagine_hold = bool(imagine_hold)
        self.enc = Encoder(z["c1"], z["c2"])
        self.rssm = RSSM(self.enc.out, z["deter"], z["units"])
        self.feat = F_ = z["deter"] + 32 * 32
        self.dec = Decoder(F_, z["c1"], z["c2"])
        self.rew = mlp(F_, BINS, z["units"], zero=True)
        self.outcome = mlp(F_, BINS, z["units"], zero=True)
        self.reach = mlp(2 * F_, len(DCENT), z["units"])
        self.actor = Head(F_, NA, z["units"])
        with torch.no_grad():
            self.actor.net[-1].bias[STICK:] = -2.0
        self.critic = Head(F_, NS * BINS, z["units"], zero=True)
        self.slow = copy.deepcopy(self.critic).requires_grad_(False)
        self.ens = Ensemble(F_ + NA, 32 * 32)
        self.lp, self.lp_lag, self.lp_every, self.lp_k = int(lp), int(lp_lag), int(lp_every), int(lp_k)
        self.lp_head = mlp(F_ + NA, 1, z["units"], zero=True)
        self.deep = mlp(F_, DBIN, z["units"], zero=True)
        self.depth, self.depth_q = float(depth), float(depth_q)
        self.gproj = nn.Linear(DESC, F_)
        self.hands = Head(F_, NA, z["units"])
        self.hands.load_state_dict(self.actor.state_dict())
        self.hs, self.dgoal, self.hs_shuffle, self.wm_freeze = float(hs), int(dgoal), int(hs_shuffle), int(wm_freeze)
        self._snaps, self._oldwm, self.lp_pay, self._lp_last = [], None, float(lp_pay), np.full(n, -1, np.int64)
        self.anchor, self.actor_wait, self._parent_actor, self._u0, self.no_camera = float(anchor), int(actor_wait), None, None, int(no_camera)
        self.place_kind = place_kind
        if place_kind == "v2":
            from couch.agent.drives import Place2
            self.place = Place2()
        else:
            self.place = Place()
        self.twohot = TwoHot()
        self.register_buffer("ret_lo", torch.zeros(NS))
        self.register_buffer("ret_hi", torch.zeros(NS))
        self.register_buffer("int_m", torch.ones(()))
        self.register_buffer("a_std", torch.ones(()))
        self.register_buffer("dcent", torch.tensor(DCENT))
        self.register_buffer("place_rho", torch.zeros(()))
        self.register_buffer("lp_std", torch.zeros(()))
        self.register_buffer("dbins", torch.linspace(0.0, DSEC, DBIN))
        self.to(self.dev)
        self.make_opt()
        self.replay = Replay(cap, n, arrays) if learn else None
        self.stores = None
        self.rng, self.arng = np.random.default_rng(seed), np.random.default_rng([seed, 99])
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.steps, self.updates, self.online, self.stats, self.plan_stats = 0, 0, 0, {}, {}
        self.reset()

    def make_opt(self):
        wm = [p for m in (self.enc, self.rssm, self.dec, self.rew, self.reach) for p in m.parameters()]
        self.groups = {"wm": wm, "actor": list(self.actor.parameters()), "hands": list(self.hands.parameters()) + list(self.gproj.parameters()),
                       "critic": list(self.critic.parameters()) + list(self.outcome.parameters()), "ens": list(self.ens.parameters()),
                       "place": list(self.place.parameters()), "lp": list(self.lp_head.parameters()), "deep": list(self.deep.parameters())}
        self.opt = {"wm": torch.optim.Adam(wm, 1e-4, eps=1e-8), "actor": torch.optim.Adam(self.groups["actor"], self.lr, eps=1e-5), "hands": torch.optim.Adam(self.groups["hands"], 1e-4, eps=1e-5),
                    "critic": torch.optim.Adam(self.groups["critic"], self.lr, eps=1e-5), "ens": torch.optim.Adam(self.groups["ens"], 1e-4, eps=1e-8),
                    "place": torch.optim.Adam(self.groups["place"], 3e-4, eps=1e-8), "lp": torch.optim.Adam(self.groups["lp"], 3e-4, eps=1e-8),
                    "deep": torch.optim.Adam(self.groups["deep"], 3e-4, eps=1e-8)}
        self.clip = {"wm": 1000.0, "actor": 100.0, "hands": 100.0, "critic": 100.0, "ens": 100.0, "place": 100.0, "lp": 100.0, "deep": 100.0}

    def fresh_heads(self, seed=0):
        torch.manual_seed(seed)
        z = SIZES[self.size]
        self.rew = mlp(self.feat, BINS, z["units"], zero=True).to(self.dev)
        self.actor = Head(self.feat, NA, z["units"]).to(self.dev)
        with torch.no_grad():
            self.actor.net[-1].bias[STICK:] = -2.0
        self.critic = Head(self.feat, NS * BINS, z["units"], zero=True).to(self.dev)
        self.slow = copy.deepcopy(self.critic).requires_grad_(False)
        self.outcome = mlp(self.feat, BINS, z["units"], zero=True).to(self.dev)
        self.ret_lo.zero_()
        self.ret_hi.zero_()
        self.a_std.fill_(1.0)
        self.make_opt()

    def values(self, net, f, g, m):
        logits = net(f, g, m).float()
        return [self.twohot.mean(logits[..., k * BINS:(k + 1) * BINS]) for k in range(NS)]

    def value(self, f, g=None, m=None):
        g = torch.zeros_like(f) if g is None else g
        m = torch.zeros(f.shape[:-1], device=f.device) if m is None else m
        return self.values(self.critic, f, g, m)[0]

    def reset(self):
        self.h = torch.zeros(self.n, self.rssm.deter, device=self.dev)
        self.z = torch.zeros(self.n, 32 * 32, device=self.dev)
        self.gfeat = torch.zeros(self.n, self.feat, device=self.dev)
        self.gmask = torch.zeros(self.n, device=self.dev)
        self.gdesc = torch.zeros(self.n, DESC, device=self.dev)
        self.prev = np.zeros((self.n, 1 + NB), np.uint8)
        self.prev[:, 0] = 12
        self.held = np.zeros(self.n, bool)

    def amp(self):
        return torch.autocast("cuda", torch.bfloat16, enabled=self.dev.type == "cuda")

    def dist(self, f, g):
        return (self.reach(torch.cat([f, g], -1)).float().softmax(-1) * self.dcent).sum(-1)

    def phi(self, f, q=None):
        q = self.depth_q if q is None else q
        cdf = self.deep(f).float().softmax(-1).cumsum(-1)
        k = (cdf < q).sum(-1).clamp(max=DBIN - 1)
        hi = cdf.gather(-1, k.unsqueeze(-1)).squeeze(-1)
        lo = torch.where(k > 0, cdf.gather(-1, (k - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1), torch.zeros_like(hi))
        frac = ((q - lo) / (hi - lo).clamp(min=1e-6)).clamp(0.0, 1.0)
        return ((k.float() - 1.0 + frac).clamp(min=0.0) * (DSEC / (DBIN - 1))) / 60.0

    def depth_loss(self, f, el):
        ok = el >= 0
        if not ok.any():
            return torch.zeros((), device=self.dev), {}
        sec = (el[ok].float() * TICK_S).clamp(0.0, DSEC)
        pos = sec / DSEC * (DBIN - 1)
        lo = pos.floor().long().clamp(0, DBIN - 2)
        w = (pos - lo.float()).clamp(0.0, 1.0)
        lsm = self.deep(f[ok]).float().log_softmax(-1)
        loss = -((1 - w) * lsm.gather(-1, lo.unsqueeze(-1)).squeeze(-1) + w * lsm.gather(-1, (lo + 1).unsqueeze(-1)).squeeze(-1)).mean()
        with torch.no_grad():
            ph = self.phi(f[ok])
            cover = float((sec / 60.0 >= ph).float().mean())
        return loss, {"depth_loss": float(loss.detach()), "depth_phi_mean": float(ph.mean()), "depth_el_mean_min": float(sec.mean() / 60.0), "depth_cover": cover, "depth_rows": int(ok.sum())}

    def hindsight(self, feat, x, did, okA, boundary, n=1024, kmax=48):
        B, T = boundary.shape
        b = torch.randint(B, (n,), device=self.dev)
        k = torch.randint(1, kmax + 1, (n,), device=self.dev)
        t = BURN + (torch.rand(n, device=self.dev) * (T - 1 - BURN - k).clamp(min=1)).long()
        cut = boundary.float().cumsum(1)
        ok = (t + k < T) & okA[b, t.clamp(max=T - 2)]
        ok = ok & (cut[b, (t + k).clamp(max=T - 1)] == cut[b, t])
        b, t, k = b[ok], t[ok], k[ok]
        if not len(b):
            return torch.zeros((), device=self.dev), {}
        s, s1, gl = feat[b, t], feat[b, t + 1], feat[b, t + k]
        with torch.no_grad():
            adv = (self.dist(s, gl) - self.dist(s1, gl)).float() - 1.0
            w = torch.exp((adv / adv.abs().mean().clamp(min=0.1)).clamp(-3.0, 3.0)) * (0.98 ** k.float())
            w = w / w.mean()
        xb = x[b, t + k] if not self.hs_shuffle else x[torch.randint(B, (len(b),), device=self.dev), torch.randint(BURN, T, (len(b),), device=self.dev)]
        g = self.gproj(describe(xb))
        lp, _ = logp_ent(self.hands(s, g, torch.ones(len(b), device=self.dev)), did[b, t])
        loss = -(w * lp.float()).mean()
        return loss, {"hs_loss": float(loss.detach()), "hs_pairs": int(len(b)), "hs_adv": float(adv.mean())}

    @torch.no_grad()
    def phi_now(self):
        with self.amp():
            return self.phi(torch.cat([self.h, self.z], -1)).float().cpu().numpy()

    @torch.no_grad()
    def window_feat(self, x, a, f):
        with self.amp():
            h, z, _, _ = self.observe_seq(torch.as_tensor(x, device=self.dev), onehot(torch.as_tensor(a, device=self.dev)), torch.as_tensor(f, device=self.dev))
        return torch.cat([h[:, -1], z[:, -1]], -1).float()

    def set_goal(self, i, feat):
        self.gfeat[i], self.gmask[i] = feat, 1.0

    def clear_goal(self, i):
        self.gfeat[i], self.gmask[i] = 0.0, 0.0

    @torch.no_grad()
    def goal_dist(self):
        with self.amp():
            return self.dist(torch.cat([self.h, self.z], -1), self.gfeat).float().cpu().numpy()

    @torch.no_grad()
    def observe(self, x, r, first):
        first = np.asarray(first, bool)
        row = self.replay.add(x.cpu().numpy() if torch.is_tensor(x) else x, self.prev, np.asarray(r, np.float32), first, self.held) if self.learn else None
        m = torch.as_tensor(~first, device=self.dev, dtype=torch.float32)[:, None]
        a = onehot(torch.as_tensor(self.prev, device=self.dev)) * m
        with self.amp():
            h = self.rssm.step(self.h * m, self.z * m, a)
            self.z = self.rssm.sample(self.rssm.post(h, self.enc(torch.as_tensor(x, device=self.dev))))
        self.h = h
        self.steps += 1
        return row

    def set_goal_desc(self, desc, mask):
        self.gdesc.copy_(desc)
        self.gmask.copy_(torch.as_tensor(mask, device=self.dev, dtype=torch.float32))

    @torch.no_grad()
    def act(self):
        f, g, m = torch.cat([self.h, self.z], -1), self.gfeat, self.gmask
        with self.amp():
            if self.dgoal:
                zero = torch.zeros_like(m)
                logits = torch.where(m[:, None] > 0, self.hands(f, self.gproj(self.gdesc), m), self.actor(f, torch.zeros_like(f), zero))
                g, m = torch.zeros_like(f), zero
            else:
                logits = self.actor(f, g, m)
            a = self.nocam(sample(logits))
            if self.plan > 1:
                a = self.search(a, f, g, m)
        a = a.cpu().numpy().astype(np.uint8)
        keep = self.arng.random(self.n) < self.stick
        a[keep] = self.prev[keep]
        self.prev, self.held = a, keep
        return self.prev.copy()

    @torch.no_grad()
    def search(self, a, f, g, m):
        P, M, n, D = self.plan, self.plan_m, self.n, self.rssm.deter
        logits = self.actor(f.repeat_interleave(P, 0), g.repeat_interleave(P, 0), m.repeat_interleave(P, 0))
        cand = self.nocam(sample(logits)).view(n, P, -1)
        cand[:, 0] = a
        prior = logp_ent(logits, cand.view(n * P, -1))[0].float().view(n, P)
        initial = cand.view(n * P, -1).repeat_interleave(M, 0)
        rep = lambda x: x.repeat_interleave(P * M, 0)
        gg, mm = rep(g), rep(m)
        feats, acts, _ = self.imagine(rep(f), gg, mm, initial, self.plan_h, initial)
        target = gg.unsqueeze(0).expand(len(feats), -1, -1)
        d = self.dist(feats, target)
        unc = self.ens.disag(torch.cat([feats[:-1], onehot(acts)], -1)) / self.int_m.clamp(min=1e-8)
        reward = self.twohot.mean(self.rew(feats[1:])).float() + mm[None] * (d[:-1] - d[1:]) / 8.0 - self.kappa * unc
        discount = self.gamma ** torch.arange(self.plan_h, device=self.dev, dtype=torch.float32)
        ret = (discount[:, None] * reward).sum(0)
        fk, disc = feats[-1], self.gamma ** self.plan_h
        _, _, vg = self.values(self.critic, fk, gg, mm)
        lo = self.outcome(fk)
        ve = self.twohot.quantile(lo, self.plan_q) if self.plan_q > 0 else self.twohot.mean(lo)
        ret = (ret + disc * (ve + mm * vg)).view(n, P, M).mean(-1) + self.plan_prior * prior
        best = ret.argmax(1)
        best = torch.where(torch.rand(n, device=self.dev) < self.explore, torch.zeros_like(best), best)
        self.plan_stats = {"plan_gain": float((ret.max(1).values - ret[:, 0]).mean()), "plan_spread": float(ret.std(1).mean()),
                           "plan_distinct": float((cand[:, :, 0].unsqueeze(2) != cand[:, :, 0].unsqueeze(1)).float().mean())}
        return cand[torch.arange(n, device=self.dev), best]

    def due(self):
        if not self.learn or self.replay.t * self.n < self.warm or not self.replay.ready(self.T):
            return 0
        fresh = 1.0 - (self.old if self.stores is not None else 0.0)
        want = self.replay.t * self.n * self.ratio / (self.B * self.T * fresh)
        return max(0, int(want) - self.online)

    def batch(self):
        if self.stores is None:
            return self.replay.sample(self.rng, self.B, self.T)
        if self.replay is None or not self.replay.ready(self.T) or self.replay.t * self.n < self.warm:
            return self.stores.sample(self.rng, self.B, self.T)
        k = int(round(self.B * self.old))
        a, b = self.stores.sample(self.rng, k, self.T), self.replay.sample(self.rng, self.B - k, self.T, self.stores.focus, self.shuffle, BACK)
        return tuple(np.concatenate([x, y]) for x, y in zip(a, b))

    @staticmethod
    def window_returns(r, f, tail=8):
        G = mc_returns(np.asarray(r, np.float32).T, np.asarray(f, bool).T, tail=0).T.copy()
        G[:, -tail:] = np.nan
        return G

    def step_opt(self, name, loss):
        self.opt[name].zero_grad(set_to_none=True)
        loss.backward()
        g = nn.utils.clip_grad_norm_(self.groups[name], self.clip[name])
        self.opt[name].step()
        return g

    def observe_seq(self, x, a, f):
        B, T = f.shape
        e = self.enc(x)
        h = torch.zeros(B, self.rssm.deter, device=self.dev)
        z = torch.zeros(B, 32 * 32, device=self.dev)
        hs, zs, posts, priors = [], [], [], []
        for t in range(T):
            m = (~f[:, t]).float()[:, None]
            h = self.rssm.step(h * m, z * m, a[:, t] * m)
            prior, post = self.rssm.prior(h), self.rssm.post(h, e[:, t])
            z = self.rssm.sample(post)
            hs.append(h)
            zs.append(z)
            posts.append(post)
            priors.append(prior)
        return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(posts, 1), torch.stack(priors, 1)

    def contrast(self, h, z, post, a, f, k=8, n=256, M=4):
        B, T = f.shape
        bi = torch.randint(B, (n,), device=self.dev)
        ti = torch.randint(0, T - k, (n,), device=self.dev)
        fc = torch.cat([torch.zeros(B, 1, device=self.dev), f.float().cumsum(1)], 1)
        ok = (fc[bi, ti + k + 1] - fc[bi, ti + 1]) == 0
        acts = a[bi[:, None], ti[:, None] + 1 + torch.arange(k, device=self.dev)]
        tgt = post[bi, ti + k].detach()
        lls = []
        for j in range(M + 1):
            A = acts if j == 0 else acts[torch.randperm(n, device=self.dev)]
            hh, zz = h[bi, ti].detach(), z[bi, ti].detach()
            for s in range(k):
                hh = self.rssm.step(hh, zz, A[:, s])
                p = self.rssm.prior(hh)
                zz = self.rssm.sample(p)
            lls.append((tgt * p.log()).sum((-2, -1)))
        L = torch.stack(lls, 1)[ok]
        if not len(L):
            return torch.zeros((), device=self.dev), 0.0
        loss = F.cross_entropy(L, torch.zeros(len(L), dtype=torch.long, device=self.dev))
        return loss, float((L.argmax(1) == 0).float().mean())

    def visual_contrast(self, h, z, x, a, f, k=8, n=64, M=4, shuffle=False):
        B, T = f.shape
        if T <= k:
            raise ValueError("visual contrast needs observations beyond its horizon")
        bi = torch.randint(B, (n,), device=self.dev)
        ti = torch.randint(min(BURN, T - k - 1), T - k, (n,), device=self.dev)
        fc = f.float().cumsum(1)
        ok = (fc[bi, ti + k] - fc[bi, ti]) == 0
        if not ok.any():
            return h.sum() * 0, 0.0, 0.0
        bi, ti = bi[ok], ti[ok]
        n = len(bi)
        acts = a[bi[:, None], ti[:, None] + 1 + torch.arange(k, device=self.dev)]
        if shuffle:
            acts = acts[torch.randperm(n, device=self.dev)]
        candidates = torch.stack([acts] + [acts[torch.randperm(n, device=self.dev)] for _ in range(M)])
        hh, zz = h[bi, ti].detach().repeat(M + 1, 1), z[bi, ti].detach().repeat(M + 1, 1)
        for s in range(k):
            hh = self.rssm.step(hh, zz, candidates[:, :, s].flatten(0, 1))
            p = self.rssm.prior(hh)
            u = torch.rand(n, self.rssm.stoch, 1, device=self.dev).repeat(M + 1, 1, 1)
            zz = self.rssm.sample(p, u)
        pred = self.dec(torch.cat([hh, zz], -1)).float().reshape(M + 1, n, *GRID, K)
        target = tokens(x[bi, ti + k]).detach()
        error = (pred - target[None]).square().sum((-3, -2, -1)) / K
        loss = F.cross_entropy(-error.T, torch.zeros(n, dtype=torch.long, device=self.dev)) + error[0].mean()
        equal = (error == error.min(0).values[None]).float()
        acc = (equal[0] / equal.sum(0)).mean()
        return loss, float(acc.detach()), float(error[0].mean().detach())

    def reach_loss(self, feat, f, n=512, neg=128):
        B, T = f.shape
        bi = torch.randint(B, (n,), device=self.dev)
        t1 = torch.randint(0, T, (n,), device=self.dev)
        t2 = (t1 + (torch.rand(n, device=self.dev) * (T - t1)).long()).clamp(max=T - 1)
        fc = f.float().cumsum(1)
        cut = (fc[bi, t2] - fc[bi, t1]) > 0
        y = torch.where(cut, torch.full_like(t1, len(DCENT) - 1), dclass(t2 - t1))
        bj = (bi + torch.randint(1, max(B, 2), (n,), device=self.dev)) % B
        ni = torch.randint(0, n, (neg,), device=self.dev)
        s = torch.cat([feat[bi, t1], feat[bi[ni], t1[ni]]])
        g = torch.cat([feat[bi, t2], feat[bj[ni], torch.randint(0, T, (neg,), device=self.dev)]])
        y = torch.cat([y, torch.full((neg,), len(DCENT) - 1, device=self.dev, dtype=torch.long)])
        logits = self.reach(torch.cat([s, g], -1)).float()
        return F.cross_entropy(logits, y), float((logits.argmax(-1) == y).float().mean())

    def shuffled(self, r):
        return r.flatten()[torch.randperm(r.numel(), generator=self.gen).to(r.device)].reshape(r.shape)

    def prefill(self, size=131072):
        st, rng = self.stores, np.random.default_rng([7, 11])
        j = rng.choice(len(st.items), size, p=st.w)
        rv, gv = np.zeros(size, np.float32), np.zeros(size, np.float32)
        for k, it in enumerate(st.items):
            m = j == k
            rows, cols = rng.integers(0, it["R"], m.sum()), rng.integers(0, it["n"], m.sum())
            rv[m], gv[m] = it["r"][rows, cols], it["G"][rows, cols]
        gv = gv[np.isfinite(gv)]
        self.pool = [torch.as_tensor(rv, device=self.dev), size, 0]
        self.gpool = [torch.as_tensor(np.resize(gv, size), device=self.dev), size, 0]

    def pooled(self, r, size=131072, name="pool"):
        if not hasattr(self, name):
            setattr(self, name, [torch.zeros(size, device=r.device), 0, 0])
        P = getattr(self, name)
        ok = torch.isfinite(r)
        v = r[ok].flatten()
        k = (P[2] + torch.arange(len(v), device=r.device)) % size
        P[0][k] = v
        P[2], P[1] = (P[2] + len(v)) % size, min(size, P[1] + len(v))
        if P[1] == 0:
            return r
        out = P[0][torch.randint(P[1], r.shape, generator=self.gen).to(r.device)]
        return torch.where(ok, out, r)

    def train_step(self, batch=None, log=True):
        batch = batch if batch is not None else self.batch()
        x, a, r, f = batch[:4]
        G = batch[4] if len(batch) > 4 else self.window_returns(r, f)
        fresh = ~torch.as_tensor(batch[5] if len(batch) > 5 else np.zeros_like(f), device=self.dev)[:, 1:]
        previous = torch.as_tensor(a, device=self.dev).float()
        did = previous[:, 1:]
        x = torch.as_tensor(x, device=self.dev)
        a = onehot(torch.as_tensor(a, device=self.dev))
        r = torch.as_tensor(r, device=self.dev, dtype=torch.float32)
        f = torch.as_tensor(f, device=self.dev, dtype=torch.bool)
        el = torch.as_tensor(batch[6], device=self.dev) if len(batch) > 6 else None
        boundary = f | (torch.as_tensor(batch[7], device=self.dev, dtype=torch.bool) if len(batch) > 7 else (r < 0))
        G = torch.as_tensor(G, device=self.dev, dtype=torch.float32)
        if self.shuffle:
            r = self.pooled(r)
            G = self.pooled(G, name="gpool")
        with self.amp(), torch.set_grad_enabled(not self.wm_freeze):
            h, z, post, prior = self.observe_seq(x, a, f)
            feat = torch.cat([h, z], -1)
            rec = ((self.dec(feat).float() - tokens(x)) ** 2).sum((-3, -2, -1)) / K
            rew = self.twohot.loss(self.rew(feat), r)
            dyn, rep = kl(post.detach(), prior), kl(post, prior.detach())
            con_mse = 0.0
            if self.contrast_w and self.contrast_mode != "legacy":
                con, con_acc, con_mse = self.visual_contrast(h, z, x, a, f, shuffle=self.contrast_mode == "visual_shuffled")
            else:
                con, con_acc = self.contrast(h, z, post, a, f) if self.contrast_w else (torch.zeros((), device=self.dev), 0.0)
            rch, rch_acc = self.reach_loss(feat.detach().float(), boundary)
            wm = (rec + rew + 0.5 * dyn.clamp(min=1.0) + 0.1 * rep.clamp(min=1.0)).mean() + self.contrast_w * con + rch
        g_wm = self.step_opt("wm", wm) if not self.wm_freeze else torch.zeros(())
        feat = feat.detach().float()
        ok = ~f[:, 1:]
        with self.amp():
            pred = self.ens(torch.cat([feat[:, :-1], a[:, 1:]], -1)[ok])
            ens = ((pred.float() - post.detach().flatten(-2)[:, 1:][ok].float().unsqueeze(0)) ** 2).mean()
        g_ens = self.step_opt("ens", ens)
        pstats = self.place_step(x, f, previous) if self.place_w else {}
        if self.depth and el is not None:
            el = el.clone()
            el[:, :BURN] = -1
            with self.amp():
                dl, dstats = self.depth_loss(feat, el)
            if dstats:
                pstats = pstats | dstats | {"g_deep": float(self.step_opt("deep", dl))}
        if self.lp:
            pstats = pstats | self.lp_step()
        B, T = f.shape
        later = (torch.arange(T, device=self.dev)[None] + torch.randint(4, 49, (B, T), device=self.dev)).clamp(max=T - 1)
        gfeat = feat[torch.arange(B, device=self.dev)[:, None], later]
        crossed = boundary.long().cumsum(1)
        safe_goal = crossed.gather(1, later) == crossed
        gm = ((torch.rand(B, T, device=self.dev) < self.goal_p) & (later > torch.arange(T, device=self.dev)[None]) & safe_goal).float()
        ok = torch.isfinite(G)
        ok[:, :BURN] = False
        with torch.no_grad(), self.amp():
            v_slow = self.values(self.slow, feat, torch.zeros_like(feat), torch.zeros(B, T, device=self.dev))[0].float()
        okA = ~f[:, 1:]
        okA[:, :BURN] = False
        okA = okA & fresh
        if self.hs:
            with self.amp():
                hl, hst = self.hindsight(feat, x, did, okA, boundary)
            if hst:
                pstats = pstats | hst | {"g_hands": float(self.step_opt("hands", self.hs * hl))}
        ac = self.ac_step(feat.flatten(0, 1), gfeat.flatten(0, 1), gm.flatten(), log, real=(feat, torch.nan_to_num(G), ok, okA, did, v_slow), previous=previous.flatten(0, 1))
        with torch.no_grad():
            for s, c in zip(self.slow.parameters(), self.critic.parameters()):
                s.mul_(0.98).add_(c, alpha=0.02)
        self.updates += 1
        if log:
            self.stats = {"rec": float(rec.mean().detach()), "rew": float(rew.mean().detach()), "dyn": float(dyn.mean().detach()), "rep": float(rep.mean().detach()), "ens": float(ens.detach()),
                          "contrast": float(con.detach()), "contrast_acc": con_acc, "visual_future_error": con_mse, "reach": float(rch.detach()), "reach_acc": rch_acc,
                          "g_wm": float(g_wm), "g_ens": float(g_ens), "r_batch_sum": float(r.sum()), "r_pos": int((r > 0).sum()), "r_neg": int((r < 0).sum()),
                          "G_rows": int(ok.sum()), "G_mean": float(G[ok].mean()) if ok.any() else 0.0, "G_max": float(G[ok].max()) if ok.any() else 0.0,
                          "V_real": float(v_slow[ok].mean()) if ok.any() else 0.0, "goal_boundary_rejected": int((~safe_goal).sum()), **pstats, **ac}
        return self.stats

    def nocam(self, a):
        if self.no_camera:
            a = a.clone()
            a[..., 4:8] = 0
        return a

    def wm_parts(self):
        return {"enc": self.enc, "rssm": self.rssm, "dec": self.dec}

    def lp_seed(self, path):
        sd = torch.load(path, map_location=self.dev, weights_only=False)["model"]
        snap = {n: {k[len(n) + 1:]: v for k, v in sd.items() if k.startswith(n + ".")} for n in self.wm_parts()}
        self._snaps = [(self.updates - self.lp_lag, snap)]

    def set_parent(self):
        self._parent_actor = copy.deepcopy(self.actor).requires_grad_(False)

    def seq_with(self, parts, x, a, f):
        B, T = f.shape
        e = parts["enc"](x)
        h = torch.zeros(B, self.rssm.deter, device=self.dev)
        z = torch.zeros(B, 32 * 32, device=self.dev)
        hs, zs = [], []
        for t in range(T):
            m = (~f[:, t]).float()[:, None]
            h = parts["rssm"].step(h * m, z * m, a[:, t] * m)
            z = parts["rssm"].sample(parts["rssm"].post(h, e[:, t]))
            hs.append(h)
            zs.append(z)
        return torch.stack(hs, 1), torch.stack(zs, 1)

    @torch.no_grad()
    def lp_error(self, parts, h, z, x, A, bi, ti, k, u):
        hh, zz = h[bi, ti], z[bi, ti]
        for s in range(1, k + 1):
            hh = parts["rssm"].step(hh, zz, A[bi, ti + s])
            zz = parts["rssm"].sample(parts["rssm"].prior(hh), u[s - 1])
        return ((parts["dec"](torch.cat([hh, zz], -1)).float() - tokens(x[bi, ti + k]).float()) ** 2).mean((-3, -2, -1))

    def lp_step(self, B=8, W=48, burn=16):
        rp, k = self.replay, self.lp_k
        if rp is None or rp.t < W + 2:
            return {}
        if not self._snaps or self.updates - self._snaps[-1][0] >= self.lp_every:
            self._snaps.append((self.updates, copy.deepcopy({n: m.state_dict() for n, m in self.wm_parts().items()})))
        old = [j for j, (u, _) in enumerate(self._snaps) if self.updates - u >= self.lp_lag]
        if not old:
            return {"lp_ready": 0.0}
        self._snaps = self._snaps[old[-1]:]
        if self._oldwm is None:
            self._oldwm = {n: copy.deepcopy(m).requires_grad_(False) for n, m in self.wm_parts().items()}
        for n, m in self._oldwm.items():
            m.load_state_dict(self._snaps[0][1][n])
        e = rp.t - 1
        pick = [(int(i), rp.window(e, int(i), W)) for i in self.rng.choice(rp.n, size=min(B, rp.n), replace=False)]
        ids = np.array([i for i, w in pick if w is not None])
        W_ = [w for _, w in pick if w is not None]
        if not W_:
            return {}
        x, a, f = (torch.as_tensor(np.stack([w[q] for w in W_]), device=self.dev) for q in range(3))
        A = onehot(a)
        P = W - burn - k
        bi = torch.arange(len(W_), device=self.dev).repeat_interleave(P)
        ti = torch.arange(burn, burn + P, device=self.dev).repeat(len(W_))
        fc = f.float().cumsum(1)
        ok = (fc[bi, ti + k] - fc[bi, ti - burn]) == 0
        u = torch.rand(k, len(bi), self.rssm.stoch, 1, device=self.dev)
        with torch.no_grad(), self.amp():
            h, z = self.seq_with(self.wm_parts(), x, A, f)
            ho, zo = self.seq_with(self._oldwm, x, A, f)
            lp = self.lp_error(self._oldwm, ho, zo, x, A, bi, ti, k, u) - self.lp_error(self.wm_parts(), h, z, x, A, bi, ti, k, u)
            feat = torch.cat([h[bi, ti], z[bi, ti]], -1).float()
            act = A[bi, ti + 1].float()
        rows = (e - W + 1 + ti).cpu().numpy()
        bodies = ids[bi.cpu().numpy()]
        okn = ok.cpu().numpy()
        camc = a[..., 4:8].bool().any(-1).float().cumsum(1)
        cam = ((camc[bi, ti + k] - camc[bi, ti]) > 0)[ok]
        lp, feat, act = lp[ok].float(), feat[ok], act[ok]
        if len(lp) < 8:
            return {"lp_ready": 1.0, "lp_rows": float(len(lp))}
        sd = lp.std().clamp(min=1e-8)
        self.lp_std.copy_(sd if float(self.lp_std) <= 0 else 0.99 * self.lp_std + 0.01 * sd)
        tgt = torch.where(cam, torch.zeros_like(lp), (lp / self.lp_std.clamp(min=1e-8)).clamp(-5.0, 5.0))
        written = 0
        if self.lp_pay > 0:
            v = (self.lp_pay * tgt.clamp(0.0, 3.0)).cpu().numpy()
            for (r_, i_), v_ in zip(zip(rows[okn], bodies[okn]), v):
                if r_ > self._lp_last[i_] and v_ > 0:
                    written += int(rp.reward(int(r_), int(i_), float(v_)))
            for i_ in np.unique(bodies[okn]):
                self._lp_last[i_] = max(self._lp_last[i_], int(rows[okn][bodies[okn] == i_].max()))
        if self.shuffle:
            tgt = self.pooled(tgt, name="lppool")
        with self.amp():
            pred = self.lp_head(torch.cat([feat, act], -1)).float().squeeze(-1)
            loss = ((pred - tgt) ** 2).mean()
        g = self.step_opt("lp", loss)
        with torch.no_grad():
            c = torch.nan_to_num(torch.corrcoef(torch.stack([pred.detach(), tgt]))[0, 1])
        return {"lp_ready": 1.0, "lp_rows": float(len(lp)), "lp_raw_mean": float(lp.mean()), "lp_raw_pos": float((lp > 0).float().mean()), "lp_std": float(self.lp_std),
                "lp_loss": float(loss.detach()), "lp_pred_mean": float(pred.detach().mean()), "lp_pred_corr": float(c), "lp_lag_updates": float(self.updates - self._snaps[0][0]), "g_lp": float(g), "lp_written": float(written), "lp_cam_share": float(cam.float().mean())}

    def place_step(self, x, f, previous=None):
        with self.amp():
            if self.place_kind == "v2":
                from couch.agent.drives import place_loss2
                loss, q, st = place_loss2(self.place, x, f, previous.long())
            else:
                loss, q, st = place_loss(self.place, x, f)
        g = self.step_opt("place", self.place_w * loss)
        if q is not None:
            with torch.no_grad():
                self.place_rho.copy_(q if float(self.place_rho) <= 0 else 0.98 * self.place_rho + 0.02 * q)
        return st | {"g_place": float(g), "place_rho": float(self.place_rho)}

    @torch.no_grad()
    def imagine(self, f0, g, m, previous, horizon=None, initial=None):
        D = self.rssm.deter
        h, z, a = f0[:, :D], f0[:, D:], previous
        hs, zs, acts, decisions = [h], [z], [], []
        for t in range(self.Hz if horizon is None else horizon):
            proposal = self.nocam(sample(self.actor(torch.cat([h, z], -1), g, m)))
            fresh = torch.ones(len(f0), dtype=torch.bool, device=self.dev)
            if self.imagine_hold and self.stick:
                fresh = torch.rand(len(f0), device=self.dev) >= self.stick
            if t == 0 and initial is not None:
                proposal, fresh = initial, torch.ones_like(fresh)
            a = torch.where(fresh[:, None], proposal, a)
            h = self.rssm.step(h, z, onehot(a))
            z = self.rssm.sample(self.rssm.prior(h))
            hs.append(h)
            zs.append(z)
            acts.append(a)
            decisions.append(fresh)
        return torch.cat([torch.stack(hs), torch.stack(zs)], -1).float(), torch.stack(acts), torch.stack(decisions)

    def ac_step(self, f0, g, m, log=True, real=None, previous=None, extra=None):
        gam, D = self.gamma, self.rssm.deter
        if previous is None:
            if self.imagine_hold and self.stick:
                raise ValueError("held-action imagination needs the preceding executed pad")
            previous = torch.zeros(len(f0), 1 + NB, device=self.dev)
            previous[:, 0] = 12
        with torch.no_grad(), self.amp():
            feats, acts, decisions = self.imagine(f0, g, m, previous)
            G, Mk = g.unsqueeze(0).expand(len(feats), -1, -1), m.unsqueeze(0).expand(len(feats), -1)
            r_ext = self.twohot.mean(self.rew(feats[1:])).float()
            if self.shuffle:
                r_ext = self.shuffled(r_ext)
            if self.lp:
                r_int = self.lp_head(torch.cat([feats[:-1], onehot(acts)], -1)).float().squeeze(-1)
            else:
                r_int = self.ens.disag(torch.cat([feats[:-1], onehot(acts)], -1)).float()
                self.int_m.mul_(0.99).add_(0.01 * r_int.mean())
                r_int = r_int / self.int_m.clamp(min=1e-8)
            d = self.dist(feats, G).float()
            r_goal = Mk[1:] * (d[:-1] - d[1:]) / 8.0
            slow = self.values(self.slow, feats, G, Mk)
            slow[0] = self.twohot.mean(self.outcome(feats)).float()
            rets = [lambda_return(rr, vs, gam, self.lam) for rr, vs in zip((r_ext, r_int, r_goal), slow)]
            vals = self.values(self.critic, feats[:-1], G[:-1], Mk[:-1])
            vals[0] = slow[0][:-1]
            q = torch.stack([torch.quantile(x.flatten()[:65536], torch.tensor([0.05, 0.95], device=self.dev)) for x in rets])
            self.ret_lo.mul_(0.99).add_(0.01 * q[:, 0])
            self.ret_hi.mul_(0.99).add_(0.01 * q[:, 1])
            S = (self.ret_hi - self.ret_lo).clamp(min=1.0)
            advs = [(R - v) / S[k] for k, (R, v) in enumerate(zip(rets, vals))]
            adv = advs[0] + self.beta * advs[1] + Mk[:-1] * advs[2]
            w = gam ** torch.arange(self.Hz, device=self.dev, dtype=torch.float32)[:, None]
        sil, mc, sil_pos, sil_w = torch.zeros((), device=self.dev), torch.zeros((), device=self.dev), 0.0, 0.0
        with self.amp():
            lp, ent = logp_ent(self.actor(feats[:-1], G[:-1], Mk[:-1]), acts)
            actor = -(w * decisions * (lp * adv + self.eta * ent)).sum() / decisions.sum().clamp(min=1)
            if real is not None and self.sil:
                fe, Gr, ok, okA, did, vs = real
                okS = ok[:, :-1] & okA
                wt = ((Gr[:, :-1] - vs[:, :-1]).clamp(0.0, 2.0) * (Gr[:, :-1] > 0) * okS).detach()
                if okS.any() and wt.sum() > 0:
                    lpr, _ = logp_ent(self.actor(fe[:, :-1], torch.zeros_like(fe[:, :-1]), torch.zeros(fe.shape[0], fe.shape[1] - 1, device=self.dev)), did)
                    sil = -(wt * lpr).sum() / wt.sum().clamp(min=1.0)
                    actor = actor + self.sil * sil
                    sil_pos, sil_w = float((wt > 0).sum() / okS.sum()), float(wt.sum() / okS.sum())
            anchor_kl = torch.zeros((), device=self.dev)
            if real is not None and self.anchor > 0 and self._parent_actor is not None:
                fe, okA = real[0], real[3]
                g0, m0 = torch.zeros_like(fe[:, :-1]), torch.zeros(fe.shape[0], fe.shape[1] - 1, device=self.dev)
                with torch.no_grad():
                    pp, bp = policy(self._parent_actor(fe[:, :-1], g0, m0))
                pc, bc = policy(self.actor(fe[:, :-1], g0, m0))
                kls = (pp * (pp.log() - pc.log())).sum(-1) + (bp * (bp.log() - bc.log()) + (1 - bp) * ((1 - bp).log() - (1 - bc).log())).sum(-1)
                anchor_kl = (kls * okA).sum() / okA.sum().clamp(min=1)
                actor = actor + self.anchor * anchor_kl
        if extra is not None:
            actor = actor + extra
        if self._u0 is None:
            self._u0 = self.updates
        waiting = self.updates - self._u0 < self.actor_wait
        g_a = self.step_opt("actor", actor) if not waiting else torch.zeros(())
        with self.amp():
            cl = self.critic(feats[:-1], G[:-1], Mk[:-1]).float()
            critic = 0.0
            for k in range(NS):
                c = cl[..., k * BINS:(k + 1) * BINS]
                critic = critic + (w * (self.twohot.loss(c, rets[k]) + self.twohot.loss(c, slow[k][:-1]))).mean()
            if real is not None and self.mc:
                fe, Gr, ok = real[:3]
                if ok.any():
                    cr = self.critic(fe, torch.zeros_like(fe), torch.zeros(fe.shape[:-1], device=self.dev)).float()[..., :BINS]
                    mc = self.twohot.loss(cr[ok], Gr[ok]).mean()
                    critic = critic + self.mc * (mc + self.twohot.loss(self.outcome(fe[ok]).float(), Gr[ok]).mean())
        g_c = self.step_opt("critic", critic)
        if not log:
            return {}
        gm = m.bool()
        return {"actor": float(actor.detach()), "critic": float(critic.detach()), "ent": float(ent.mean().detach()), "adv_abs": float(adv.abs().mean()),
                "adv_ext_abs": float(advs[0].abs().mean()), "adv_int_abs": float(advs[1].abs().mean()), "ret_ext": float(rets[0].mean()), "ret_int": float(rets[1].mean()),
                "r_ext": float(r_ext.mean()), "r_ext_min": float(r_ext.min()), "r_ext_max": float(r_ext.max()), "int_m": float(self.int_m),
                "r_goal": float(r_goal.sum(0)[gm].mean()) if gm.any() else 0.0, "goal_d_start": float(d[0][gm].mean()) if gm.any() else 0.0,
                "goal_d_end": float(d[-1][gm].mean()) if gm.any() else 0.0, "S_ext": float(S[0]), "S_int": float(S[1]), "S_goal": float(S[2]),
                "g_actor": float(g_a), "g_critic": float(g_c), "sil": float(sil.detach()), "sil_pos": sil_pos, "sil_w": sil_w, "mc": float(mc.detach()),
                "imagined_decision_share": float(decisions.float().mean()), "anchor_kl": float(anchor_kl.detach()), "actor_waiting": float(waiting)}

    def train(self, budget=None):
        k = self.due() if budget is None else min(budget, self.due())
        for j in range(k):
            self.train_step(log=j == k - 1)
            self.online += 1
        return k

    def state(self):
        return {"model": self.state_dict(), "opt": {k: o.state_dict() for k, o in self.opt.items()}, "steps": self.steps, "updates": self.updates, "online": self.online,
                "rng": self.rng.bit_generator.state, "arng": self.arng.bit_generator.state, "gen": self.gen.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "cfg": {"n": self.n, "shuffle": self.shuffle, "beta": self.beta, "ratio": self.ratio, "size": self.size, "B": self.B, "T": self.T, "Hz": self.Hz, "old": self.old,
                        "gamma": self.gamma, "lam": self.lam, "eta": self.eta, "warm": self.warm, "contrast": self.contrast_w, "contrast_mode": self.contrast_mode, "goal_p": self.goal_p, "plan": self.plan,
                        "plan_h": self.plan_h, "explore": self.explore, "kappa": self.kappa, "mc": self.mc, "sil": self.sil, "stick": self.stick, "lr": self.lr, "plan_q": self.plan_q, "plan_prior": self.plan_prior, "plan_m": self.plan_m, "place": self.place_w, "place_kind": self.place_kind, "lp": self.lp, "lp_lag": self.lp_lag, "lp_every": self.lp_every, "lp_k": self.lp_k, "lp_pay": self.lp_pay, "anchor": self.anchor, "actor_wait": self.actor_wait, "no_camera": self.no_camera, "imagine_hold": self.imagine_hold, "depth": self.depth, "depth_q": self.depth_q, "hs": self.hs, "dgoal": self.dgoal, "hs_shuffle": self.hs_shuffle, "wm_freeze": self.wm_freeze, "cap": None if self.replay is None else self.replay.c * self.n},
                "replay_t": None if self.replay is None else self.replay.t}

    def save(self, path, replay=False, replay_reference=None):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        state = self.state()
        if replay_reference is not None:
            state["replay_reference"] = str(Path(replay_reference).resolve())
        torch.save(state, tmp)
        tmp.replace(path)
        if replay and self.replay is not None:
            self.replay.save(path.with_name(path.stem + "_replay.npz"))

    def restore(self, path, replay=True, opt=True):
        s = torch.load(path, map_location=self.dev, weights_only=False)
        sd, legacy = adapt(s["model"], self.state_dict())
        self.load_state_dict(sd)
        if not any(k.startswith("hands.") for k in s["model"]):
            self.hands.load_state_dict(self.actor.state_dict())
        if opt and self.learn and not legacy:
            pk = s.get("cfg", {}).get("place_kind", "v1")
            for k, o in self.opt.items():
                if k in s["opt"] and not (k == "place" and pk != self.place_kind):
                    try:
                        o.load_state_dict(s["opt"][k])
                    except (ValueError, KeyError):
                        pass
        self.steps, self.updates, self.online = s["steps"], s["updates"], s.get("online", 0)
        self.rng.bit_generator.state = s["rng"]
        if "arng" in s:
            self.arng.bit_generator.state = s["arng"]
        self.gen.set_state(s["gen"].cpu())
        torch.set_rng_state(s["torch"].cpu())
        if s.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
        rp = Path(path).with_name(Path(path).stem + "_replay.npz")
        if not rp.exists() and s.get("replay_reference"):
            rp = Path(s["replay_reference"])
            if replay and self.replay is not None and not rp.is_file():
                raise FileNotFoundError(f"continuation replay is missing: {rp}")
        if replay and self.replay is not None and rp.exists():
            self.replay.load(rp)
            if s.get("replay_reference") and self.replay.t != s["replay_t"]:
                raise ValueError("referenced replay does not match the saved learner")
        return s


def adapt(sd, ref):
    out, legacy = {k: v for k, v in sd.items() if k in ref}, False
    for k, v in sd.items():
        if k in ref and ref[k].shape != v.shape and k.startswith("place."):
            out[k] = ref[k]
            continue
        if k in ref and ref[k].shape != v.shape:
            w = torch.zeros_like(ref[k])
            if k.startswith(("critic.net.", "slow.net.")) and v.shape[0] == BINS and w.shape[0] == NS * BINS:
                w[:BINS] = v
            elif k in ("ret_lo", "ret_hi") and v.dim() == 0:
                w[0] = v
            else:
                raise ValueError(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(w.shape)}")
            out[k], legacy = w, True
    for k in ref:
        if k not in out:
            out[k] = ref[k]
            legacy = legacy or not k.startswith(("place.", "place_rho", "lp_head.", "lp_std", "deep.", "dbins", "gproj.", "hands."))
    return out, legacy


def load(path, n, device="cuda", learn=True, replay=True, **kw):
    cfg = torch.load(path, map_location="cpu", weights_only=False)["cfg"] if path and Path(path).exists() else {}
    keep = {k: cfg[k] for k in ("beta", "size", "shuffle", "contrast", "contrast_mode", "goal_p", "plan", "plan_h", "explore", "kappa", "mc", "sil", "stick", "lr", "plan_q", "plan_prior", "plan_m", "place", "place_kind", "lp", "lp_lag", "lp_every", "lp_k", "lp_pay", "anchor", "actor_wait", "no_camera", "imagine_hold", "gamma", "lam", "eta", "warm", "old", "ratio", "cap", "depth", "depth_q", "hs", "dgoal", "hs_shuffle", "wm_freeze") if cfg.get(k) is not None}
    keep.update({new: cfg[old] for old, new in (("B", "batch"), ("T", "seq"), ("Hz", "horizon")) if old in cfg})
    agent = Squirrel(n, device, learn=learn, **(keep | {k: v for k, v in kw.items() if v is not None}))
    if path and Path(path).exists():
        agent.restore(path, replay=replay and learn and cfg.get("n") == n, opt=learn)
        if agent.lp and not cfg.get("lp"):
            with torch.no_grad():
                for head in (agent.critic, agent.slow):
                    head.net[-1].weight[BINS:2 * BINS].zero_()
                    head.net[-1].bias[BINS:2 * BINS].zero_()
                agent.ret_lo[1], agent.ret_hi[1] = 0.0, 0.0
    return agent
