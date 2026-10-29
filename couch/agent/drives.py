import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.squirrel import GRID, K, PD, ChNorm, tokens

NEUTRAL, CAM = 12, slice(4, 8)


class Place2(nn.Module):
    def __init__(self, c1=96, c2=128, units=256):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(K, c1, 3, 1, 1, bias=False), ChNorm(c1), nn.SiLU(), nn.Conv2d(c1, c2, 3, 1, 1, bias=False), ChNorm(c2), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(2 * c2 * GRID[0], units, bias=False), nn.LayerNorm(units), nn.SiLU(), nn.Linear(units, PD))

    def forward(self, x):
        s = x.shape[:-3]
        y = self.net(tokens(x).reshape(-1, *GRID, K).permute(0, 3, 1, 2))
        y = torch.cat([y.mean(3), y.amax(3)], 1).flatten(1)
        return F.normalize(self.head(y).float(), dim=-1).reshape(*s, PD)


def still(a):
    a = torch.as_tensor(a)
    return (a[..., 0] == NEUTRAL) & ~a[..., 1:4].bool().any(-1)


def place_loss2(place, x, f, a, n=512, kmax=20, lag=10, tau=0.1, settle=3):
    B, T = f.shape
    dev = f.device
    phi = place(x)
    fc = f.float().cumsum(1)
    bi = torch.randint(B, (n,), device=dev)
    t1 = torch.randint(0, T - 1, (n,), device=dev)
    k = torch.exp(torch.rand(n, device=dev) * math.log(kmax + 1)).long().clamp(1, kmax)
    t2 = (t1 + k).clamp(max=T - 1)
    ok = ((fc[bi, t2] - fc[bi, t1]) == 0) & (t2 > t1)
    st = still(a).to(dev)
    run = torch.zeros(B, T, dtype=torch.long, device=dev)
    c = torch.zeros(B, dtype=torch.long, device=dev)
    for t in range(T):
        c = torch.where(st[:, t] & ~f[:, t], c + 1, torch.zeros_like(c))
        run[:, t] = c
    ends = torch.nonzero(run >= settle + 2)
    rb, rt1, rt2 = bi[:0], t1[:0], t2[:0]
    if len(ends):
        pick = ends[torch.randint(len(ends), (min(n // 4, len(ends)),), device=dev)]
        rb, e = pick[:, 0], pick[:, 1]
        span = (run[rb, e] - settle).clamp(min=2)
        rt2 = e
        rt1 = e - 1 - (torch.rand(len(e), device=dev) * (span - 1).float()).long()
    cam = torch.as_tensor(a, device=dev)[..., CAM].bool().any(-1).float().cumsum(1)
    rcam = (cam[rb, rt2] - cam[rb, rt1]) > 0
    bi, t1, t2 = torch.cat([bi[ok], rb]), torch.cat([t1[ok], rt1]), torch.cat([t2[ok], rt2])
    logits = phi[bi, t1] @ phi[bi, t2].T / tau
    eye = torch.eye(len(bi), dtype=torch.bool, device=dev)
    logits = logits.masked_fill((bi[:, None] == bi[None]) & ~eye, -1e4)
    y = torch.arange(len(bi), device=dev)
    loss = 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
    with torch.no_grad():
        acc = float((logits.argmax(1) == y).float().mean())
        bl, tl = torch.randint(B, (n,), device=dev), torch.randint(0, T - lag, (n,), device=dev)
        okl = (fc[bl, tl + lag] - fc[bl, tl]) == 0
        d = (phi[bl, tl] - phi[bl, tl + lag]).norm(dim=-1)[okl]
        far = (phi[bl, tl] - phi[(bl + 1 + torch.randint(max(B - 1, 1), (n,), device=dev)) % B, torch.randint(0, T, (n,), device=dev)]).norm(dim=-1)
        q = torch.quantile(d.float(), 0.75) if len(d) >= 16 else None
        dr = (phi[rb, rt1] - phi[rb, rt2]).norm(dim=-1)
        out = {"place": float(loss.detach()), "place_acc": acc, "place_d_lag": float(d.mean()) if len(d) else 0.0, "place_d_far": float(far.mean()),
               "reaff_pairs": int(len(rb)), "reaff_cam_pairs": int(rcam.sum()), "reaff_d": float(dr.mean()) if len(rb) else 0.0,
               "reaff_cam_d": float(dr[rcam].mean()) if rcam.any() else 0.0}
    return loss, q, out


class Gate:
    def __init__(self, n, window=20, move=10):
        self.n, self.w, self.m = n, int(window), int(move)
        self.cam = np.full(n, 10 ** 6)
        self.moved = np.zeros((self.w, n), bool)
        self.k = 0

    def step(self, act, first, dark):
        act = np.asarray(act)
        first = np.asarray(first, bool)
        self.cam = np.where(act[:, CAM].any(-1), 0, self.cam + 1)
        self.cam[first] = 0
        self.moved[self.k % self.w] = act[:, 0] != NEUTRAL
        self.moved[:, first] = False
        self.k += 1
        return (self.cam >= self.w) & (self.moved.sum(0) >= self.m) & ~np.asarray(dark, bool)


class Look:
    def __init__(self, n, p=0.002, length=12, taps=(0, 4, 8), seed=0):
        self.n, self.p, self.L, self.taps = n, float(p), int(length), set(taps)
        self.left = np.zeros(n, int)
        self.btn = np.zeros(n, int)
        self.rng = np.random.default_rng([seed, 4242])
        self.chunks = 0

    def apply(self, act, first):
        act = act.copy()
        on = np.zeros(self.n, bool)
        self.left[np.asarray(first, bool)] = 0
        start = (self.left == 0) & (self.rng.random(self.n) < self.p)
        self.left[start] = self.L
        self.btn[start] = np.where(self.rng.random(int(start.sum())) < 0.5, 4, 5)
        self.chunks += int(start.sum())
        for i in np.flatnonzero(self.left > 0):
            j = self.L - self.left[i]
            act[i, 0] = NEUTRAL
            act[i, 1:] = 0
            if j in self.taps:
                act[i, self.btn[i]] = 1
            self.left[i] -= 1
            on[i] = True
        return act, on


class Wander:
    def __init__(self, n, sticks=25, alpha=1.5, lo=3, hi=60, seed=0):
        self.n, self.sticks, self.alpha, self.lo, self.hi = n, int(sticks), float(alpha), int(lo), int(hi)
        self.dir, self.left = np.full(n, NEUTRAL, np.int64), np.zeros(n, np.int64)
        self.rng = np.random.default_rng([seed, 5151])
        self.segments = 0

    def apply(self, act, wild):
        act, wild = act.copy(), np.asarray(wild, bool)
        self.left[~wild] = 0
        new = wild & (self.left <= 0)
        k = int(new.sum())
        if k:
            self.dir[new] = self.rng.integers(0, self.sticks, k)
            self.left[new] = np.minimum(self.hi, np.floor(self.lo * (1.0 - self.rng.random(k)) ** (-1.0 / self.alpha))).astype(np.int64)
            self.segments += k
        act[wild, 0] = self.dir[wild]
        self.left[wild] -= 1
        return act, wild & ~new


class Frontier:
    def __init__(self, n, agent, unit=0.2, cap=65536, keep=True):
        self.n, self.ag, self.dev, self.unit, self.cap, self.keep = n, agent, agent.dev, float(unit), int(cap), bool(keep)
        self.P = torch.zeros(cap, PD, device=self.dev)
        self.Pt = torch.zeros((cap, *GRID, K) if keep else (1,), dtype=torch.int8, device=self.dev)
        self.N = 0
        self.acc = {"pays": 0, "gated_new": 0, "ticks": 0, "gate_open": 0}

    def rho(self):
        return float(self.ag.place_rho)

    @torch.no_grad()
    def refresh(self):
        if self.keep:
            for i in range(0, self.N, 4096):
                self.P[i:i + 4096] = self.ag.place(self.Pt[i:i + 4096])

    @torch.no_grad()
    def step(self, tok, gate, phi=None, live=None):
        tok = torch.as_tensor(tok, device=self.dev)
        phi = self.ag.place(tok) if phi is None else phi
        rho, pay, info = self.rho(), np.zeros(self.n, np.float32), []
        d = torch.cdist(phi, self.P[:self.N]).min(1).values if self.N else torch.full((self.n,), float("inf"), device=self.dev)
        if live is not None:
            d = torch.where(torch.as_tensor(np.asarray(live, bool), device=self.dev), d, torch.zeros_like(d))
        cand = torch.nonzero(d > rho).flatten().cpu().numpy()
        gate = np.asarray(gate, bool)
        self.acc["ticks"] += self.n
        self.acc["gate_open"] += int(gate.sum())
        N0 = self.N
        for i in cand:
            if self.N >= self.cap:
                break
            if self.N > N0 and float((self.P[N0:self.N] - phi[i]).norm(dim=-1).min()) <= rho:
                continue
            self.P[self.N] = phi[i]
            if self.keep:
                self.Pt[self.N] = tok[i]
            self.N += 1
            if gate[i]:
                pay[i] = self.unit
                info.append((int(i), self.unit, 0.0, self.N - 1))
                self.acc["pays"] += 1
            else:
                self.acc["gated_new"] += 1
        return pay, info

    def prime(self, rp, rows=None):
        rows = np.arange(max(0, rp.t - rp.c), rp.t) if rows is None else rows
        for r in rows:
            self.step(rp.x[r % rp.c], np.zeros(self.n, bool))
        self.acc = {k: 0 for k in self.acc}
        return {"prime_rows": int(len(rows)), "protos": self.N}

    def report(self):
        a, bm = self.acc, max(self.acc["ticks"], 1) / 600.0
        out = {"pays_per_body_min": round(a["pays"] / bm, 3), "gated_new_per_body_min": round(a["gated_new"] / bm, 3), "gate_open_share": round(a["gate_open"] / max(a["ticks"], 1), 4),
               "protos": self.N, "rho": round(self.rho(), 4)}
        self.acc = {k: 0 for k in self.acc}
        return out

    def save(self, path):
        torch.save({"P": self.P[:self.N].cpu(), "Pt": self.Pt[:self.N].cpu() if self.keep else None, "N": self.N, "unit": self.unit}, path)

    def load(self, path):
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.N = int(s["N"])
        self.P[:self.N] = s["P"].to(self.dev)
        if self.keep and s["Pt"] is not None:
            self.Pt[:self.N] = s["Pt"].to(self.dev)
        self.refresh()
