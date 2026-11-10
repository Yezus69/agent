import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from couch.agent.one import GRID, K, symexp, symlog, tok

BINS = 255
HORIZONS = (0.99, 0.997, 0.9995)


class Far(nn.Module):
    def __init__(self, d, k=0, w=1024, layers=3, gammas=HORIZONS):
        super().__init__()
        self.d, self.k, self.gammas = d, k, tuple(float(g) for g in gammas)
        self.register_buffer("mu", torch.zeros(d + k))
        self.register_buffer("sd", torch.ones(d + k))
        self.register_buffer("bins", torch.linspace(-6.0, 6.0, BINS))
        body, n = [], d + k
        for _ in range(layers):
            body += [nn.Linear(n, w), nn.LayerNorm(w), nn.SiLU()]
            n = w
        self.body, self.out = nn.Sequential(*body), nn.Linear(w, len(self.gammas) * BINS)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def cfg(self):
        return {"d": self.d, "k": self.k, "w": self.out.in_features, "layers": len(self.body) // 3, "gammas": self.gammas}

    def logits(self, x):
        return self.out(self.body((x.float() - self.mu) / self.sd)).view(*x.shape[:-1], len(self.gammas), BINS)

    def forward(self, x):
        return symexp((self.logits(x).softmax(-1) * self.bins).sum(-1))

    def loss(self, x, G):
        t = symlog(G.float()).clamp(float(self.bins[0]), float(self.bins[-1]))
        i = torch.bucketize(t, self.bins).clamp(1, BINS - 1)
        lo, hi = self.bins[i - 1], self.bins[i]
        w = ((t - lo) / (hi - lo)).clamp(0.0, 1.0)
        lp = self.logits(x).log_softmax(-1)
        return -((1 - w) * lp.gather(-1, (i - 1).unsqueeze(-1))[..., 0] + w * lp.gather(-1, i.unsqueeze(-1))[..., 0])


def save(net, path, **extra):
    tmp = Path(str(path) + ".tmp")
    torch.save({"cfg": net.cfg(), "net": net.state_dict()} | extra, tmp)
    tmp.replace(path)


def load(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    net = Far(**s["cfg"])
    net.load_state_dict(s["net"])
    return net.to(dev).eval(), s


@torch.no_grad()
def returns(r, live, v, gammas, lam):
    T = r.shape[0]
    g = torch.as_tensor(gammas, device=r.device, dtype=torch.float32)
    G = torch.empty(T, *v.shape[1:], device=r.device)
    G[-1] = v[-1]
    for t in range(T - 2, -1, -1):
        G[t] = r[t][..., None] + g * live[t][..., None] * ((1 - lam) * v[t + 1] + lam * G[t + 1])
    return G


def mc(r, live, gammas):
    T = r.shape[0]
    G = np.zeros((T, r.shape[1], len(gammas)), np.float32)
    acc = np.zeros((r.shape[1], len(gammas)), np.float32)
    g = np.asarray(gammas, np.float32)
    for t in range(T - 1, -1, -1):
        acc = r[t][:, None] + g * live[t][:, None] * acc
        G[t] = acc
    return G


def chunks(run):
    return sorted(Path(run).glob("dump/d*.npz"))


def read(run, keys=("h", "pad", "lid", "lit", "first", "phi", "phis", "fresh"), tok=False, since=0, files=None):
    fs = [f for f in (chunks(run) if files is None else files) if int(f.stem[1:]) >= since]
    out, pays, toks, ticks, t0 = {k: [] for k in keys}, [], [], [], None
    nxt = None
    for f in fs:
        k0 = int(f.stem[1:])
        if nxt is not None and k0 != nxt:
            break
        with np.load(f) as z:
            for k in keys:
                out[k].append(z[k])
            pays.append(z["pay"])
            stride = int(z["stride"])
            if tok:
                toks.append(z["tok"])
                ticks.append(k0 + stride * np.arange(len(toks[-1])))
            nxt = k0 + len(z["lid"])
        t0 = k0 if t0 is None else t0
    if t0 is None:
        return None
    D = {k: np.concatenate(v) for k, v in out.items()} | {"t0": t0, "stride": stride, "pay": np.concatenate(pays)}
    if tok:
        D["tok"] = np.concatenate(toks)
        D["at"] = np.full(nxt - t0, -1, np.int64)
        D["at"][np.concatenate(ticks) - t0] = np.arange(len(D["tok"]))
    return D


def pay_rows(D, kinds=(0, 1, 2)):
    T, n = D["lid"].shape
    r = np.zeros((T, n), np.float32)
    p = D["pay"]
    if len(p):
        row, i = p[:, 0].astype(np.int64) - D["t0"], p[:, 1].astype(np.int64)
        ok = (row >= 0) & (row < T) & np.isin(p[:, 3].astype(np.int64), kinds)
        np.add.at(r, (row[ok], i[ok]), p[ok, 2].astype(np.float32))
    return r


def alive(lid):
    return np.concatenate([lid[1:] == lid[:-1], np.zeros((1, lid.shape[1]), bool)]).astype(np.float32)


def records(phi, lid, lit):
    T, n = phi.shape
    m, out, peak = np.full(n, -np.inf), np.zeros((T, n), np.float32), np.zeros((T, n), np.float32)
    for t in range(T):
        new = (lid[t] != lid[t - 1]) if t else np.ones(n, bool)
        m = np.where(new, -np.inf, m)
        up = lit[t] & (phi[t] > m)
        out[t] = np.where(up & np.isfinite(m), phi[t] - m, 0.0)
        m = np.where(up, phi[t], m)
        peak[t] = np.where(np.isfinite(m), m, 0.0)
    return out, peak


def pooled(x, mu, sd):
    v = (tok(x.reshape(-1, *GRID, K)) - mu) / sd
    p3 = lambda u: torch.sign(u.mean((1, 2))) * u.abs().pow(3.0).mean((1, 2)).pow(1.0 / 3.0)
    return torch.cat([p3(v), v.mean((1, 2)), v[:, :8].mean((1, 2)), v[:, 7:].mean((1, 2)), v[:, :, :10].mean((1, 2)), v[:, :, 10:].mean((1, 2)), v[:, 4:11, 5:15].mean((1, 2)), v.std((1, 2))], -1)


class Still(nn.Module):
    def __init__(self, mu, sd, k=64):
        super().__init__()
        self.register_buffer("mu", mu.clone())
        self.register_buffer("sd", sd.clone())
        self.register_buffer("m", torch.zeros(8 * K))
        self.register_buffer("W", torch.zeros(8 * K, k))

    def forward(self, x):
        return nn.functional.normalize((pooled(x, self.mu, self.sd) - self.m) @ self.W, dim=-1)

    @torch.no_grad()
    def fit(self, A, P, N, eps=0.05, extra=None, share=0.5):
        A, P, N = A.double(), P.double(), N.double()
        self.m.copy_(A.mean(0).float())
        Sw, Sb = (A - P).T @ (A - P) / len(A), (A - N).T @ (A - N) / len(A)
        if extra is not None:
            d = (extra[0] - extra[1]).double()
            Sw = (1.0 - share) * Sw + share * (d.T @ d) / len(d)
        lw, Qw = torch.linalg.eigh(Sw + eps * Sw.diagonal().mean() * torch.eye(len(Sw), dtype=Sw.dtype, device=Sw.device))
        Wh = Qw / lw.sqrt()
        lb, Qb = torch.linalg.eigh(Wh.T @ Sb @ Wh)
        k = self.W.shape[1]
        self.W.copy_((Wh @ Qb[:, -k:]).float())
        return {"between_over_within_top": [round(float(v), 2) for v in lb[-5:].flip(0)], "kept": k, "between_over_within_last_kept": round(float(lb[-k]), 3)}


class Place(nn.Module):
    def __init__(self, mu, sd, k=64, w=512):
        super().__init__()
        self.register_buffer("mu", mu.clone())
        self.register_buffer("sd", sd.clone())
        self.register_buffer("m", torch.zeros(8 * K))
        self.register_buffer("s", torch.ones(8 * K))
        self.f = nn.Sequential(nn.Linear(8 * K, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, k))

    def of(self, q):
        return nn.functional.normalize(self.f((q - self.m) / self.s), dim=-1)

    def forward(self, x):
        return self.of(pooled(x, self.mu, self.sd))


def true_place(pos, sigma, d=256, seed=7):
    g = torch.Generator().manual_seed(seed)
    w, b = torch.randn(4, d, generator=g) / sigma, torch.rand(d, generator=g) * 2 * math.pi
    return torch.nn.functional.normalize(torch.cos(pos.float() @ w.to(pos.device) + b.to(pos.device)), dim=-1)


class Reach(nn.Module):
    def __init__(self, k=32, top=48):
        super().__init__()
        self.top = top
        self.p = nn.Linear(K, k)
        self.a = nn.Sequential(nn.Linear(K, 64), nn.GELU(), nn.Linear(64, 1))
        self.o = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))

    def enc(self, x):
        v = tok(x.reshape(-1, GRID[0] * GRID[1], K))
        a = self.a(v).squeeze(-1)
        i = a.topk(self.top, -1).indices
        z = nn.functional.normalize(self.p(v.gather(1, i[..., None].expand(-1, -1, K))), dim=-1)
        return z, a.gather(1, i).softmax(-1)

    def score(self, S, wa, wb):
        ab, ba = (S.max(-1).values * wa).sum(-1), (S.max(-2).values * wb).sum(-1)
        return ab, ba

    def pair(self, za, wa, zb, wb):
        ab, ba = self.score(torch.einsum("bik,bjk->bij", za, zb), wa, wb)
        g = ((za * wa[..., None]).sum(1) * (zb * wb[..., None]).sum(1)).sum(-1)
        return self.o(torch.stack([0.5 * (ab + ba), torch.maximum(ab, ba), torch.minimum(ab, ba), ab * ba, g], -1)).squeeze(-1)

    def many(self, zq, wq, Z, W):
        ab, ba = self.score(torch.einsum("qik,mjk->qmij", zq, Z), wq[:, None], W[None])
        g = torch.einsum("qk,mk->qm", (zq * wq[..., None]).sum(1), (Z * W[..., None]).sum(1))
        return self.o(torch.stack([0.5 * (ab + ba), torch.maximum(ab, ba), torch.minimum(ab, ba), ab * ba, g], -1)).squeeze(-1)
