import math

import torch
import torch.nn as nn

from couch.agent.one import GRID, K, tok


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
