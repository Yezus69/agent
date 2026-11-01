import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, K = (15, 20), 64


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


class Trunk(nn.Module):
    def __init__(self, c=128, out=512):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(K, c, 3, 1, 1), nn.SiLU(), nn.Conv2d(c, c, 3, 2, 1), nn.SiLU(), nn.Conv2d(c, c, 3, 2, 1), nn.SiLU())
        self.fc = nn.Sequential(nn.Linear(c * 20, out), nn.LayerNorm(out), nn.SiLU())

    def forward(self, x):
        s = x.shape[:-3]
        y = tok(x).reshape(-1, *GRID, K).permute(0, 3, 1, 2)
        return self.fc(self.conv(y).flatten(1)).reshape(*s, -1)


class Place(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.trunk = Trunk(c=96, out=256)
        self.head = nn.Linear(256, dim)

    def forward(self, x):
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            y = self.head(self.trunk(x))
        return F.normalize(y.float(), dim=-1)


def infonce(place, xa, xb, temp=0.1):
    za, zb = place(xa), place(xb)
    logits = za @ zb.T / temp
    y = torch.arange(len(za), device=za.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)), float((logits.argmax(1) == y).float().mean())


class Novelty:
    def __init__(self, n, dim=64, theta=0.3, cap=262144, device="cuda"):
        self.n, self.theta, self.dev = n, float(theta), torch.device(device)
        self.C = torch.zeros(cap, dim, device=self.dev)
        self.N = np.zeros(cap, np.int64)
        self.k = 0
        self.seen = [set() for _ in range(n)]
        self.made = 0

    def reset(self, i):
        self.seen[i] = set()

    @torch.no_grad()
    def step(self, e, lit):
        r, cell = np.zeros(self.n, np.float32), np.full(self.n, -1, np.int64)
        idx = np.flatnonzero(lit)
        if not len(idx):
            return r, cell
        E = e[torch.as_tensor(idx, device=e.device)].float()
        if self.k:
            sim, j = (E @ self.C[:self.k].T).max(1)
            d, j = (1.0 - sim).cpu().numpy(), j.cpu().numpy()
        else:
            d, j = np.full(len(idx), 2.0), np.full(len(idx), -1)
        k0 = self.k
        for q, i in enumerate(idx):
            jj = int(j[q])
            if d[q] > self.theta:
                if self.k > k0:
                    s2, j2 = (self.C[k0:self.k] @ E[q]).max(0)
                    if 1.0 - float(s2) <= self.theta:
                        jj = k0 + int(j2)
                if (jj < k0 and d[q] > self.theta or jj < 0) and self.k < len(self.C):
                    jj = self.k
                    self.C[jj] = E[q]
                    self.k += 1
                    self.made += 1
            cell[i] = jj
            if jj >= 0 and jj not in self.seen[i]:
                self.seen[i].add(jj)
                r[i] = 1.0 / math.sqrt(self.N[jj] + 1)
                self.N[jj] += 1
        return r, cell

    def state(self):
        return {"C": self.C[:self.k].cpu(), "N": self.N[:self.k].copy(), "theta": self.theta}

    def load(self, s):
        self.k = len(s["C"])
        self.C[:self.k] = s["C"].to(self.dev)
        self.N[:self.k] = s["N"]
