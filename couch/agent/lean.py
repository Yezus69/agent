import collections
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, K = (15, 20), 64
STICK, NB = 25, 5
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")
NA = STICK + NB + 1
NH = 5
NX = STICK + NB + NH
HID = 512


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


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Trunk()
        self.inp = nn.Sequential(nn.Linear(512 + NX, HID), nn.LayerNorm(HID), nn.SiLU())
        self.gru = nn.GRUCell(HID, HID)
        self.pi = nn.Linear(HID, NA)
        self.v = nn.Linear(HID, 2)
        with torch.no_grad():
            self.inp[0].weight[:, -NH:] = 0.0
            nn.init.orthogonal_(self.pi.weight, 0.01)
            self.pi.bias.zero_()
            self.pi.bias[STICK:STICK + NB] = -2.0
            self.pi.bias[-1] = math.log(3.0)
            nn.init.orthogonal_(self.v.weight, 0.1)
            self.v.bias.zero_()

    def embed(self, x, extra):
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            e = self.inp(torch.cat([self.trunk(x), extra.to(torch.bfloat16 if x.is_cuda else extra.dtype)], -1))
        return e.float()

    def step(self, x, extra, h, first):
        h = self.gru(self.embed(x, extra), h * (~first).float().unsqueeze(-1))
        return h, self.pi(h), self.v(h)

    def seq(self, x, extra, h0, first):
        e = self.embed(x, extra)
        h, hs = h0, []
        for t in range(first.shape[1]):
            h = self.gru(e[:, t], h * (~first[:, t]).float().unsqueeze(-1))
            hs.append(h)
        H = torch.stack(hs, 1)
        return self.pi(H), self.v(H), H


def heads(logits):
    return logits[..., :STICK].float().log_softmax(-1), logits[..., STICK:STICK + NB].float(), logits[..., -1].float()


def sample(logits, first):
    ls, lb, lk = heads(logits)
    s = torch.multinomial(ls.exp().reshape(-1, STICK), 1).reshape(ls.shape[:-1])
    b = torch.bernoulli(torch.sigmoid(lb))
    k = torch.bernoulli(torch.sigmoid(lk)) * (~first).float()
    return s, b, k


def logp(logits, s, b, k, first):
    ls, lb, lk = heads(logits)
    new = ls.gather(-1, s.long().unsqueeze(-1)).squeeze(-1) - F.binary_cross_entropy_with_logits(lb, b.float(), reduction="none").sum(-1)
    return torch.where(first, new, torch.where(k > 0.5, F.logsigmoid(lk), F.logsigmoid(-lk) + new))


def entropy(logits, first):
    ls, lb, lk = heads(logits)
    hs = -(ls.exp() * ls).sum(-1)
    hb = F.binary_cross_entropy_with_logits(lb, torch.sigmoid(lb), reduction="none").sum(-1)
    pk = torch.sigmoid(lk)
    hk = torch.where(first, torch.zeros_like(pk), F.binary_cross_entropy_with_logits(lk, pk, reduction="none"))
    new = torch.where(first, torch.ones_like(pk), 1.0 - pk)
    return hs, hb, hk, new


def kl(logits, ref, first):
    ls, lb, lk = heads(logits)
    rs, rb, rk = heads(ref)
    ks = (ls.exp() * (ls - rs)).sum(-1)
    pb = torch.sigmoid(lb)
    kb = (pb * (F.logsigmoid(lb) - F.logsigmoid(rb)) + (1 - pb) * (F.logsigmoid(-lb) - F.logsigmoid(-rb))).sum(-1)
    pk = torch.sigmoid(lk)
    kk = torch.where(first, torch.zeros_like(pk), pk * (F.logsigmoid(lk) - F.logsigmoid(rk)) + (1 - pk) * (F.logsigmoid(-lk) - F.logsigmoid(-rk)))
    return kk + torch.where(first, torch.ones_like(pk), 1 - pk) * (ks + kb)


def extras(prev_s, prev_b, hud, first):
    n = len(prev_s)
    x = np.zeros((n, NX), np.float32)
    x[np.arange(n), prev_s] = 1.0
    x[:, STICK:STICK + NB] = prev_b
    x[np.asarray(first, bool), :STICK + NB] = 0.0
    x[:, -NH:] = hud
    return x


def gae(r, v, first, gamma, lam, v_last, first_last):
    T = len(r)
    adv, last = np.zeros_like(r), np.zeros_like(v_last)
    for t in reversed(range(T)):
        nxt_first = first_last if t == T - 1 else first[t + 1]
        nv = v_last if t == T - 1 else v[t + 1]
        nv = np.where(nxt_first, v[t], nv)
        delta = r[t] + gamma * nv - v[t]
        last = delta + gamma * lam * np.where(nxt_first, 0.0, last)
        adv[t] = last
    return adv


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


class Ledger:
    def __init__(self, n, coin=0.1, star=10.0, hold=3, star_hold=5, step=5, gap=30):
        self.n, self.coin, self.star, self.hold, self.star_hold, self.step_max, self.gap = n, coin, star, hold, star_hold, step, gap
        self.coin_ref = np.full(n, -1, np.int64)
        self.star_ref = np.full(n, -1, np.int64)
        self.off = np.zeros(n, np.int64)
        self.hist = [collections.deque(maxlen=max(hold, star_hold)) for _ in range(n)]

    def step(self, t, coins, stars, shown, dark):
        out = []
        for i in range(self.n):
            h = self.hist[i]
            h.append((t, int(coins[i]) if shown[i] and not dark[i] else -1, int(stars[i]) if not dark[i] else -1))
            self.off[i] = 0 if (shown[i] and not dark[i]) else self.off[i] + 1
            if self.off[i] >= self.gap:
                self.coin_ref[i] = -1
            c = [x[1] for x in list(h)[-self.hold:]]
            if len(c) == self.hold and c[0] >= 0 and all(v == c[0] for v in c):
                v = c[0]
                if self.coin_ref[i] < 0:
                    self.coin_ref[i] = v
                elif 1 <= v - self.coin_ref[i] <= self.step_max:
                    out.append((i, list(h)[-self.hold][0] - 1, "coin", self.coin * (v - self.coin_ref[i]), int(v - self.coin_ref[i])))
                    self.coin_ref[i] = v
            s = [x[2] for x in list(h)[-self.star_hold:]]
            if len(s) == self.star_hold and s[0] >= 0 and all(v == s[0] for v in s):
                v = s[0]
                if self.star_ref[i] < 0:
                    self.star_ref[i] = v
                elif v == self.star_ref[i] + 1:
                    out.append((i, list(h)[-self.star_hold][0] - 1, "star", self.star, 1))
                    self.star_ref[i] = v
        return out

    def state(self):
        return {"star_ref": self.star_ref.copy()}

    def load(self, s):
        self.star_ref[:] = s["star_ref"]
