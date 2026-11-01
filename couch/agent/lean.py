import collections
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.place import GRID, K, Novelty, Place, Trunk, infonce, tok  # noqa: F401

STICK, NB = 25, 5
BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")
NA = STICK + NB + 1
NH = 5
NX = STICK + NB + NH
HID = 512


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
