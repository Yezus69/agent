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
MAPD, CAP, KQ, NC, NAVE = 64, 600.0, 8, 2 * STICK, 0.25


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

    def sample(self, p):
        i = torch.multinomial(p.reshape(-1, self.classes), 1).squeeze(-1)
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


class Health(nn.Module):
    def __init__(self, units=8):
        super().__init__()
        self.units = units
        self.register_buffer("gate", torch.zeros(()))
        self.net = nn.Sequential(nn.Conv2d(K, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.SiLU(), nn.Flatten(), nn.Linear(GRID[0] * GRID[1] * 32, 128), nn.LayerNorm(128), nn.SiLU(),
                                 nn.Linear(128, units + 2))

    def forward(self, x):
        return self.net(tokens(x).reshape(-1, *GRID, K).permute(0, 3, 1, 2)).reshape(*x.shape[:-3], self.units + 2)

    def put(self, sd):
        self.load_state_dict({"gate": torch.zeros(())} | dict(sd))

    @torch.no_grad()
    def read(self, x):
        p = self.forward(x).float().softmax(-1)
        conf, lv = p[..., :-1].max(-1)
        return torch.where((p[..., -1] < 0.5) & (conf >= self.gate), lv, torch.full_like(lv, -1))


class Pain:
    def __init__(self, n, hold=3, need=3):
        self.hold, self.need = hold, need
        self.ring, self.ref = np.full((hold, n), -1, np.int16), np.full(n, -1, np.int16)

    def step(self, lv, first, dark):
        first = np.asarray(first, bool)
        self.ring[:, first], self.ref[first] = -1, -1
        self.ring = np.roll(self.ring, 1, 0)
        self.ring[0] = np.where(np.asarray(dark, bool), -1, lv)
        known = self.ring >= 0
        lvl = self.ring[known.argmax(0), np.arange(self.ring.shape[1])]
        same = self.ring == lvl
        stable = known.any(0) & (known.sum(0) >= self.need) & (same | ~known).all(0)
        self.ref = np.where(stable & (self.ref < 0), lvl, self.ref).astype(np.int16)
        drop, up = stable & (lvl < self.ref), stable & (lvl > self.ref)
        lost = np.where(drop, self.ref - lvl, 0).astype(np.int16)
        back = np.where(drop, self.hold - 1 - same[::-1].argmax(0), 0)
        self.ref = np.where(drop | up, lvl, self.ref).astype(np.int16)
        return lost, up, back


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


def mc_returns(r, first, gamma=GAMMA, tail=MC_H, dead=None):
    R, n = r.shape
    G, g = np.zeros((R, n), np.float32), np.zeros(n, np.float32)
    for t in range(R - 2, -1, -1):
        g = np.where(first[t + 1], 0.0, r[t + 1] + gamma * g * ((r[t + 1] >= 0) if dead is None else ~dead[t + 1])).astype(np.float32)
        G[t] = g
    last = np.array([np.flatnonzero(first[:, i]).max(initial=0) for i in range(n)])
    rows = np.arange(R)[:, None]
    G[(rows >= last[None]) & (rows > R - 1 - tail)] = np.nan
    return G


def dclass(k):
    k = k.long()
    return torch.where(k <= 0, torch.zeros_like(k), (torch.floor(torch.log2(k.clamp(min=1).float())).long() + 1).clamp(max=len(DCENT) - 1))


SPEC = {"x": ((GRID[0], GRID[1], K), torch.int8), "a": ((1 + NB,), torch.uint8), "r": ((), torch.float32), "f": ((), torch.bool), "G": ((), torch.float32), "dead": ((), torch.bool), "h": ((), torch.bool),
        "pain": ((), torch.float32), "cnt": ((), torch.float32)}


class Replay:
    def __init__(self, cap, n, arrays=None):
        self.n, self.c, self.pain_returns = n, cap // n, True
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
        k = self.t % self.c
        self.x[k], self.a[k], self.r[k], self.f[k], self.G[k], self.dead[k], self.h[k], self.pain[k], self.cnt[k] = x, a, 0.0, f, 0.0, False, h, 0.0, 0.0
        self.t += 1
        for i in np.flatnonzero(np.asarray(r) != 0):
            self.reward(self.t - 1, int(i), float(np.asarray(r)[i]))
        return self.t - 1

    def reward(self, row, i, v, death=None, note=0.0, pain=False, counter=False):
        t, lo = self.t, max(0, self.t - self.c)
        if not (lo <= row < t):
            return False
        s, death = row % self.c, (v < 0 and not pain) if death is None else death
        if pain and not self.pain_returns:
            self.pain[s, i] += v
            return True
        if counter:
            self.cnt[s, i] += v
        c0 = v - (GAMMA * self.G[s, i] if death and not self.dead[s, i] else 0.0)
        self.r[s, i] += v
        if pain:
            self.pain[s, i] += v
        if death:
            self.dead[s, i] = True
        if death or abs(v) >= note:
            self.note(row, i)
        L = min(row - lo, 4096)
        if L <= 0 or abs(c0) <= 1e-4:
            return True
        w = c0 * GAMMA ** np.arange(L)
        js = np.arange(row - 1, row - 1 - min(L, int(np.count_nonzero(np.abs(w) > 1e-4))), -1)
        nxt = (js + 1) % self.c
        stop = self.f[nxt, i] | (self.dead[nxt, i] & (js + 1 != row))
        js = js[:int(np.argmax(stop))] if stop.any() else js
        self.G[js % self.c, i] += w[:len(js)]
        return True

    def clear_rewards(self):
        self.r[:], self.G[:], self.pain[:], self.cnt[:], self.meta[1] = 0.0, 0.0, 0.0, 0.0, 0

    def paid(self, k, i=slice(None)):
        return self.r[k, i] - (self.pain[k, i] if self.pain_returns else 0.0) - self.cnt[k, i]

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
        return self.x[k, e], self.a[k, e], self.r[k, e], self.f[k, e], np.where(rows < t - MC_H, self.G[k, e], np.nan).astype(np.float32), self.h[k, e], self.dead[k, e], self.pain[k, e]

    def save(self, path):
        np.savez(path, x=self.x, a=self.a, r=self.r, f=self.f, G=self.G, dead=self.dead, h=self.h, pain=self.pain, cnt=self.cnt, t=self.t)

    def load(self, path):
        with np.load(path) as z:
            if z["x"].shape != self.x.shape:
                raise ValueError(f"replay shape {z['x'].shape} != {self.x.shape}")
            self.x[:], self.a[:], self.r[:], self.f[:] = z["x"], z["a"], z["r"], z["f"]
            self.t = int(z["t"])
            self.dead[:] = z["dead"] if "dead" in z else self.r < 0
            self.h[:] = z["h"] if "h" in z else False
            self.pain[:] = z["pain"] if "pain" in z else 0.0
            self.cnt[:] = z["cnt"] if "cnt" in z else 0.0
            if "G" in z:
                self.G[:] = z["G"]
            else:
                k = np.arange(max(0, self.t - self.c), self.t) % self.c
                self.G[k] = np.nan_to_num(mc_returns(self.r[k], self.f[k], tail=0, dead=self.dead[k]))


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

    def __init__(self, stores, cache_dir, log=print, focus=0.25, hold=5, blind=False, seed=0):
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
        return out, it["prev"][s:s + T, i], it["r"][s:s + T, i], it["first"][s:s + T, i], it["G"][s:s + T, i], np.zeros(T, bool), it["r"][s:s + T, i] < 0, np.zeros(T, np.float32)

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
                 gamma=GAMMA, lam=0.95, eta=3e-4, learn=True, warm=2048, old=0.5, contrast=1.0, goal_p=0.25, plan=32, plan_h=10, explore=0.2, kappa=0.05, mc=1.0, sil=1.0, stick=0.0, lr=1e-4, plan_q=0.0, plan_prior=0.02, plan_m=8, arrays=None, nav=0.0):
        super().__init__()
        torch.manual_seed(seed)
        z = SIZES[size]
        self.n, self.dev, self.shuffle, self.beta, self.ratio, self.learn, self.old = n, torch.device(device), bool(shuffle), float(beta), float(ratio), bool(learn), float(old)
        self.B, self.T, self.Hz, self.gamma, self.lam, self.eta, self.warm, self.size = batch, seq, horizon, gamma, lam, eta, warm, size
        self.contrast_w, self.goal_p, self.plan, self.plan_h, self.explore, self.kappa, self.mc, self.sil, self.stick, self.lr = float(contrast), float(goal_p), int(plan), int(plan_h), float(explore), float(kappa), float(mc), float(sil), float(stick), float(lr)
        self.plan_q, self.plan_prior, self.plan_m, self.nav = float(plan_q), float(plan_prior), int(plan_m), float(nav)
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
        self.phi = mlp(F_, MAPD, z["units"])
        self.prog = mlp(F_ + MAPD, NC, z["units"], zero=True)
        self.qout = mlp(F_, NC, z["units"], zero=True)
        self.ps = mlp(F_, 1, z["units"] // 4)
        self.pot = mlp(F_, BINS, z["units"], zero=True)
        self.twohot = TwoHot()
        self.register_buffer("lam_map", torch.ones(()))
        self.register_buffer("ret_lo", torch.zeros(NS))
        self.register_buffer("ret_hi", torch.zeros(NS))
        self.register_buffer("int_m", torch.ones(()))
        self.register_buffer("a_std", torch.ones(()))
        self.register_buffer("dcent", torch.tensor(DCENT))
        self.register_buffer("pawr_sd", torch.zeros(()))
        self.register_buffer("pot_n", torch.zeros((), dtype=torch.long))
        with torch.random.fork_rng(devices=[]):
            self.health = Health()
            self.danger = mlp(F_, 1, z["units"] // 4, zero=True)
        self.register_buffer("health_ok", torch.zeros((), dtype=torch.bool))
        self.to(self.dev)
        self.make_opt()
        self.replay = Replay(cap, n, arrays) if learn else None
        self.stores, self.pawr, self.pawr_k, self.pawr_warm, self.pain_k, self.pain_c, self.pain_out = None, 0.0, 10, 1000, None, 1.0, False
        self.rng, self.arng = np.random.default_rng(seed), np.random.default_rng([seed, 99])
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.goal_f, self.depth, self.nav_stats = torch.zeros(0, F_, device=self.dev), np.zeros(n, int), {}
        self.steps, self.updates, self.online, self.stats, self.plan_stats, self.ps_delta, self.imag_ps = 0, 0, 0, {}, {}, 0.0, 0.0
        self.sensed = None
        self.reset()

    def make_opt(self):
        wm = [p for m in (self.enc, self.rssm, self.dec, self.rew, self.reach) for p in m.parameters()]
        self.groups = {"wm": wm, "actor": list(self.actor.parameters()), "critic": list(self.critic.parameters()) + list(self.outcome.parameters()), "ens": list(self.ens.parameters()),
                       "map": list(self.phi.parameters()) + list(self.prog.parameters()) + list(self.qout.parameters()), "ps": list(self.ps.parameters()),
                       "pot": list(self.pot.parameters()), "danger": list(self.danger.parameters())}
        self.opt = {"wm": torch.optim.Adam(wm, 1e-4, eps=1e-8), "actor": torch.optim.Adam(self.groups["actor"], self.lr, eps=1e-5),
                    "critic": torch.optim.Adam(self.groups["critic"], self.lr, eps=1e-5), "ens": torch.optim.Adam(self.groups["ens"], 1e-4, eps=1e-8),
                    "map": torch.optim.Adam(self.groups["map"], 3e-4, eps=1e-5), "ps": torch.optim.AdamW(self.groups["ps"], 3e-4, eps=1e-5, weight_decay=0.05),
                    "pot": torch.optim.Adam(self.groups["pot"], self.lr, eps=1e-5), "danger": torch.optim.Adam(self.groups["danger"], 3e-4, eps=1e-5)}
        self.clip = {"wm": 1000.0, "actor": 100.0, "critic": 100.0, "ens": 100.0, "map": 100.0, "ps": 100.0, "pot": 100.0, "danger": 100.0}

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
        self.pot = mlp(self.feat, BINS, z["units"], zero=True).to(self.dev)
        self.danger = mlp(self.feat, 1, z["units"] // 4, zero=True).to(self.dev)
        self.pawr_sd.zero_()
        self.pot_n.zero_()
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
        self.prev = np.zeros((self.n, 1 + NB), np.uint8)
        self.prev[:, 0] = 12
        self.held = np.zeros(self.n, bool)
        self.commit = np.zeros(self.n, int)

    def amp(self):
        return torch.autocast("cuda", torch.bfloat16, enabled=self.dev.type == "cuda")

    def dist(self, f, g):
        return (self.reach(torch.cat([f, g], -1)).float().softmax(-1) * self.dcent).sum(-1)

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
    def progress(self, f):
        return self.ps_value(f)

    def ps_value(self, f):
        with self.amp():
            return self.ps(f).float().squeeze(-1)

    def ps_pairs(self, batch):
        xa, aa, fa, xb, ab, fb, y = batch[:7]
        B = len(y)
        x, f = torch.as_tensor(np.concatenate([xa, xb]), device=self.dev), torch.as_tensor(np.concatenate([fa, fb]), device=self.dev)
        with torch.no_grad(), self.amp():
            h, z, _, _ = self.observe_seq(x, onehot(torch.as_tensor(np.concatenate([aa, ab]), device=self.dev)), f)
        p = self.ps_value(torch.cat([h[:, -1], z[:, -1]], -1).float())
        return p, p[:B] - p[B:], torch.as_tensor(y, device=self.dev, dtype=torch.float32)

    def ps_step(self, judged, B=64):
        batch = judged.sample(self.rng, B)
        p, d, yt = self.ps_pairs(batch)
        t = torch.as_tensor(batch[7], device=self.dev, dtype=torch.float32) if len(batch) > 7 else torch.full_like(yt, float("nan"))
        reg = torch.isfinite(t) & (self.ps_delta > 0)
        loss = 1e-3 * (p ** 2).mean()
        if reg.any():
            loss = loss + F.huber_loss(d[reg], t[reg], delta=self.ps_delta, reduction="sum") / len(yt)
        if (~reg).any():
            loss = loss + F.binary_cross_entropy_with_logits(d[~reg], yt[~reg], reduction="sum") / len(yt)
        g = self.step_opt("ps", loss)
        sure = (yt - 0.5).abs() > 0.1
        return {"ps_loss": float(loss.detach()), "ps_acc": float(((d > 0) == (yt > 0.5))[sure].float().mean()) if sure.any() else 0.0, "ps_abs": float(p.abs().mean().detach()), "g_ps": float(g)}

    @torch.no_grad()
    def ps_eval(self, judged, B=256):
        if not judged.has_val():
            return {}
        _, d, yt = self.ps_pairs(judged.sample(np.random.default_rng(0), B, val=True))
        sure = (yt - 0.5).abs() > 0.1
        return {"ps_val_acc": float(((d > 0) == (yt > 0.5))[sure].float().mean()) if sure.any() else 0.0, "ps_val_loss": float(F.binary_cross_entropy_with_logits(d, yt)), "ps_val_n": int(len(yt))}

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
        xt = torch.as_tensor(x, device=self.dev)
        with self.amp():
            h = self.rssm.step(self.h * m, self.z * m, a)
            self.z = self.rssm.sample(self.rssm.post(h, self.enc(xt)))
            if self.health_ok:
                self.sensed = self.health.read(xt).cpu().numpy()
        self.h = h
        self.steps += 1
        return row

    @torch.no_grad()
    def act(self):
        f, g, m = torch.cat([self.h, self.z], -1), self.gfeat, self.gmask
        with self.amp():
            a = sample(self.actor(f, g, m))
            if self.plan > 1:
                a = self.search(a, f, g, m)
            fresh_nav = hold_nav = np.zeros(self.n, bool)
            if self.nav > 0 and len(self.goal_f):
                a, fresh_nav, hold_nav = self.navigate(a, f)
        a = a.cpu().numpy().astype(np.uint8)
        self.sampled = a.copy()
        keep = (self.arng.random(self.n) < self.stick) & ~fresh_nav & ~hold_nav
        a[keep | hold_nav] = self.prev[keep | hold_nav]
        self.prev, self.held = a, keep | hold_nav
        return self.prev.copy()

    @torch.no_grad()
    def toward(self, f):
        ge = self.phi(self.goal_f).float()
        d = torch.cdist(self.phi(f).float(), ge)
        dmin, j = d.min(1)
        return ge[j], dmin

    @torch.no_grad()
    def navigate(self, a, f):
        g, dmin = self.toward(f)
        q = self.prog(torch.cat([f, g.to(f.dtype)], -1)).float() - 2.0 * (self.qout(f).float() < -0.3).float()
        idx = torch.where(torch.rand(self.n, device=self.dev) < NAVE, torch.randint(NC, (self.n,), device=self.dev), q.argmax(-1))
        cand = torch.zeros_like(a)
        cand[:, 0], cand[:, 1] = (idx % STICK).to(a.dtype), (idx // STICK).to(a.dtype)
        top = self.depth == 0
        hold = top & (self.commit > 0)
        use = top & ~hold & (self.arng.random(self.n) < self.nav)
        self.commit = np.where(use, KQ - 1, np.where(hold, self.commit - 1, 0))
        self.nav_stats = {"nav_goal_dist": float(dmin.mean()), "nav_q_gap": float((q.max(-1).values - q.mean(-1)).mean()), "nav_used": float((use | hold).mean())}
        return torch.where(torch.as_tensor(use, device=self.dev)[:, None], cand, a), use, hold

    def map_step(self, feat, did, r, f, G, n=1024, m=4):
        B, T, _ = feat.shape
        dv = self.dev
        with self.amp():
            e = self.phi(feat).float()
        fc = f.float().cumsum(1)
        bi, t1 = torch.randint(B, (n,), device=dv), torch.randint(0, T - 1, (n,), device=dv)
        t2 = (t1 + torch.randint(1, 17, (n,), device=dv)).clamp(max=T - 1)
        clean = (fc[bi, t2] - fc[bi, t1]) == 0
        dl = (e[bi, t1] - e[bi, t2]).norm(dim=-1)
        viol = (F.relu(dl - (t2 - t1).float()) ** 2)[clean].mean() if clean.any() else torch.zeros((), device=dv)
        bj, tj = (bi + torch.randint(1, max(B, 2), (n,), device=dv)) % B, torch.randint(0, T, (n,), device=dv)
        spread = (e[bi, t1] - e[bj, tj]).norm(dim=-1).clamp(max=CAP).mean()
        T2 = T - KQ
        dead = (r < 0).float().cumsum(1)
        same = torch.cat([torch.zeros(B, 1, device=dv), (did[:, 1:, :2] == did[:, :-1, :2]).all(-1).float().cumsum(1)], 1)
        ok = ((fc[:, KQ:] - fc[:, :T2]) == 0) & ((same[:, KQ - 1:KQ - 1 + T2] - same[:, :T2]) == KQ - 1)
        died = (dead[:, KQ:] - dead[:, :T2]) > 0
        ok[:, :BURN] = False
        rows = ok.nonzero()
        rows = rows[torch.randint(len(rows), (min(len(rows), 512),), device=dv)] if len(rows) else rows
        lq = torch.zeros((), device=dv)
        if len(rows):
            b, t = rows[:, 0].repeat_interleave(m), rows[:, 1].repeat_interleave(m)
            ed = e.detach()
            g = ed[torch.randint(B, (len(b),), device=dv), torch.randint(0, T, (len(b),), device=dv)]
            if len(self.goal_f):
                with torch.no_grad(), self.amp():
                    ge = self.phi(self.goal_f).float()
                half = torch.rand(len(b), device=dv) < 0.5
                g = torch.where(half[:, None], ge[torch.randint(len(ge), (len(b),), device=dv)], g)
            tgt = torch.where(died[b, t], -2.0, ((ed[b, t] - g).norm(dim=-1) - (ed[b, t + KQ] - g).norm(dim=-1)) / KQ)
            cand = (did[b, t, 0] + STICK * did[b, t, 1]).long()
            with self.amp():
                pred = self.prog(torch.cat([feat[b, t], g], -1)).float().gather(-1, cand[:, None]).squeeze(-1)
            lq = F.smooth_l1_loss(pred, tgt)
        lo = torch.zeros((), device=dv)
        okg = torch.isfinite(G[:, :-1])
        okg[:, :BURN] = False
        if okg.any():
            cg = (did[..., 0] + STICK * did[..., 1]).long()[okg]
            with self.amp():
                po = self.qout(feat[:, :-1][okg]).float().gather(-1, cg[:, None]).squeeze(-1)
            lo = F.smooth_l1_loss(po, G[:, :-1][okg])
        loss = (-spread + self.lam_map * viol) / CAP + lq + lo
        g_map = self.step_opt("map", loss)
        with torch.no_grad():
            self.lam_map.mul_(torch.exp(0.02 * (viol.detach() - 1.0))).clamp_(1e-3, 1e4)
        return {"map_viol": float(viol.detach()), "map_spread": float(spread.detach()), "map_lam": float(self.lam_map), "prog": float(lq.detach()), "qout": float(lo.detach()), "g_map": float(g_map)}

    @torch.no_grad()
    def search(self, a, f, g, m):
        P, M, n, D = self.plan, self.plan_m, self.n, self.rssm.deter
        logits = self.actor(f.repeat_interleave(P, 0), g.repeat_interleave(P, 0), m.repeat_interleave(P, 0))
        cand = sample(logits).view(n, P, -1)
        cand[:, 0] = a
        prior = logp_ent(logits, cand.view(n * P, -1))[0].float().view(n, P)
        A = onehot(cand.view(n * P, -1)).repeat_interleave(M, 0)
        rep = lambda x: x.repeat_interleave(P * M, 0)
        h, z, gg, mm = rep(f[:, :D]), rep(f[:, D:]), rep(g), rep(m)
        d0 = self.dist(torch.cat([h, z], -1), gg)
        ret, disc = torch.zeros(n * P * M, device=self.dev), 1.0
        for _ in range(self.plan_h):
            unc = self.ens.disag(torch.cat([torch.cat([h, z], -1).float(), A], -1)) / self.int_m.clamp(min=1e-8)
            h = self.rssm.step(h, z, A)
            z = self.rssm.sample(self.rssm.prior(h))
            fk = torch.cat([h, z], -1)
            d1 = self.dist(fk, gg)
            ret = ret + disc * (self.twohot.mean(self.rew(fk)).float() + mm * (d0 - d1) / 8.0 - self.kappa * unc)
            d0, disc = d1, disc * self.gamma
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

    def pawr_targets(self, feat, r, f, fresh, dead, pain=None):
        B, T = f.shape
        K, n = self.pawr_k, T - self.pawr_k
        if not self.pawr or n <= BURN + 1:
            return None
        with torch.no_grad(), self.amp():
            phi = self.ps(feat).float().squeeze(-1)
            vp = self.twohot.mean(self.pot(feat)).float()
        P = K if self.pain_k is None else self.pain_k
        if pain is None:
            cut, ev = f | dead, r.clamp(max=0.0)
            hurt, wk = torch.where(dead, 0.0, ev), lambda k: (k <= P) * self.pain_c - 1.0
        else:
            cut, ev = f | dead, torch.where(dead, r, torch.zeros_like(r)).clamp(max=0.0)
            hurt, wk = pain.clamp(max=0.0), lambda k: (k <= P) * self.pain_c
        rp = torch.zeros_like(phi)
        rp[:, 1:] = self.gamma * phi[:, 1:] - phi[:, :-1]
        acc, harm, live, disc = torch.zeros(B, n, device=self.dev), torch.zeros(B, n, device=self.dev), torch.ones(B, n, device=self.dev), 1.0
        for k in range(1, K + 1):
            c = cut[:, k:k + n].float()
            acc = acc + live * disc * (ev[:, k:k + n] + wk(k) * hurt[:, k:k + n] + (1.0 - c) * rp[:, k:k + n])
            harm = harm + live * disc * hurt[:, k:k + n]
            live, disc = live * (1.0 - c), disc * self.gamma
        y = acc
        A = y - vp[:, :n]
        mask = fresh[:, :n] & ~cut[:, 1:n + 1]
        mask[:, :BURN] = False
        mu = A[mask].mean() if mask.any() else torch.zeros((), device=self.dev)
        sd = (A - mu)[mask].std() if mask.sum() > 1 else torch.ones((), device=self.dev)
        sd = torch.where(self.pawr_sd > 0, 0.99 * self.pawr_sd + 0.01 * sd, sd)
        return y, ((A - mu) / sd.clamp(min=1e-6)).clamp(-3.0, 3.0), mask, sd, A, harm

    def batch(self):
        if self.stores is None:
            return self.replay.sample(self.rng, self.B, self.T)
        if self.replay is None or not self.replay.ready(self.T) or self.replay.t * self.n < self.warm:
            return self.stores.sample(self.rng, self.B, self.T)
        k = int(round(self.B * self.old))
        a, b = self.stores.sample(self.rng, k, self.T), self.replay.sample(self.rng, self.B - k, self.T, self.stores.focus, self.shuffle, BACK)
        return tuple(np.concatenate([x, y]) for x, y in zip(a, b))

    @staticmethod
    def window_returns(r, f, dead=None, tail=8):
        G = mc_returns(np.asarray(r, np.float32).T, np.asarray(f, bool).T, tail=0, dead=None if dead is None else np.asarray(dead, bool).T).T.copy()
        G[:, -tail:] = np.nan
        return G

    def step_opt(self, name, loss, *more):
        for k in (name, *more):
            self.opt[k].zero_grad(set_to_none=True)
        loss.backward()
        g = nn.utils.clip_grad_norm_(self.groups[name], self.clip[name])
        for k in more:
            nn.utils.clip_grad_norm_(self.groups[k], self.clip[k])
            self.opt[k].step()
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
        dead_np = batch[6] if len(batch) > 6 else np.asarray(r) < 0
        G = batch[4] if len(batch) > 4 else self.window_returns(r, f, dead_np)
        fresh = ~torch.as_tensor(batch[5] if len(batch) > 5 else np.zeros_like(f), device=self.dev)[:, 1:]
        dead = torch.as_tensor(dead_np, device=self.dev, dtype=torch.bool)
        pain = torch.as_tensor(batch[7], device=self.dev, dtype=torch.float32) if self.pain_out and len(batch) > 7 else None
        did = torch.as_tensor(a, device=self.dev)[:, 1:].float()
        x = torch.as_tensor(x, device=self.dev)
        a = onehot(torch.as_tensor(a, device=self.dev))
        r = torch.as_tensor(r, device=self.dev, dtype=torch.float32)
        f = torch.as_tensor(f, device=self.dev, dtype=torch.bool)
        G = torch.as_tensor(G, device=self.dev, dtype=torch.float32)
        if self.shuffle:
            r = self.pooled(r)
            G = self.pooled(G, name="gpool")
        with self.amp():
            h, z, post, prior = self.observe_seq(x, a, f)
            feat = torch.cat([h, z], -1)
            rec = ((self.dec(feat).float() - tokens(x)) ** 2).sum((-3, -2, -1)) / K
            rew = self.twohot.loss(self.rew(feat), r)
            dyn, rep = kl(post.detach(), prior), kl(post, prior.detach())
            con, con_acc = self.contrast(h, z, post, a, f) if self.contrast_w else (torch.zeros((), device=self.dev), 0.0)
            rch, rch_acc = self.reach_loss(feat.detach().float(), f)
            wm = (rec + rew + 0.5 * dyn.clamp(min=1.0) + 0.1 * rep.clamp(min=1.0)).mean() + self.contrast_w * con + rch
        g_wm = self.step_opt("wm", wm)
        feat = feat.detach().float()
        ok = ~f[:, 1:]
        with self.amp():
            pred = self.ens(torch.cat([feat[:, :-1], a[:, 1:]], -1)[ok])
            ens = ((pred.float() - post.detach().flatten(-2)[:, 1:][ok].float().unsqueeze(0)) ** 2).mean()
        g_ens = self.step_opt("ens", ens)
        mp = self.map_step(feat.detach().float(), did, r, f, G) if self.nav > 0 else {}
        B, T = f.shape
        later = (torch.arange(T, device=self.dev)[None] + torch.randint(4, 49, (B, T), device=self.dev)).clamp(max=T - 1)
        gfeat = feat[torch.arange(B, device=self.dev)[:, None], later]
        gm = ((torch.rand(B, T, device=self.dev) < self.goal_p) & (later > torch.arange(T, device=self.dev)[None])).float()
        ok = torch.isfinite(G)
        ok[:, :BURN] = False
        with torch.no_grad(), self.amp():
            v_slow = self.values(self.slow, feat, torch.zeros_like(feat), torch.zeros(B, T, device=self.dev))[0].float()
        okA = ~f[:, 1:]
        okA[:, :BURN] = False
        okA = okA & fresh
        pw, pot = self.pawr_targets(feat, r, f, fresh, dead, pain), {}
        if pw is not None:
            y, padv, pmask, psd, A, harm = pw
            n = y.shape[1]
            with self.amp():
                lpot = self.twohot.loss(self.pot(feat[:, BURN:n]), y[:, BURN:]).mean()
                dg = self.danger(feat[:, BURN:n]).float().squeeze(-1)
            ldg = F.mse_loss(dg, harm[:, BURN:])
            pot = {"pot_loss": float(lpot.detach()), "g_pot": float(self.step_opt("pot", lpot)), "danger_loss": float(ldg.detach()), "g_danger": float(self.step_opt("danger", ldg)),
                   "danger_mean": float(dg.detach().mean()), "harm_mean": float(harm[:, BURN:].mean()), "pawr_rows": float(pmask.float().mean()), "pawr_sd": float(psd),
                   "pawr_A_mean": float(A[pmask].mean()) if pmask.any() else 0.0, "pot_n": int(self.pot_n), "pawr_on": int(self.pot_n >= self.pawr_warm)}
            cam, none = (did[:, :n, 4:8] > 0).any(-1) & pmask, (did[:, :n, 1:8] == 0).all(-1) & pmask
            if cam.any() and none.any():
                pot["pawr_cam_minus_none"] = float(padv[cam].mean() - padv[none].mean())
            self.pot_n += 1
        on = pw is not None and int(self.pot_n) > self.pawr_warm
        ac = self.ac_step(feat.flatten(0, 1), gfeat.flatten(0, 1), gm.flatten(), log, real=(feat, torch.nan_to_num(G), ok, okA, did, v_slow) + ((padv, pmask) if on else (None, None)))
        with torch.no_grad():
            if pw is not None:
                self.pawr_sd.copy_(psd)
            for s, c in zip(self.slow.parameters(), self.critic.parameters()):
                s.mul_(0.98).add_(c, alpha=0.02)
        self.updates += 1
        if log:
            self.stats = {"rec": float(rec.mean().detach()), "rew": float(rew.mean().detach()), "dyn": float(dyn.mean().detach()), "rep": float(rep.mean().detach()), "ens": float(ens.detach()),
                          "contrast": float(con.detach()), "contrast_acc": con_acc, "reach": float(rch.detach()), "reach_acc": rch_acc,
                          "g_wm": float(g_wm), "g_ens": float(g_ens), "r_batch_sum": float(r.sum()), "r_pos": int((r > 0).sum()), "r_neg": int((r < 0).sum()),
                          "G_rows": int(ok.sum()), "G_mean": float(G[ok].mean()) if ok.any() else 0.0, "G_max": float(G[ok].max()) if ok.any() else 0.0,
                          "V_real": float(v_slow[ok].mean()) if ok.any() else 0.0, "r_pain": float(pain.sum()) if pain is not None else float(r[~dead].clamp(max=0.0).sum()), **ac, **mp, **pot}
        return self.stats

    def ac_step(self, f0, g, m, log=True, real=None):
        gam, D = self.gamma, self.rssm.deter
        with torch.no_grad(), self.amp():
            h, z = f0[:, :D], f0[:, D:]
            hs, zs, acts = [h], [z], []
            for _ in range(self.Hz):
                a = sample(self.actor(torch.cat([h, z], -1), g, m))
                h = self.rssm.step(h, z, onehot(a))
                z = self.rssm.sample(self.rssm.prior(h))
                hs.append(h)
                zs.append(z)
                acts.append(a)
            feats = torch.cat([torch.stack(hs), torch.stack(zs)], -1).float()
            acts = torch.stack(acts)
            G, Mk = g.unsqueeze(0).expand(len(feats), -1, -1), m.unsqueeze(0).expand(len(feats), -1)
            r_ext = self.twohot.mean(self.rew(feats[1:])).float()
            if self.imag_ps:
                pv = self.ps(feats).float().squeeze(-1)
                r_ext = r_ext + self.imag_ps * (pv[1:] - pv[:-1])
            if self.shuffle:
                r_ext = self.shuffled(r_ext)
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
            actor = -(w * (lp * adv + self.eta * ent)).mean()
            if real is not None and self.sil:
                fe, Gr, ok, okA, did, vs = real[:6]
                okS = ok[:, :-1] & okA
                wt = ((Gr[:, :-1] - vs[:, :-1]).clamp(0.0, 2.0) * (Gr[:, :-1] > 0) * okS).detach()
                if okS.any() and wt.sum() > 0:
                    lpr, _ = logp_ent(self.actor(fe[:, :-1], torch.zeros_like(fe[:, :-1]), torch.zeros(fe.shape[0], fe.shape[1] - 1, device=self.dev)), did)
                    sil = -(wt * lpr).sum() / wt.sum().clamp(min=1.0)
                    actor = actor + self.sil * sil
                    sil_pos, sil_w = float((wt > 0).sum() / okS.sum()), float(wt.sum() / okS.sum())
            pawr = torch.zeros((), device=self.dev)
            if real is not None and len(real) > 7 and real[6] is not None and real[7].any():
                fe, did, padv, pmask = real[0], real[4], real[6], real[7]
                n = padv.shape[1]
                lpp, _ = logp_ent(self.actor(fe[:, :n], torch.zeros_like(fe[:, :n]), torch.zeros(fe.shape[0], n, device=self.dev)), did[:, :n])
                pawr = -(padv * lpp)[pmask].mean()
                actor = actor + self.pawr * pawr
        g_a = self.step_opt("actor", actor)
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
                "pawr": float(pawr.detach())}

    def train(self, budget=None):
        k = self.due() if budget is None else min(budget, self.due())
        for j in range(k):
            self.train_step(log=j == k - 1)
            self.online += 1
        return k

    def state(self):
        return {"model": self.state_dict(), "opt": {k: o.state_dict() for k, o in self.opt.items()}, "steps": self.steps, "updates": self.updates, "online": self.online,
                "rng": self.rng.bit_generator.state, "gen": self.gen.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "cfg": {"n": self.n, "shuffle": self.shuffle, "beta": self.beta, "ratio": self.ratio, "size": self.size, "B": self.B, "T": self.T, "Hz": self.Hz, "old": self.old,
                        "gamma": self.gamma, "lam": self.lam, "eta": self.eta, "warm": self.warm, "contrast": self.contrast_w, "goal_p": self.goal_p, "plan": self.plan,
                        "plan_h": self.plan_h, "explore": self.explore, "kappa": self.kappa, "mc": self.mc, "sil": self.sil, "stick": self.stick, "lr": self.lr, "plan_q": self.plan_q, "plan_prior": self.plan_prior, "plan_m": self.plan_m, "nav": self.nav, "ps_delta": self.ps_delta, "imag_ps": self.imag_ps, "pawr": self.pawr, "pawr_k": self.pawr_k, "pawr_warm": self.pawr_warm, "pain_k": self.pain_k, "pain_c": self.pain_c, "pain_out": self.pain_out, "cap": None if self.replay is None else self.replay.c * self.n},
                "replay_t": None if self.replay is None else self.replay.t, "goal_f": self.goal_f.cpu()}

    def save(self, path, replay=False):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        torch.save(self.state(), tmp)
        tmp.replace(path)
        if replay and self.replay is not None:
            self.replay.save(path.with_name(path.stem + "_replay.npz"))

    def restore(self, path, replay=True, opt=True):
        s = torch.load(path, map_location=self.dev, weights_only=False)
        sd, legacy = adapt(s["model"], self.state_dict())
        self.load_state_dict(sd)
        if opt and self.learn and not legacy:
            for k, o in self.opt.items():
                if k in s["opt"]:
                    try:
                        o.load_state_dict(s["opt"][k])
                    except ValueError:
                        pass
        if s.get("goal_f") is not None:
            self.goal_f = s["goal_f"].to(self.dev)
        self.steps, self.updates, self.online = s["steps"], s["updates"], s.get("online", 0)
        self.rng.bit_generator.state = s["rng"]
        self.gen.set_state(s["gen"].cpu())
        torch.set_rng_state(s["torch"].cpu())
        if s.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
        rp = Path(path).with_name(Path(path).stem + "_replay.npz")
        if replay and self.replay is not None and rp.exists():
            self.replay.load(rp)
        return s


def adapt(sd, ref):
    out, legacy = dict(sd), False
    for k, v in sd.items():
        if k in ref and ref[k].shape != v.shape:
            w = torch.zeros_like(ref[k])
            if k.startswith(("critic.net.", "slow.net.")) and v.shape[0] == BINS and w.shape[0] == NS * BINS:
                w[:BINS] = v
            elif k in ("ret_lo", "ret_hi") and v.dim() == 0:
                w[0] = v
            else:
                raise ValueError(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(w.shape)}")
            out[k], legacy = w, True
    for k in [k for k in out if k.startswith("hurt.") and k not in ref]:
        del out[k]
    for k in ref:
        if k not in out:
            out[k] = ref[k]
            legacy = legacy or not k.startswith(("phi.", "prog.", "qout.", "lam_map", "ps.", "pot.", "pawr_sd", "pot_n", "health.", "health_ok", "danger."))
    return out, legacy


class Judged:
    KEYS = ("xa", "aa", "fa", "xb", "ab", "fb", "y")

    def __init__(self, path, shuffle=False, seed=0, cap=0, tau=0.0, front=0, share=0.0, gap=50):
        self.path, self.shuffle, self.seed, self.cap, self.seen, self.parts = Path(path), bool(shuffle), seed, cap, [], []
        self.tau, self.front, self.share, self.gap, self.reserve, self.score, self.scored = float(tau), int(front), float(share), int(gap), [], {}, False
        self.train = self.val = np.zeros((0, 2), int)
        self.refresh()

    def soft(self, q):
        return self.tau > 0 and "rs" in q

    def refresh(self):
        new = [p for p in sorted(self.path.glob("c*.npz")) if p.name not in self.seen]
        for p in new:
            with np.load(p) as z:
                part = {k: z[k] for k in z.files}
            side = p.with_name("r" + p.name[1:])
            if "xs" in part and "rs" not in part and side.exists():
                with np.load(side) as z:
                    part |= {k: z[k] for k in z.files}
            if self.shuffle:
                rng = np.random.default_rng([self.seed, len(self.seen)])
                part["y"] = rng.permutation(part["y"])
                if "rs" in part:
                    part["rs"] = rng.permutation(part["rs"])
            self.parts.append(part)
            self.seen.append(p.name)
        if new:
            self.trim()
        return len(new)

    def trim(self):
        rev = [i for i, q in enumerate(self.parts) if q is not None and "xs" in q]
        self.reserve = [i for i in self.reserve if self.parts[i] is not None]
        if not self.front or self.scored:
            old = [i for i in rev if i not in self.reserve]
            for i in old[:max(0, len(old) - self.cap)] if self.cap else []:
                self.parts[i] = None
        idx = np.array([(i, r) for i, q in enumerate(self.parts) if q is not None for r in range(len(q["y"]))], int).reshape(-1, 2)
        held = idx[:, 1] % 10 == 9
        soft = np.array([self.soft(self.parts[i]) for i in idx[:, 0]], bool)
        rv = np.array(["xs" in self.parts[i] for i in idx[:, 0]], bool)
        self.train = np.where(soft[:, None], np.stack([idx[:, 0], -np.ones(len(idx), int)], 1), idx)[~held]
        self.val = idx[held & rv] if (held & rv).any() else idx[held]

    def frontier(self):
        rise = {}
        for i, q in enumerate(self.parts):
            if q is not None and "xs" in q and "rs" in q:
                rs = q["rs"][np.argsort(q["ts"], kind="stable")].astype(np.float64)
                rise[i] = float(rs.max() - rs[0])
        if not rise:
            return
        self.score = rise
        self.reserve = sorted(rise, key=lambda i: (-rise[i], -i))[:self.front]
        self.scored = True
        self.trim()

    def __len__(self):
        return len(self.train)

    def has_val(self):
        return len(self.val) > 0

    def pair(self, q, rng):
        t, s = q["ts"].astype(np.int64), q["rs"].astype(np.float64)
        for _ in range(16):
            a, b = (int(v) for v in rng.integers(len(t), size=2))
            if abs(t[a] - t[b]) >= self.gap:
                d = (s[a] - s[b]) / self.tau
                return a, b, 1.0 / (1.0 + np.exp(-d)), d
        r = int(rng.integers(len(q["y"])))
        return q["ia"][r], q["ib"][r], q["y"][r], np.nan

    def get(self, i, r, rng=None):
        q = self.parts[i]
        if "xs" not in q:
            return tuple(q[k][r] for k in self.KEYS) + (np.float32(np.nan),)
        if r < 0 and self.soft(q):
            a, b, y, d = self.pair(q, rng)
        else:
            r = r if r >= 0 else int(rng.integers(len(q["y"])))
            a, b, y, d = q["ia"][r], q["ib"][r], q["y"][r], np.nan
        return q["xs"][a], q["as"][a], q["fs"][a], q["xs"][b], q["as"][b], q["fs"][b], np.float32(y), np.float32(d)

    def sample(self, rng, B, val=False):
        if val:
            pick = self.val[np.linspace(0, len(self.val) - 1, min(B, len(self.val))).round().astype(int)]
        else:
            res = [i for i in self.reserve if self.parts[i] is not None]
            k = int(round(B * self.share)) if res else 0
            pick = self.train[rng.integers(len(self.train), size=B - k)]
            if k:
                pick = np.concatenate([pick, np.stack([np.array(res)[rng.integers(len(res), size=k)], -np.ones(k, int)], 1)])
        items = [self.get(int(i), int(r), rng) for i, r in pick]
        return tuple(np.stack([it[k] for it in items]) for k in range(len(self.KEYS) + 1))


def load(path, n, device="cuda", learn=True, replay=True, **kw):
    cfg = torch.load(path, map_location="cpu", weights_only=False)["cfg"] if path and Path(path).exists() else {}
    keep = {k: cfg[k] for k in ("beta", "size", "shuffle", "contrast", "goal_p", "plan", "plan_h", "explore", "kappa", "mc", "sil", "stick", "lr", "plan_q", "plan_prior", "plan_m", "nav") if k in cfg}
    agent = Squirrel(n, device, learn=learn, **(keep | {k: v for k, v in kw.items() if v is not None}))
    if path and Path(path).exists():
        agent.restore(path, replay=replay and learn and cfg.get("n") == n, opt=learn)
    agent.ps_delta, agent.imag_ps, agent.pawr, agent.pawr_k = float(cfg.get("ps_delta", 0.0)), float(cfg.get("imag_ps", 0.0)), float(cfg.get("pawr", 0.0)), int(cfg.get("pawr_k", 10))
    agent.pawr_warm = int(cfg.get("pawr_warm", 1000))
    agent.pain_k, agent.pain_c, agent.pain_out = cfg.get("pain_k"), float(cfg.get("pain_c", 1.0)), bool(cfg.get("pain_out", False))
    return agent
