import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.hindsight import BLK, H, W

K = 20
NB = 5
START, LAND, DEPTH, AIR, ZL = 12, 20.0, 2.0, 10, 8
CY, CX = [(g + 0.5) * BLK for g in np.mgrid[: H // BLK, : W // BLK]]


def pads(p):
    s = p[..., 0].astype(np.float32)
    return np.concatenate([np.stack([(s % 5 - 2) / 2, (s // 5 - 2) / 2], -1), p[..., 1:1 + NB].astype(np.float32)], -1)


def window(tok, u, v, r):
    g = np.pad(tok, ((r, r), (r, r), (0, 0)))
    rr, cc = int(np.clip(v // 16, 0, 14)), int(np.clip(u // 16, 0, 19))
    return g[rr:rr + 2 * r + 1, cc:cc + 2 * r + 1].reshape(-1)


def box(p, r):
    u, v = float(p[0]), float(p[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        lo = np.clip(np.ceil((np.asarray(p, np.float64) - r - BLK / 2) / BLK), 0, 99).astype(int)
        hi = np.clip(np.floor((np.asarray(p, np.float64) + r - BLK / 2) / BLK) + 1, 0, 99).astype(int)
        return slice(lo[1], hi[1]), slice(lo[0], hi[0])
    h = BLK / 2
    return (slice(min(max(math.ceil((v - r - h) / BLK), 0), 99), min(max(math.floor((v + r - h) / BLK) + 1, 0), 99)),
            slice(min(max(math.ceil((u - r - h) / BLK), 0), 99), min(max(math.floor((u + r - h) / BLK) + 1, 0), 99)))


def flow_at(back, p, avoid):
    s = box(p, 20)
    cx, cy = CX[s], CY[s]
    m = np.ones(cx.shape, bool)
    for f in avoid:
        if f is not None:
            m &= ~((np.abs(cx - f[0]) <= 18) & (cy >= f[1] - 44) & (cy <= f[1] + 8))
    if m.sum() < 3:
        s = box(p, 44)
        m = np.ones(CX[s].shape, bool)
    v = back[s][m].astype(np.float64)
    if not len(v):
        return np.zeros(2)
    if not np.isfinite(v).all():
        return np.median(v, 0)
    v, k = np.sort(v, 0), len(v)
    return v[k // 2] if k % 2 else (v[k // 2 - 1] + v[k // 2]) / 2


def ahead(e, t, q, k, thr=0.5):
    out, p = [], np.asarray(q, np.float64)
    for j in range(t, t + k):
        avoid = [e["feet"][x, :2] if e["feet"][x, 2] >= thr else None for x in (j, j + 1)]
        n = p.copy()
        for _ in range(2):
            n = p - flow_at(e["back"][j], n, avoid)
        p = n
        out.append(p.copy())
    return np.array(out)


def back(e, t, l, thr=0.5):
    p = e["feet"][l, :2].astype(np.float64)
    for j in range(l - 1, t - 1, -1):
        p = p + flow_at(e["back"][j], p, [e["feet"][x, :2] if e["feet"][x, 2] >= thr else None for x in (j, j + 1)])
    return p


def context(e, t, thr=0.5):
    f = e["feet"][t, :2]
    tok = e["tok"][t].astype(np.float32)
    pooled = tok.reshape(3, 5, 4, 5, 32).mean((1, 3)).reshape(-1)
    disp = np.concatenate([(f - e["feet"][t - j, :2]) / 20 for j in (1, 2, 3)])
    ground = np.concatenate([flow_at(e["back"][t - j], f, [f]) / 20 for j in (1, 2, 3)])
    return np.concatenate([window(tok, f[0], f[1], 2), pooled, f / [W, H], [e["feet"][t, 2]], disp, ground, pads(e["pad"][t - 4:t]).reshape(-1)]).astype(np.float32)


def query(e, t, q):
    f = e["feet"][t, :2]
    return np.concatenate([window(e["tok"][t].astype(np.float32), q[0], q[1], 1), (q - f) / 100, q / [W, H]]).astype(np.float32)


def samples(e, rng, k=K, near=2, far=0, thr=0.5, dark=20.0, stride=1, act=0, hind=0):
    n = len(e["pad"])
    seen = e["feet"][:, 2] >= thr
    ok = np.zeros(n, bool)
    ok[4:n - k - 1] = True
    ok &= seen & np.roll(seen, 1) & np.roll(seen, 2) & np.roll(seen, 3) & (e["dark"] >= dark)
    g = e["goal"] if "goal" in e and e["goal"].shape[1] >= 5 else None
    ts = np.flatnonzero(ok)[::stride]
    if act and g is not None:
        hot = np.convolve(((g[:, 0] >= 0) & (g[:, 2] >= 1)).astype(float), np.ones(2 * act + 1), "same") > 0
        ts = np.union1d(ts, np.flatnonzero(ok & hot))
    press = (e["pad"][:, 1:] > 0).any(1)
    press &= ~np.concatenate([[False], press[:-1]])
    if hind:
        ts = np.union1d(ts, np.flatnonzero(ok & press))
    ctx, chunk, rows = [], [], []
    for t in ts:
        if not (e["dark"][t:t + k + 1] >= dark).all():
            continue
        f = e["feet"][t, :2]
        c = context(e, t)
        if not np.isfinite(c).all():
            continue
        qs = [f + np.array([rng.uniform(-110, 110), rng.uniform(-45, 25)]) for _ in range(near)]
        qs += [np.array([rng.uniform(8, W - 8), rng.uniform(48, H - 8)]) for _ in range(far)]
        if g is not None and g[t, 0] >= 0:
            qs.append(g[t, :2].astype(np.float64))
        if hind and press[t] and seen[t + hind]:
            qs.append(back(e, t, t + hind))
        fk = e["feet"][t + 1:t + k + 1]
        a = len(ctx)
        for q in qs:
            if not (8 <= q[0] < W - 8 and 48 <= q[1] < H - 8):
                continue
            tr = ahead(e, t, q, k)
            y = tr - fk[:, :2]
            m = (fk[:, 2] >= thr) & (tr[:, 0] >= 0) & (tr[:, 0] < W) & (tr[:, 1] >= 0) & (tr[:, 1] < H)
            if np.isfinite(y[m]).all():
                rows.append((a, query(e, t, q), np.nan_to_num(y).astype(np.float32), m, (q - f).astype(np.float32)))
        if rows and rows[-1][0] == a:
            ctx.append(c)
            chunk.append(pads(e["pad"][t:t + k]))
    return ctx, chunk, rows


class Forward(nn.Module):
    def __init__(self, dc, dq, da=2 + NB, h=512, g=256, drop=0.1, k=K, heads=0):
        super().__init__()
        self.k = k
        self.cfg = {"dc": dc, "dq": dq, "da": da, "h": h, "g": g, "drop": drop, "k": k, "heads": heads}
        self.register_buffer("mu", torch.zeros(dc + dq))
        self.register_buffer("sd", torch.ones(dc + dq))
        self.ctx = nn.Sequential(nn.Linear(dc + dq, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h), nn.GELU())
        self.h0, self.inp = nn.Linear(h, g), nn.Linear(da, 64)
        self.gru = nn.GRU(64, g, batch_first=True)
        self.head = nn.Sequential(nn.Linear(g + h, h), nn.GELU(), nn.Linear(h, 2))
        self.ev = nn.ModuleList(nn.Sequential(nn.Linear(2 * g + h, h // 2), nn.GELU(), nn.Linear(h // 2, 4)) for _ in range(heads))

    def encode(self, c, q):
        return self.ctx((torch.cat([c, q], -1) - self.mu) / self.sd)

    def forward(self, c, q, a, q0, ev=False):
        hc = self.encode(c, q)
        b, r, g = hc.shape[0], a.shape[0] // hc.shape[0], self.cfg["g"]
        y, _ = self.gru(self.inp(a), self.h0(hc).repeat_interleave(r, 0)[None].contiguous())
        w = self.head[0]
        z = (y @ w.weight[:, :g].T).view(b, r, a.shape[1], -1) + (hc @ w.weight[:, g:].T + w.bias)[:, None, None]
        tr = (q0[:, None, None] + self.head[2](self.head[1](z)) * 10).view(b * r, a.shape[1], 2)
        if not ev:
            return tr
        s = y[:, START:]
        f = torch.cat([s.mean(1), s.amax(1), hc.repeat_interleave(r, 0)], -1)
        return tr, torch.stack([m(f) for m in self.ev])

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**c["cfg"])
        m.load_state_dict(c["net"])
        return m.to(device).eval()


def edges(x, prev=None):
    x = x > 0
    p = torch.cat([x[:, :1] if prev is None else prev[:, None] > 0, x[:, :-1]], 1)
    return x & ~p


def events(y, m, chunk, prev, land=LAND, depth=DEPTH, air=AIR, zl=ZL):
    k = y.shape[1]
    ea, ez = edges(chunk[..., 2], prev[:, 2]).float(), edges(chunk[..., 4], prev[:, 4]).float()
    ca, cz = F.pad(ea.cumsum(1), (1, 0)), F.pad(ez.cumsum(1), (1, 0))
    j = torch.arange(k, device=y.device)
    hi = (j + 2).clamp(max=k)
    ok = (ca[:, hi] - ca[:, (j - air + 2).clamp(0, k)] == 0) & (cz[:, hi] - cz[:, (j - zl + 2).clamp(0, k)] == 0)
    d = torch.hypot(y[..., 0], depth * y[..., 1])
    near = (d < land) & m
    good = ok & m & (j >= START)
    arrive = (near & good).any(1)
    first = torch.where(ea > 0, j, k).min(1).values
    fly = (j >= first[:, None]) & (j < first[:, None] + air - 1)
    touch = (near & fly).any(1)
    best = torch.where(good, d, torch.full_like(d, 1e9)).argmin(1)
    miss = y[torch.arange(len(y), device=y.device), best]
    return arrive, touch, miss, good.any(1)


def programs(k=K, nb=NB, a_idx=0, z_idx=2, hold=8, rest=12, act=20):
    ring = sorted([c for c in range(25) if max(abs(c % 5 - 2), abs(c // 5 - 2)) == 2], key=lambda c: np.arctan2(c // 5 - 2, c % 5 - 2))
    out, kinds, start, lock = [], [], [], []

    def add(segs, kind, s, lk):
        p = np.zeros((k, 1 + nb), np.int64)
        p[:, 0] = 12
        t = 0
        for c, n, verb in segs:
            p[t:t + n, 0] = c
            if verb != "go":
                p[t:t + 3, 1 + a_idx] = 1
            if verb == "pound":
                p[t + 6, 1 + z_idx] = 1
            t += n
        out.append(p)
        kinds.append(kind)
        start.append(s)
        lock.append(lk)

    for c in sorted(ring) + [12]:
        for kind in ("go", "jump", "pound"):
            if k <= act or kind == "go":
                add([(c, k, kind)], kind, 0, 1 if kind == "go" else 8)
            else:
                add([(c, hold, kind)], kind, rest, rest)
    for L in range(10, k - act + 1, 10):
        for i, c in enumerate(ring):
            for d in (-2, 2):
                add([(c, L, "go"), (ring[(i + d) % 16], k - L, "go")], "go", 0, 1)
            for kind in ("jump", "pound"):
                for c2 in (ring[i - 1], c, ring[(i + 1) % 16], 12):
                    add([(c, L, "go"), (c2, hold, kind)], kind, L + rest, 1)
    return np.stack(out), np.array(kinds), np.array(start), np.array(lock)
