import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import ARRIVE, DEATH, ENTRY, EXIT, FADE, H, HIT, WET, Res, heat, layout, tokmap


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


class Hurt(nn.Module):
    def __init__(self, w=128, heads=4, classes=6):
        super().__init__()
        self.body = nn.Sequential(conv(5, 32, 2), conv(32, 48, 2), conv(48, 64), conv(64, 96, 2), conv(96, 96), conv(96, w, 2), conv(w, w))
        self.att = nn.Conv2d(w, heads, 1)
        self.state = nn.Sequential(nn.Linear(w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, classes))
        self.pair = nn.Sequential(nn.Linear(3 * w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 240), torch.linspace(-1, 1, 320), indexing="ij")
        self.register_buffer("pos", torch.stack([xx, yy])[None])

    def feat(self, img):
        x = img.permute(0, 3, 1, 2).float() / 127.5 - 1
        h = self.body(torch.cat([x, self.pos.expand(len(x), -1, -1, -1)], 1))
        a = self.att(h).flatten(2).softmax(-1)
        return torch.cat([h.mean((2, 3)), (h.flatten(2)[:, None] * a[:, :, None]).sum(-1).flatten(1)], 1)

    @torch.no_grad()
    def drop(self, fa, fb):
        return torch.sigmoid(self.pair(torch.cat([fa, fb, fb - fa], 1))[:, 0])


class Danger(nn.Module):
    def __init__(self, k=64, w=96, ks=(5, 10, 20)):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3 * k + 5, w, 1), Res(w, 1), Res(w, 2), Res(w, 4), Res(w, 1), nn.Conv2d(w, len(ks), 1))
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])
        self.register_buffer("bias", torch.zeros(len(ks)))

    @torch.no_grad()
    def forward(self, tok3, foot3):
        x = torch.cat([tokmap(tok3), heat(foot3), self.pos.expand(len(tok3), -1, -1, -1)], 1)
        return torch.sigmoid((self.net(x) + self.bias[None, :, None, None]).mean((2, 3)))


class Sense:
    def __init__(self, hurt, danger, n, dev, gap=8):
        self.hurt, self.danger, self.gap = hurt, danger, gap
        self.ring = None
        self.p, self.risk, self.calm, self.hits = torch.zeros(n, device=dev), torch.zeros(n, 3, device=dev), torch.full((n,), 99, device=dev), 0

    @torch.no_grad()
    def step(self, frames, tok3, foot3, d):
        f = self.hurt.feat(frames)
        self.ring = f[None].repeat(self.gap + 1, 1, 1) if self.ring is None else torch.cat([self.ring[1:], f[None]])
        self.ring[:, d] = f[d]
        self.p = self.hurt.drop(self.ring[0], self.ring[-1])
        hit = (self.p >= 0.5) & (self.calm >= 15)
        self.calm = torch.where(hit, torch.zeros_like(self.calm), self.calm + 1)
        self.hits += int(hit.sum())
        self.risk = self.danger(tok3, foot3)
        return hit


def load(hurt_path, danger_path, n, dev):
    h, g = Hurt().to(dev).eval(), Danger().to(dev).eval()
    h.load_state_dict(torch.load(hurt_path, map_location=dev))
    g.load_state_dict(torch.load(danger_path, map_location=dev))
    return Sense(h, g, n, dev)


def chain_rows(path, tick, kinds=("enter", "leave")):
    ev = []
    if Path(path).exists():
        for line in open(path):
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get("kind") in kinds and isinstance(j.get("tick"), int) and isinstance(j.get("env"), int) and j["env"] >= 0:
                ev.append((j["tick"], j["env"], kinds.index(j["kind"]), j.get("why")))
    out = []
    if not ev or not len(tick):
        return out
    t = np.array([e[0] for e in ev], np.int64)
    g, ck = np.r_[0, np.cumsum(np.diff(t) < -100)], np.r_[0, np.cumsum(np.diff(tick) < 0)]
    for k, (tt, env, kind, why) in enumerate(ev):
        c = int(g[k]) - int(g[-1]) + int(ck[-1])
        if c < 0:
            continue
        rows = np.flatnonzero(ck == c)
        lo, hi = int(rows[0]), int(rows[-1]) + 1
        out.append((lo + int(np.searchsorted(tick[lo:hi], tt)), env, kind, why, hi, tt))
    return out


def hits(p, starts, calm=15):
    on, hit, c = p >= 128, np.zeros(p.shape, bool), np.full(p.shape[1], 99)
    for r in range(len(p)):
        if r in starts:
            c[:] = 99
        hit[r] = on[r] & (c >= calm)
        c = np.where(hit[r], 0, c + 1)
    return hit


def backfill(run):
    run = Path(run)
    root = run / "store"
    meta = json.load(open(root / "meta.json"))
    n, cols = meta["n"], layout(meta["factors"])
    tick = np.fromfile(root / "tick.bin", np.int64)
    R = min((root / f"{c}.bin").stat().st_size // (n * np.dtype(dt).itemsize * int(np.prod(sh))) for c, (dt, sh) in cols.items() if c not in ("ev", "meter"))
    tick = tick[:R * n].reshape(R, n)[:, 0]
    ev, st = np.zeros((R, n), np.uint8), {"rows": int(R), "lost": 0}
    starts = np.r_[0, np.flatnonzero(np.diff(tick) != 1) + 1] if R else np.zeros(0, int)
    lens = np.diff(np.r_[starts, R])
    sp = run / "sense.bin"
    if sp.exists() and R:
        raw = np.fromfile(sp, np.uint8)
        raw = raw[:len(raw) // (2 * n) * 2 * n].reshape(-1, n, 2)[..., 0]
        extra = len(raw) - (R + H * len(starts))
        st["sense_extra"] = int(extra)
        if 0 <= extra <= 2 * H:
            srow = np.arange(R) + np.repeat(H * np.arange(len(starts)), lens)
            ev |= np.where(hits(raw[srow], set(starts.tolist())), HIT, 0).astype(np.uint8)
    for r, env, kind, why, hi, t in chain_rows(run / "chain.jsonl", tick, ("enter", "leave", "advance")):
        bit = ENTRY if kind == 0 else (DEATH | FADE) if kind == 1 and why == "fade" else ARRIVE if kind == 2 and why == "verified" else 0
        if env >= n:
            continue
        if bit and r < hi and tick[r] == t:
            ev[r, env] |= bit
        elif bit:
            st["lost"] += 1
    return ev, st
