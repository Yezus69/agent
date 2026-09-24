import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.perception.encoder import _pca, prep

R, C, CELL = 15, 20, 16
CHUNK = 5


def fourier(xy, n=8):
    x = xy.float() / torch.tensor([C * CELL, R * CELL], device=xy.device) * 2 - 1
    f = (2.0 ** torch.arange(n, device=xy.device)) * math.pi
    a = x[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class Nav(nn.Module):
    def __init__(self, din=32, d=192, layers=4, heads=6, nstick=25, nbtn=5, demb=128):
        super().__init__()
        self.inp = nn.Linear(din, d)
        self.pos = nn.Parameter(torch.randn(R * C, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.goal_img = nn.Linear(d, d)
        self.goal_pt = nn.Linear(32, d)
        self.wp_pt = nn.Linear(32, d)
        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.trunk = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.place = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, demb))
        self.wp = nn.Linear(d, 3)
        self.motor = nn.Linear(2 * d, CHUNK * (nstick + nbtn))
        self.nstick, self.nbtn = nstick, nbtn

    def run(self, tok, extra=None):
        x = self.inp(tok.float()) + self.pos
        x = torch.cat([self.cls.expand(len(x), -1, -1), x] + ([extra[:, None]] if extra is not None else []), 1)
        y = self.norm(self.trunk(x))
        return y[:, 0], y[:, 1:1 + R * C]

    def embed(self, tok):
        c, _ = self.run(tok)
        return c, F.normalize(self.place(c), dim=-1)

    def waypoint(self, tok, gcls=None, gpt=None):
        g = self.goal_img(gcls) + self.kind[0] if gcls is not None else self.goal_pt(fourier(gpt)) + self.kind[1]
        _, t = self.run(tok, g)
        o = self.wp(t)
        return o[..., 0], o[..., 1:]

    def act(self, tok, wpt):
        c, t = self.run(tok, self.wp_pt(fourier(wpt)) + self.kind[2])
        cell = cell_of(wpt)
        tc = t[torch.arange(len(t)), cell]
        o = self.motor(torch.cat([c, tc], -1)).view(len(t), CHUNK, self.nstick + self.nbtn)
        return o[..., :self.nstick], o[..., self.nstick:]


def cell_of(xy):
    col = (xy[..., 0] / CELL).long().clamp(0, C - 1)
    row = (xy[..., 1] / CELL).long().clamp(0, R - 1)
    return row * C + col


def decode_wp(logits, off):
    k = logits.argmax(-1)
    o = off[torch.arange(len(k)), k].clamp(-0.5, 0.5)
    return torch.stack([(k % C + 0.5 + o[:, 0]) * CELL, (k // C + 0.5 + o[:, 1]) * CELL], -1)


def jpegs(z):
    off, jp = z["film_off"], z["film_jpg"]
    with ThreadPoolExecutor(12) as ex:
        return np.stack(list(ex.map(lambda i: cv2.imdecode(jp[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1], range(len(off) - 1))))


class Tokens:
    def __init__(self, eyes, keep, din=32):
        self.eyes, self.keep, self.din = eyes, torch.as_tensor(keep.ravel(), device=eyes.device), din
        self.mu = self.W = None

    @torch.no_grad()
    def raw(self, frames, bs=128):
        return torch.cat([self.eyes(torch.from_numpy(np.ascontiguousarray(frames[s:s + bs])).to(self.eyes.device))[0] for s in range(0, len(frames), bs)])

    def fit(self, patches):
        self.mu, self.W = _pca(patches.reshape(-1, patches.shape[-1])[:: 7], self.din, None)

    @torch.no_grad()
    def __call__(self, patches):
        t = ((patches.float() - self.mu) @ self.W) * self.keep[None, :, None]
        return t.half()

    def state(self):
        return {"mu": self.mu.cpu(), "W": self.W.cpu(), "keep": self.keep.cpu()}


def labels(rows, T, k_wp=(9, 10, 11), max_spread=30.0):
    wp = np.full((T, 2), np.nan, np.float32)
    best = np.full(T, 99)
    pg = []
    for s, k, gx, gy, vis, sp in rows:
        s, k = int(s), int(k)
        if sp > max_spread:
            continue
        if k in k_wp and abs(k - 10) < best[s]:
            wp[s], best[s] = (gx, gy), abs(k - 10)
        if 12 <= k <= 40:
            pg.append((s, k, gx, gy))
    return wp, np.array(pg, np.float32).reshape(-1, 4)


def segments(bright):
    cut = (bright < 20) | (bright > 235)
    return np.cumsum(cut) * 2 + cut
