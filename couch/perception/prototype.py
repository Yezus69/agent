import json
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.perception.encoder import prep

CELL, SIZES, TOPN, SURE, OVER = 16, (16, 32, 64), 3, 0.3, 0.5


def crop(frame, b, k=2.0, lo=32.0, out=224):
    s = max(k * max(float(b[2]), float(b[3])), lo)
    m = np.float32([[out / s, 0, (s / 2 - float(b[0])) * out / s], [0, out / s, (s / 2 - float(b[1])) * out / s]])
    return cv2.warpAffine(np.ascontiguousarray(frame), m, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(127, 127, 127))


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def kmeans(x, k, it=50, seed=0):
    x = unit(x)
    k = min(k, len(x))
    c = x[np.random.default_rng(seed).choice(len(x), k, replace=False)]
    for _ in range(it):
        a = (x @ c.T).argmax(1)
        c = unit(np.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)]))
    return c


def cover(b, a):
    w = min(b[0] + b[2] / 2, a[0] + a[2] / 2) - max(b[0] - b[2] / 2, a[0] - a[2] / 2)
    h = min(b[1] + b[3] / 2, a[1] + a[3] / 2) - max(b[1] - b[3] / 2, a[1] - a[3] / 2)
    return max(w, 0) * max(h, 0) / max(b[2] * b[3], 1e-6)


def near(b, enemies, a=None, R=1.0):
    for e in enemies:
        if e[4] < SURE or (a is not None and cover(e, a) > OVER and e[2] * e[3] < 2 * a[2] * a[3]):
            continue
        if np.hypot(max(0.0, abs(e[0] - b[0]) - (e[2] + b[2]) / 2), max(0.0, abs(e[1] - b[1]) - (e[3] + b[3]) / 2)) <= R * max(b[2], b[3]):
            return 1.0
    return 0.0


def column(patches, b):
    gy, gx = patches.shape[:2]
    x = int(np.clip(b[0] // CELL, 0, gx - 1))
    y0, y1 = int(np.clip((b[1] - b[3] / 2) // CELL, 0, gy - 1)), int(np.clip((b[1] + b[3] / 2) // CELL, 0, gy - 1))
    return np.asarray(patches[y0:y1 + 1, x], np.float32)


class Look:
    def __init__(self, model, device, k=2.0, lo=32.0, out=224, batch=64):
        self.m, self.dev, self.k, self.lo, self.out, self.batch = model, torch.device(device), k, lo, out, batch

    @torch.no_grad()
    def __call__(self, frames, boxes):
        if not len(boxes):
            return np.zeros((0, 768), np.float32)
        g, out = self.out // CELL, []
        r = max(1, round(g / (2 * self.k)))
        for i in range(0, len(boxes), self.batch):
            x = np.stack([crop(f, b, self.k, self.lo, self.out) for f, b in zip(frames[i:i + self.batch], boxes[i:i + self.batch])])
            h = self.m(pixel_values=prep(x, self.dev, long_side=self.out).to(torch.bfloat16)).last_hidden_state.float()
            p = h[:, 5:].reshape(len(x), g, g, -1)[:, g // 2 - r:g // 2 + r, g // 2 - r:g // 2 + r]
            out.append(p.mean((1, 2)).cpu().numpy())
        return np.concatenate(out)


def margin(d, pos, neg):
    s = (d @ pos.T).max(-1)
    return s if neg is None else s - np.maximum((d @ neg.T).max(-1) - s, 0)


class Prototype:
    def __init__(self, pos, mu, neg=None, grid=None, gneg=None, gmu=None, thr=1.0, fthr=1.0, gfloor=0.5, ctx=0.1, R=1.0, k=2.0, lo=32.0, out=224, phrase=""):
        self.pos, self.mu, self.neg = unit(pos), np.asarray(mu, np.float32), None if neg is None or not len(neg) else unit(neg)
        self.grid, self.gneg = None if grid is None or not len(grid) else unit(grid), None if gneg is None or not len(gneg) else unit(gneg)
        self.gmu = np.zeros(len(self.mu), np.float32) if gmu is None else np.asarray(gmu, np.float32)
        self.thr, self.fthr, self.gfloor, self.ctx, self.R, self.k, self.lo, self.out, self.phrase = float(thr), float(fthr), float(gfloor), float(ctx), float(R), k, lo, out, str(phrase)

    @classmethod
    def fit(cls, views, mu, neg=(), cols=(), gneg=(), gmu=None, K=4, Kg=4, seed=0, **kw):
        c = lambda x, m, k: kmeans(unit(np.asarray(x, np.float32) - m), k, seed=seed) if len(x) else None
        gm = np.zeros(np.shape(mu), np.float32) if gmu is None else gmu
        return cls(c(views, mu, K), mu, c(neg, mu, K), c(cols, gm, Kg), c(gneg, gm, Kg), gm, **kw)

    def score(self, desc, ctx=None):
        s = margin(unit(np.asarray(desc, np.float32) - self.mu), self.pos, self.neg)
        return s + self.ctx * (0 if ctx is None else np.asarray(ctx, np.float32))

    def cells(self, patches, skip=(), n=TOPN):
        if self.grid is None:
            return []
        p = unit(np.asarray(patches, np.float32) - self.gmu)
        gy, gx = p.shape[:2]
        s = margin(p.reshape(-1, p.shape[-1]), self.grid, self.gneg).reshape(gy, gx)
        for b in skip:
            x0, x1 = int(np.clip((b[0] - b[2] / 2) // CELL, 0, gx - 1)), int(np.clip((b[0] + b[2] / 2) // CELL, 0, gx - 1))
            y0, y1 = int(np.clip((b[1] - b[3] / 2) // CELL, 0, gy - 1)), int(np.clip((b[1] + b[3] / 2) // CELL, 0, gy - 1))
            s[y0:y1 + 1, x0:x1 + 1] = -9
        o = np.argsort(-s.ravel())[:n]
        return [((int(j) % gx) * CELL + CELL / 2, (int(j) // gx) * CELL + CELL / 2, float(s.ravel()[j])) for j in o if s.ravel()[j] >= self.gfloor]

    def windows(self, cells, a=None):
        return [[x, y, h / 2, h] for x, y, _ in cells for h in SIZES if a is None or cover([x, y, h / 2, h], a) <= OVER]

    def save(self, path):
        z = lambda x: np.zeros((0, len(self.mu)), np.float32) if x is None else x
        np.savez(path, pos=self.pos, mu=self.mu, neg=z(self.neg), grid=z(self.grid), gneg=z(self.gneg), gmu=self.gmu,
                 meta=json.dumps({"thr": self.thr, "fthr": self.fthr, "gfloor": self.gfloor, "ctx": self.ctx, "R": self.R, "k": self.k, "lo": self.lo, "out": self.out, "phrase": self.phrase}))

    @classmethod
    def load(cls, path):
        z = np.load(Path(path))
        return cls(z["pos"], z["mu"], z["neg"], z["grid"], z["gneg"], z["gmu"], **json.loads(str(z["meta"])))
