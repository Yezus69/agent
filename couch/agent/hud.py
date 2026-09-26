import base64
import io
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

BOX = (50, 13, 70, 33)
STAR_BOX = (270, 13, 290, 33)
URL = "http://127.0.0.1:8091"


def glyph(jpg):
    return mark(np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")))


def mark(rgb, box=BOX):
    a = rgb[box[1]:box[3], box[0]:box[2]].astype(np.int16)
    return ((a[..., 0] > 235) & (a[..., 1] > 120) & (a[..., 2] < 120)).astype(np.float32).ravel()


class Counter:
    def __init__(self, path, n, window=9, least=20):
        h = np.load(path)
        self.C, self.labels, self.window, self.least = h["centroids"], h["lives"], window, least
        self.seen = [[] for _ in range(n)]
        self.value = np.full(n, -1)

    def reset(self, i):
        self.seen[i], self.value[i] = [], -1

    def __call__(self, i, rgb):
        g = mark(rgb)
        self.seen[i] = (self.seen[i] + [int(self.labels[((g[None] - self.C) ** 2).sum(1).argmin()]) if g.sum() >= self.least else -1])[-self.window:]
        w = np.array([v for v in self.seen[i] if v >= 0])
        if len(w) <= self.window // 2:
            return False
        v, c = np.unique(w, return_counts=True)
        if c.max() <= len(w) / 2:
            return False
        died = 0 <= v[c.argmax()] < self.value[i]
        self.value[i] = v[c.argmax()]
        return bool(died)


def glyphs(path):
    z = np.load(path)
    jpg, off = z["jpg"], z["off"]
    return np.stack([glyph(jpg[off[i]:off[i + 1]].tobytes()) for i in range(len(off) - 1)])


def kmeans(X, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return C, a


def read(crops):
    w, h = crops[0].width * 4, crops[0].height * 4
    s = Image.new("RGB", (3 * (w + 8), 3 * (h + 8)))
    for n, c in enumerate(crops[:9]):
        s.paste(c.resize((w, h), Image.NEAREST), ((n % 3) * (w + 8), (n // 3) * (h + 8)))
    b = io.BytesIO()
    s.save(b, "PNG")
    q = "These are crops of the top-left corner of a game screen from different moments. Next to the character's head there is an x and a number (the lives counter). The crops were grouped because they look alike. What number do most of them show? Answer with the number only, or none if no counter is shown."
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}, {"type": "text", "text": q}]}],
            "temperature": 0, "max_tokens": 1000, "chat_template_kwargs": {"enable_thinking": False}}
    with urlopen(Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=300) as r:
        t = json.load(r)["choices"][0]["message"]["content"]
    m = re.search(r"\d+", t)
    return int(m.group()) if m else -1


def fit(paths, body, k=12, sample=20000, seed=0):
    rng = np.random.default_rng(seed)
    G, src = [], []
    for p in paths:
        g = glyphs(p)
        G.append(g)
        src += [(p, i) for i in range(len(g))]
    G = np.concatenate(G)
    pick = rng.choice(len(G), min(sample, len(G)), replace=False)
    C, a = kmeans(G[pick], k)
    labels = []
    for j in range(k):
        members = pick[a == j]
        if not len(members):
            labels.append(-1)
            continue
        crops = []
        for m in rng.choice(members, min(9, len(members)), replace=False):
            p, i = src[m]
            z = np.load(p)
            crops.append(Image.open(io.BytesIO(z["jpg"][z["off"][i]:z["off"][i + 1]].tobytes())).convert("RGB").crop((20, 6, 53 + 20, 18 + 20)))
        labels.append(read(crops) if C[j].sum() >= 3 else -1)
    np.savez(Path(body) / "hud.npz", centroids=C, lives=np.array(labels))
    return {"clusters": k, "lives": labels, "sizes": np.bincount(a, minlength=k).tolist()}


def lives(path, body, window=9):
    h = np.load(Path(body) / "hud.npz")
    g = glyphs(path)
    d = ((g[:, None] - h["centroids"][None]) ** 2).sum(-1)
    raw = h["lives"][d.argmin(1)]
    out = np.full(len(raw), -1)
    for t in range(len(raw)):
        w = raw[max(0, t - window // 2):t + window // 2 + 1]
        w = w[w >= 0]
        if len(w):
            v, c = np.unique(w, return_counts=True)
            out[t] = v[c.argmax()] if c.max() > len(w) / 2 else -1
    return out


def deaths(L, hold=10):
    known = np.flatnonzero(L >= 0)
    out = np.zeros(len(L), bool)
    for a, b in zip(known[:-1], known[1:]):
        if L[b] < L[a] and (L[b:b + hold][L[b:b + hold] >= 0] == L[b]).all():
            out[b] = True
    return out


OVERLAY = ("This is a frame of a video game. Some elements are drawn on top of the game world as a fixed overlay that does not move with the camera: counters, "
           "meters, icons, the heads-up display. List every such overlay element visible in this frame with its bounding box [x1, y1, x2, y2] in coordinates from "
           "0 to 1000 relative to the image width and height. Do not include anything that is part of the game world. Answer in JSON.")
BOXES = {"type": "object", "required": ["overlays"], "properties": {"overlays": {"type": "array", "items": {"type": "object", "required": ["name", "box"], "properties": {
    "name": {"type": "string"}, "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}}}}}


def overlay(paths, body, frames=16, least=2, seed=0):
    rng = np.random.default_rng(seed)
    counts, names = None, []
    for p in rng.choice(paths, frames, replace=len(paths) < frames):
        z = np.load(p)
        i = int(rng.integers(len(z["tick"])))
        jpg = z["jpg"][z["off"][i]:z["off"][i + 1]].tobytes()
        h, w = np.asarray(Image.open(io.BytesIO(jpg))).shape[:2]
        req = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}}, {"type": "text", "text": OVERLAY}]}],
                 "temperature": 0, "max_tokens": 3000, "response_format": {"type": "json_schema", "json_schema": {"name": "overlays", "strict": True, "schema": BOXES}}}
        with urlopen(Request(URL + "/v1/chat/completions", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}), timeout=300) as r:
            found = json.loads(json.load(r)["choices"][0]["message"]["content"])["overlays"]
        grid = np.zeros((h // 16, w // 16), bool)
        for o in found:
            x1, y1, x2, y2 = (min(max(v, 0), 1000) / 1000 for v in o["box"])
            grid[int(y1 * h) // 16:max(int(y1 * h) // 16 + 1, -(-int(y2 * h) // 16)), int(x1 * w) // 16:max(int(x1 * w) // 16 + 1, -(-int(x2 * w) // 16))] = True
        counts = grid.astype(int) if counts is None else counts + grid
        names.append([o["name"] for o in found])
    mask = counts >= least
    np.save(Path(body) / "hud_mask.npy", mask)
    return {"cells": int(mask.sum()), "names": names, "counts": counts.tolist()}
