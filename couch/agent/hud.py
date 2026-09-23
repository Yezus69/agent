import base64
import io
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

BOX = (50, 13, 70, 33)
URL = "http://127.0.0.1:8091"


def glyph(jpg):
    a = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB").crop(BOX), np.int16)
    return ((a[..., 0] > 235) & (a[..., 1] > 120) & (a[..., 2] < 120)).astype(np.float32).ravel()


def glyphs(path):
    z = np.load(path)
    return np.stack([glyph(z["jpg"][z["off"][i]:z["off"][i + 1]].tobytes()) for i in range(len(z["tick"]))])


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
