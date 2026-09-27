import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BOX = (50, 13, 70, 33)
SCENES = ("grounds", "castle", "course", "menu", "other")
SHOWN = ("lives", "coins", "stars", "power")
FIELDS = {"black": 2, "text": 2, "scene": len(SCENES), "coins": 33, "stars": 22, "lives": 22, "health": 10, "shown": 8}
SLOTS = {"coins": 3, "stars": 2, "lives": 2}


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


def digits(value, slots):
    if value is None or value < 0:
        return [10] * slots
    d = [int(c) for c in str(int(value))[-slots:]]
    return d + [10] * (slots - len(d))


def targets(rows):
    out = {k: [] for k in FIELDS}
    for r in rows:
        r = r or {}
        out["black"].append(-1 if r.get("black") is None else int(bool(r["black"])))
        out["text"].append(-1 if r.get("text_box") is None else int(bool(r["text_box"])))
        out["scene"].append(SCENES.index(r["scene"]) if r.get("scene") in SCENES else -1)
        shown = r.get("hud")
        for k, s in SLOTS.items():
            v = r.get(k)
            ok = isinstance(v, (int, float)) and v >= 0 or (v is None and isinstance(shown, list))
            out[k].append(digits(v if isinstance(v, (int, float)) else None, s) if ok else [-1] * s)
        h = r.get("health")
        out["health"].append(int(min(h, 8)) if isinstance(h, (int, float)) and 0 <= h else (9 if h is None and isinstance(shown, list) else -1))
        out["shown"].append([int(x in shown) for x in SHOWN] if isinstance(shown, list) else [-1] * 4)
    return {k: np.asarray(v, np.int64) for k, v in out.items()}


class Head(nn.Module):
    def __init__(self, h=64, drop=0.3):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.GELU(), nn.Conv2d(32, h, 3, 2, 1), nn.GELU(), nn.Conv2d(h, h, 3, 2, 1), nn.GELU())
        self.glyph = nn.Conv2d(h, 11, 1)
        self.where = nn.Parameter(torch.zeros(sum(SLOTS.values()), 30 * 40))
        self.rest = nn.Sequential(nn.Conv2d(h, h, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Dropout(drop), nn.Linear(h * 15 * 20, sum(FIELDS.values()) - 11 * sum(SLOTS.values())))

    def forward(self, x):
        f = self.trunk(x.permute(0, 3, 1, 2).float() / 255 - 0.5)
        d = torch.einsum("kp,ncp->nkc", torch.softmax(self.where, -1), self.glyph(f).flatten(2))
        r = self.rest(f)
        return torch.cat([r[:, :9], d.flatten(1), r[:, 9:]], 1)


def split(out):
    parts, i = {}, 0
    for k, n in FIELDS.items():
        parts[k], i = out[:, i:i + n], i + n
    for k, s in SLOTS.items():
        parts[k] = parts[k].view(len(out), s, 11)
    parts["shown"] = parts["shown"].view(len(out), 4, 2)
    return parts


def loss(out, T):
    p, tot = split(out), 0.0
    for k in FIELDS:
        lg, t = p[k], T[k]
        if lg.dim() == 3:
            lg, t = lg.flatten(0, 1), t.flatten()
        m = t >= 0
        if m.any():
            tot = tot + F.cross_entropy(lg[m], t[m])
    return tot


def fit(X, T, steps=3000, batch=64, lr=1e-3, device="cuda", seed=0):
    torch.manual_seed(seed)
    X = torch.as_tensor(X, device=device)
    T = {k: torch.as_tensor(v, device=device) for k, v in T.items()}
    head = Head().to(device)
    opt = torch.optim.AdamW([{"params": [p for n, p in head.named_parameters() if n != "where"]}, {"params": [head.where], "lr": 30 * lr, "weight_decay": 0.0}], lr, weight_decay=1e-2)
    for s in range(steps):
        i = torch.randint(len(X), (batch,), device=device)
        x = X[i].float() * (0.85 + 0.3 * torch.rand(batch, 1, 1, 1, device=device)) + 20 * (torch.rand(batch, 1, 1, 3, device=device) - 0.5)
        l = loss(head(x.clamp(0, 255)), {k: v[i] for k, v in T.items()})
        opt.zero_grad()
        l.backward()
        opt.step()
        for g, base in zip(opt.param_groups, (lr, 30 * lr)):
            g["lr"] = base * 0.5 * (1 + np.cos(np.pi * (s + 1) / steps))
    head.eval()
    return {"head": head.state_dict()}


def value(d):
    v, n = 0, 0
    for c in d.tolist():
        if c == 10:
            break
        v, n = v * 10 + c, n + 1
    return v if n and all(c == 10 for c in d.tolist()[n:]) else -1


class Reader:
    def __init__(self, path, device="cuda"):
        v = torch.load(path, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        self.head = Head().to(self.device).eval()
        self.head.load_state_dict(v["head"])

    @torch.no_grad()
    def logits(self, frames):
        return self.head(torch.as_tensor(np.ascontiguousarray(frames), device=self.device))

    def __call__(self, frames):
        p = split(self.logits(frames))
        a = {k: v.argmax(-1).cpu().numpy() for k, v in p.items()}
        out = {k: np.array([value(d) for d in a[k]]) for k in SLOTS}
        out["health"] = np.where(a["health"] == 9, -1, a["health"])
        out["black"], out["text"], out["scene"] = a["black"].astype(bool), a["text"].astype(bool), a["scene"]
        out["shown"] = a["shown"].astype(bool)
        out["course"] = out["shown"][:, 1]
        return out


def accuracy(out, T):
    p, res = split(out), {}
    for k in FIELDS:
        lg, t = p[k], T[k]
        if lg.dim() == 3:
            ok = ((lg.argmax(-1) == t) | (t < 0)).all(1) & (t >= 0).any(1)
            m = (t >= 0).any(1)
        else:
            ok, m = (lg.argmax(-1) == t) & (t >= 0), t >= 0
        res[k] = (float(ok.sum() / m.sum().clamp(min=1)), int(m.sum()))
    return res
