from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCENES = ("grounds", "castle", "course", "menu", "other")
SHOWN = ("lives", "coins", "stars", "power")
FIELDS = {"black": 2, "text": 2, "scene": len(SCENES), "coins": 33, "stars": 33, "lives": 22, "health": 10, "shown": 8}
SLOTS = {"coins": 3, "stars": 3, "lives": 2}
OBJECTIVE_HOLD = 5
OBJECTIVE_STABLE = 300
OBJECTIVE_CALIBRATE = 3000  # ticks after a power-on in which the objective count is only being learned: the highest count held in them is the session's start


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
        x = torch.roll(x, (int(torch.randint(-2, 3, ())), int(torch.randint(-3, 4, ()))), (1, 2))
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


def migrate(sd):
    w = sd["where"]
    if len(w) == 7:
        sd = dict(sd, where=torch.cat([w[:5], w[4:5], w[5:]]))
    return sd


class Reader:
    def __init__(self, path, device="cuda"):
        v = torch.load(path, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        self.head = Head().to(self.device).eval()
        self.head.load_state_dict(migrate(v["head"]))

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
        out["health_visible"] = out["shown"][:, SHOWN.index("power")]
        for field in ("coins", "stars"):
            visible = out["shown"][:, SHOWN.index(field)] & (out["scene"] != SCENES.index("menu"))
            out[field] = np.where(visible, out[field], -1)
        out["course"] = out["shown"][:, 1]
        return out


class Health(nn.Module):
    def __init__(self, units=8, grid=(15, 20), k=64):
        super().__init__()
        self.units, self.grid, self.k = units, tuple(grid), k
        self.register_buffer("gate", torch.zeros(()))
        self.net = nn.Sequential(nn.Conv2d(k, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.SiLU(), nn.Flatten(), nn.Linear(grid[0] * grid[1] * 32, 128), nn.LayerNorm(128), nn.SiLU(),
                                 nn.Linear(128, units + 2))

    @torch.no_grad()
    def read(self, x):
        p = self.net((x.float() / 127.0).reshape(-1, *self.grid, self.k).permute(0, 3, 1, 2)).float().softmax(-1)
        conf, lv = p[..., :-1].max(-1)
        return torch.where((p[..., -1] < 0.5) & (conf >= self.gate), lv, torch.full_like(lv, -1))


class Pain:
    def __init__(self, n, hold=3, need=3, init_ref=-1):
        self.hold, self.need, self.init_ref = hold, need, int(init_ref)
        self.ring, self.ref = np.full((hold, n), -1, np.int16), np.full(n, self.init_ref, np.int16)

    def step(self, lv, first, dark):
        first = np.asarray(first, bool)
        self.ring[:, first], self.ref[first] = -1, self.init_ref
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
        return lost, back


class MeterReader:
    def __init__(self, source):
        with np.load(source, allow_pickle=False) as data:
            self.box = data["box"].tolist()
            self.template, self.mask = data["template"], data["mask"]
            self.weight, self.bias = data["w"], data["bias"]
            self.supported, self.margin = data["supported"], data["veto"]
            self.floor, self.units = float(data["floor"]), int(data["units"])
        if self.weight.shape != (self.units + 2, self.mask.size * 4):
            raise ValueError("meter scale or feature dimensions do not match its weights")

    def _observation(self, frame):
        import cv2

        h, w = frame.shape[:2]
        x, y, size, width, height = self.box
        side = max(8, round(size * w / width))
        radius = side // 2
        left, top = round(x * w / width) - radius, round(y * h / height) - radius
        right, bottom = left + side + 2 * radius, top + side + 2 * radius
        window = cv2.copyMakeBorder(frame[max(0, top):min(h, bottom), max(0, left):min(w, right)],
                                    max(0, -top), max(0, bottom - h), max(0, -left), max(0, right - w), cv2.BORDER_CONSTANT)
        grid = self.template.shape[0]
        grey = cv2.resize(window, (2 * grid, 2 * grid), interpolation=cv2.INTER_AREA).astype(np.float32).mean(-1)
        dx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
        dy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
        edges = np.stack((dx, dy), -1) / np.sqrt(dx * dx + dy * dy + 16)[..., None]
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(edges, self.template, cv2.TM_CCORR))
        col, row = round(u * side / grid), round(v * side / grid)
        crop = cv2.resize(window[row:row + side, col:col + side], (size, size), interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(crop, self.mask.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32)
        light = rgb.mean(-1, keepdims=True)
        color = rgb / np.maximum(1, np.linalg.norm(rgb, axis=-1, keepdims=True))
        feature = (np.concatenate((color, light / (48 + light.mean())), -1) * self.mask[..., None]).ravel()
        return score, feature / np.maximum(1, np.linalg.norm(feature))

    def __call__(self, frames):
        scores, features = zip(*(self._observation(frame) for frame in frames), strict=True)
        logits = np.stack(features) @ self.weight.T + self.bias
        order = np.argsort(logits, axis=1)[:, -2:]
        top = order[:, 1]
        values = np.take_along_axis(logits, order, axis=1)
        gap = values[:, 1] - values[:, 0]
        score_arr = np.asarray(scores)
        known = (score_arr > self.floor) & (
            (self.supported[top] & (gap > self.margin[top]))
            | ((~self.supported[top]) & (top <= self.units) & (gap > 1.8))
        )
        return np.where(known, top, -1)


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


class Ledger:
    def __init__(self, n, hold=3, star_hold=OBJECTIVE_HOLD, step=5, gap=30, star_sure=OBJECTIVE_STABLE, calibrate=OBJECTIVE_CALIBRATE):
        self.n, self.hold, self.star_hold, self.step_max, self.gap, self.star_sure = n, hold, star_hold, step, gap, star_sure
        # 11-26: a body paused on the castle grounds for its first half minute and the count reader read the pause page's own "x 0" for 300 ticks, so the session
        # settled at 0 before the HUD's 1 had been held once, and the 1 that followed was sensed as a star: 50 of pay on a kept window rehearsed in half of an
        # hour's batches (the spread of the credit rose sixfold and the fleet fell behind its control). The session's start count is now the highest count held
        # in the first `calibrate` ticks after a power-on, however long one count was held in them; no objective is sensed inside that time
        self.calibrate, self.born = calibrate, np.full(n, -1, np.int64)
        self.coin_ref = np.full(n, -1, np.int64)
        self.star_ref = np.full(n, -1, np.int64)
        self.star_high = np.full(n, -1, np.int64)
        self.star_for = np.zeros(n, np.int64)
        self.last_read = np.full(n, -1, np.int64)
        self.calibrating = np.zeros(n, bool)
        self.alt, self.alt_for = np.full(n, -1, np.int64), np.zeros(n, np.int64)
        self.pending = [[] for _ in range(n)]
        self.off = np.zeros(n, np.int64)
        self.hist = [deque(maxlen=max(hold, star_hold)) for _ in range(n)]

    def reset(self, first):
        for i in np.flatnonzero(first):
            self.coin_ref[i] = self.star_ref[i] = self.star_high[i] = self.alt[i] = self.last_read[i] = -1
            self.off[i] = self.star_for[i] = self.alt_for[i] = 0
            self.calibrating[i], self.born[i] = True, -1
            self.hist[i].clear()
            self.pending[i].clear()

    def step(self, t, coins, stars, shown, dark, *, with_levels=False):
        out = []
        for i in range(self.n):
            h = self.hist[i]
            if self.born[i] < 0:
                self.born[i] = t
            h.append((t, int(coins[i]) if shown[i] and not dark[i] else -1, int(stars[i]) if not dark[i] else -1))
            self.off[i] = 0 if h[-1][1] >= 0 else self.off[i] + 1
            if self.off[i] >= self.gap:
                self.coin_ref[i] = -1
            c = [x[1] for x in list(h)[-self.hold:]]
            if len(c) == self.hold and c[0] >= 0 and all(v == c[0] for v in c):
                v = c[0]
                if self.coin_ref[i] < 0:
                    self.coin_ref[i] = v
                elif 1 <= v - self.coin_ref[i] <= self.step_max:
                    out.append((i, list(h)[-self.hold][0], "coin", int(v - self.coin_ref[i])))
                    self.coin_ref[i] = v
            s = [x[2] for x in list(h)[-self.star_hold:]]
            if len(s) == self.star_hold and s[0] >= 0 and all(v == s[0] for v in s):
                v = s[0]
                source = list(h)[-self.star_hold][0]
                if self.calibrating[i]:
                    self.star_high[i] = max(self.star_high[i], v)
                if self.calibrating[i] and (v != self.star_ref[i] or source - self.last_read[i] > self.gap):
                    self.star_for[i] = 0
                    self.star_ref[i] = v
                elif self.star_ref[i] < 0:
                    self.star_ref[i] = v
                elif v == self.star_ref[i] + 1:
                    if v > self.star_high[i] and source - self.last_read[i] <= self.gap:
                        self.pending[i].append((v, source))
                    self.star_ref[i], self.star_for[i] = v, 0
                if v == self.star_ref[i]:
                    self.last_read[i] = t
                    self.star_for[i], self.alt_for[i] = self.star_for[i] + 1, 0
                else:
                    self.star_for[i], self.alt_for[i], self.alt[i] = 0, self.alt_for[i] + 1 if v == self.alt[i] else 1, v
                    if v < self.star_ref[i] and self.alt_for[i] >= self.star_sure:
                        self.star_ref[i], self.star_for[i], self.alt_for[i] = v, self.alt_for[i], 0
                if self.star_for[i] >= self.star_sure and (not self.calibrating[i] or t - self.born[i] >= self.calibrate):
                    self.calibrating[i] = False
                    out.extend((i, tick, "star", value if with_levels else 1) for value, tick in self.pending[i] if self.star_high[i] < value <= self.star_ref[i])
                    self.star_high[i] = max(self.star_high[i], self.star_ref[i])
                    self.pending[i].clear()
        return out

    def held(self, i):
        return max(0, int(self.star_ref[i]) - len(self.pending[i]))

    def settled(self, t, oldest):
        latest = max(0, t + 2 - max(self.hold, self.star_hold))
        return [min([latest] + [at for _, at in rows if at >= oldest]) for rows in self.pending]

    def steady(self):
        return (self.star_ref >= 0) & (self.star_for >= self.star_sure)
