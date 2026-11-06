import io
import json
import threading
import time
import zlib
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

SCENES = ("grounds", "castle", "course", "menu", "other")
SHOWN = ("lives", "coins", "stars", "power")
FIELDS = {"black": 2, "text": 2, "scene": len(SCENES), "coins": 33, "stars": 33, "lives": 22, "health": 10, "shown": 8}
SLOTS = {"coins": 3, "stars": 3, "lives": 2}
KEYS = ("black", "text_box", "scene", "coins", "stars", "lives", "health", "hud")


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


def sheet(ims):
    h, w = ims[0].shape[0] * 2, ims[0].shape[1] * 2
    img = Image.new("RGB", (2 * w, ((len(ims) + 1) // 2) * (h + 24)))
    for j, im in enumerate(ims):
        x, y = (j % 2) * w, (j // 2) * (h + 24)
        img.paste(Image.fromarray(im).resize((w, h), Image.NEAREST), (x, y + 24))
        ImageDraw.Draw(img).text((x + 6, y + 4), f"#{j + 1}", fill=(255, 255, 0))
    return img


def unpack(path):
    with np.load(path) as z:
        src, jpg, off = z["src"], z["jpg"], z["off"]
    return [(str(src[i]), jpg[off[i]:off[i + 1]].tobytes()) for i in range(len(off) - 1)]


def decode(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def encode(im):
    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(im)).save(b, "JPEG", quality=90)
    return b.getvalue()


class Relabel:
    def __init__(self, s2, prompt, base, out, every=30.0, need=100, per=4, cap=2000, rate=0.0002, calls=2, checks=4, seed=0, device="cuda", steps=8000, keep=4000):
        self.s2, self.prompt, self.base, self.out, self.every, self.need, self.per, self.rate, self.calls, self.checks, self.device, self.steps = s2, prompt, base, Path(out), every * 60, need, per, rate, calls, checks, device, steps
        self.rng, self.pool, self.jobs, self.sent, self.asked, self.claims = np.random.default_rng([seed, 47]), deque(maxlen=cap), [], deque(), deque(), deque()
        self.prev, self.reader, self.current, self.fitting, self.last, self.fits, self.seen, self.verdicts = None, None, None, None, time.time(), [], [], []
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows = {k: v for k, v in (json.loads((self.out / "labels.json").read_text()) if (self.out / "labels.json").exists() else {}).items()}
        self.jpgs = dict(unpack(self.out / "frames.npz")) if (self.out / "frames.npz").exists() else {}
        self.fresh, self.keep = 0, keep

    def offer(self, frames, read, tick):
        key = np.stack([np.asarray(read[k]) for k in SLOTS], 1)
        pick = self.rng.random(len(frames)) < self.rate
        if self.prev is not None:
            pick |= (key != self.prev).any(1)
        self.prev = key
        self.pool.extend((i, tick, encode(frames[i])) for i in np.flatnonzero(pick))
        self.step()

    def claim(self, e, shots):
        self.claims.append(([(e, t, encode(im)) for t, im in shots], 0))

    def ask(self, batch):
        return self.s2.ask(self.prompt.format(n=len(batch)), [np.asarray(sheet([decode(b) for _, _, b in batch]))], key="hud")

    def step(self, final=False):
        now = time.time()
        for job in [j for j in self.jobs if j[0].done()]:
            self.jobs.remove(job)
            (f, batch, tries), got = job, {}
            try:
                a = f.result()
            except Exception:
                a = None
            for o in a if isinstance(a, list) else []:
                try:
                    j = int(o.get("frame", 0)) - 1
                except (TypeError, ValueError, AttributeError):
                    continue
                if 0 <= j < len(batch):
                    e, t, b = batch[j]
                    self.rows[f"live{t}:{e}"], self.jpgs[f"live{t}:{e}"], self.fresh, got[j] = {q: o.get(q) for q in KEYS}, b, self.fresh + 1, o.get("stars")
            stars = [s if type(s) is int and s >= 0 else None for s in map(got.get, range(len(batch)))]
            if tries is None:
                self.seen += [(e, t, s) for (e, t, _), s in zip(batch, stars) if s is not None]
            elif stars[0] is not None and stars.count(stars[0]) == len(stars):
                self.verdicts.append((*batch[-1][:2], stars[0]))
            elif tries == 0:
                self.claims.appendleft((batch, 1))
            else:
                self.verdicts.append((*batch[-1][:2], None))
        for q in (self.sent, self.asked):
            while q and now - q[0] > 60:
                q.popleft()
        while len(self.asked) < self.checks and self.claims:
            batch, tries = self.claims.popleft()
            self.jobs.append((self.ask(batch), batch, tries))
            self.asked.append(now)
        if final:
            return
        while len(self.sent) < self.calls and len(self.pool) >= self.per:
            batch = [self.pool.popleft() for _ in range(self.per)]
            self.jobs.append((self.ask(batch), batch, None))
            self.sent.append(now)
        if self.fitting is None and self.fresh >= self.need and now - self.last >= self.every:
            self.last, self.fresh = now, 0
            self.save()
            self.fitting = threading.Thread(target=self.refit, args=(dict(self.rows), dict(self.jpgs)), daemon=True)
            self.fitting.start()
        elif self.fitting is not None and not self.fitting.is_alive():
            self.fitting = None

    def save(self):
        for k in list(self.rows)[:max(0, len(self.rows) - self.keep)]:
            self.rows.pop(k, None)
            self.jpgs.pop(k, None)
        (self.out / "labels.json").write_text(json.dumps(self.rows))
        srcs = list(self.jpgs)
        np.savez(self.out / "frames.npz", src=np.array(srcs), jpg=np.frombuffer(b"".join(self.jpgs[k] for k in srcs), np.uint8), off=np.cumsum([0] + [len(self.jpgs[k]) for k in srcs]))

    def refit(self, rows, jpgs, current=None):
        base = [(k, b, lab[k]) for fz, lj in self.base for lab in [json.loads(Path(lj).read_text())] for k, b in unpack(fz) if k in lab]
        live = [(k, jpgs[k], rows[k]) for k in sorted(rows) if k in jpgs]
        held = np.array([zlib.crc32(k.split(":")[0].encode()) % 5 == 0 for k, _, _ in base] + [j % 5 == 0 for j in range(len(live))])
        X = np.stack([decode(b) for _, b, _ in base + live])
        T = targets([r for _, _, r in base + live])
        v = fit(X[~held], {k: t[~held] for k, t in T.items()}, steps=self.steps, device=self.device)
        path = self.out / f"reader_{len(self.fits):03d}.pt"
        torch.save(v, path)
        for old in sorted(self.out.glob("reader_*.pt"))[:-10]:
            if not any(f.get("accepted") and f["path"] == str(old) for f in self.fits[-10:]):
                old.unlink(missing_ok=True)
        new, old = Reader(path, self.device), current or self.current
        Th = {k: torch.as_tensor(t[held], device=self.device) for k, t in T.items()}
        nb, part = len(base), np.flatnonzero(held)
        score = lambda r, m: accuracy(torch.cat([r.logits(X[part[m][s:s + 128]]) for s in range(0, int(m.sum()), 128)]), {k: t[torch.as_tensor(m, device=self.device)] for k, t in Th.items()})
        on_base, on_live = part < nb, part >= nb
        got = {"base": [score(new, on_base), score(old, on_base)] if on_base.any() else None, "live": [score(new, on_live), score(old, on_live)] if on_live.any() else None}
        mean = lambda a: np.mean([a[k][0] for k in SLOTS])
        ok = got["live"] is not None and mean(got["live"][0]) > mean(got["live"][1]) and (got["base"] is None or mean(got["base"][0]) >= mean(got["base"][1]) - 0.01)
        self.fits.append({"path": str(path), "accepted": bool(ok), "live": len(live), "base": nb, "acc": {k: [round(mean(x[0]), 3), round(mean(x[1]), 3)] for k, x in got.items() if x}})
        (self.out / "fits.json").write_text(json.dumps(self.fits))
        if ok:
            self.reader = new


class Ledger:
    def __init__(self, n, hold=3, star_hold=5, step=5, gap=30, star_sure=300):
        self.n, self.hold, self.star_hold, self.step_max, self.gap, self.star_sure = n, hold, star_hold, step, gap, star_sure
        self.coin_ref = np.full(n, -1, np.int64)
        self.star_ref = np.full(n, -1, np.int64)
        self.star_for = np.zeros(n, np.int64)
        self.alt, self.alt_for, self.pend = np.full(n, -1, np.int64), np.zeros(n, np.int64), np.full(n, -1, np.int64)
        self.off = np.zeros(n, np.int64)
        self.hist = [deque(maxlen=max(hold, star_hold)) for _ in range(n)]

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
                    out.append((i, list(h)[-self.hold][0] - 1, "coin", int(v - self.coin_ref[i])))
                    self.coin_ref[i] = v
            s = [x[2] for x in list(h)[-self.star_hold:]]
            if len(s) == self.star_hold and s[0] >= 0 and all(v == s[0] for v in s):
                v = s[0]
                if self.star_ref[i] < 0:
                    self.star_ref[i] = v
                elif v == self.star_ref[i] + 1:
                    self.star_ref[i], self.star_for[i], self.pend[i] = v, 0, list(h)[-self.star_hold][0] - 1
                if v == self.star_ref[i]:
                    self.star_for[i], self.alt_for[i] = self.star_for[i] + 1, 0
                    if self.pend[i] >= 0 and self.star_for[i] >= self.star_sure:
                        out.append((i, int(self.pend[i]), "star", 1))
                        self.pend[i] = -1
                else:
                    self.star_for[i], self.alt_for[i], self.alt[i] = 0, self.alt_for[i] + 1 if v == self.alt[i] else 1, v
                    if v < self.star_ref[i] and self.alt_for[i] >= self.star_sure:
                        self.star_ref[i], self.star_for[i], self.alt_for[i], self.pend[i] = v, self.alt_for[i], 0, -1
        return out

    def held(self, i):
        return max(0, int(self.star_ref[i]) - int(self.pend[i] >= 0))

    def steady(self):
        return (self.star_ref >= 0) & (self.star_for >= self.star_sure)
