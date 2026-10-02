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
READ = ("The image shows {n} numbered frames of Super Mario 64 (Nintendo 64), each upscaled 2x, the number written above each frame. For EVERY frame read the "
        "heads-up display and the scene. In this game the HUD shows the lives count next to Mario's head at the top left, the star count at the top right, a coin "
        "counter (coin icon, x, number) at the top only while Mario is inside a course, and a round POWER meter at the top centre only while Mario is hurt or under water. "
        "Answer with JSON only: a list of {n} objects with keys frame (1-{n}), black (bool: the frame is black or a fade with no game view), text_box (bool: a dialogue "
        "or message box is on screen), scene (\"grounds\" outside the castle, \"castle\" inside the castle, \"course\" inside a course level, \"menu\" for star select, pause, "
        "title or score screens, \"other\"), coins (int, the coin count shown; null when no coin counter is shown), stars (int or null), lives (int or null), "
        "health (int 0-8 slices left in the POWER meter when it is shown; 8 when Mario is in play and it is not shown; null otherwise), "
        "hud (list of the HUD elements actually visible in the frame, among \"lives\", \"coins\", \"stars\", \"power\"). "
        "Read the digits exactly as displayed; never guess a number you cannot read.")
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


class Relabel:
    def __init__(self, s2, base, out, every=30.0, need=100, per=4, cap=2000, rate=0.002, calls=6, seed=0, device="cuda", steps=3000, keep=4000):
        self.s2, self.base, self.out, self.every, self.need, self.per, self.rate, self.calls, self.device, self.steps = s2, base, Path(out), every * 60, need, per, rate, calls, device, steps
        self.rng, self.pool, self.jobs, self.sent = np.random.default_rng([seed, 47]), deque(maxlen=cap), [], deque()
        self.prev, self.reader, self.current, self.fitting, self.last, self.tick, self.fits = None, None, None, None, time.time(), 0, []
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows = {k: v for k, v in (json.loads((self.out / "labels.json").read_text()) if (self.out / "labels.json").exists() else {}).items()}
        self.jpgs = dict(unpack(self.out / "frames.npz")) if (self.out / "frames.npz").exists() else {}
        self.fresh, self.keep = 0, keep

    def offer(self, frames, read):
        key = np.stack([np.asarray(read[k]) for k in SLOTS], 1)
        pick = self.rng.random(len(frames)) < self.rate
        if self.prev is not None:
            pick |= (key != self.prev).any(1)
        self.prev, self.tick = key, self.tick + 1
        for i in np.flatnonzero(pick):
            b = io.BytesIO()
            Image.fromarray(np.ascontiguousarray(frames[i])).save(b, "JPEG", quality=90)
            self.pool.append((f"live{self.tick}:{i}", b.getvalue()))
        self.step()

    def step(self):
        now = time.time()
        for job in [j for j in self.jobs if j[0].done()]:
            self.jobs.remove(job)
            try:
                a = job[0].result()
            except Exception:
                a = None
            for o in a if isinstance(a, list) else []:
                try:
                    j = int(o.get("frame", 0)) - 1
                except (TypeError, ValueError, AttributeError):
                    continue
                if 0 <= j < len(job[1]):
                    src, b = job[1][j]
                    self.rows[src], self.jpgs[src], self.fresh = {q: o.get(q) for q in KEYS}, b, self.fresh + 1
        while self.sent and now - self.sent[0] > 60:
            self.sent.popleft()
        while len(self.sent) < self.calls and len(self.pool) >= self.per:
            batch = [self.pool.popleft() for _ in range(self.per)]
            self.jobs.append((self.s2.ask(READ.format(n=len(batch)), [np.asarray(sheet([decode(b) for _, b in batch]))], key="hud"), batch))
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
        base = [(k, b, json.loads(Path(lj).read_text())) for fz, lj in self.base for k, b in unpack(fz)]
        base = [(k, b, lab[k]) for k, b, lab in base if k in lab]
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


class Referee:
    def __init__(self, s2, relabel=None, keys=("stars", "lives"), cool=100):
        self.s2, self.relabel, self.keys, self.cool = s2, relabel, tuple(keys), cool
        self.jobs, self.override, self.last, self.calls, self.changed, self.n = {}, {}, {}, 0, 0, 0

    def reset(self, i):
        self.override.pop(i, None)
        self.last.pop(i, None)
        self.jobs.pop(i, None)

    def offer(self, i, frame, read, raw, clock):
        if i in self.jobs or clock - self.last.get(i, -10 ** 9) < self.cool:
            return False
        self.last[i], self.n = clock, self.n + 1
        b = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(frame)).save(b, "JPEG", quality=90)
        self.jobs[i] = (self.s2.ask(READ.format(n=1), [np.asarray(sheet([np.asarray(frame)]))], key="hud", effort="low"), dict(read), dict(raw), clock, f"ref{self.n}:{i}", b.getvalue())
        self.calls += 1
        return True

    def poll(self, clock):
        out = []
        for i, (f, read, raw, t0, src, b) in list(self.jobs.items()):
            if not f.done():
                continue
            del self.jobs[i]
            try:
                a = f.result()
            except Exception:
                a = None
            rows = a if isinstance(a, list) else [a] if isinstance(a, dict) else []
            o = rows[0] if rows and isinstance(rows[0], dict) else None
            if o is None:
                out.append((i, None, None, None, int(clock[i] - t0), b))
                continue
            if self.relabel is not None:
                self.relabel.rows[src], self.relabel.jpgs[src], self.relabel.fresh = {q: o.get(q) for q in KEYS}, b, self.relabel.fresh + 1
            if not (isinstance(o.get(self.keys[0]), (int, float)) and o[self.keys[0]] >= 0):
                out.append((i, None, None, None, int(clock[i] - t0), b))
            for k in self.keys:
                v = o.get(k)
                if isinstance(v, (int, float)) and v >= 0:
                    if int(v) != read[k]:
                        self.override.setdefault(i, {})[k] = (raw[k], int(v))
                        self.changed += read[k] >= 0
                    out.append((i, k, read[k], int(v), int(clock[i] - t0), b))
        return out

    def value(self, i, k, reader):
        o = self.override.get(i, {}).get(k)
        return o[1] if o is not None and o[0] == reader else reader

    def stats(self):
        return {"referee_calls": self.calls, "referee_changed": self.changed, "referee_pending": len(self.jobs)}
