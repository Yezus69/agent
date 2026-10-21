import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.chain import CEIL, FLOOR
from couch.agent.motor import ARRIVE, DEALT, DEATH, ENTRY, EXIT, FADE, H, HIT, WET, Res, Store, heat, layout, tokmap


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


class Hurt(nn.Module):
    def __init__(self, w=128, heads=4, classes=8):
        super().__init__()
        self.body = nn.Sequential(conv(5, 32, 2), conv(32, 48, 2), conv(48, 64), conv(64, 96, 2), conv(96, 96), conv(96, w, 2), conv(w, w))
        self.att = nn.Conv2d(w, heads, 1)
        self.state = nn.Sequential(nn.Linear(w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, classes))
        self.pair = nn.Sequential(nn.Linear(3 * w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 240), torch.linspace(-1, 1, 320), indexing="ij")
        self.register_buffer("pos", torch.stack([xx, yy])[None])
        self.register_buffer("wetok", torch.ones(()))

    def feat(self, img):
        x = img.permute(0, 3, 1, 2).float() / 127.5 - 1
        h = self.body(torch.cat([x, self.pos.expand(len(x), -1, -1, -1)], 1))
        a = self.att(h).flatten(2).softmax(-1)
        return torch.cat([h.mean((2, 3)), (h.flatten(2)[:, None] * a[:, :, None]).sum(-1).flatten(1)], 1)

    def pairlogit(self, fa, fb):
        return self.pair(torch.cat([fa, fb, fb - fa], 1))

    @torch.no_grad()
    def drop(self, fa, fb):
        return torch.sigmoid(self.pairlogit(fa, fb)[:, 0])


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


class Dealt(nn.Module):
    def __init__(self, w=128, heads=4, gap=10, th=0.5):
        super().__init__()
        self.eye = Hurt(w, heads)
        self.head = nn.Sequential(nn.Linear(3 * w * (heads + 1), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.register_buffer("gap", torch.tensor(gap))
        self.register_buffer("th", torch.tensor(th))

    def feat(self, img):
        return self.eye.feat(img)

    def logit(self, fa, fb):
        return self.head(torch.cat([fa, fb, fb - fa], 1))[:, 0]


class Pulse:
    def __init__(self, n, th, k=2, refr=20):
        self.th, self.k, self.refr, self.run, self.last = th, k, refr, np.zeros(n, int), np.full(n, 10 ** 9)

    def step(self, p, ok):
        self.run = np.where((p >= self.th) & ok, self.run + 1, 0)
        ev = (self.run == self.k) & (self.last >= self.refr)
        self.last = np.where(ev, 0, self.last + 1)
        return ev


LV = np.array([8, 7, 7, 5, 3, 1, 0])


class Hits:
    def __init__(self, n, k=6, m=10, j=3, th=0.5, refr=30, w=0, alone=False, wetback=30, back=100, bands=True):
        self.k, self.m, self.j, self.th, self.refr, self.w, self.alone, self.wetback, self.back, self.bands = k, m, j, th, refr, w, alone, wetback, back, bands
        self.t, self.s, self.age, self.cand, self.run = 0, np.zeros(n, int), np.zeros(n, int), np.full(n, -1), np.zeros(n, int)
        self.fresh, self.prun, self.pt, self.wrun = np.ones(n, bool), np.zeros(n, int), np.full(n, -10 ** 9), np.zeros(n, int)
        self.wett, self.last, self.up, self.prev = np.full(n, -10 ** 9), np.full(n, 10 ** 9), np.full(n, -10 ** 9), np.zeros(n, int)

    def step(self, band, wet, p, dark):
        self.t += 1
        self.wrun = np.where(wet & ~dark, self.wrun + 1, 0)
        self.wett = np.where(self.wrun >= 3, self.t, self.wett)
        self.prun = np.where((p >= self.th) & ~dark, self.prun + 1, 0)
        self.pt = np.where(self.prun > 0, self.t, self.pt)
        self.run = np.where(band == self.cand, self.run + 1, 1)
        self.cand = band.copy()
        conf = (self.run == self.k) & (band != self.s) & ~dark
        bev = conf & (LV[band] < LV[self.s]) & ((self.s != 0) | (band != 1)) & (self.age >= self.m) & ~self.fresh & (self.t - self.pt <= self.w if self.w else True) & self.bands
        bev &= (LV[band] != LV[self.prev]) | (self.t - self.up > self.back)
        rise = conf & (LV[band] > LV[self.s])
        self.prev, self.up = np.where(rise, self.s, self.prev), np.where(rise, self.t, self.up)
        self.s, self.age = np.where(conf, band, self.s), np.where(conf, self.k, self.age + 1)
        self.fresh = (self.fresh & (self.run < self.k)) | dark
        self.cand[dark], self.run[dark] = -1, 0
        hit = (bev | (self.alone & (self.prun == self.j))) & ~dark & (self.t - self.wett > self.wetback) & (self.last >= self.refr)
        self.last = np.where(hit, 0, self.last + 1)
        return hit


PAIR = dict(k=1, m=0, j=1, th=0.5, refr=15, w=0, alone=True, back=0, bands=False)


class Sense:
    def __init__(self, hurt, danger, n, dev, gap=8, back=30, dealer=None):
        self.hurt, self.danger, self.gap, self.back, self.dealer = hurt, danger, gap, back, dealer
        self.dring, self.dok, self.pd, self.dealts, self.dnow = None, None, torch.zeros(n, device=dev), 0, np.zeros(n, bool)
        self.pulse = Pulse(n, float(dealer.th)) if dealer is not None else None
        self.bands = hurt.state[-1].out_features == 8
        self.dec = Hits(n) if self.bands else Hits(n, **PAIR)
        self.ring, self.t = None, 0
        self.p, self.risk, self.hits = torch.zeros(n, device=dev), torch.zeros(n, 3, device=dev), 0
        self.meter, self.prob = np.full(n, 255, np.uint8), np.zeros((n, 8), np.float32)
        self.lowt, self.onset = np.full(n, -10 ** 9), np.full(n, -10 ** 9)
        self.dark, self.low = np.zeros(n, bool), np.zeros(n, bool)

    @torch.no_grad()
    def step(self, frames, tok3, foot3, d):
        self.t += 1
        f = self.hurt.feat(frames)
        self.ring = f[None].repeat(self.gap + 1, 1, 1) if self.ring is None else torch.cat([self.ring[1:], f[None]])
        self.ring[:, d] = f[d]
        self.p = self.hurt.drop(self.ring[0], self.ring[-1])
        lum = (frames.float() @ torch.tensor([0.299, 0.587, 0.114], device=frames.device)).mean((1, 2)).cpu().numpy()
        dark = (lum < FLOOR) | (lum > CEIL)
        on = dark & ~self.dark
        self.low[on], self.onset[on] = self.t - self.lowt[on] <= self.back, self.t
        self.dark = dark
        band, wet = np.zeros(len(lum), int), np.zeros(len(lum), bool)
        if self.bands:
            z = self.hurt.state(f)
            self.prob = torch.cat([z[:, :7].softmax(1), torch.sigmoid(z[:, 7:])], 1).float().cpu().numpy()
            band = self.prob[:, :7].argmax(1)
            self.meter = np.where(dark, 255, band).astype(np.uint8)
            self.lowt = np.where(~dark & (self.prob[:, 4:7].sum(1) >= 0.5), self.t, self.lowt)
            wet = (self.prob[:, 7] >= 0.5) if self.hurt.wetok > 0 else (self.meter == 1)
        hit = self.dec.step(band, wet, self.p.float().cpu().numpy(), dark | d.cpu().numpy())
        self.hits += int(hit.sum())
        bits = np.where(self.dec.wrun >= 3, WET, 0).astype(np.uint8) | np.where(hit, HIT, 0).astype(np.uint8)
        self.risk = self.danger(tok3, foot3)
        if self.dealer is not None:
            bits |= np.where(self.deal(frames, dark, d), DEALT, 0).astype(np.uint8)
        return bits, self.meter.copy()

    def deal(self, frames, dark, d):
        f, g = self.dealer.feat(frames), int(self.dealer.gap) + 1
        ok = torch.as_tensor(~dark, device=f.device)
        if self.dring is None:
            self.dring, self.dok = f[None].repeat(g, 1, 1), ok[None].repeat(g, 1)
        self.dring, self.dok = torch.cat([self.dring[1:], f[None]]), torch.cat([self.dok[1:], ok[None]])
        self.dring[:, d], self.dok[:, d] = f[d], False
        self.pd = torch.sigmoid(self.dealer.logit(self.dring[0], self.dring[-1]))
        self.dnow = self.pulse.step(self.pd.float().cpu().numpy(), self.dok.all(0).cpu().numpy())
        self.dealts += int(self.dnow.sum())
        return self.dnow

    def dealt(self, i):
        return bool(self.dnow[i])

    def died(self, i):
        return bool(self.low[i]) if self.bands else None


def outcome(why, low):
    if why == "enter":
        return ENTRY
    if why in ("fade", "exit"):
        return DEATH | FADE if low or (low is None and why == "fade") else FADE | (EXIT if why == "exit" else 0)
    return 0


def load_dealt(path, dev):
    sd = torch.load(path, map_location=dev)
    m = Dealt(gap=int(sd["gap"]), th=float(sd["th"])).to(dev).eval()
    m.load_state_dict(sd)
    return m


def load(hurt_path, danger_path, n, dev, dealt_path=""):
    sd = torch.load(hurt_path, map_location=dev)
    h, g = Hurt(classes=sd["state.3.weight"].shape[0]).to(dev).eval(), Danger().to(dev).eval()
    sd.setdefault("wetok", torch.zeros(()))
    h.load_state_dict(sd)
    g.load_state_dict(torch.load(danger_path, map_location=dev))
    return Sense(h, g, n, dev, dealer=load_dealt(dealt_path, dev) if dealt_path else None)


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
    R = min((root / f"{c}.bin").stat().st_size // (n * np.dtype(dt).itemsize * int(np.prod(sh))) for c, (dt, sh) in cols.items() if c not in Store.FILL)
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
