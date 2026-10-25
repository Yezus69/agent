import json
import os
from pathlib import Path

import numpy as np

LEVEL = np.array([8.0, 8.0, 7.0, 5.5, 3.5, 1.5, 0.0])
RATE = {"stars": 1.0, "coins": 0.01, "lives": 0.5, "band": 0.06, "goal": 0.2}
COIN_UP, COIN_DOWN, LIFE_DOWN, LIFE_UP, BAND, STAR, GOAL, MASKED = 1, 2, 4, 8, 16, 32, 64, 128
FIELDS = ("band", "lives", "coins", "stars")
DONE, CUT, DIED = 1, 2, 4
PARAMS = {"k": 20, "kc": 30, "mask": 100, "dark": 3, "pre": 0, "risk": 150, "cap": 5, "hold": 300, "band": 0, "seen": 0.9}
LABELS = "/home/yezus/agent/runs/s5/loopon/labels"


def readings(count, hud=None):
    count = np.asarray(count).astype(np.int64)
    dark = (count < 0).all(-1)
    band = np.asarray(hud)[..., 0].astype(np.int64) if hud is not None else np.full(dark.shape, -1)
    band = np.where(dark | (band > 6), -1, band)
    return np.stack([band, count[..., 2], count[..., 0], count[..., 1]], -1), dark


class Ledger:
    def __init__(self, n, k=PARAMS["k"], kc=PARAMS["kc"], mask=PARAMS["mask"], dark=PARAMS["dark"], pre=PARAMS["pre"], risk=PARAMS["risk"], cap=PARAMS["cap"], hold=PARAMS["hold"], band=PARAMS["band"], seen=PARAMS["seen"]):
        self.n, self.k, self.kc, self.mask, self.dark, self.pre, self.risk, self.cap, self.hold, self.wband, self.seen = n, k, kc, mask, dark, pre, risk, cap, hold, band, seen
        self.pres = np.zeros(n)
        self.cur, self.cand = np.full((4, n), -1, np.int64), np.full((4, n), -1, np.int64)
        self.cn, self.ct = np.zeros((4, n), np.int64), np.zeros((4, n), np.int64)
        self.trig, self.dk, self.death = np.full((n, 8), -10 ** 9, np.int64), np.zeros(n, np.int64), np.full(n, -10 ** 9, np.int64)
        self.paid, self.count = set(), {}

    def masked(self, b, t):
        return bool(((self.trig[b] >= t - self.mask) & (self.trig[b] <= t + self.pre)).any())

    def moved(self, b, t):
        return self.risk <= 0 or bool(((self.trig[b] >= t - self.risk) & (self.trig[b] <= t)).any())

    def trigger(self, b, t):
        self.trig[b] = np.r_[self.trig[b, 1:], t]

    def step(self, t, val, dark, flags):
        val, flags, dark = np.array(val, np.int64), np.asarray(flags, np.int64), np.asarray(dark, bool)
        self.pres = np.where(dark, self.pres, self.pres + ((val[:, 2] >= 0) - self.pres) / 50.0)
        val[:, 2] = np.where(dark, -1, np.maximum(val[:, 2], 0))
        self.dk = np.where(dark, self.dk + 1, 0)
        for b in np.flatnonzero((self.dk >= self.dark) | ((flags & (DONE | CUT | DIED)) > 0)):
            self.trigger(b, t)
        out = []
        for f in range(4):
            v = val[:, f]
            ok = ~np.asarray(dark, bool) & (v >= 0)
            same = ok & (v == self.cur[f])
            self.cand[f], self.cn[f] = np.where(same, self.cur[f], self.cand[f]), np.where(same, 0, self.cn[f])
            again = ok & ~same & (v == self.cand[f])
            new = ok & ~same & ~again
            self.cn[f] = np.where(again, self.cn[f] + 1, np.where(new, 1, self.cn[f]))
            self.cand[f], self.ct[f] = np.where(new, v, self.cand[f]), np.where(new, t, self.ct[f])
            ready = ok & ~same & ((self.cn[f] == (self.kc if f == 2 else self.k)) | ((self.cn[f] == self.hold) & (f in (1, 3)) & (self.hold > 0)))
            init = ready & (self.cur[f] < 0)
            self.cur[f] = np.where(init, self.cand[f], self.cur[f])
            for b in np.flatnonzero(ready & ~init):
                e = self.event(f, int(b), int(self.ct[f, b]), int(self.cur[f, b]), int(self.cand[f, b]))
                if e is not None:
                    out.append(e)
        return out

    def event(self, f, b, t, old, new):
        d, name = new - old, FIELDS[f]
        long = self.hold > 0 and self.cn[FIELDS.index(name), b] >= self.hold
        if name in ("lives", "stars") and abs(d) != 1 or name == "lives" and not (self.moved(b, t) or long) or name == "stars" and self.hold > 0 and not long:
            return None
        if name == "coins" and (self.cap and (d > self.cap or d < 0 and (new != 0 or not self.moved(b, t))) or d > 0 and self.pres[b] < self.seen):
            return None
        self.cur[f, b], self.cn[f, b] = new, 0
        m = self.masked(b, t)
        r, src = 0.0, 0
        if name == "coins":
            r, src = (RATE["coins"] * d, COIN_UP) if d > 0 else (RATE["coins"] * d, COIN_DOWN)
            if d > 0 and m:
                r, src = 0.0, MASKED
        elif name == "lives":
            if d < 0:
                r, src = (-RATE["lives"], LIFE_DOWN) if t - self.death[b] > self.mask else (0.0, MASKED)
                self.death[b] = t
                self.trigger(b, t)
            else:
                r, src = (0.0, MASKED) if m else (RATE["lives"], LIFE_UP)
        elif name == "band":
            lo, hi = LEVEL[new], LEVEL[old]
            if lo >= hi:
                return None
            r, src = (0.0, MASKED) if m or lo == 0 or not self.wband else (-RATE["band"] * (hi - lo), BAND)
        else:
            r, src = (0.0, MASKED) if d > 0 and m else (RATE["stars"] * d, STAR)
        self.count[name] = self.count.get(name, 0) + 1
        return {"body": b, "tick": t, "field": name, "old": old, "new": new, "r": round(float(r), 4), "src": src}

    def pay(self, b, gid):
        key = f"{int(b)}|{gid}"
        if gid is None or key in self.paid:
            return 0.0
        self.paid.add(key)
        return RATE["goal"]

    def state(self):
        return {"paid": sorted(self.paid), "params": {"k": self.k, "kc": self.kc, "mask": self.mask, "dark": self.dark, "pre": self.pre, "risk": self.risk, "cap": self.cap, "hold": self.hold, "band": self.wband, "seen": self.seen}, "count": self.count}

    def load(self, st):
        self.paid = set(st.get("paid", []))


def label(root, **kw):
    root = Path(root)
    n = json.load(open(root / "meta.json"))["n"]
    cnt = np.fromfile(root / "count.bin", np.int16)
    R = len(cnt) // (n * 4)
    cnt = cnt[:R * n * 4].reshape(R, n, 4)
    flag = np.fromfile(root / "flag.bin", np.uint8)[:R * n].reshape(-1, n)
    tick = np.fromfile(root / "tick.bin", np.int64)[:R * n].reshape(-1, n)
    hp = root / "hud.bin"
    hud = np.fromfile(hp, np.int16)[:R * n * 4].reshape(-1, n, 4) if hp.exists() and hp.stat().st_size else None
    R = min(R, len(flag), len(tick), len(hud) if hud is not None else R)
    val, dark = readings(cnt[:R], hud[:R] if hud is not None else None)
    r, src, led, evs = np.zeros((R, n), np.float32), np.zeros((R, n), np.uint8), Ledger(n, **kw), []
    for t in range(R):
        if t and tick[t, 0] != tick[t - 1, 0] + 1:
            c, led = led.count, Ledger(n, **kw)
            led.count = c
        for e in led.step(t, val[t], dark[t], flag[t]):
            r[e["tick"], e["body"]] += e["r"]
            src[e["tick"], e["body"]] |= e["src"]
            evs.append(e)
    return r, src, evs, led


def name(root):
    return str(Path(root).resolve()).split("/runs/")[-1].replace("/", "_")


def write(root, out=LABELS, **kw):
    r, src, evs, led = label(root, **kw)
    Path(out).mkdir(parents=True, exist_ok=True)
    r.astype(np.float16).tofile(Path(out) / f"{name(root)}.r.bin")
    src.tofile(Path(out) / f"{name(root)}.src.bin")
    json.dump({"store": str(root), "rows": len(r), "params": led.state()["params"], "count": led.count}, open(Path(out) / f"{name(root)}.json", "w"))
    return len(r), led.count


def patch(root, col, row, body, n, value):
    p, dt = Path(root) / f"{col}.bin", np.float16 if col == "r" else np.uint8
    off = (int(row) * n + int(body)) * np.dtype(dt).itemsize
    fd = os.open(p, os.O_RDWR)
    try:
        old = np.frombuffer(os.pread(fd, np.dtype(dt).itemsize, off), dt)
        if len(old) == 0:
            return False
        new = np.array([old[0] + value], dt) if col == "r" else np.array([old[0] | value], dt)
        os.pwrite(fd, new.tobytes(), off)
        return True
    finally:
        os.close(fd)
