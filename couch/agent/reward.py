import json

import numpy as np


def mass(prob, thr=0.5):
    return (prob * (prob > thr)).sum((1, 2))


class Checker:
    def __init__(self, fn, workers=4, queue=8, cap=3000):
        from concurrent.futures import ThreadPoolExecutor

        self.fn, self.pool, self.pending, self.queue, self.cap, self.calls = fn, ThreadPoolExecutor(workers), {}, queue, cap, 0

    def submit(self, i, frame):
        if i in self.pending or len(self.pending) >= self.queue or self.calls >= self.cap:
            return False
        self.pending[i], self.calls = self.pool.submit(self.fn, frame.copy()), self.calls + 1
        return True

    def poll(self):
        out = {}
        for i, f in list(self.pending.items()):
            if f.done():
                del self.pending[i]
                try:
                    out[i] = f.result() or {}
                except Exception:
                    out[i] = {}
        return out


class Task:
    def __init__(self, n, reader, log, coin=1.0, star=50.0, death=20.0, entry=5.0, cap=8, arm=3, off=10, dark=20, agree=3, settle=30, shuffle=False):
        self.reader, self.log = reader, log
        self.coin, self.star, self.death, self.entry, self.cap, self.arm, self.off, self.dark, self.agree, self.settle, self.shuffle = coin, star, death, entry, cap, arm, off, dark, agree, settle, shuffle
        self.on, self.onrun, self.offrun, self.black = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
        self.prev = {k: np.full(n, -1) for k in ("coins", "stars", "lives")}
        self.same = {k: np.zeros(n, int) for k in self.prev}
        self.val = {k: np.full(n, -1) for k in self.prev}
        self.low = np.zeros(n, int)
        self.t, self.at, self.clock = np.zeros(n, int), np.zeros(n, int), np.full(n, -1)
        self.coins, self.picks, self.starred, self.valid = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, int)
        self.deaths, self.window = 0, []

    def __call__(self, env, frames, patches, d):
        n = len(frames)
        v = self.reader(frames)
        self.clock = np.where(d, 0, self.clock + 1)
        for i in np.flatnonzero(d & self.on):
            self.close(i, False)
        for k in self.prev:
            self.prev[k][d], self.val[k][d], self.same[k][d] = -1, -1, 0
        self.on[d], self.onrun[d], self.offrun[d] = False, 0, 0
        raw = {k: np.asarray(v[k]) for k in self.prev}
        for k in raw:
            self.same[k] = np.where((raw[k] == self.prev[k]) & (raw[k] >= 0), self.same[k] + 1, 1)
        new = {k: np.where(self.same[k] >= self.agree, raw[k], self.val[k]) for k in raw}
        self.black = frames[:, ::8, ::8].mean((1, 2, 3)) < self.dark
        c = np.asarray(v["course"], bool) & ~self.black & ~d
        self.onrun, self.offrun = np.where(c, self.onrun + 1, 0), np.where(c, 0, self.offrun + 1)
        start = ~self.on & (self.onrun >= self.arm)
        stop = self.on & (self.offrun >= self.off)
        both = lambda k: (new[k] >= 0) & (self.val[k] >= 0)
        self.low = np.where(self.on & (new["coins"] >= 0) & (new["coins"] < self.coins), self.low + 1, 0)
        self.coins = np.where(self.low >= self.settle, new["coins"], self.coins)
        picks = np.clip(np.where(new["coins"] >= 0, new["coins"] - self.coins, 0), 0, self.cap) * self.on
        starev = both("stars") & (new["stars"] > self.val["stars"])
        died = both("lives") & (new["lives"] < self.val["lives"])
        self.deaths += int(died.sum())
        self.starred |= starev
        dark = stop & self.black & ~self.starred
        paid = np.roll(picks, 1) if self.shuffle else picks
        r = self.coin * paid + self.star * starev + self.entry * start - self.death * dark
        for i in np.flatnonzero(start):
            self.t[i], self.at[i], self.coins[i], self.picks[i], self.starred[i], self.valid[i] = 0, self.clock[i], max(new["coins"][i], 0), 0, False, 0
        self.on = (self.on | start) & ~stop
        self.t += self.on
        self.valid += self.on & (raw["coins"] >= 0)
        self.coins = np.where(self.on, np.maximum(self.coins, new["coins"]), self.coins)
        self.picks += picks
        for i in np.flatnonzero(stop):
            self.close(i, bool(dark[i]))
        self.val, self.prev = new, raw
        return r.astype(np.float32), stop | d, self.on.copy()

    def close(self, i, dark):
        row = {"env": int(i), "entry": int(self.at[i]), "ticks": int(self.t[i]), "coins": int(self.coins[i]), "picks": int(self.picks[i]), "valid": round(float(self.valid[i] / max(self.t[i], 1)), 3), "dark": dark, "star": bool(self.starred[i])}
        self.window.append(row)
        with open(self.log, "a") as f:
            f.write(json.dumps(row) + "\n")

    def active(self):
        return self.on

    def label(self, i):
        return ("course" if self.on[i] else "net"), f"c{self.val['coins'][i]}s{self.val['stars'][i]}l{self.val['lives'][i]}"

    def stats(self):
        w, self.window, deaths, self.deaths = self.window, [], self.deaths, 0
        ticks = sum(x["ticks"] for x in w)
        return {"visits": len(w), "picks": sum(x["picks"] for x in w), "picks_per_min": round(600 * sum(x["picks"] for x in w) / max(ticks, 1), 2), "coins_med": float(np.median([x["coins"] for x in w])) if w else None,
                "coins_max": max((x["coins"] for x in w), default=None), "dark_ends": sum(x["dark"] for x in w), "hud_deaths": deaths, "stars": sum(x["star"] for x in w), "valid": round(float(np.mean([x["valid"] for x in w])), 3) if w else None}
