import json

import numpy as np

OBJECTIVE = ("{brief}\n\nYou are System 2 of this agent. System 1 reads these counters off the screen every tick: {counters}. It learns by reinforcement from the "
             "rewards defined here and from nothing else, and it learns only from rewards it meets often (several times a minute): a reward it has never received "
             "teaches it nothing, however large. Choose the counter whose rise is the objective, and the counters whose rise pays often on the way to it, weighted so "
             "the objective itself pays the most. Reply only JSON: {{\"progress\": {{\"<counter>\": <reward per unit gained>}}, \"success\": \"<counter>\", "
             "\"success_reward\": <number>, \"life_lost_cost\": <number>, \"why\": \"<at most 20 words>\"}}. Progress pays per unit gained inside one visit to a "
             "level; a life lost ends the visit.")


def objective(s2, brief, log, counters=("coins", "stars", "lives", "health")):
    a = s2.ask(OBJECTIVE.format(brief=brief, counters=", ".join(counters)), key="objective", effort="medium").result(300)
    if not isinstance(a, dict):
        raise RuntimeError("System 2 gave no objective")
    prog = a.get("progress") if isinstance(a.get("progress"), dict) else {}
    w = {"coin": float(prog.get("coins", 0) or 0), "star": float(a.get("success_reward", 0) or 0) if a.get("success") == "stars" else 0.0, "death": abs(float(a.get("life_lost_cost", 0) or 0))}
    if w["coin"] > 0:
        w = {k: v / w["coin"] for k, v in w.items()}
    with open(log, "w") as f:
        f.write(json.dumps({"answer": a, "weights": w}, indent=1))
    return w


class Task:
    def __init__(self, n, reader, log, coin=1.0, star=50.0, death=20.0, entry=5.0, cap=3, arm=50, off=10, dark=20, agree=3, sure=10, settle=30, shuffle=False):
        self.reader, self.log = reader, log
        self.coin, self.star, self.death, self.entry, self.cap, self.arm, self.off, self.dark, self.shuffle = coin, star, death, entry, cap, arm, off, dark, shuffle
        self.agree, self.settle = {"coins": agree, "stars": sure, "lives": sure}, settle
        self.on, self.black, self.seen_black, self.due, self.entered = (np.zeros(n, bool) for _ in range(5))
        self.onrun, self.offrun, self.low, self.bank = (np.zeros(n, int) for _ in range(4))
        self.prev = {k: np.full(n, -1) for k in self.agree}
        self.same = {k: np.zeros(n, int) for k in self.agree}
        self.val = {k: np.full(n, -1) for k in self.agree}
        self.smax, self.coins, self.clock = np.full(n, -1), np.full(n, -1), np.full(n, -1)
        self.t, self.at, self.picks, self.valid, self.starred = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
        self.deaths, self.window = 0, []

    def reset(self, i):
        for k in self.agree:
            self.prev[k][i], self.val[k][i], self.same[k][i] = -1, -1, 0
        self.on[i], self.onrun[i], self.offrun[i], self.smax[i], self.bank[i], self.due[i], self.entered[i], self.coins[i] = False, 0, 0, -1, 0, False, False, -1

    def __call__(self, env, frames, patches, d):
        v = self.reader(frames)
        self.clock = np.where(d, 0, self.clock + 1)
        for i in np.flatnonzero(d):
            if self.on[i]:
                self.close(i, False)
            self.reset(i)
        raw, new = {k: np.asarray(v[k]) for k in self.agree}, {}
        for k, need in self.agree.items():
            self.same[k] = np.where((raw[k] == self.prev[k]) & (raw[k] >= 0), self.same[k] + 1, 1)
            new[k] = np.where(self.same[k] >= need, raw[k], self.val[k])
        self.black = frames[:, ::8, ::8].mean((1, 2, 3)) < self.dark
        c = np.asarray(v["course"], bool) & (raw["coins"] >= 0) & ~self.black & ~d
        self.onrun, self.offrun = np.where(c, self.onrun + 1, 0), np.where(c, 0, self.offrun + 1)
        was = self.on.copy()
        start, stop = ~was & (self.onrun >= self.arm), was & (self.offrun >= self.off)
        self.seen_black |= was & self.black
        for i in np.flatnonzero(start):
            self.t[i], self.at[i], self.coins[i], self.picks[i], self.starred[i], self.valid[i], self.seen_black[i], self.low[i] = 0, self.clock[i], -1, 0, False, 0, False, 0
        self.on = (was | start) & ~stop
        cv = new["coins"]
        self.coins = np.where(self.on & (cv >= 0) & (self.coins < 0), cv, self.coins)
        self.low = np.where(self.on & (cv >= 0) & (cv < self.coins), self.low + 1, 0)
        self.coins = np.where(self.low >= self.settle, cv, self.coins)
        picks = np.clip(np.where((cv >= 0) & (self.coins >= 0), cv - self.coins, 0), 0, self.cap) * was
        self.coins = np.where(self.on & (cv >= 0) & (self.coins >= 0), np.maximum(self.coins, cv), self.coins)
        st = new["stars"]
        starev = (st >= 0) & (self.smax >= 0) & (st > self.smax)
        self.smax = np.where(st >= 0, np.maximum(self.smax, st), self.smax)
        lv = new["lives"]
        self.deaths += int(((lv >= 0) & (self.val["lives"] >= 0) & (lv < self.val["lives"])).sum())
        self.starred |= starev
        dark = stop & self.seen_black & ~self.starred
        if self.shuffle:
            self.bank += np.roll(picks, 1)
            paid = np.where(was, self.bank, 0)
            self.bank = np.where(was, 0, self.bank)
        else:
            paid = picks
        r = self.coin * paid + self.star * starev + self.entry * self.due - self.death * dark
        self.due = start & ~self.entered
        self.entered |= start
        self.t += self.on
        self.valid += self.on & (raw["coins"] >= 0)
        self.picks += picks
        for i in np.flatnonzero(stop):
            self.close(i, bool(dark[i]))
            new["coins"][i], raw["coins"][i], self.same["coins"][i] = -1, -1, 0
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
