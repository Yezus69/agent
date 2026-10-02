import json

import numpy as np

OBJECTIVE = ("{brief}\n\nYou are System 2 of this agent. System 1 reads these counters off the screen every tick: {counters}. It learns by reinforcement from the "
             "rewards defined here and from nothing else, and it learns only from rewards it meets often (several times a minute): a reward it has never received "
             "teaches it nothing, however large. Choose the counter whose rise is the objective, and the counters whose rise pays often on the way to it, weighted so "
             "the objective itself pays the most. Reply only JSON: {{\"progress\": {{\"<counter>\": <reward per unit gained>}}, \"success\": \"<counter>\", "
             "\"success_reward\": <number>, \"life_lost_cost\": <number>, \"object\": \"<the thing on screen to reach to gain the progress counter, at most 8 words>\", "
             "\"why\": \"<at most 20 words>\"}}. Progress pays per unit gained inside one visit to a level; a life lost ends the visit.")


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
    def __init__(self, n, reader, log, coin=1.0, star=50.0, death=20.0, entry=5.0, cap=3, arm=50, off=10, dark=20, agree=3, sure=10, jump=30, shuffle=False, approach=None, approach_w=0.05, approach_cap=8.0, gamma=1.0, relabel=None, referee=None):
        self.reader, self.log, self.gamma, self.cbank, self.cbest, self.relabel, self.referee = reader, log, gamma, np.zeros(n), np.zeros(n), relabel, referee
        self.approach, self.aw, self.acap, self.amax, self.near = approach, approach_w, approach_cap, np.zeros(n), np.zeros(n)
        self.coin, self.star, self.death, self.entry, self.cap, self.arm, self.off, self.dark, self.shuffle = coin, star, death, entry, cap, arm, off, dark, shuffle
        self.agree, self.jump = {"coins": agree, "stars": sure, "lives": sure}, jump
        self.on, self.black, self.seen_black, self.due, self.entered = (np.zeros(n, bool) for _ in range(5))
        self.onrun, self.offrun, self.high, self.bank = (np.zeros(n, int) for _ in range(4))
        self.prev = {k: np.full(n, -1) for k in self.agree}
        self.rval = {k: np.full(n, -1) for k in self.agree}
        self.same = {k: np.zeros(n, int) for k in self.agree}
        self.val = {k: np.full(n, -1) for k in self.agree}
        self.smax, self.coins, self.clock, self.conf, self.ask_due, self.pend = np.full(n, -1), np.full(n, -1), np.full(n, -1), np.full(n, -1), np.ones(n, bool), {}
        self.t, self.at, self.picks, self.valid, self.starred = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
        self.deaths, self.window = 0, []
        self.hud = {"picks": np.zeros(n, int), "rise": np.zeros(n, int), "star": np.zeros(n, bool), "stars": np.full(n, -1), "entry": np.zeros(n, bool), "late": np.zeros(n, int), "star_frame": {}}

    def reset(self, i):
        for k in self.agree:
            self.prev[k][i], self.val[k][i], self.same[k][i], self.rval[k][i] = -1, -1, 0, -1
        self.conf[i], self.ask_due[i] = -1, True
        self.pend.pop(i, None)
        if self.referee is not None:
            self.referee.reset(i)
        self.on[i], self.onrun[i], self.offrun[i], self.smax[i], self.bank[i], self.due[i], self.entered[i], self.coins[i] = False, 0, 0, -1, 0, False, False, -1

    def __call__(self, env, frames, patches, d):
        v = self.reader(frames)
        if self.relabel is not None:
            self.relabel.current = self.reader
            try:
                self.relabel.offer(frames, v)
            except Exception as e:
                try:
                    print(json.dumps({"relabel_error": f"{type(e).__name__} {str(e)[:200]}"}), flush=True)
                except OSError:
                    pass
            if self.relabel.reader is not None:
                self.reader, self.relabel.reader = self.relabel.reader, None
        self.readout = {k: np.asarray(v[k]).copy() for k in ("coins", "stars", "lives", "health")}
        self.shown = np.asarray(v["shown"]).any(1)
        self.clock = np.where(d, 0, self.clock + 1)
        r = -np.where(d, self.cbest, 0.0)
        self.cbank, self.cbest = np.where(d, 0.0, self.cbank), np.where(d, 0.0, self.cbest)
        for i in np.flatnonzero(d):
            if self.on[i]:
                self.close(i, False)
            self.reset(i)
        raw, new = {k: np.asarray(v[k]) for k in self.agree}, {}
        for k, need in self.agree.items():
            self.same[k] = np.where((raw[k] == self.prev[k]) & (raw[k] >= 0), self.same[k] + 1, 1)
            new[k] = np.where(self.same[k] >= need, raw[k], self.val[k])
        late, confirmed, frame_at = np.zeros(len(d), int), np.zeros(len(d), bool), {}
        self.black = frames[:, ::8, ::8].mean((1, 2, 3)) < self.dark
        if self.referee is not None:
            for i, k, _, strong, back, b in self.referee.poll(self.clock):
                if k is None:
                    self.ask_due[i] = True
                elif k == "stars" and not d[i]:
                    if strong == self.conf[i]:
                        self.pend.pop(i, None)
                    elif i in self.pend and self.pend[i][0] == strong:
                        _, t0, b0 = self.pend.pop(i)
                        if 0 <= self.conf[i] < strong:
                            confirmed[i], late[i], frame_at[i] = True, int(self.clock[i] - t0), b0
                        self.conf[i] = strong
                    else:
                        self.pend[i], self.ask_due[i] = (strong, int(self.clock[i]) - back, b), True
            raw_new = {k: new[k].copy() for k in self.referee.keys}
            for k in self.referee.keys:
                new[k] = np.array([self.referee.value(i, k, int(v)) for i, v in enumerate(new[k])])
            changed = ~d & np.any([(raw_new[k] != self.rval[k]) & (raw_new[k] >= 0) & (self.rval[k] >= 0) for k in self.referee.keys], 0)
            for i in np.flatnonzero(changed | (self.ask_due & self.shown & ~self.black & ~d)):
                self.ask_due[i] = not self.referee.offer(int(i), frames[i], {k: int(new[k][i]) for k in self.referee.keys}, {k: int(raw_new[k][i]) for k in self.referee.keys}, int(self.clock[i]))
            for k in self.referee.keys:
                self.rval[k] = raw_new[k]
        c = np.asarray(v["course"], bool) & (raw["coins"] >= 0) & ~self.black & ~d
        self.onrun, self.offrun = np.where(c, self.onrun + 1, 0), np.where(c, 0, self.offrun + 1)
        was = self.on.copy()
        start, stop = ~was & (self.onrun >= self.arm), was & (self.offrun >= self.off)
        self.seen_black |= was & self.black
        for i in np.flatnonzero(start):
            self.t[i], self.at[i], self.coins[i], self.picks[i], self.starred[i], self.valid[i], self.seen_black[i], self.high[i], self.amax[i], self.near[i] = 0, self.clock[i], -1, 0, False, 0, False, 0, 0.0, 0.0
        self.on = (was | start) & ~stop
        cv = new["coins"]
        self.coins = np.where(self.on & (cv >= 0) & (self.coins < 0), cv, self.coins)
        rise = np.where((cv >= 0) & (self.coins >= 0), cv - self.coins, 0)
        self.high = np.where(self.on & (rise > self.cap), self.high + 1, 0)
        ok = self.on & (rise > 0) & ((rise <= self.cap) | (self.high >= self.jump))
        gained = np.where(ok, rise, 0) * was
        picks = np.minimum(gained, self.cap)
        self.coins = np.where(ok, cv, self.coins)
        st = new["stars"]
        starev = confirmed if self.referee is not None else (st >= 0) & (self.smax >= 0) & (st > self.smax)
        self.smax = np.where(st >= 0, np.maximum(self.smax, st), self.smax)
        self.ask_due |= stop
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
        near = np.zeros(len(d))
        if self.approach is not None and patches is not None:
            p, _, h = self.approach.top(patches, self.approach.thr)
            size = (h * (p > 0)).float().cpu().numpy()
            gain = np.clip(size - self.amax, 0, self.acap) * was * ~self.black
            self.amax = np.where(picks > 0, 0.0, np.maximum(self.amax, size))
            near = self.aw * gain
            self.near += near
        held = self.cbest.copy()
        self.cbank = self.cbank + self.coin * paid
        self.cbest = np.maximum(self.cbest, self.cbank)
        self.cbank = np.where(stop, 0.0, self.cbank)
        r = r + self.gamma * self.cbest - held + self.star * starev + self.entry * self.due - self.death * dark + near
        self.due = start & ~self.entered
        self.entered |= start
        self.t += self.on
        self.valid += self.on & (raw["coins"] >= 0)
        self.picks += picks
        for i in np.flatnonzero(stop):
            self.close(i, bool(dark[i]))
            new["coins"][i], raw["coins"][i], self.same["coins"][i] = -1, -1, 0
        self.val, self.prev = new, raw
        shown_stars = np.where(self.conf >= 0, self.conf, -1) if self.referee is not None else new["stars"]
        self.hud = {"picks": np.asarray(picks, int).copy(), "rise": np.asarray(gained, int).copy(), "star": starev.copy(), "stars": shown_stars.copy(), "entry": start.copy(), "late": np.where(starev, late, 0), "star_frame": frame_at}
        return r.astype(np.float32), stop | d, self.on.copy()

    def close(self, i, dark):
        row = {"env": int(i), "entry": int(self.at[i]), "ticks": int(self.t[i]), "coins": int(self.coins[i]), "picks": int(self.picks[i]), "valid": round(float(self.valid[i] / max(self.t[i], 1)), 3), "dark": dark, "star": bool(self.starred[i]), "near": round(float(self.near[i]), 2)}
        self.window.append(row)
        try:
            with open(self.log, "a") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass

    def active(self):
        return self.on

    def label(self, i):
        return ("course" if self.on[i] else "net"), f"c{self.val['coins'][i]}s{self.val['stars'][i]}l{self.val['lives'][i]}"

    def stats(self):
        w, self.window, deaths, self.deaths = self.window, [], self.deaths, 0
        ticks = sum(x["ticks"] for x in w)
        return {"visits": len(w), "picks": sum(x["picks"] for x in w), "near": round(sum(x["near"] for x in w), 1), "picks_per_min": round(600 * sum(x["picks"] for x in w) / max(ticks, 1), 2), "coins_med": float(np.median([x["coins"] for x in w])) if w else None,
                "coins_max": max((x["coins"] for x in w), default=None), "dark_ends": sum(x["dark"] for x in w), "hud_deaths": deaths, "stars": sum(x["star"] for x in w), "valid": round(float(np.mean([x["valid"] for x in w])), 3) if w else None} | (self.referee.stats() if self.referee is not None else {})
