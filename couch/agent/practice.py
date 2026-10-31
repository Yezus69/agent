import json
from pathlib import Path

import numpy as np

STICK, NB = 25, 7
RING = (22, 23, 24, 19, 14, 9, 4, 3, 2, 1, 0, 5, 10, 15, 20, 21)
FWD = 22
BUTTONS7 = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
FAMILIES = {
    "commit": {"rot": (-1.5, 1.5), "L": (15.0, 40.0)},
    "follow": {"rot": (-1.5, 1.5), "L": (15.0, 40.0)},
    "runup": {"back": (5.0, 15.0), "turn": (6.0, 10.0), "rot": (-1.5, 1.5), "L": (15.0, 30.0)},
    "hop": {"rot": (-1.5, 1.5), "pa": (3.0, 20.0), "da": (1.0, 8.0), "L": (15.0, 40.0)},
}


def ring_of(cell):
    i, j = cell % 5 - 2, cell // 5 - 2
    if i == 0 and j == 0:
        return None
    if max(abs(i), abs(j)) == 1:
        i, j = 2 * i, 2 * j
    return RING.index((j + 2) * 5 + i + 2)


def rotate(cell, k):
    r = ring_of(int(cell))
    r = RING.index(FWD) if r is None else r
    return RING[(r + int(k)) % len(RING)]


class CEM:
    def __init__(self, space, batch=24, elite=6, floor=0.08, mu=None):
        self.names = list(space)
        self.lo = np.array([space[k][0] for k in self.names], np.float64)
        self.hi = np.array([space[k][1] for k in self.names], np.float64)
        self.mu = (self.lo + self.hi) / 2 if mu is None else np.array([mu[k] for k in self.names], np.float64)
        self.sd = (self.hi - self.lo) / 2
        self.floor, self.batch, self.elite, self.pool, self.rounds = floor * (self.hi - self.lo), batch, elite, [], 0

    def ask(self, rng):
        x = np.clip(self.mu + self.sd * rng.standard_normal(len(self.names)), self.lo, self.hi)
        return dict(zip(self.names, x.tolist()))

    def tell(self, params, score):
        self.pool.append(([params[k] for k in self.names], float(score)))
        if len(self.pool) < self.batch:
            return False
        xs, ys = np.array([p for p, _ in self.pool]), np.array([s for _, s in self.pool])
        top = xs[np.argsort(-ys)[:self.elite]]
        self.mu, self.sd = top.mean(0), np.maximum(top.std(0), self.floor)
        self.pool, self.rounds = [], self.rounds + 1
        return True

    def state(self):
        return {"mu": dict(zip(self.names, self.mu.round(4).tolist())), "sd": dict(zip(self.names, self.sd.round(4).tolist())), "rounds": self.rounds, "pending": len(self.pool)}

    def load(self, s):
        self.mu = np.array([s["mu"][k] for k in self.names], np.float64)
        self.sd = np.array([s["sd"][k] for k in self.names], np.float64)
        self.rounds = s.get("rounds", 0)


class Practice:
    def __init__(self, n, run, rho=0.5, window=150, death_window=220, death_cost=1.0, cool=30, families=None, seed=0, shuffle=False, batch=24, elite=6):
        self.n, self.run, self.rho, self.window, self.dwin, self.dcost, self.cool = n, Path(run), float(rho), int(window), int(death_window), float(death_cost), int(cool)
        self.names = list(families or FAMILIES)
        self.cem = {k: CEM(FAMILIES[k], batch, elite) for k in self.names}
        self.rng, self.shuffle = np.random.default_rng([seed, 7041]), bool(shuffle)
        self.kind = np.zeros(n, np.int8)
        self.t0, self.row0, self.end, self.free = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.fam, self.par, self.base_cell, self.elig_p = [None] * n, [None] * n, np.full(n, FWD, np.int64), np.zeros(n, np.float32)
        self.open, self.seq = [], 0
        self.base = {"n": 0, "mean": 0.0, "m2": 0.0}
        self.post = {k: {"n": 0, "mean": 0.0, "m2": 0.0} for k in self.names}
        self.stats = self.fresh()
        (self.run / "practice").mkdir(parents=True, exist_ok=True)

    @staticmethod
    def fresh():
        return {"practice": 0, "control": 0, "settled": 0, "practice_y": 0.0, "control_y": 0.0, "deaths_practice": 0, "deaths_control": 0}

    def family(self):
        young = [k for k in self.names if self.post[k]["n"] < self.cem[k].batch]
        if young:
            return young[int(self.rng.integers(len(young)))]
        draws = {}
        for k in self.names:
            p = self.post[k]
            sd = np.sqrt(p["m2"] / max(p["n"] - 1, 1)) if p["n"] > 1 else 1.0
            draws[k] = p["mean"] + sd / np.sqrt(max(p["n"], 1)) * self.rng.standard_normal()
        return max(draws, key=draws.get)

    def pad(self, i, k, fresh):
        f, p = self.fam[i], self.par[i]
        out = np.zeros(1 + NB, np.uint8)
        rot = int(round(p["rot"]))
        if f == "runup":
            back = int(round(p["back"]))
            out[0] = rotate(self.base_cell[i], int(round(p["turn"])) if k < back else rot)
        else:
            out[0] = rotate(self.base_cell[i] if f in ("commit", "hop") else fresh[0], rot)
        if f == "hop":
            pa, da = int(round(p["pa"])), int(round(p["da"]))
            out[1 + BUTTONS7.index("A")] = int((k % pa) < min(da, pa))
        return out

    def length(self, f, p):
        return int(round(p["L"])) + (int(round(p["back"])) if f == "runup" else 0)

    def step(self, t, row, act, fresh, elig, elig_p, dark):
        act = np.array(act, copy=True)
        src = np.zeros(self.n, np.uint8)
        for i in range(self.n):
            if self.kind[i] and (dark[i] or t >= self.end[i]):
                self.stop(i, t)
            if not self.kind[i] and elig[i] and not dark[i] and t >= self.free[i]:
                self.start(i, t, row, fresh[i], float(elig_p[i]))
            if self.kind[i] == 1:
                act[i] = self.pad(i, t - self.t0[i], fresh[i])
                src[i] = 1
            elif self.kind[i] == 2:
                src[i] = 2
        return act, src

    def start(self, i, t, row, a, p):
        practice = self.rng.random() < self.rho
        self.kind[i] = 1 if practice else 2
        if practice:
            self.fam[i] = self.family()
            self.par[i] = self.cem[self.fam[i]].ask(self.rng)
            L = self.length(self.fam[i], self.par[i])
        else:
            self.fam[i], self.par[i] = None, None
            L = int(self.rng.integers(15, 41))
        self.t0[i], self.row0[i], self.end[i], self.base_cell[i], self.elig_p[i] = t, row, t + L, int(a[0]), p
        self.stats["practice" if practice else "control"] += 1
        self.seq += 1
        self.open.append({"id": self.seq, "body": i, "kind": "practice" if practice else "control", "family": self.fam[i], "params": self.par[i], "t0": int(t), "row0": int(row),
                          "L": L, "elig_p": round(p, 4), "propensity": self.rho if practice else 1.0 - self.rho, "t_end": None, "sm": [], "died": False})

    def stop(self, i, t):
        for s in self.open:
            if s["body"] == i and s["t_end"] is None:
                s["t_end"] = int(t)
        self.kind[i], self.free[i] = 0, t + self.cool

    def death(self, i, t):
        for s in self.open:
            if s["body"] == i and not s["died"] and s["t0"] <= t <= s["t0"] + self.dwin:
                s["died"] = True
        if self.kind[i]:
            self.stop(i, t)

    def track(self, sm):
        for s in self.open:
            if len(s["sm"]) <= self.window:
                v = sm[s["body"]]
                s["sm"].append(float(v) if np.isfinite(v) else None)

    def settle(self, t):
        done, keep = [], []
        for s in self.open:
            (done if t - s["t0"] >= max(self.window, self.dwin) and s["t_end"] is not None else keep).append(s)
        self.open = keep
        out = []
        for s in done:
            v = [x for x in s["sm"] if x is not None]
            if len(v) < 2:
                continue
            gain, end = max(v) - v[0], v[-1] - v[0]
            y = gain - (self.dcost if s["died"] else 0.0)
            s |= {"y": round(y, 4), "gain": round(gain, 4), "end_gain": round(end, 4), "settled": int(t)}
            del s["sm"]
            if s["kind"] == "control":
                self.upd(self.base, y)
                self.stats["control_y"] += y
                self.stats["deaths_control"] += int(s["died"])
            else:
                adv = y - self.base["mean"]
                s["adv"] = round(adv, 4)
                fam = s["family"]
                self.upd(self.post[fam], adv)
                self.cem[fam].tell(s["params"], (rng_shuffle(self.rng, adv, self.base) if self.shuffle else adv))
                self.stats["practice_y"] += y
                self.stats["deaths_practice"] += int(s["died"])
            self.stats["settled"] += 1
            out.append(s)
        if out:
            with open(self.run / "practice" / "segments.jsonl", "a") as fh:
                for s in out:
                    fh.write(json.dumps(s) + "\n")
        return out

    @staticmethod
    def upd(acc, y):
        acc["n"] += 1
        d = y - acc["mean"]
        acc["mean"] += d / acc["n"]
        acc["m2"] += d * (y - acc["mean"])

    def report(self):
        out, self.stats = dict(self.stats), self.fresh()
        return out | {"base_y": round(self.base["mean"], 4), "base_n": self.base["n"], "families": {k: {"adv": round(self.post[k]["mean"], 4), "n": self.post[k]["n"]} | self.cem[k].state() for k in self.names},
                      "active": int((self.kind > 0).sum())}

    def save(self, path):
        json.dump({"base": self.base, "post": self.post, "cem": {k: c.state() for k, c in self.cem.items()}, "seq": self.seq}, open(path, "w"))

    def load(self, path):
        s = json.load(open(path))
        self.base, self.seq = s["base"], s["seq"]
        self.post |= {k: v for k, v in s["post"].items() if k in self.post}
        for k, c in s["cem"].items():
            if k in self.cem:
                self.cem[k].load(c)


def rng_shuffle(rng, adv, base):
    sd = np.sqrt(base["m2"] / max(base["n"] - 1, 1)) if base["n"] > 1 else 1.0
    return float(rng.standard_normal() * sd)
