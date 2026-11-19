import collections

import numpy as np


DARK, WIN, PRE, LOOK, RUN, SETTLE, SPAN, FLOOR = 3, 60, 10, 600, 3, 5, 25, 0
MEMORY, TOP, REC, RATIO = 18000, 16, 3 * 15 * 20 * 64, 32


def mean(rows, lo, hi):
    if hi <= lo:
        return None
    x = np.mean([r[3] for r in rows[lo:hi]], 0)
    return x / (np.linalg.norm(x) + 1e-6)


class Sense:
    def __init__(self, n, c, cap=None, left=True):
        self.n, self.c, self.cap, self.left = n, c, cap, left
        self.rows = [collections.deque(maxlen=2000) for _ in range(n)]
        self.run0, self.open, self.life = np.full(n, -1), [[] for _ in range(n)], np.zeros(n, int)
        self.visited, self.paid, self.s0, self.events, self.old = [[] for _ in range(n)], np.zeros(n, int), np.zeros(n, int), [], [None] * n

    def at(self, i, t):
        return t - self.rows[i][0][0]

    def scene(self, i, b):
        r, j = list(self.rows[i]), self.at(i, b)
        e = j
        while e < min(len(r), j + SPAN) and not r[e][1]:
            e += 1
        return mean(r, j + SETTLE if e > j + SETTLE else j, e)

    def gone(self, i, a):
        r, j = list(self.rows[i]), self.at(i, a)
        s = j
        while s > max(0, j - SPAN) and not r[s - 1][1]:
            s -= 1
        return mean(r, s, j - SETTLE if j - SETTLE > s else j)

    def kind(self, i, a, b, cut):
        r = list(self.rows[i])
        before = [x[2] for x in r[max(0, self.at(i, a - LOOK)):self.at(i, a)] if x[2] >= 0][-PRE:]
        after = np.array([x[2] for x in r[self.at(i, b):self.at(i, min(b + WIN, cut))] if x[2] >= 0])
        ref = int(np.bincount(before).argmax()) if before else None
        if ref == FLOOR and not (after <= FLOOR).any():
            return "gameover"
        if ref is None or len(after) < RUN:
            return "unread"
        one = np.r_[False, after == ref - 1, False]
        s, e = np.flatnonzero(~one[:-1] & one[1:]), np.flatnonzero(one[:-1] & ~one[1:])
        return "death" if len(s) and (e - s).max() >= RUN else "arrival"

    def start(self, i, t):
        if self.s0[i] == -1 and t >= self.life[i] and not self.rows[i][-1][1]:
            self.s0[i] = t
        if self.s0[i] >= 0:
            j, r = self.at(i, self.s0[i]), list(self.rows[i])
            if len(r) - j >= SPAN or any(x[1] for x in r[j:]):
                v = self.scene(i, self.s0[i])
                if v is not None:
                    self.visited[i].append(v)
                self.s0[i] = -2

    def newlife(self, i, s):
        self.life[i], self.visited[i], self.paid[i], self.s0[i] = s, [], 0, -1
        r = list(self.rows[i])
        self.s0[i] = next((x[0] for x in r[max(0, self.at(i, s)):] if not x[1]), -1)
        if self.s0[i] >= 0:
            self.start(i, r[-1][0])

    def final(self, i, f, cut):
        self.open[i].remove(f)
        k = self.kind(i, f["a"], f["b"], cut)
        over, k = k == "gameover", "death" if k == "gameover" else k
        if self.s0[i] >= 0:
            self.start(i, self.rows[i][-1][0])
        cur = f["b"] >= self.life[i]
        st = {"life": self.life[i], "visited": self.visited[i], "paid": self.paid[i]} if cur else self.old[i]
        paid, dist = False, None
        if st is not None and self.left and f["a"] >= st["life"]:
            g = self.gone(i, f["a"])
            if g is not None:
                st["visited"].append(g)
        if st is not None and k == "arrival" and f["b"] >= st["life"]:
            s = self.scene(i, f["b"])
            dist = None if s is None or not st["visited"] else round(float(min(1 - s @ u for u in st["visited"])), 4)
            if s is not None and all(1 - float(s @ u) > self.c for u in st["visited"]):
                st["visited"].append(s)
                if self.cap is None or st["paid"] < self.cap:
                    paid, st["paid"] = True, st["paid"] + 1
        if cur:
            self.paid[i] = st["paid"]
        self.events.append({"body": i, "a": int(f["a"]), "b": int(f["b"]), "kind": k, "paid": paid, "dist": dist, "life": int(st["life"]) if st else -1, "gameover": over and cur})
        if k == "death" and cur:
            self.newlife(i, f["b"])

    def flush(self, i, cut):
        for f in sorted(self.open[i], key=lambda f: f["a"]):
            self.final(i, f, min(f["b"] + WIN, cut))

    def step(self, t, dark, lives, mt, first):
        for i in range(self.n):
            self.rows[i].append((t, bool(dark[i]), int(lives[i]) if not dark[i] else -1, mt[i]))
            if first[i]:
                self.old[i] = {"life": self.life[i], "visited": self.visited[i], "paid": self.paid[i]}
                self.newlife(i, t)
            if dark[i]:
                self.run0[i] = t if self.run0[i] < 0 else self.run0[i]
            elif self.run0[i] >= 0:
                a, self.run0[i] = self.run0[i], -1
                if t - a >= DARK:
                    self.flush(i, a)
                    self.open[i].append({"a": a, "b": t})
            for f in [f for f in self.open[i] if t >= f["b"] + WIN]:
                self.final(i, f, f["b"] + WIN)
            if self.s0[i] != -2:
                self.start(i, t)
        out, self.events = self.events, []
        return out

    def sure(self, i, t, oldest=0):
        pending = [self.run0[i]] + [f["a"] for f in self.open[i]]
        return min([t + 1] + [a for a in pending if a >= oldest])


