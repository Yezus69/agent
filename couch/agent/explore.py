from collections import deque

import numpy as np


class Explore:
    def __init__(self, n, dim, length=(8, 30), rate=0.2, cap=256, seed=0):
        lo, hi = length
        if not 0 < lo <= hi or not 0 <= rate <= 1 or cap < 1:
            raise ValueError((length, rate, cap))
        self.n, self.dim, self.length, self.rate, self.cap = n, dim, (lo, hi), rate, cap
        self.rng = np.random.default_rng([seed, 53])
        self.ring = [deque(maxlen=hi) for _ in range(n)]
        self.segment = [[] for _ in range(n)]
        self.past = [deque(maxlen=16) for _ in range(n)]
        self.adv = np.zeros(n, int)
        self.tick = np.zeros(n, int)
        self.away = np.zeros(n, int)
        self.executing = [None] * n
        self.at = np.zeros(n, int)
        self.archive = []
        self.started = 0

    def _feature(self, feature):
        f = np.asarray(feature, np.float32).reshape(-1)
        if len(f) != self.dim:
            raise ValueError((len(f), self.dim))
        return f / (np.linalg.norm(f) + 1e-6)

    def _offer(self, entry):
        if self.archive:
            sim = np.array([entry["start"] @ x["start"] for x in self.archive])
            close = np.flatnonzero(sim > 0.95)
            if len(close):
                lower = close[[self.archive[j]["score"] < entry["score"] for j in close]]
                if len(lower):
                    self.archive[int(lower[sim[lower].argmax()])] = entry
                return
        if len(self.archive) < self.cap:
            self.archive.append(entry)
        else:
            j = int(np.argmin([x["score"] for x in self.archive]))
            if entry["score"] > self.archive[j]["score"]:
                self.archive[j] = entry

    def _finish(self, i):
        rows, lo = self.segment[i], self.length[0]
        if len(rows) >= lo:
            entry = {"start": rows[0][1].copy(), "pads": np.stack([x[2] for x in rows]),
                     "score": max(x[3] for x in rows) + 10 * self.adv[i], "lo": rows[0][0], "hi": rows[-1][0]}
            self.past[i].append(entry)
            self._offer(entry)
        self.segment[i], self.adv[i] = [], 0

    def observe(self, i, feature, pad, near, score):
        f, p = self._feature(feature), np.asarray(pad, np.int64).copy()
        self.tick[i] += 1
        row = (int(self.tick[i]), f, p, float(score))
        self.ring[i].append(row)
        if near:
            self.away[i] = 0
            self.segment[i].append(row)
            if len(self.segment[i]) >= self.length[1]:
                self._finish(i)
        else:
            self.away[i] += 1
            self._finish(i)
            if self.away[i] > 5:
                self.abort(i)

    def credit(self, i, ticks_ago):
        tick = int(self.tick[i] - ticks_ago)
        if any(x[0] == tick for x in self.segment[i]):
            self.adv[i] += 1
            return True
        for entry in reversed(self.past[i]):
            if entry["lo"] <= tick <= entry["hi"]:
                entry["score"] += 10
                if not any(entry is x for x in self.archive):
                    self._offer(entry)
                return True
        return False

    def _mutate(self, pads):
        x = pads.copy()
        for t in np.flatnonzero(self.rng.random(len(x)) < 0.2):
            y, z = divmod(int(x[t, 0]), 5)
            dy, dz = self.rng.integers(-1, 2, 2)
            x[t, 0] = np.clip(y + dy, 0, 4) * 5 + np.clip(z + dz, 0, 4)
        if x.shape[1] > 1:
            pressed = np.argwhere(x[:, 1:] != 0)
            if len(pressed) and len(x) > 1:
                t, b = pressed[self.rng.integers(len(pressed))]
                d = -1 if self.rng.random() < 0.5 else 1
                if not 0 <= t + d < len(x):
                    d = -d
                q = int(np.clip(t + d * self.rng.integers(1, 4), 0, len(x) - 1))
                x[t, b + 1], x[q, b + 1] = 0, 1
            if self.rng.random() < 0.3:
                b, t, k = self.rng.integers(x.shape[1] - 1), self.rng.integers(len(x)), self.rng.integers(1, 4)
                x[t:min(t + k, len(x)), b + 1] ^= 1
        x[:, 0] = np.clip(x[:, 0], 0, 24)
        x[:, 1:] = x[:, 1:] != 0
        return x

    def propose(self, i, feature):
        if self.executing[i] is not None or not self.archive or self.rng.random() >= self.rate:
            return False
        f = self._feature(feature)
        sim = np.array([f @ x["start"] for x in self.archive])
        near = np.argsort(-sim, kind="stable")[:8]
        j = max(near, key=lambda k: (self.archive[k]["score"], sim[k]))
        self.executing[i], self.at[i] = self._mutate(self.archive[j]["pads"]), 0
        self.started += 1
        return True

    def act(self, i):
        x = self.executing[i]
        if x is None:
            return None
        out = x[self.at[i]].copy()
        self.at[i] += 1
        if self.at[i] == len(x):
            self.executing[i], self.at[i] = None, 0
        return out

    def abort(self, i):
        self.executing[i], self.at[i] = None, 0

    def save(self, path):
        __import__("torch").save({"archive": self.archive}, path)

    def load(self, path):
        self.archive = [x for x in __import__("torch").load(path, weights_only=False)["archive"] if len(x["start"]) == self.dim][:self.cap]

    def stats(self):
        return {"executions": self.started, "archive": len(self.archive),
                "best": max((x["score"] for x in self.archive), default=None)}
