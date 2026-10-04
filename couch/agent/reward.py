import json
from pathlib import Path

import numpy as np

from couch.agent.policy import COUNTERS


class Reward:
    def __init__(self, n, reader, schema, ledger=None, relabel=None, star=1.0, coin=0.01, gamma=0.999, sure=30, agree=3):
        self.relabel, self.reader, self.star, self.coin, self.gamma, self.path = relabel, reader, star, coin, gamma, Path(ledger) if ledger else None
        self.goal, self.progress = next(k for k, v in schema.items() if v == "objective"), [k for k, v in schema.items() if v == "progress"]
        self.agree = {k: sure if k == self.goal else agree for k in COUNTERS}
        saved = json.loads(self.path.read_text()) if self.path and self.path.exists() else []
        self.L = np.array(saved, float) if len(saved) == n else np.zeros(n)
        self.raw, self.same, self.val = ({k: np.full(n, x, int) for k in COUNTERS} for x in (-1, 0, -1))
        self.phi, self.gained, self.refunded, self.lives, self.deaths = np.zeros(n), 0, 0, np.full(n, -1), 0

    def __call__(self, frames, boot, wiped, v=None):
        v = self.reader(frames) if v is None else v
        if self.relabel is not None:
            self.relabel.current = self.reader
            self.relabel.offer(frames, v)
            if self.relabel.reader is not None:
                self.reader, self.relabel.reader = self.relabel.reader, None
        black = np.asarray(v["black"], bool)
        for k, need in self.agree.items():
            raw = np.where(black, -1, np.asarray(v[k]))
            self.same[k] = np.where(boot | (raw != self.raw[k]), 1, self.same[k] + 1)
            self.raw[k] = raw
            self.val[k] = np.where(boot, -1, np.where(self.same[k] >= need, raw, self.val[k]))
        self.L[np.asarray(wiped, bool)] = 0
        s = self.val[self.goal]
        delta = np.where(s >= 0, s - self.L, 0)
        self.L = np.where(s >= 0, s, self.L)
        self.gained, self.refunded = self.gained + int(delta.clip(min=0).sum()), self.refunded - int(delta.clip(max=0).sum())
        phi = self.coin * sum(np.maximum(self.val[k], 0) for k in self.progress)
        r = self.star * delta + self.gamma * phi - self.phi
        self.phi = phi
        shown, now = np.asarray(v["shown"], bool).any(1) & ~black, self.val["lives"]
        died = ~boot & (now >= 0) & (self.lives >= 0) & (now == self.lives - 1)
        self.lives, self.deaths = np.where(boot, -1, np.where(now >= 0, now, self.lives)), self.deaths + int(died.sum())
        return r.astype(np.float32), np.stack([self.val[k] for k in COUNTERS], 1), shown, died, delta > 0

    def save(self):
        if self.path:
            self.path.write_text(json.dumps(self.L.tolist()))

    def stats(self):
        out = {"stars_gained": self.gained, "stars_refunded": self.refunded, "deaths": self.deaths, "ledger": int(self.L.sum()), "progress_mean": float(self.phi.mean() / self.coin)}
        self.gained = self.refunded = self.deaths = 0
        return out
