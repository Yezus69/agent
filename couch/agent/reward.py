import json
import os
from pathlib import Path

import numpy as np

from couch.agent.policy import COUNTERS


class Reward:
    def __init__(self, n, reader, schema, ledger=None, relabel=None, sure=30, agree=3):
        self.relabel, self.reader, self.path = relabel, reader, Path(ledger) if ledger else None
        self.goal = next(k for k, v in schema.items() if v == "objective")
        self.agree = {k: sure if k == self.goal else agree for k in COUNTERS}
        saved = json.loads(self.path.read_text()) if self.path and self.path.exists() else []
        self.L = np.array(saved, float) if len(saved) == n else np.full(n, -1.0)
        self.raw, self.same, self.val = ({k: np.full(n, x, int) for k in COUNTERS} for x in (-1, 0, -1))
        self.gained, self.refunded, self.lives, self.deaths = 0, 0, np.full(n, -1), 0

    def __call__(self, frames, boot, v=None):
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
        s = self.val[self.goal]
        delta = np.where((s >= 0) & (self.L >= 0), s - self.L, 0)
        self.L = np.where(s >= 0, s, self.L)
        self.gained, self.refunded = self.gained + int(delta.clip(min=0).sum()), self.refunded - int(delta.clip(max=0).sum())
        now = self.val["lives"]
        died = ~boot & (now >= 0) & (self.lives >= 0) & (now == self.lives - 1)
        self.lives, self.deaths = np.where(boot, -1, np.where(now >= 0, now, self.lives)), self.deaths + int(died.sum())
        return delta.astype(np.float32), np.stack([self.val[k] for k in COUNTERS], 1), died

    def save(self):
        if self.path:
            self.path.with_suffix(".tmp").write_text(json.dumps(self.L.tolist()))
            os.replace(self.path.with_suffix(".tmp"), self.path)

    def stats(self):
        out = {"stars_gained": self.gained, "stars_refunded": self.refunded, "deaths": self.deaths, "ledger": int(self.L.clip(min=0).sum())}
        self.gained = self.refunded = self.deaths = 0
        return out
