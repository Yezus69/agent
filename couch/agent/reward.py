import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

from couch.agent.policy import COUNTERS


class Reward:
    def __init__(self, n, reader, schema, ledger=None, relabel=None, sure=30, agree=3, gap=10):
        self.relabel, self.reader, self.path = relabel, reader, Path(ledger) if ledger else None
        self.goal = next(k for k, v in schema.items() if v == "objective")
        self.agree = {k: sure if k == self.goal else agree for k in COUNTERS}
        saved = json.loads(self.path.read_text()) if self.path and self.path.exists() else []
        self.L = np.array(saved, float) if len(saved) == n else np.full(n, -1.0)
        self.raw, self.same, self.val = ({k: np.full(n, x, int) for k in COUNTERS} for x in (-1, 0, -1))
        self.gained, self.refunded, self.lives, self.deaths = 0, 0, np.full(n, -1), 0
        self.past, self.open, self.claimed, self.moved, self.late = deque(maxlen=gap + 1), np.zeros(n, bool), np.full(n, -1), np.full(n, -1), []
        self.claims, self.false, self.dropped = 0, 0, 0

    def __call__(self, frames, boot, tick=0, v=None):
        v = self.reader(frames) if v is None else v
        if self.relabel is not None:
            self.relabel.current = self.reader
            self.relabel.offer(frames, v, tick)
            if self.relabel.reader is not None:
                self.reader, self.relabel.reader = self.relabel.reader, None
        black = np.asarray(v["black"], bool)
        for k, need in self.agree.items():
            raw = np.where(black, -1, np.asarray(v[k]))
            self.same[k] = np.where(boot | (raw != self.raw[k]), 1, self.same[k] + 1)
            self.raw[k] = raw
            self.val[k] = np.where(boot, -1, np.where(self.same[k] >= need, raw, self.val[k]))
        s = self.val[self.goal]
        if self.relabel is None:
            delta = np.where((s >= 0) & (self.L >= 0), s - self.L, 0)
            self.L = np.where(s >= 0, s, self.L)
        else:
            delta = self.check(frames, s, tick)
        paid = np.concatenate([delta, [p for _, _, p in self.late]])
        self.gained, self.refunded = self.gained + int(paid.clip(min=0).sum()), self.refunded - int(paid.clip(max=0).sum())
        now = self.val["lives"]
        died = ~boot & (now >= 0) & (self.lives >= 0) & (now == self.lives - 1)
        self.lives, self.deaths = np.where(boot, -1, np.where(now >= 0, now, self.lives)), self.deaths + int(died.sum())
        return delta.astype(np.float32), np.stack([self.val[k] for k in COUNTERS], 1), died

    def settle(self):
        rl, L, self.late = self.relabel, self.L, []
        for e, t, v in rl.verdicts:
            self.open[e], self.false, self.dropped = False, self.false + int(v == L[e]), self.dropped + int(v is None)
            if v is None:
                self.claimed[e] = -1
            elif v != L[e]:
                if L[e] >= 0:
                    self.late.append((e, t, v - L[e]))
                L[e], self.moved[e] = v, t
        rl.verdicts = []
        return self.late

    def check(self, frames, s, tick):
        rl, L = self.relabel, self.L
        self.past.append(frames)
        self.settle()
        want = {e: x for e, t, x in rl.seen if x != L[e] and t > self.moved[e]}
        want |= {e: s[e] for e in np.flatnonzero((s >= 0) & (s != L) & (s != self.claimed))}
        rl.seen = []
        for e, x in want.items():
            if not self.open[e]:
                self.open[e], self.claimed[e], self.claims = True, x, self.claims + 1
                rl.claim(e, [(tick - len(self.past) + 1, self.past[0][e]), (tick, frames[e])])
        return np.zeros(len(s))

    def drain(self, wait=60.0):
        late, t0 = [], time.time()
        while self.open.any() and time.time() - t0 < wait:
            time.sleep(0.05)
            self.relabel.step(True)
            late += self.settle()
        self.late = late

    def save(self):
        if self.path:
            self.path.with_suffix(".tmp").write_text(json.dumps(self.L.tolist()))
            os.replace(self.path.with_suffix(".tmp"), self.path)

    def stats(self):
        out = {"stars_gained": self.gained, "stars_refunded": self.refunded, "deaths": self.deaths, "ledger": int(self.L.clip(min=0).sum()), "claims": self.claims, "claims_false": self.false, "claims_dropped": self.dropped}
        self.gained = self.refunded = self.deaths = self.claims = self.false = self.dropped = 0
        return out
