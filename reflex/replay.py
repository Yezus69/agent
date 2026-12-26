"""Draws moments of past lives again, larger, by playing the same pads from the same power-on."""
from pathlib import Path

import numpy as np

from reflex.games import game


class Replay:
    def __init__(self, name, where, n=16, size=(480, 360), home=Path(), **k):
        """name: which game; home: the folder in which the lives' saves lie"""
        self.n, self.home, self.pad = n, home, game(name).pad
        self.fleet = game(name).fleet(n, where, size=size, groups=1, wide=n, **k)

    def draw(self, moments, keep=None):
        """moments: dicts with seed, idle, late, pads (codes, one a decision) and perhaps save. keep: which decisions to draw, counted
        from the end (0 is the picture after the last pad). -> for each moment its pictures, oldest first"""
        f, keep, out = self.fleet, sorted(keep or [0], reverse=True), [[] for _ in moments]
        for a in range(0, len(moments), self.n):
            part = moments[a:a + self.n]
            m = len(part)
            for i, x in enumerate(part):
                f.restart(i, save=self.home / x["save"] if x.get("save") else None, seed=x["seed"], idle=x["idle"])
            act = np.zeros((self.n, len(self.pad.sizes)), int)
            f.go(0, act, who=False)
            while not (f.slot["ready"][:m] == 1).all():
                pass
            f.slot["late"][:m] = [x["late"] for x in part]
            ends = np.array([len(x["pads"]) for x in part])
            plans = [self.pad.unpack(x["pads"]) for x in part]
            for t in range(-1, ends.max()):
                # a life sees its first picture before it presses anything: one empty pad comes first
                on = np.append(t < ends, np.zeros(self.n - m, bool))
                for i in np.flatnonzero(on):
                    act[i] = plans[i][t] if t >= 0 else 0
                left = np.append(ends, np.zeros(self.n - m, int)) - 1 - t
                show = on & np.isin(left, keep)
                f.slot["blind"] = ~show
                f.go(0, act, who=on)
                f.wait(0)
                for i in np.flatnonzero(show):
                    out[a + i].append(f.rgb[i].copy())
        return out

    def close(self):
        self.fleet.close()
