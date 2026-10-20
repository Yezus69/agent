import itertools
from pathlib import Path

import numpy as np

HELD = (7, 13, 19, 26, 31, 38, 42, 47)
TRAIN = tuple(m for m in range(48) if m not in HELD)
ROW = np.dtype([("tick", "<i4"), ("body", "<i2"), ("map", "<i2")])
_I, _J = np.arange(25) % 5 - 2, np.arange(25) // 5 - 2
SYM = [(_I, _J), (-_J, _I), (-_I, -_J), (_J, -_I), (-_I, _J), (_I, -_J), (_J, _I), (-_J, -_I)]
STICK = np.array([(j + 2) * 5 + i + 2 for i, j in SYM for _ in range(6)])
PERM = np.array([p for _ in SYM for p in itertools.permutations(range(3))])
INV = np.array([next(k for k in range(48) if (STICK[k][STICK[m]] == np.arange(25)).all() and (PERM[k][PERM[m]] == np.arange(3)).all()) for m in range(48)])


def apply(pads, maps, abz=(1, 2, 3)):
    pads, maps, abz = np.asarray(pads), np.asarray(maps), np.asarray(abz)
    out = pads.copy()
    out[:, 0] = STICK[maps, pads[:, 0]]
    out[np.arange(len(pads))[:, None], abz[PERM[maps]]] = pads[:, abz]
    return out


def chosen(phys, maps, abz=(1, 2, 3)):
    return apply(phys, INV[np.asarray(maps)], abz)


def read(run):
    return np.fromfile(Path(run) / "maps.bin", ROW)


class Schedule:
    def __init__(self, n, every, held, run, seed=0, tick=0, abz=(1, 2, 3)):
        self.every, self.t, self.abz, self.changes = every, tick, abz, 0
        self.rng = np.random.default_rng([seed, 48])
        self.sets = [np.array(HELD if i in held else TRAIN) for i in range(n)]
        self.maps = np.array([self.rng.choice(s) for s in self.sets])
        self.next = tick + self.rng.integers(1, every + 1, n)
        self.fh = open(Path(run) / "maps.bin", "ab")
        self.log(np.arange(n))

    def log(self, idx):
        rows = np.zeros(len(idx), ROW)
        rows["tick"], rows["body"], rows["map"] = self.t, idx, self.maps[idx]
        self.fh.write(rows.tobytes())
        self.fh.flush()

    def __call__(self, pads):
        due = np.flatnonzero(self.t >= self.next)
        for i in due:
            self.maps[i] = self.rng.choice(self.sets[i][self.sets[i] != self.maps[i]])
        if len(due):
            self.next[due] += self.every
            self.changes += len(due)
            self.log(due)
        self.t += 1
        return apply(pads, self.maps, self.abz)
