"""Evaluation-only perturbations, independently triggered in matched games."""

import numpy as np

from couch.adapter.base import CELLS, STICK, stick_dir


def rotation_table(degrees):
    vectors = np.array([stick_dir(i) for i in range(CELLS)])
    radians = np.deg2rad(degrees)
    x, y, strength = vectors.T
    target = np.arctan2(y, x)[None, :] + radians[:, None]
    similarity = np.cos(target)[:, :, None]*x + np.sin(target)[:, :, None]*y
    return np.where(strength[:, None] == strength, similarity, -np.inf).argmax(2)


class MotionChallenge:
    def __init__(self, seed, bodies, groups, degrees, duration, max_delay):
        if bool(degrees) != (duration > 0) or duration < 0 or max_delay < 0:
            raise ValueError("specify degrees and a positive duration together, and a nonnegative delay")
        if degrees and (len(degrees) > bodies or not np.isfinite(degrees).all()):
            raise ValueError("need at least one body per finite turn angle")
        rng = np.random.default_rng([seed, 2])
        angles = np.resize(np.asarray(degrees or [0], float), bodies)
        delays = np.rint(np.linspace(0, max_delay, bodies)).astype(int)
        rng.shuffle(angles)
        rng.shuffle(delays)
        self.angles = np.tile(angles, groups)
        self.delays = np.tile(delays, groups)
        self.duration = duration
        self.lookup = rotation_table(self.angles)
        self.onset = np.full(bodies*groups, -1)
        self.count = np.zeros_like(self.onset)

    def apply(self, tick, pads, ready):
        moving = pads[:, 0] != STICK["center"]
        self.onset[(self.onset < 0) & ready & moving] = tick
        started = self.onset >= 0
        elapsed = tick - self.onset - self.delays
        delayed = started & (elapsed < 0)
        pads[delayed] = 0
        pads[delayed, 0] = STICK["center"]
        turns = started & (elapsed >= 0) & (elapsed < self.duration) & moving
        rotated = self.lookup[turns, pads[turns, 0]]
        self.count[turns] += rotated != pads[turns, 0]
        pads[turns, 0] = rotated
