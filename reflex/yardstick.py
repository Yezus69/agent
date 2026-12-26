"""How hard is a fight? Players made of a few rules try it: one who knows the foe's habits, and several who only know what helps against every foe.

python -m reflex.yardstick [--hard .2 .5 .8] [--count 96]
The distance between the first and the best of the others is all that notes about a foe can ever be worth. For building the game only."""
import argparse
import time

import numpy as np

from reflex.yards import ENDED, HEALTH, ROOT, Yards

F = 36
A, STRIKE, ROLL, SHIELD, HEAVY = 1, 2, 32, 64, 128
CHASE, WIND, HIT, REST, OPEN = range(5)


class Rules:
    """Ten decisions a second for n players at once, from the game's own facts."""
    def __init__(self, way, n, rng):
        self.way, self.rng, self.since, self.guess = way, rng, np.zeros(n), np.full(n, 0.5)

    def __call__(self, t):
        f = t[:, F:]
        mode, blow, since, harm, rest, red, ring = f[:, 0], f[:, 1], f[:, 2], f[:, 3], f[:, 4], f[:, 5], f[:, 20]
        wind, busy = f[:, 8], f[:, 11] > 0
        x, z, wide = f[:, 13], f[:, 15], f[:, 21]
        far = np.hypot(x, z)
        to = np.stack([x, z], 1) / np.maximum(far, 1e-3)[:, None]
        near = far < wide + 1.6
        stick = np.where(near[:, None], 0, to)
        bits = np.zeros(len(t), int)
        danger = np.isin(mode, [WIND]) | (mode == HIT) & (harm >= 0)
        if self.way == "knows":
            bits[(harm >= 0) & (harm <= 0.22)] |= ROLL
            free = ~danger & ((mode == REST) & (rest > 0.45) & (f[:, 23] < 1) | (mode == OPEN) | (mode == CHASE) & (since < 0.3))
        elif self.way == "walks away":
            stick = np.where(danger[:, None], -to, stick)
            free = (mode == REST) | (mode == OPEN)
        elif self.way == "shield":
            bits[danger & (red < 1)] |= SHIELD
            new = (mode == WIND) & (since < 0.12)
            self.guess[new] = self.rng.uniform(0.4, 1.6, new.sum())
            bits[(mode == WIND) & (red > 0) & (np.abs(since - self.guess) < 0.051)] |= ROLL
            free = (mode == REST) | (mode == OPEN)
        elif self.way == "guesses":  # rolls once at a time it makes up
            new = (mode == WIND) & (since < 0.12)
            self.guess[new] = self.rng.uniform(0.4, 1.6, new.sum())
            bits[(mode == WIND) & (np.abs(since - self.guess) < 0.051)] |= ROLL
            free = (mode == REST) | (mode == OPEN)
        elif self.way == "rolls on":  # rolls all the time while a blow hangs over it
            bits[danger & (since > 0.35)] |= ROLL
            free = (mode == REST) | (mode == OPEN)
        if self.way == "knows all":  # when, and besides the foe's secret
            harm_near = (harm >= 0) & (harm <= 0.22)
            secret = f[:, 27]
            bits[harm_near & (secret != 4)] |= ROLL
            bits[(harm >= 0) & (harm <= 0.13) & (secret == 4)] |= SHIELD
            calm = ~danger & ((mode == REST) & (rest > 0.45) & (f[:, 23] < 1) | (mode == OPEN))
            free = np.select([secret == 0, secret == 1, secret == 2, secret == 3], [calm | (mode == CHASE) & (since < 0.3), mode != WIND, calm, np.zeros(len(t), bool)], mode == OPEN)
            fx, fz = f[:, 16], f[:, 17]
            behind = np.stack([x - fx * (wide + 1.2), z - fz * (wide + 1.2)], 1)  # the place behind its back
            away = np.hypot(*behind.T)
            back = secret == 1
            facing = (-x * fx - z * fz) / np.maximum(far, 1e-3)  # 1: it looks at me
            side = np.stack([-to[:, 1], to[:, 0]], 1)  # round it, not through it
            go = np.where((facing > 0.2)[:, None], side + 0.35 * to, behind / np.maximum(away, 1e-3)[:, None])
            stick = np.where((back & ~harm_near & (mode != CHASE))[:, None], go, stick)
            free = np.where(back, (facing < 0.05) & near, free)
            stick = np.where((back & free)[:, None], to, stick)
            hard_ = (secret == 3) & near & ~busy & ((mode == REST) & (rest > 0.7) & (f[:, 23] < 1) | (mode == OPEN))
            bits[hard_ & (np.floor(t[:, 0]) % 2 == 0)] |= HEAVY
        rolling = f[:, 9] == 2
        bits[(ring >= 0) & (ring <= 0.25)] |= A
        hit = free & near & ~busy & (np.floor(t[:, 0]) % 2 == 0)
        bits[hit] |= STRIKE
        bits[rolling] &= ~ROLL  # let go, so that the next press counts
        bits = np.where((np.floor(t[:, 0]) % 2 == 1) & (self.way == "rolls on"), bits & ~ROLL, bits)
        return np.clip(stick * 127, -127, 127).astype(int), bits


def play(y, way, foes, hard, attempt=0, longest=1800):
    n = y.n
    rules = [Rules(way, m.stop - m.start, np.random.default_rng(1)) for m in y.groups]
    for i in range(n):
        y.start(i, 0, seed=int(foes[i]) * 64 + attempt, hard=hard)
    while (y.slot["ready"] != 1).any() or y.waiting:
        y._hand_out()
        time.sleep(0.005)
    over, won, took, age, hurts = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n), np.zeros(n), np.zeros(n)
    for g, m in enumerate(y.groups):
        y.go(g, np.zeros((m.stop - m.start, 2), int), 0, np.zeros(m.stop - m.start, int), late=1, blind=1)
    for k in range(longest):
        for g, m in enumerate(y.groups):
            y.wait(g)
            t = y.truth[m]
            i = np.arange(m.start, m.stop)[~over[m]]
            took[i], age[i] = 1 - y.truth[i, F + 7], k
            hurts[i] += y.truth[i, 6] > 0
            end = i[y.truth[i, ENDED] > 0]
            over[end], won[end] = True, y.truth[end, ENDED] == 2
            y.slot["ready"][end] = 0  # it has had its life
            stick, bits = rules[g](t)
            y.go(g, stick, 0, bits, late=1, blind=1)
        if over.all():
            break
    for g in range(len(y.groups)):
        y.wait(g)
    return won, took, age, hurts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hard", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--by_secret", action="store_true")
    p.add_argument("--first", type=int, default=40)
    p.add_argument("--last", type=int, default=64)
    p.add_argument("--ways", nargs="+", default=["knows all", "knows", "shield", "rolls on"])
    a = p.parse_args()
    cpus = [c + t for c in range(a.first, a.last) for t in (0, 64)]
    y = Yards(["duel"], a.count, "stick", wide=len(cpus), boot=cpus, play=cpus, exe=ROOT / "runs/lab/worlds/20261223/engine/yardgodot_fleet")
    try:
        while y.sleeper["state"][0] != 1:
            time.sleep(0.05)
        for hard in a.hard:
            for way in a.ways:
                t = time.time()
                won, took, age, hurts = play(y, way, np.arange(a.count) + 5000, hard)
                print(f"hard {hard:.1f} {way:11s} won {won.mean():.2f}  took {took.mean():.2f} of its life  {age.mean() / 10:5.1f} s  hurt {hurts.mean():.1f} times, once in {age.sum() / 10 / max(hurts.sum(), 1):.1f} s   ({time.time() - t:.0f} s)", flush=True)
                if a.by_secret:
                    k = y.truth[:, F + 27]
                    print("      " + "  ".join(f"{name} {won[k == j].mean():.2f} of {(k == j).sum()}" for j, name in enumerate(["none", "back", "after", "heavy", "parry"])), flush=True)
    finally:
        y.close()
