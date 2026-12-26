"""Our own games as if they were foreign ones: switched on, a pad ten times a second, a picture. Nothing else reaches the player; what the
slots and truth() tell is for the examiner alone.

A game always is in the same place (`world`), as a bought one is; the number of a life (`seed`) only moves the small chances in it. A life is a
copy of the game asleep at its first moment. The same number, pause and pads lead to the same life."""
import ctypes
import itertools
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from reflex.body import LOOKS, STICKS
from reflex.yards import BUTTONS, DIED, ENDED, EXE, HEALTH, PROGRESS, ROOT, Yards

CARDS, LONGEST, IDLE = ROOT / "runs/lab/reflex/cards", 6001, 20  # LONGEST: so many pads of a life lived again
NUMBER = itertools.count()


def yards(name, n, world=1, hard=0.5, more=(), longest=LONGEST, **k):
    """Room for n copies of a game that sleeps at its first moment"""
    return Yards([name], n, f"ours_{os.getpid()}_{next(NUMBER)}", draws=True, role="bought", longest=longest, more=[f"--world={world}", f"--hard={hard}", *more], **k)


def awake(y, there):
    """Waits until `there` is true, as long as the sleeping game lives"""
    while not there():
        if y.roots[0].poll() is not None:
            raise RuntimeError(f"{y.games[0]} broke down: " + (y.logs / f"{y.games[0]}.log").read_text()[-2000:])
        time.sleep(0.001)


def card(name):
    """The booklet of the game: title, manual, buttons {name: what it does}, steer. Read out of the game once, then kept"""
    kept = CARDS / f"{name}.json"
    if not kept.exists():
        CARDS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as logs:
            y = yards(name, 1, logs=logs)
            try:
                awake(y, lambda: y.sleeper["state"][0] == 1)
                book = y.card(0)
            finally:
                y.close()
        book["buttons"] = {b: does for b, does in book["buttons"].items() if b in BUTTONS}
        new = kept.with_suffix(f".{os.getpid()}")
        new.write_text(json.dumps(book, indent=1))
        os.replace(new, kept)
    return json.loads(kept.read_text())


class Press:
    """What our games take for a row of choices: the stick, then 0 or 1 for each button of the booklet, last the view"""
    def __init__(self, name):
        self.bits = np.array([1 << BUTTONS.index(b) for b in card(name)["buttons"]])

    def __call__(self, act):
        act = np.asarray(act)
        return STICKS[act[:, 0]], LOOKS[act[:, -1]], act[:, 1:-1] @ self.bits


class Ours:
    def __init__(self, name, n, where, size=(160, 120), groups=2, seed=0, wide=96, boot=None, play=None, world=1, hard=0.5, exe=EXE, **ignored):
        """wide: how many games may run at once; boot, play: the processors for what nobody sees and for playing"""
        self.press, self.n, self.where, self.rng = Press(name), n, Path(where), np.random.default_rng(seed)
        self.y = y = yards(name, n, world, hard, size=size, groups=groups, wide=wide, boot=boot, play=play, exe=exe, logs=self.where)
        self.groups, self.rgb, self.map, self.slot, self.again = y.groups, y.rgb, y.map, y.slot, np.zeros(n, bool)
        for i in range(n):
            self.restart(i)
        self._begin(range(n))

    def restart(self, i, save=None, seed=None, idle=None, late=0, script=None):
        """Switch game i off and on again. It leaves its group with the next go and is ready again soon. late: so many thirtieths of a second pass before
        a pad is felt. script: choices that the game plays first, unseen. As in any life an empty pad comes before them."""
        s = self.slot[i]
        s["ready"], s["relive"], s["late"] = 0, 0, late
        s["seed"] = self.rng.integers(1 << 16) if seed is None else seed
        s["idle"] = self.rng.integers(IDLE + 1) if idle is None else idle
        if script is not None:
            n, pad = len(script) + 1, self.y.script[i]
            pad[0] = 0
            pad["stick"][1:n], pad["look"][1:n], pad["buttons"][1:n] = self.press(script)
            s["relive"] = n
        self.again[i] = True

    def _begin(self, who):
        for i in who:
            self.again[i] = False
            self.y.start(i, 0, seed=int(self.slot["seed"][i]))
        awake(self.y, lambda: self.y.look(0) is not None and not self.y.waiting)  # only so many can stand in line for the sleeper

    def go(self, g, act, who=True):
        """Hand every ready game of group g (or those of `who`) its pad, choices [m, parts]; they play on their own from here. Returns who plays."""
        m, s = self.groups[g], self.slot
        self._begin(m.start + np.flatnonzero(self.again[m]))
        return self.y.go(g, *self.press(act), s["late"][m].copy(), s["blind"][m].copy(), who)

    def wait(self, g, limit=10):
        """Until every game of the group that plays has its picture. -> the games that hung or broke down: they begin again"""
        hung = [int(i) for i in self.y.wait(g, limit, limit)]
        for i in hung:
            self.restart(i)
        self._begin(hung)
        return hung

    def done(self, m):
        """The game's own score: what share of it is done, for the games m"""
        return self.y.truth[m, PROGRESS]

    def saved(self, i):
        """These games write no saves"""

    def truth(self, i):
        """For the examiner alone: won or not, share of the game done, health, where the hero is, lives lost, what the foes have lost since the last step"""
        t = self.y.truth[i]
        return int(t[ENDED] == 2), float(t[PROGRESS]), float(t[HEALTH]), *map(float, t[4:7]), int(t[DIED]), float(t[8])

    def close(self):
        self.y.close()
        shutil.rmtree(self.where, ignore_errors=True)


class Live:
    """A game by the clock: thirty pictures a second, whatever the player does; it takes the newest pad and never waits. All that run at a time are copies
    of the same sleeping game."""
    PLACES, shops = 64, {}

    def __init__(self, name, room, seed, card, save=None, world=1, hard=0.5, size=(160, 120)):
        shops = self.shops.setdefault((name, world, hard, size), [])
        shop = next((s for s in shops if s[1]), None)
        if shop is None:  # two places for each game's pictures: one that is shown, one that is drawn
            y = yards(name, 2 * self.PLACES, world, hard, more=["--clock"], longest=1, fps=30, size=size, logs=tempfile.mkdtemp(prefix="ours_"))
            shops.append(shop := (y, set(range(self.PLACES))))
        self.shops_, self.shop, self.y, self.i, self.press = shops, shop, shop[0], shop[1].pop(), Press(name)
        self.slot, self.pad = self.y.slot[self.i:self.i + 1], self.y.script[self.i:self.i + 1, 0]
        self.act(np.zeros(len(self.press.bits) + 2, int))
        self.y.start(self.i, 0, seed=seed)

    def start(self):
        awake(self.y, lambda: self.y.look(0) is not None and self.slot["ready"][0] == 1)
        self.first = int(self.slot["steps"][0])
        self.y.lib.yard_wake(ctypes.c_void_p(self.slot.ctypes.data))

    def ready(self):
        awake(self.y, lambda: self.slot["steps"][0] != self.first)

    def newest(self):
        """-> the newest picture, and for the examiner alone whether the game is won and how many tenths of it are done"""
        rgb = self.y.rgb[self.i + self.slot["steps"][0] % 2 * self.PLACES].copy()
        return rgb, int(self.slot["stars"][0]), int(self.slot["level"][0])

    def share(self):
        """For the examiner alone: how much of the game is done"""
        return float(self.y.truth[self.i, PROGRESS])

    def act(self, act):
        (stick,), (look,), (buttons,) = self.press(np.asarray(act)[None])
        self.pad.view("u8")[0] = np.array((stick, look, buttons, 0), self.pad.dtype).view("u8")  # all of it at once

    def close(self):
        self.slot["life"] += 1  # it sees that and ends itself
        self.shop[1].add(self.i)
        if len(self.shop[1]) == self.PLACES:
            self.shops_.remove(self.shop)
            self.y.close()
            shutil.rmtree(self.y.logs, ignore_errors=True)
