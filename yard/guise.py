"""What must not matter differs from life to life: left and right, colours, which button does what, the words of the booklet.
Nobody who has only learned a game's looks and habits by heart gets far like this; who understands what is seen and read does not mind.
The game itself knows nothing of it: pictures and truth are changed on their way in, the gamepad on its way out."""
import json
import re
from functools import lru_cache

import numpy as np

from yard.player import BUTTONS
from yard.stage import RUNS

SWAP = 8  # the first eight buttons may change places: a b x y l r zl zr
NAME = r"ZL|ZR|[ABXYLR]"
SIGNS = re.compile(rf"(?P<open>[\[(])(?P<in>{NAME})(?P<shut>[\])])|(?P<verb>\b(?:[Pp]ress|PRESS|[Hh]old|HOLD|[Tt]ap|TAP|[Pp]ush|PUSH|[Ww]ith|WITH|[Bb]utton|BUTTON)\s+)(?P<after>{NAME})\b|^(?P<alone>{NAME})(?=$|[\s:]+[▶►>]|:)|(?<![\w'])(?P<free>ZL|ZR|[BXYLR]|A(?=\s+[A-Z]))(?![\w'])")


@lru_cache(None)
def wordings(game):
    f = RUNS / "booklets" / f"{game}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def cone(r):
    """Other colours: turned round the wheel, paler or stronger, darker or lighter -> 3 x 3 and an exponent"""
    a, s, g = r.normal(0, 0.5), np.exp(r.uniform(-0.9, 0.4)), np.exp(r.uniform(-0.3, 0.25))
    grey = np.full((3, 3), 1 / 3)
    k = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) / np.sqrt(3)
    turn = np.cos(a) * np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * grey
    return ((grey + s * (np.eye(3) - grey)) @ turn * g * np.exp(r.uniform(-0.12, 0.12, (3, 1)))).astype(np.float32), float(np.exp(r.uniform(-0.35, 0.35)))


class Guise:
    def __init__(self, r, much=1.0):
        """much: how likely each kind of change is, 0 for the game as it is"""
        on = lambda p: r.random() < p * much
        self.flip = on(0.5)
        self.cone = cone(r) if on(0.7) else None
        self.of = np.arange(len(BUTTONS))  # which of the game's buttons each of the player's buttons presses
        if on(0.5):
            self.of[:SWAP] = r.permutation(SWAP)
        self.back = np.argsort(self.of)
        self.sign = np.array([-1.0 if self.flip else 1.0, 1.0] * 2, np.float32)
        self.called = {BUTTONS[g].upper(): BUTTONS[p].upper() for p, g in enumerate(self.of)}  # the game's name of a button -> the player's

    def words(self, r, game, about, much=1.0):
        """What a game says of itself, in another wording; now and then only some of it, now and then nothing at all."""
        on = lambda p: r.random() < p * much
        W, manual, title, what = wordings(game), about.get("manual", ""), about.get("title", ""), {}
        put = lambda t: re.sub(r"\{(\w+)\}", lambda m: self.called.get(k := m[1].upper().removeprefix("D_"), k), t)
        if W and on(0.75):
            manual = put(W["manuals"][r.integers(len(W["manuals"]))])
        else:
            manual = self.renamed(manual)
        if on(0.3):
            manual = " ".join(t for t in re.split(r"(?<=[.!?])\s+", manual) if r.random() < 0.6)
        if on(0.15):
            manual = ""
        if on(0.4):
            title = ""
        for k, v in about.get("buttons", {}).items():
            if k in BUTTONS:
                other = W.get("buttons", {}).get(k)
                what[BUTTONS[self.back[BUTTONS.index(k)]]] = put(other[r.integers(len(other))]) if other and on(0.75) else self.renamed(v)
        silent = [k for k in what if on(0.05)]  # of these the booklet does not say what they do: one has to find out
        what.update({k: "" for k in silent})
        if not {"a", "b"} & what.keys():  # with one of these two one goes on when somebody has spoken: a button that no booklet names never comes to the hands
            what["a"] = ["Go on", "Accept, next", "Yes", ""][r.integers(4)]
        return dict(title=title, manual=manual, buttons=dict(sorted(what.items())))

    def renamed(self, text):
        """Words on the screen that name a button of the game, as this player calls it."""
        if (self.of == np.arange(len(self.of))).all():
            return text

        def other(m):
            g = m.groupdict()
            new = lambda k: self.called.get(k, k)
            if g["in"]:
                return g["open"] + new(g["in"]) + g["shut"]
            return g["verb"] + new(g["after"]) if g["after"] else new(g["alone"] or g["free"])

        return SIGNS.sub(other, text)

    @property
    def yes(self):
        """The game's buttons under the player's A and B: with these one goes on when somebody has spoken"""
        return 4 + self.of[:2]

    def to_game(self, pads):
        pads = np.asarray(pads, np.float32)
        return np.concatenate([pads[..., :4] * self.sign, pads[..., 4:][..., self.back]], -1)

    def from_game(self, pads):
        pads = np.asarray(pads, np.float32)
        return np.concatenate([pads[..., :4] * self.sign, pads[..., 4:][..., self.of]], -1)

    def seen_as(self, button):
        """The game's button (its place in PAD) as this player has it on its gamepad"""
        return int(np.flatnonzero(np.asarray(self.of) == button - 4)[0]) + 4

    def truth(self, t):
        """The truth of a moment as it is behind the looking-glass (a copy)."""
        t = t.copy()
        if self.flip:
            t[114 : 114 + 16 * 120 : 16] *= -1
            t[[17, 18, 19, 22, 25, 32, 35, 38, 50, 53]] *= -1  # across: the camera's own right keeps its first number, up and back change it; places
        return t

    def page(self, page):
        """What was read, as this player finds it."""
        if self.flip and len(page["at"]):
            page = dict(page, at=page["at"] * np.array([-1, 1, 1, 1], np.float32) + np.array([1, 0, 0, 0], np.float32))
        return page
