"""The games this program can play. Of each it knows a booklet, a pad and how to run many copies of it; nothing else in here knows which game it is."""
from functools import partial
from pathlib import Path

import yaml

from reflex.pad import Pad

ROOT = Path(__file__).resolve().parents[1]


class Mario:
    pad = Pad({0: ("jump", -2.2), 1: ("strike", -3.0), 6: ("crouch", -3.0)})  # A, B, Z
    counter = "How many stars does the counter at the top right show?"

    @property
    def booklet(self):
        return yaml.safe_load((ROOT / "couch/configs/sm64.yaml").read_text())["brief"]

    def fleet(self, *a, **k):
        from reflex.fleet import Fleet
        return Fleet(*a, **k)

    def live(self, room, seed, card, save=None):
        """One game that runs by the clock and waits for nobody: the untouched one, for exams"""
        from reflex.fleet import Live
        return Live(room, seed, card, save)


class Ours:
    """One of our own games, used as if it were a foreign one: power-on, a pad, a picture"""
    counter = ""

    def __init__(self, name):
        """name: strange_kitchen, or strange_kitchen:2 for the second of its worlds"""
        from reflex import ours
        name, _, world = name.partition(":")
        self.name, card = name, ours.card(name)
        self.pad = Pad({ours.BUTTONS.index(b): (does, -2.6) for b, does in card["buttons"].items()}, views=range(7), turn=-3.0)
        self.booklet = "GAME: {title}\n{manual}\nCONTROLS: the left stick moves{steer}; the right stick turns the view.\n{buttons}".format(
            title=card["title"], manual=card["manual"], steer=" relative to the camera (up = away from it)" if card.get("steer") == "camera" else "",
            buttons="\n".join(f"- {b.upper()}: {does}" for b, does in card["buttons"].items()))
        self.fleet, self.live = partial(ours.Ours, name, world=int(world or 1)), partial(ours.Live, name, world=int(world or 1))


def game(name):
    return Mario() if name == "sm64" else Ours(name)
