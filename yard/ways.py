"""Whole games played ahead of time by the teacher alone, without pictures. In practice a life may then begin in the middle of one (yard/crowd.py): so the late rooms, the bosses and the ends are practised as often as the first minute, and on ever new layouts.
python -m yard.ways --games @file --at-once 4 --hours 10 [--home folder]      -> <runs>/ways/<game>/<seed>_<hard>_<progress>.pads: what was pressed at every tenth of a second; .gains: when the game came forward, and by what; .steps: when a step on the way to that was done"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from yard.check import alone
from yard.stage import HOME, PAD, RUNS, Stage

FOLDER = RUNS / "ways"


class Ways:
    """Those there are by now"""

    def __init__(self, folder=FOLDER):
        self.folder, self.all, self.read = folder, {}, 0.0

    def of(self, game):
        """All plays of this game"""
        if time.time() - self.read > 60:
            self.read, self.all = time.time(), {d.name: sorted(d.glob("*.pads")) for d in self.folder.glob("*") if d.is_dir()}
        return self.all.get(game) or []

    def pick(self, game, r, gate=False):
        """A moment in one of them: (seed, how hard, all that was pressed before it); None when nobody has played this game yet. gate: not just any moment, but some seconds before the game came forward"""
        if not (files := self.of(game)):
            return None
        f = files[r.integers(len(files))]
        pads, at = np.fromfile(f, np.float32).reshape(-1, len(PAD)), (r.random() < 0.6 and gains(f, ".steps") or gains(f)) if gate else []
        end = max(0, int(at[r.integers(len(at))]) - int(r.integers(15, 80))) if len(at) else int(r.integers(30, max(31, len(pads) - 60)))
        return *named(f), pads[:end]


def named(f):
    """What the name of such a file says: the layout's number and how hard it was"""
    seed, hard, _ = f.stem.split("_")
    return int(seed), float(hard)


def gains(f, what=".gains"):
    """When the game came forward in this play, or (.steps) a step on the way was done; [] when that was not written down"""
    f = f.with_suffix(what)
    return [x[0] for x in json.loads(f.read_text())] if f.exists() else []


def note(f, home):
    """Plays it once more, without pictures, to write down when the game came forward and when steps were done"""
    from yard.crowd import EXTRA

    (seed, hard), pads, out, was, steps = named(f), np.fromfile(f, np.float32).reshape(-1, len(PAD)), [], 0.0, []
    s = Stage([f.parent.name], home, pictures=False, extra=EXTRA)
    try:
        s.new(seed, 0, hard)
        for t, p in enumerate(pads):
            s.press(p)
            s._wait(60)
            here = s._where[1]
            if (now := float(here[0])) > was + 1e-4:
                out.append((t, round(now - was, 4), ""))
                was = now
            if (n := int(here[8 + 4 * int(here[7])])) > len(steps):
                steps += [(t,)] * (n - len(steps))
        if not f.with_suffix(".gains").exists():
            f.with_suffix(".gains").write_text(json.dumps(out))
        f.with_suffix(".steps").write_text(json.dumps(steps))
    finally:
        s.close()
    return len(out), was


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", required=True, help="a,b,c or @file with their names; the file may change while this runs")
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--at-once", type=int, default=4)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--minutes", type=float, default=8, help="of the game, at most")
    p.add_argument("--copies", type=int, default=14)
    p.add_argument("--first", type=int, default=0, help="the lowest number of a layout: practice stays below 2**23, what is kept back for looking how good it is begins at 9000000")
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--note", action="store_true", help="only write down when the game came forward in the plays where that is missing")
    a = p.parse_args()
    os.nice(10)
    r, end, busy = np.random.default_rng(), time.time() + 3600 * a.hours, []
    from yard.crowd import EXTRA

    def one(game):
        seed, hard, folder = a.first + int(r.integers(1 << 20 if a.first else 1 << 23)), int(r.integers(0, 40)) / 64, a.folder / game  # so much of a number that it is the same in every program
        folder.mkdir(parents=True, exist_ok=True)
        keep = folder / f"{seed}.part"
        d = alone(a.home, game, seed, hard, a.minutes, copies=a.copies, clock=1500, extra=(*EXTRA, f"--keep={keep}"))
        if keep.exists() and d["progress"] > 0.02:
            name = f"{seed}_{hard}_{d['progress']:.2f}"
            (folder / f"{name}.gains").write_text(json.dumps([(x["step"], x["much"], x["why"]) for x in d["notes"] if x["what"] == "gain"]))
            keep.rename(folder / f"{name}.pads")
        print(time.strftime("%H:%M"), game, seed, hard, d["end"], d["progress"], f"{d['seconds']:.0f} s in {d['took']:.0f} s", *d["errors"][:1], flush=True)

    with ThreadPoolExecutor(a.at_once) as pool:
        if a.note:
            todo = [f for f in a.folder.glob("*/*.pads") if not f.with_suffix(".gains").exists() or not f.with_suffix(".steps").exists()]
            for f, got in zip(todo, pool.map(lambda f: note(f, a.home), todo)):
                print(f.parent.name, f.stem, "came forward", got[0], "times, to", round(got[1], 2), flush=True)
            return
        while time.time() < end:
            busy = [(g, j) for g, j in busy if not j.done()]
            if len(busy) < a.at_once:
                games = [g for g in (Path(a.games[1:]).read_text().split() if a.games[0] == "@" else a.games.split(",")) if g]
                many = {g: len(list((a.folder / g).glob("*.pads"))) + sum(x == g for x, _ in busy) for g in games}
                g = min(games, key=lambda g: (many[g], r.random()))
                busy.append((g, pool.submit(one, g)))
            else:
                time.sleep(2)


if __name__ == "__main__":
    main()
