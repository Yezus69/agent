"""A body alone in a game: nobody shows it anything and nobody looks ahead. Now and then it sets itself a place, somewhere in its picture or anywhere around, and tries to go there. All it lives through is written down as stretches.
python -m yard.alone brain.pt out.pkl --games red_ridge,errand_town --lives 12"""
import argparse
import json
import math
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from yard import crowd
from yard.learn import EYES
from yard.stage import HOME, Stage


class Own(crowd.Crowd):
    """The same from a game that says nothing about itself (yard/steer.py --keep 1). Only pictures, pads and what the body feels go in; where a stretch of a practice game holds the truth there are noughts"""

    def __init__(self, P, name, book, page):
        self.hands = ThreadPoolExecutor(2)
        self.player, self.brain, self.names, self.books = P, P.brain, {}, {json.dumps(book): tuple(x.numpy() for x in (page[0][page[1]], page[2], page[3]))}
        self.bodies = [SimpleNamespace(i=i, name=name, seed=i, hard=0.0, book=book, t=0, sent=0, gone_by=0, over=0, rows=[], table=[], fate=[], diary=[], pages=[], calls=[], heard={}, guise=SimpleNamespace(flip=False), watcher=SimpleNamespace(errand=None)) for i in range(P.n)]

    def read(self, i, page):
        """The player reads something new"""
        self.player.signs(i, page)
        self.bodies[i].pages.append((self.bodies[i].t, page))

    def keep(self, rgb, t):
        """After it has looked at the picture of tick t, before it is told what was pressed. A picture it missed was for it as the one before"""
        k, none = crowd.sensed(self.player, torch.as_tensor(rgb))(), np.zeros(2048, np.float32)
        for b in self.bodies:
            for _ in range(b.t, t if b.rows else 0):
                b.rows.append(dict(b.rows[-1])), b.fate.append(b.fate[-1])
            b.t = t
            self._keep(b, none, None, None, 0.0, none[: crowd.NP], none[: crowd.NP], False, k, b.t, b.calls, self.hands.submit(cv2.imencode, ".jpg", k["small"][b.i][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]))
            b.t += 1

    def store(self, path, pressed):
        """pressed (ticks, n, 18): what was on the gamepad from every picture to the next"""
        for b in self.bodies:
            for r, pad in zip(b.rows, pressed[b.t - len(b.rows) :, b.i]):
                r.update(press=pad, do=pad)
        with open(path, "wb") as f:
            pickle.dump(dict(stretches=[s for b in self.bodies for s in self._cut(b, True)], books=self.books), f, protocol=5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brain"), p.add_argument("out", type=Path)
    p.add_argument("--games", required=True)
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--lives", type=int, default=12, help="for each game")
    p.add_argument("--ticks", type=int, default=750)
    p.add_argument("--each", type=int, default=10)
    p.add_argument("--card", type=int, default=0)
    p.add_argument("--seed", type=int, default=20_000_000)
    a = p.parse_args()
    games, r = a.games.split(","), np.random.default_rng(a.seed)
    lives = [(g, a.seed + 1000 * i + k, float(r.uniform(0, 0.6))) for k in range(a.lives) for i, g in enumerate(games)]
    want, S, books, due = len(lives), [], {}, {}
    crowd.Stage = partial(Stage, twin=False)
    c = crowd.Crowd(games, a.each, f"cuda:{a.card}", EYES, card=a.card, seed=1, copies=0, share=0.0, log=str(a.out) + ".log", room=a.home, lives=lives, told=(0, 0))
    c.load(a.brain)
    done, t0, P = 0, time.time(), c.player
    while done < want:
        for b in c.bodies:
            b.limit = a.ticks
        S += c.tick()
        for b in c.bodies:
            if b.state == "living" and b.t >= due.get((b.i, b.life), 20):
                due[b.i, b.life] = b.t + int(r.integers(24, 60))
                P.order(b.i, 1, r.random(2)) if r.random() < 0.5 else P.order_way(b.i, 1, r.uniform(-math.pi, math.pi), math.exp(r.uniform(math.log(2), math.log(20))))
        for about, (words, read, means, used) in c.books:
            books[about] = words[read].numpy(), means.numpy(), used.numpy()
        c.books.clear()
        if len(c.done) > done:
            done = len(c.done)
            print(done, "of", want, "lives,", len(S), "stretches", c.ticks, "ticks", round(time.time() - t0), "s", {k: c.done[-1][k] for k in ("game", "end", "ticks", "deaths", "progress")}, flush=True)
    c.close()
    with open(a.out, "wb") as f:
        pickle.dump(dict(stretches=S, books=books), f, protocol=5)
    os._exit(0)


if __name__ == "__main__":
    main()
