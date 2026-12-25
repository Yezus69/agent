"""An examination that stays the same: stretches of lives in layouts nobody practises, also in games nobody practises. Every brain can be asked about them while it learns (yard/learn.py --exam).
python -m yard.examset out.pkl --games a,b --lives 4 --card 1        with --gates 3: so many more lives of every game, begun some seconds before the game came forward in a play kept back (yard/gates.py)"""
import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np

SEEDS = 10_000_000  # practice draws below 2 ** 23


def main():
    from yard.crowd import Crowd
    from yard.learn import EYES
    from yard.stage import HOME

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--games", required=True)
    p.add_argument("--brain", default="")
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--lives", type=int, default=4, help="for each game")
    p.add_argument("--each", type=int, default=10)
    p.add_argument("--card", type=int, default=1)
    p.add_argument("--ticks", type=int, default=330)
    p.add_argument("--gates", type=int, default=0)
    p.add_argument("--share", type=float, default=0.5)
    a = p.parse_args()
    games, r = a.games.split(","), np.random.default_rng(1)
    lives = [(g, SEEDS + 1000 * i + k, float(r.uniform(0, 0.6))) for k in range(a.lives) for i, g in enumerate(games)]
    if a.gates:
        from yard.gates import FOLDER, questions

        lives += [x for x in questions(FOLDER, a.gates, True) if x[0] in games]
    want, S, books = len(lives), [], {}
    c = Crowd(games, a.each, f"cuda:{a.card}", EYES, card=a.card, seed=1, copies=40, share=a.share, shaken=0.3, much=0.0, log=str(a.out) + ".log", room=a.home, lives=lives, told=(0, 0))
    if a.brain:
        c.load(a.brain)
    done, t0 = 0, time.time()
    while done < want and time.time() - t0 < 1500:
        for b in c.bodies:
            b.limit = a.ticks
        S += [{k: v for k, v in s.items() if k not in ("seen", "lie")} for s in c.tick()]
        for about, (words, read, means, used) in c.books:
            books[about] = words[read].numpy(), means.numpy(), used.numpy()
        c.books.clear()
        if len(c.done) > done:
            done = len(c.done)
            print(done, "of", want, "lives,", len(S), "stretches", round(time.time() - t0), "s", flush=True)
    c.close()
    with open(a.out, "wb") as f:
        pickle.dump(dict(stretches=S, books=books), f, protocol=5)
    os._exit(0)


if __name__ == "__main__":
    main()
