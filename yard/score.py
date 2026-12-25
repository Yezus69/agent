"""What can this brain do alone? python -m yard.score brain.pt --games a,b --lives 12 [--hard 0.2] [--minutes 6] [--blind | --empty | --by forward] [--cards 0,1] --out scores.json
New layouts it never saw (for every brain the same ones), nobody helps, always the likeliest press; the first two seconds are pressed by chance.
steer: metres made toward the next step for every metre gone (1: always straight there, 0: no idea where to); toward: how many of them a second; progress: share of the whole game done.
What it is worth is seen beside others on the same layouts: --by forward and --by chance (who do not look), --by teacher (who can look ahead), --blind (the same brain with a black picture)."""
import argparse
import contextlib
import json
import queue
import time
import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp

from yard.learn import EYES
from yard.stage import HOME, PAD


def draw(c, b, film):
    """One picture of the film: what the pupil sees, where it points at (what it wants: round; its next step: square) and what it presses."""
    im = cv2.cvtColor(c.seen[b.i], cv2.COLOR_RGB2BGR)
    for a, (name, shape) in enumerate((("goal", 0), ("next", 1))):
        point = c.player.out["point"][b.i, a]
        k = int(point[:-1].argmax())
        if k < 300 and point[-1] < 0:
            x, y = k % 20 * 32 + 16, k // 20 * 32 + 16
            cv2.circle(im, (x, y), 13, (0, 80, 255), 3) if shape == 0 else cv2.rectangle(im, (x - 10, y - 10), (x + 10, y + 10), (255, 200, 0), 3)
    d = b.pend
    cv2.circle(im, (590, 430), 34, (255, 255, 255), 2), cv2.circle(im, (int(590 + 30 * d[0]), int(430 - 30 * d[1])), 9, (0, 200, 255), -1)
    cv2.putText(im, " ".join(PAD[4 + j].upper() for j in np.where(d[4:] > 0.5)[0]), (440, 440), 0, 0.9, (0, 200, 255), 3)
    cv2.putText(im, f"{b.t / 10:.0f} s  {b.toward:.0f} of {b.walked:.0f} m the right way", (10, 470), 0, 0.6, (255, 255, 255), 2)
    film.write(im)


def run(i, lives, a, card, q):
    from yard import crowd

    torch.set_num_threads(2)
    if a.plain:
        crowd.EXTRA = ()
    torch.manual_seed(i)
    games = a.games.split(",")
    want, got = len(lives), []
    c = crowd.Crowd(games, min(a.each, want), f"cuda:{card}", a.eyes, card=card, seed=i, share=float(a.by == "teacher"), log=str(a.out.with_suffix(f".{i}.log")), learn=a.by == "teacher", by="pupil" if a.by == "teacher" else a.by, blind=a.blind, lives=list(lives), loose=a.loose, room=a.home, ponder=a.ponder, much=a.much, told=dict(nothing=(0, 0), goal=(1, 0), next=(0, 1), both=(1, 1))[a.told])
    if not a.empty and a.by in ("pupil", "teacher"):
        c.load(a.brain)
    films, seen = {}, set()
    while len(got) < want:
        c.tick()
        for b in c.bodies if a.films and c.by == "pupil" else ():
            if b.state == "living" and b.t > 1 and not b.gone:
                if b.name not in seen and i == 0:
                    seen.add(b.name)
                    films[b.i, b.seed] = cv2.VideoWriter(str(a.out.with_suffix("")) + f"_{b.name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
                if (b.i, b.seed) in films:
                    draw(c, b, films[b.i, b.seed])
        if c.done:
            print(*(f"{d['game']} {d['end']} steer {d['steer']} progress {d['progress']} in {d['ticks'] / 10:.0f} s" for d in c.done), sep="\n", flush=True)
        got += c.done
        c.done = []
        for b in c.bodies:
            b.limit = int(a.minutes * 600)
    [f.release() for f in films.values()]
    q.put(got)
    for b in c.bodies:
        b.stage.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brain")
    p.add_argument("--games", required=True)
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--lives", type=int, default=12, help="for each game")
    p.add_argument("--hard", type=float, default=0.2)
    p.add_argument("--minutes", type=float, default=6)
    p.add_argument("--each", type=int, default=24)
    p.add_argument("--cards", default="0,1")
    p.add_argument("--loose", type=float, default=0.0)
    p.add_argument("--ponder", type=int, default=0, help="how many ways to try out in the head before every press")
    p.add_argument("--told", default="nothing", choices=["nothing", "goal", "next", "both"], help="with a grown-up beside it who points at the goal, at the next step, or at both: what is missing then is not knowing where to")
    p.add_argument("--much", type=float, default=0.0, help="disguised games, see yard/guise.py")
    p.add_argument("--films", action="store_true", help="one of each game")
    p.add_argument("--plain", action="store_true", help="the games as they are: no speech boxes over them, every body as it was built")
    p.add_argument("--by", default="pupil", choices=["pupil", "forward", "chance", "teacher"], help="who plays")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--empty", action="store_true")
    p.add_argument("--seed", type=int, default=9_000_000)
    p.add_argument("--eyes", default=EYES)
    p.add_argument("--out", type=Path, default=Path("score.json"))
    a = p.parse_args()
    games, cards = a.games.split(","), [int(x) for x in a.cards.split(",")]
    lives = [(g, a.seed + zlib.crc32(g.encode()) % 900 * 1000 + k, a.hard) for k in range(a.lives) for g in games]
    ctx, t0 = mp.get_context("spawn"), time.time()
    q = ctx.Queue()
    jobs = [ctx.Process(target=run, args=(i, lives[i :: len(cards)], a, c, q)) for i, c in enumerate(cards) if lives[i :: len(cards)]]
    [j.start() for j in jobs]
    got = []
    while any(j.is_alive() for j in jobs) or not q.empty():
        with contextlib.suppress(queue.Empty):
            got += q.get(timeout=3)
        if any(j.exitcode not in (None, 0) for j in jobs):
            [j.terminate() for j in jobs]
            raise SystemExit("one of the players broke, see above")
    [j.join(20) for j in jobs]
    by = defaultdict(list)
    for d in got:
        by[d["game"]].append(d)
    mean = lambda D, k: round(float(np.mean([k(d) for d in D])), 3)
    points = lambda D, k: round(sum(d["points"][k][0] for d in D) / max(1, sum(d["points"][k][1] for d in D)), 2)  # of the moments it was in the picture
    out = {g: dict(lives=len(D), won=mean(D, lambda d: d["end"] == "won"), progress=mean(D, lambda d: d["progress"]), steer=round(sum(d["toward"] * d["ticks"] / 10 for d in D) / max(1, sum(d["walked"] for d in D)), 3), toward=mean(D, lambda d: d["toward"]), stood=mean(D, lambda d: d["stood"]), hurt=mean(D, lambda d: d["hurt"]), deaths=mean(D, lambda d: d["deaths"]), seconds=mean(D, lambda d: d["ticks"] / 10), points_at_goal=points(D, 0), points_at_next=points(D, 1), finds_by_name=points(D, 2)) for g, D in sorted(by.items())}
    out["all"] = {k: round(float(np.mean([v[k] for v in out.values()])), 3) for k in ("steer", "toward", "progress", "won", "hurt", "deaths")}
    if "trace" in got[0]:
        np.savez_compressed(a.out.with_suffix(".npz"), **{f"{d['game']}_{d['seed']}": d.pop("trace") for d in got})  # truth 0-63 and the pad at every tenth of a second
    json.dump(dict(brain=a.brain, by=a.by, blind=a.blind, empty=a.empty, hard=a.hard, loose=a.loose, ponder=a.ponder, told=a.told, much=a.much, minutes=a.minutes, games=out, lives=got), open(a.out, "w"), indent=1)
    for g, v in out.items():
        print(f"{g:18s} {v}")
    print(f"({time.time() - t0:.0f} s)")
