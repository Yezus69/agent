"""Whole games are lost at the few moments where one act opens the way. How many of these does the player get through, all alone, in layouts nobody has practised?
Each question begins some seconds before the teacher once brought the game forward there (yard/ways.py), and it has half a minute. The same questions every time, so two brains can be compared one by one.
python -m yard.gates out.jsonl --brain brain.pt [--by pupil|chance|still] [--guide] [--cards 0,1] [--each 11] [--of 6]     questions: <runs>/ways_apart, never practised"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

from yard.home import APART
from yard.stage import HOME, PAD, RUNS
from yard.ways import gains, named

FOLDER, LIMIT = RUNS / "ways_apart", 300


def questions(folder, of, steps=False):
    """steps: also before a step on the way was done. Of every game up to `of` moments, spread over its plays and over the whole length of the game -> [(game, seed, how hard, all that was pressed before)]"""
    out = []
    for d in sorted(x for x in Path(folder).glob("*") if x.is_dir()):
        r = np.random.default_rng(7)
        there = [(f, t) for f in sorted(d.glob("*.pads")) for t in (sorted({*gains(f), *gains(f, ".steps")}) if steps else gains(f))]
        there = [x for i, x in enumerate(there) if not i or there[i - 1][0] != x[0] or x[1] - there[i - 1][1] > 10]  # what comes at one and the same moment counts once
        for f, t in (there[i] for i in sorted(r.permutation(len(there))[:of])):
            back = int(r.integers(20, 70))
            out.append((d.name, *named(f), np.fromfile(f, np.float32).reshape(-1, len(PAD))[: max(0, t - back)]))
    return out


def work(i, card, a, some, q):
    from yard import crowd
    from yard.learn import EYES

    torch.set_num_threads(3)
    games = list(dict.fromkeys(x[0] for x in some))
    c = crowd.Crowd(games, min(a.each, len(some)), f"cuda:{card}", EYES, card=card, seed=i, copies=0, share=0.0, log=str(a.out) + f".{i}.log", learn=False, loose=0.0, lives=list(some), room=a.home, fast=True, told=(1, 1) if a.guide else (0, 0), by={"still": "chance"}.get(a.by, a.by), shaken=0.0)
    if a.by == "pupil":
        c.load(a.brain)
    elif a.by == "still":
        crowd.by_chance = lambda r, before, new: np.zeros(crowd.NP, np.float32)
    c.enough = lambda b: b.first is not None or b.t >= LIMIT
    reel = defaultdict(list)  # (body, life) -> what it saw and pressed
    while any(b.state != "resting" for b in c.bodies):
        before = {b.i: (b.life, b.o["truth"].copy(), b.seed) for b in c.bodies if b.state == "living"} if a.films else {}
        ended = len(c.done)
        c.tick()
        for i_, (life, t, _) in before.items():
            reel[i_, life].append((c.seen[i_][::2, ::2].copy(), c.bodies[i_].pend.copy(), t))
        for d in c.done[ended:] if a.films else ():
            i_, life = next((k, v[0]) for k, v in before.items() if v[2] == d["seed"] and (c.bodies[k].state != "living" or c.bodies[k].t == 0) and (k, v[0]) in reel)
            film(a.out.with_suffix("") / f"{d['game']}_{d['seed']}_{d['after']}_{'through' if d['first'] is not None else 'not'}.mp4", reel.pop((i_, life)))
        for d in c.done:
            q.put({k: d[k] if isinstance(d[k], str) or d[k] is None else np.asarray(d[k]).item() for k in ("game", "seed", "hard", "end", "progress", "ticks", "deaths", "first", "after")})
        c.done.clear()
    q.put(None)
    c.close()
    os._exit(0)


def film(path, reel):
    """What it saw and what it pressed; a circle where the goal is, a cross where to next, as the game knows it"""
    import cv2

    from yard.crowd import onward, world_of

    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 276))
    for rgb, pad, t in reel:
        im = np.concatenate([rgb[:, :, ::-1], np.zeros((36, 320, 3), np.uint8)])
        (cam, axes), tan, tall = world_of(t), np.tan(np.radians(t[28]) / 2), max(0.1, float(t[40]))
        for place, colour in ((t[50:53], (0, 255, 255)), (onward(t), (255, 255, 0))) if t[48] > 0 else ():
            p = axes @ (place + np.array([0, 0.3 * tall, 0]) - cam)
            if p[2] > 0.1:
                cv2.circle(im, (int((p[0] / p[2] / tan * 0.75 + 1) * 160), int((1 - p[1] / p[2] / tan) * 120)), 6, colour, 2)
        cv2.arrowedLine(im, (20, 258), (int(20 + 14 * pad[0]), int(258 - 14 * pad[1])), (255, 255, 255), 2)
        far = np.linalg.norm(t[50:53] - t[32:35]) / tall if t[48] > 0 else -1
        cv2.putText(im, f"goal {far:.1f} off  wants {PAD[int(t[58])] if t[58] >= 0 else '-'}   presses " + " ".join(k for k, v in zip(PAD[4:], pad[4:]) if v > 0.5), (44, 262), 0, 0.4, (255, 255, 255), 1)
        out.write(im)
    out.release()


def show(rows, of):
    """-> lines to read: how many are got through, and how quickly"""
    G = defaultdict(list)
    for d in rows:
        G[d["game"]].append(d)
    share = lambda x: np.mean([d["first"] is not None for d in x]) if x else np.nan
    known, new = [d for d in rows if d["game"] not in APART], [d for d in rows if d["game"] in APART]
    quick = [d["first"] / 10 for d in rows if d["first"] is not None]
    lines = [f"{of}: gets through {share(known):.2f} of {len(known)} in the games it practises, {share(new):.2f} of {len(new)} in the others; in {np.median(quick) if quick else 0:.1f} s; died in {np.mean([d['deaths'] > 0 for d in rows]):.2f}"]
    return lines + ["   " + "  ".join(f"{g} {sum(d['first'] is not None for d in x)}/{len(x)}" for g, x in sorted(G.items(), key=lambda q: share(q[1])))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--brain", default="")
    p.add_argument("--by", default="pupil")
    p.add_argument("--guide", action="store_true", help="it is told where the goal is and which way leads there")
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--cards", default="0,1")
    p.add_argument("--each", type=int, default=11)
    p.add_argument("--of", type=int, default=6, help="questions a game")
    p.add_argument("--games", default="", help="only these")
    p.add_argument("--films", action="store_true", help="of every question, in a folder beside out")
    a = p.parse_args()
    cards, all_, t0 = [int(x) for x in a.cards.split(",")], questions(a.folder, a.of), time.time()
    if a.games:
        all_ = [x for x in all_ if x[0] in a.games.split(",")]
    names = sorted({x[0] for x in all_})
    part = [[x for x in all_ if names.index(x[0]) % len(cards) == i] for i in range(len(cards))]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    jobs = [ctx.Process(target=work, args=(i, card, a, part[i], q)) for i, card in enumerate(cards)]
    [j.start() for j in jobs]
    rows, left = [], len(jobs)
    a.out.write_text("")
    while left:
        try:
            d = q.get(timeout=5)
        except Exception:
            if not any(j.is_alive() for j in jobs):
                break
            continue
        if d is None:
            left -= 1
        else:
            rows.append(d)
            with open(a.out, "a") as f:  # line by line: nothing is lost whatever happens at the end
                f.write(json.dumps(d) + "\n")
    print("\n".join(show(rows, f"{a.brain or a.by}{' with a guide' if a.guide else ''}")), f"\n{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
