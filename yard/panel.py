"""What can this brain do, skill by skill, in games it never practised? Lives with the teacher beside them are written down once; every brain is then asked about the very same moments, and nothing of it is ever learned from.
python -m yard.panel write panel.pkl brain.pt --games a,b --lives 6 --seconds 90 [--home ...] [--card 1]
python -m yard.panel ask panel.pkl brain.pt [another.pt ...] [--card 1] [--out table.json]
Every brain is asked twice: as it is, and with a black picture, an empty map and no words. Only what it can do more than then comes from seeing."""
import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from yard.learn import EYES, Eyes, Shelf, losses, think
from yard.player import FELT, FORE, Brain
from yard.stage import HOME

SKILLS = {  # what is measured -> what it means to an onlooker
    "way off, degrees": "steers, degrees off",
    "turns it finds": "turns when it must",
    "goal picked": "points at the goal",
    "next step picked": "points at the next step",
    "finds it by name": "finds a thing by its name",
    "names it right": "names a thing it sees",
    "presses found": "presses that were needed",
    "presses right": "its presses that were right",
    "stick: beyond what cannot be known": "stick, how surprised",
    "own ideas: share of the best found": "picks its best idea beforehand",
}


def write(a):
    from yard.crowd import Crowd

    games = a.games.split(",")
    lives = [(g, 9_500_000 + i, a.hard) for i in range(a.lives) for g in games]
    c = Crowd(games, min(a.each, len(lives)), f"cuda:{a.card}", a.eyes, card=a.card, seed=4, copies=24, share=0.35, log=str(a.panel.with_suffix(".log")), lives=lives, room=a.home, much=a.much, fast=True)
    c.load(a.brains[0])
    S, books, want, t0 = [], {}, len(lives), time.time()
    while len(c.done) < want:
        S += c.tick()
        books.update({about: (words[read].numpy(), means.numpy(), used.numpy()) for about, (words, read, means, used) in c.books})
        c.books.clear()
        for b in c.bodies:
            b.limit = int(a.seconds * 10)
        if time.time() - t0 > 60 * a.minutes:
            break
    print(len(S), "stretches of", len(c.done), "lives in", round(time.time() - t0), "s", {g: sum(s["game"] == g for s in S) for g in games})
    with open(a.panel, "wb") as f:
        pickle.dump(dict(stretches=S, books=books), f, protocol=5)
    c.close()


def auc(score, truth, known):
    """How often it is surer where it is so than where it is not (0.5: it knows nothing)"""
    s, t = score[known], truth[known]
    if t.sum() < 5 or (~t).sum() < 5:
        return None
    rank = np.empty(len(s))
    rank[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    return float((rank[t].mean() - (t.sum() + 1) / 2) / (~t).sum())


@torch.no_grad()
def ask(a):
    with open(a.panel, "rb") as f:
        P = pickle.load(f)
    dev = f"cuda:{a.card}"
    eyes, shelf, by, out = Eyes(a.eyes, dev), Shelf(10), defaultdict(list), {}
    shelf.books = P["books"]
    [by[s["game"]].append(s) for s in P["stretches"]]
    for path in a.brains:
        brain = Brain().to(dev).eval()
        brain.take(torch.load(path, map_location="cpu", weights_only=False)["brain"])
        for blind in (False, True):
            for game, S in by.items():
                torch.manual_seed(0)
                N, felt, fore, truth = defaultdict(list), [], [], []
                for i in range(0, len(S), a.batch):
                    b, _ = shelf.pack(S[i : i + a.batch])
                    b = {k: v.to(dev) for k, v in b.items()}
                    if blind:
                        b["rgb"].zero_(), b["map"].fill_(-1), b["page"].fill_(-1)
                    o, spot, there = think(brain, eyes, b)
                    _, n, _ = losses(brain, o, b, spot, there)
                    [N[k].append(v) for k, v in n.items()]
                    live = b["live"] > 0
                    felt.append(o["felt"][live].float().cpu().numpy()), fore.append(o["fore"][live].float().cpu().numpy())
                    truth.append([b[k][live].cpu().numpy() for k in ("felt", "fore", "fore_known")])
                row = {k: round(float(np.mean(N[k])), 3) for k in (*SKILLS, "knows whether it is anywhere", "goal in sight or in mind", "next step in sight or in mind", "what if: share of the best way found") if N.get(k)}
                felt, fore, (tf, to, tk) = np.concatenate(felt), np.concatenate(fore), [np.concatenate(x) for x in zip(*truth)]
                row.update({f"feels it: {k}": auc(felt[:, j], tf[:, j] > 0.5, np.ones(len(tf), bool)) for j, k in enumerate(FELT[:3])})
                row.update({f"sees it coming: {k}": auc(fore[:, j], to[:, j] > 0.5, tk[:, j] > 0) for j, k in enumerate(FORE)})
                row[f"error in {FELT[3]}"], row[f"error in {FELT[4]}"] = (round(float(np.abs(1 / (1 + np.exp(-felt[:, j])) - tf[:, j]).mean()), 3) for j in (3, 4))
                out[f"{Path(path).parent.name}/{Path(path).stem}{' blind' if blind else ''}", game] = {k: round(v, 3) if v is not None else None for k, v in row.items()}
    who, games = list(dict.fromkeys(k[0] for k in out)), list(by)
    for k in dict.fromkeys(k for r in out.values() for k in r):
        print(f"{SKILLS.get(k, k):44s}", *(f"{g[:13]:>14s}" for g in games))
        for w in who:
            print(f"   {w[-40:]:41s}", *(f"{out[w, g].get(k) if out[w, g].get(k) is not None else '-':>14}" for g in games))
    if a.out:
        json.dump({f"{w}|{g}": r for (w, g), r in out.items()}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=["write", "ask"])
    p.add_argument("panel", type=Path)
    p.add_argument("brains", nargs="+")
    p.add_argument("--games", default="")
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--eyes", default=EYES)
    p.add_argument("--lives", type=int, default=6, help="for each game")
    p.add_argument("--seconds", type=float, default=90)
    p.add_argument("--minutes", type=float, default=20, help="to stop after, whatever is missing")
    p.add_argument("--hard", type=float, default=0.2)
    p.add_argument("--much", type=float, default=1.0)
    p.add_argument("--each", type=int, default=12)
    p.add_argument("--card", type=int, default=1)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    write(a) if a.do == "write" else ask(a)
