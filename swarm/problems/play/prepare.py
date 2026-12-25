"""Lays out what this problem needs under runs/lab/swarm/data/play: public/ for the agents, private/ for the judge."""
import json
import os
import shutil
import sys

import numpy as np

G = "/home/yezus/agent/runs/lab/worlds/20261223"
CODE, HOME = G + "/dev_code/1112/dev12", G + "/studio/school_31"
OUT = "/home/yezus/agent/runs/lab/swarm/data/play"
SEALED = G + "/studio/school_sealed"  # five more that no brain, no agent and no test has touched: opened once, at the end
UNSEEN = ["drowned_keys", "errand_town", "red_ridge", "sunken_crypts", "grand_workshop"]  # nobody has ever practised these (yard/home.py APART)
MINE = ["player", "sight", "stage", "words", "reader", "pretrained", "__init__"]  # of the player's code only what the player itself is: not the games' teacher, not the truth


def main():
    os.makedirs(OUT + "/public/yard", exist_ok=True), os.makedirs(OUT + "/public/kept", exist_ok=True), os.makedirs(OUT + "/private", mode=0o700, exist_ok=True)
    for m in MINE:
        shutil.copyfile(f"{CODE}/yard/{m}.py", f"{OUT}/public/yard/{m}.py")
    for a, b in ((G + "/learn/real34/brain_end.pt", "brain.pt"), ("/home/yezus/agent/runs/lab/worlds/20261222/night/eyes/eyes_026050k.pt", "eyes.pt")):
        if not os.path.exists(f"{OUT}/public/{b}"):
            shutil.copyfile(a, f"{OUT}/public/{b}")
    json.dump(dict(code=CODE, home=HOME, sealed=SEALED), open(OUT + "/private/where.json", "w"))
    Q = []
    for g in UNSEEN:
        k = 0
        for f in sorted(f for f in os.listdir(f"{G}/ways_apart/{g}") if f.endswith(".pads")):
            seed, hard, _ = f[:-5].split("_")
            was = 0
            for t, much, why in json.load(open(f"{G}/ways_apart/{g}/{f[:-5]}.gains")):
                if t - was > 20:  # from half a second after one step forward to the next: all of them together are the whole game. What comes at one and the same moment counts once
                    Q.append(dict(game=g, seed=int(seed), hard=float(hard), pads=f"{G}/ways_apart/{g}/{f}", at=was + 5 if was else 0, why=str(why), k=k, teacher=(t - was) / 10))
                    k += 1
                was = t
    broken = {(b["game"], b["k"]) for b in json.load(open(OUT + "/private/broken.json"))} if os.path.exists(OUT + "/private/broken.json") else set()  # these do not begin as they were recorded (runs/lab/child/spots.py)
    Q = [q for q in Q if (q["game"], q["k"]) not in broken and q["teacher"] <= 90]  # and nobody is asked what took one who knows the way longer than there is time
    json.dump(Q, open(OUT + "/private/open.json", "w"))
    W = [dict(game=g, seed=9_400_000 + 1000 * i + j, hard=0.2, pads="", at=0, why="", k=f"whole{j}") for i, g in enumerate(UNSEEN) for j in range(10)]
    json.dump(W, open(OUT + "/private/whole.json", "w"))
    W = [dict(game=g, seed=9_400_000 + 1000 * i + j, hard=0.2, pads="", at=0, why="", k=f"whole{j}") for i, g in enumerate(["chase_me", "far_and_wide", "old_kingdom", "screens", "town_by_bike"]) for j in range(10)]
    json.dump(W, open(OUT + "/private/sealed.json", "w"))
    print({g: sum(q["game"] == g for q in Q) for g in UNSEEN}, [q["why"] for q in Q[:12]])


if __name__ == "__main__":
    main()
