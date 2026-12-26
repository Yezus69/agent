"""Does experience make him learn faster? Bodies with more and more childhood behind them practise games that none of them has ever met: the same learner,
the same amount of practice, and nobody tells them anything. No coach, no names, no way to the goal; the only pay is the game's own score.

python -m reflex.speed run CARD FIRST LAST       takes one job after the other off the list until none is left; start one for every free share of the machine
python -m reflex.speed table [PARTS]              how far whole fresh tries came, after how much practice"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "runs/lab/reflex/speed"
BODIES = {0: "zero", 5.4: "e1/after_30_minutes.pt", 15.7: "e1/after_15M.pt", 31.8: "e1_31M", 49.7: "e1_49M", 68.0: "e1_67M"}  # million decisions of childhood
LAST = 40  # points that a whole game is worth (learn.POINTS)
GAMES = ["ring_of_beasts", "strange_kitchen:2", "ashen_keep", "leaps", "star_isles", "vault_job"]  # never practised in any childhood
LIMIT = 2.0  # million decisions of practice: 56 hours of the game
JOBS = [(g, b, s) for s in (1, 2) for b in (0, 68.0, 31.8, 5.4, 15.7, 49.7) for g in GAMES]


def place(game, body, seed):
    return HOME / f"{game.replace(':', '_')}_{body:g}_{seed}"


def run(card, first, last):
    for game, body, seed in JOBS:
        if (HOME / "STOP").exists():
            break
        home = place(game, body, seed)
        try:
            home.mkdir(parents=True)  # whoever makes the folder has the job
        except FileExistsError:
            continue
        with open(home / "log", "w") as log:
            subprocess.run(["capped", "--max", "20G", sys.executable, "-m", "reflex.learn", f"speed/{home.name}", "--game", game, "--score", "--grown", BODIES[body], "--seed", str(seed), "--cards", card, "--first", first,
                            "--cores", last, "--hours", "0.35", "--limit", str(LIMIT), "--port", str(28000 + int(first) * 10 + int(card)), "--games", "512", "--rate", "6e-4", "--epochs", "3", "--relive", "0.5",
                            "--warm", "3"], stdout=log, stderr=log, cwd=ROOT)


def curve(home, parts):
    """How many of 100 of the game are done in whole fresh tries, on average, in each part of the practice -> [(mean, tries), ...]"""
    if not (home / "learn.jsonl").exists():
        return None
    rows = [json.loads(x) for x in (home / "learn.jsonl").read_text().splitlines()]
    tries = [(r["played"] / 1e6 / LIMIT * parts, r["stars"][0]) for r in rows if r.get("stars") and r["stars"][0]["tries"]]
    out = []
    for k in range(parts):
        here = [(100 / LAST * sum(x["reach"]), x["tries"]) for at, x in tries if k <= at < k + 1 or k == parts - 1 and at >= parts]
        n = sum(t for _, t in here)
        out.append((sum(l * t for l, t in here) / n if n else np.nan, n))
    return out


def table(parts=4):
    parts = int(parts)
    for game in GAMES:
        print(f"{game}: % of the game done in whole fresh tries, after so many million decisions of practice")
        for body in BODIES:
            rows = [c for s in (1, 2) if (c := curve(place(game, body, s), parts))]
            if rows:
                print(f"   childhood {body:5.1f}M | " + " | ".join(f"to {LIMIT * (k + 1) / parts:.1f}M: " + " and ".join(f"{r[k][0]:.1f} ({r[k][1]})" for r in rows) for k in range(parts)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    {"run": run, "table": table}[sys.argv[1]](*sys.argv[2:])
