"""For whoever watches a run; nothing here ever reaches the player.

python -m reflex.look ways RUN [ROWS]            every star: how many whole tries, how many came to its last steps, how many really took a star
python -m reflex.look steps RUN STAR [FROM]      every step of one way (stars from 0; o2: the way over to star 2): who came there, and how often practice makes it from how far before
python -m reflex.look count RUN                  the last whole tries played once more: how many stars does the game itself count at their end?
python -m reflex.look exam RUN/EXAM                what came out of an exam
python -m reflex.look life RUN FILE OUT.png [EVERY s] [FROM s]     a kept life (best, stars_*.pt) as a sheet of pictures"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from reflex.learn import OVER, Way
from reflex.net import NAMES

HOME = Path(__file__).resolve().parents[1] / "runs/lab/reflex"
CORES = dict(boot=[60, 61, 62, 63, 124, 125, 126, 127], play=[60, 61, 62, 63, 124, 125, 126, 127])


def rows(run, many):
    return [json.loads(x) for x in (HOME / run / "learn.jsonl").read_text().splitlines()[-many:]]


def ladder(run):
    return json.loads((HOME / run / "ladder.json").read_text())["stars"]


def ways(run, many=2):
    names = json.loads((HOME / run / "names.json").read_text())
    for r in rows(run, int(many)):
        print(f"{r['seconds']:5d} s {r['played'] / 1e6:.1f}M {r['speed'] / 1e3:.1f}k/s lr {r.get('lr', 0):.1e} kl {r.get('kl', 0):.4f} drift {r.get('drift', 0):.2f} age {r.get('age')} spent {r.get('spent')} mastered {r.get('mastered')}")
        for star, x in enumerate(r.get("stars", [])):
            reach = x["reach"] + [0] * 128
            last = [k for k in range(len(x["steps"])) if k >= len(x["steps"]) - 7]
            print(f"   star {star + 1}: {x['tries']:3d} tries, really {100 * x['truth']:3.0f}%, level {x.get('level', 0):.1f} | " + " ".join(f"{names[x['steps'][k]]}:{100 * reach[k]:.0f}" for k in last))
        if r.get("silent") is not None:
            print(f"   told nothing (names the new place right in {100 * r.get('says', 0):.0f}% of the seconds in which it changes" + (f"; on his own he goes where the list would send him {100 * r['agree']:.0f}% of the time" if "agree" in r else "") + "): " + ", ".join(f"star {int(k) % OVER + 1}{' from the one before' * (int(k) >= OVER)} {b} of {n}" for k, (n, b) in r["silent"].items()))
        if r.get("scouts"):
            print("   scouts found: " + ", ".join(f"{names[int(y) % NAMES]} (star {int(y) // NAMES // 64 % OVER + 1}{' over' * (int(y) // NAMES // 64 >= OVER)}) {a} of {n}" for y, (a, n) in r["scouts"].items() if n > 3))
        for star, x in r.get("over", {}).items():  # those who came straight from the star before: first over a bridge, then the same way
            reach = x["reach"] + [0] * 128
            print(f"   over to star {int(star) + 1}: {x['tries']:3d} tries, really {100 * x['truth']:3.0f}% | " + " ".join(f"{names[y]}:{100 * reach[k]:.0f}" for k, y in enumerate(x["steps"][:x["own"]])))


def steps(run, star, first=0):
    over, star, names = str(star).startswith("o"), int(str(star).lstrip("o")), json.loads((HOME / run / "names.json").read_text())
    way, x, told = Way(1), ladder(run)[star], rows(run, 1)[0]
    way.load(ladder(run))
    reach = (told["over"][str(star)] if over else told["stars"][star])["reach"] + [0] * 128
    print("must", [names[y] for y in x["must"]], "save", x["save"], "after", x["after"], "whole", x["whole"])
    for k, key in list(enumerate(way.keys[star + OVER * over]))[int(first):]:
        odds = told["odds"].get(str(key))
        print(f"{k:3d} {names[key % NAMES]:32s} {100 * reach[k]:3.0f}% | practice " + (" ".join(f"{100 * p:.0f}({n})" for p, n in zip(*odds)) if odds else "never"))


def camera(run, n, size):
    from reflex.replay import Replay
    folder = HOME / run
    return Replay((folder / "game").read_text().strip() if (folder / "game").exists() else "sm64", f"/dev/shm/reflex_look_{run}", n, size, home=folder, **CORES)


def count(run):
    import torch
    lives, have, got = torch.load(HOME / run / "whole.pt", weights_only=False), [x["number"] for x in ladder(run)], defaultdict(list)
    cam = camera(run, 16, (160, 120))
    for a in range(0, len(lives), 16):
        part = lives[a:a + 16]
        cam.draw(part, keep=[0])
        for x, stars in zip(part, cam.fleet.slot["stars"][:len(part)]):
            got[x["star"]].append(int(stars) > have[x["star"]])
    cam.close()
    for star, x in sorted(got.items()):
        print(f"star {star + 1}: taken in {sum(x)} of {len(x)} whole tries")


def exam(run):
    for r in (json.loads(x) for x in (HOME / run / "exams.jsonl").read_text().splitlines()):
        stars = np.array(r["stars"])
        kind = ("black picture" if r["black"] else "pictures") + (", told by nobody but itself" if r.get("alone") else ", told nothing" if r.get("mute") else ", with list and eye")
        print(f"{kind:34s} {r['lives']} lives of {r['minutes']} minutes, {r['played'] / 1e6:.0f}M decisions of practice, {r['milliseconds']} ms, {r['late_pads']} of {r['pads']} pads late:",
              ", ".join(f"{(stars >= n).sum()} lives with {n} star{'s' * (n > 1)} or more" for n in range(1, max(stars.max(), 1) + 1)) + ";", f"{stars.clip(0).sum()} stars in all")
        for n in range(stars.max()):
            t = sorted(x[n] for x in r["star_times"] if len(x) > n)
            print(f"      star {n + 1}: first after {t[0]:.0f} s, middle {t[len(t) // 2]:.0f} s; lives that had it after " + ", ".join(f"{m} min {sum(x <= 60 * m for x in t)}" for m in (5, 10, 12, 15) if m <= r["minutes"]))


def life(run, path, out, every=4.0, first=0.0):
    import torch
    from PIL import Image, ImageDraw
    x, names, gap = torch.load(path, weights_only=False), json.loads((HOME / run / "names.json").read_text()), int(float(every) * 10)
    n = len(x["pads"])
    keep = [n - t for t in range(int(float(first) * 10), n + 1, gap)]
    cam, tiles = camera(run, 1, (320, 240)), []
    for t, p in zip(range(int(float(first) * 10), n + 1, gap), cam.draw([x], keep=keep)[0]):
        im = Image.fromarray(p)
        pen = ImageDraw.Draw(im)
        pen.text((4, 4), f"{t / 10:.0f} s", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        pen.text((4, 224), " + ".join(names[y % NAMES] for y, at in x["when"].items() if t - gap < at <= t)[:52], fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
        tiles.append(np.asarray(im))
    print("stars at the end:", cam.fleet.slot["stars"][0])
    cam.close()
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
    Image.fromarray(np.concatenate([np.concatenate(tiles[r:r + 6], 1) for r in range(0, len(tiles), 6)])).save(out)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    {f.__name__: f for f in (ways, steps, count, exam, life)}[sys.argv[1]](*sys.argv[2:])
