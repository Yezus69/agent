"""Does a body that hears words do what they say, in a game it has never played?

Lives of a run are lived again up to some place, then the body from our own games takes over, told an errand in words. It has practised nothing
here. The same moments are played once with each errand; what counts is where it goes with one word and not with another.

python -m reflex.told BODY RUN "WAY PLACE" "ERRAND" "ERRAND" ... --places NAME,NAME ...
WAY: which star (from 1; o3: the way over to star 3); PLACE: the place after which it takes over, or born: where the star before was taken"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from reflex.games import game
from reflex.learn import OVER
from reflex.net import NAMES, Grown
from reflex.sense import Judge
from reflex.words import Words

ROOT = Path(__file__).resolve().parents[1] / "runs/lab/reflex"


@torch.no_grad()
def main(a):
    dev, home, rng = f"cuda:{a.card}", ROOT / a.run, np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    names, pad, words = json.loads((home / "names.json").read_text()), game(a.game).pad, Words("cpu")
    net = Grown(pad, words.say([pad.meant.get(b, "") for b in range(14)]), finds=True).to(dev, memory_format=torch.channels_last).eval()
    net.body.load_state_dict(torch.load(ROOT / a.body / "last.pt", map_location="cpu", weights_only=True)["net"], strict=False)
    net.names[:len(a.errands)], net.things[:len(a.errands)] = words.say(a.errands).to(dev), words.say([e.partition(": ")[2] for e in a.errands]).to(dev)
    way, place = a.start.split(" ")
    star = OVER * way.startswith("o") + int(way.lstrip("o")) - 1
    lives = []
    for x in torch.load(home / "best.pt", weights_only=False) + torch.load(home / "whole.pt", weights_only=False):
        if x["star"] == star:
            at = x.get("born", 0) if place == "born" else next((t for y, t in x["when"].items() if names[y % NAMES] == place), 0)
            if 60 < at <= len(x["pads"]):
                lives.append((x, at))
    lives = [lives[k] for k in rng.permutation(len(lives))[:a.lives]]
    n, judge = len(lives), Judge(home, dev)
    judge.refresh()
    f = game(a.game).fleet(n, f"/dev/shm/reflex_told_{a.card}", groups=1, wide=2 * len(a.cpus), boot=a.cpus, play=a.cpus)
    out = {}
    for k, errand in enumerate(a.errands):
        until, script = np.array([t for _, t in lives]), [pad.unpack(x["pads"]) for x, _ in lives]
        length = np.maximum(until - 24, 2)  # so much it watches before it takes over
        for i, (x, _) in enumerate(lives):
            f.restart(i, home / x["save"] if x["save"] else None, seed=x["seed"], idle=x["idle"], late=x["late"], script=script[i][:length[i] - 1])
        press = np.stack([s[t - 1] for s, t in zip(script, length)])
        f.go(0, press, who=False)
        while not (f.slot["ready"] == 1).all():
            time.sleep(0.01)
        memory, last, before = torch.zeros(n, net.size, device=dev), torch.zeros(n, len(pad.sizes), dtype=torch.long, device=dev), None
        goal, seen = torch.full((n,), k, device=dev), [[] for _ in lives]
        for t in range(a.long + 24):
            f.go(0, press)
            f.wait(0)
            now = torch.from_numpy(np.asarray(f.rgb)).to(dev)
            with torch.autocast("cuda", torch.bfloat16):
                logits, memory = net.step(net.see(now, now if before is None else before), goal, last, memory)
            memory, before, last = memory.float(), now, pad.draw(logits)
            old = length < until
            press = last.cpu().numpy()
            press[old] = [script[i][length[i]] for i in np.flatnonzero(old)] if old.any() else press[old]
            last = torch.from_numpy(press).to(dev)
            length += 1
            if t % 4 == 0:
                sure, y = judge.head(judge.tokens(now)).softmax(-1).max(-1)
                for i in np.flatnonzero(~old):
                    if sure[i] > 0.45:
                        seen[i].append(names[int(y[i])])
        out[errand] = [bool(set(a.places) & set(s)) for s in seen]
        print(f"{errand!r:36s} {100 * np.mean(out[errand]):3.0f}% of {n} came to {a.places} | " + ", ".join(f"{y} {c}" for y, c in Counter(y for s in seen for y in set(s)).most_common(9)), flush=True)
    f.close()
    with open(home / "told.jsonl", "a") as file:
        file.write(json.dumps(dict(body=a.body, played=int(torch.load(ROOT / a.body / "last.pt", map_location="cpu", weights_only=True)["played"]), start=a.start, places=a.places, came={k: float(np.mean(v)) for k, v in out.items()}, lives=n)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("body")
    p.add_argument("run")
    p.add_argument("start")
    p.add_argument("errands", nargs="+")
    p.add_argument("--places", nargs="+", required=True)
    p.add_argument("--game", default="sm64")
    for k, v in dict(lives=64, long=200, card=1, seed=1).items():
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--cpus", type=int, nargs="*", default=[62, 63, 126, 127])
    main(p.parse_args())
