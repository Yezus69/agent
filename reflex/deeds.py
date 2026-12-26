"""What could one try in a game that nobody has ever seen? A language model looks once at pictures of the first two minutes, before any practice, and
writes a list of errands (take: egg). No order, no plan, nothing about what is right: which errand helps when, the player finds out by himself.

python -m reflex.deeds GAME RUN [--body e1_67M]      writes RUN/deeds.json, and the pictures it saw to RUN/deeds.png"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from reflex.games import game
from reflex.mind import ask
from reflex.net import Grown
from reflex.words import Words

ROOT = Path(__file__).resolve().parents[1]
VERBS = "go, take, use, open, put, fight, strike, shoot, climb, jump on, ride, enter, unlock, talk to, push, turn, pour, carry, drink, eat, light, cut, wash, wait"
SYSTEM = """You see pictures from the first two minutes of a video game that nobody here has ever played, and its booklet. A player will try things out in it by himself.
Write down what he could try: short errands, each one "verb: thing".
- verbs: only these: {verbs}
- thing: what a child would call it, one to three plain words, something that has a place in the game world and can be seen in a picture. No sentences, no numbers, no "all" or "next".
- first the things that you see in the pictures, then things that must exist later by what the booklet says.
- different things rather than many verbs for one thing; two verbs for one thing only if both make sense.
- also things that may turn out to be useless: you do not know what the game wants, and you do not say it.
Between 24 and {many} errands. Answer with JSON only: {{"errands": ["verb: thing", ...]}}"""


def pictures(name, body, many=24, seconds=100, n=24, card=1, cpus=range(60, 64)):
    """Pictures from the first lives in this game, as unlike each other as possible"""
    g, dev, cpus = game(name), f"cuda:{card}", list(cpus)
    fleet = g.fleet(n, f"/dev/shm/reflex_deeds_{os.getpid()}", size=(320, 240), groups=1, wide=len(cpus), boot=cpus, play=cpus, seed=7)
    words = Words("cpu")
    net = Grown(g.pad, words.say([g.pad.meant.get(b, "") for b in range(14)]), finds=True).to(dev, memory_format=torch.channels_last).eval()
    net.body.load_state_dict(torch.load(ROOT / "runs/lab/reflex" / body / "last.pt", map_location="cpu", weights_only=True)["net"], strict=False)
    net.names[0] = words.say(["win the game"])[0].to(dev)
    while not (fleet.slot["ready"] == 1).all():
        time.sleep(0.05)
    memory, last = torch.zeros(n, net.size, device=dev), torch.zeros(n, len(g.pad.sizes), dtype=torch.long, device=dev)
    goal, before, press, seen = torch.zeros(n, dtype=torch.long, device=dev), None, np.zeros((n, len(g.pad.sizes)), int), []
    fleet.go(0, press, who=False)
    with torch.no_grad():
        for t in range(seconds * 10):
            fleet.go(0, press)
            fleet.wait(0)
            now = torch.from_numpy(np.asarray(fleet.rgb)).to(dev)
            small = torch.nn.functional.interpolate(now.permute(0, 3, 1, 2).float(), size=(120, 160), mode="area").permute(0, 2, 3, 1).round().byte()
            with torch.autocast("cuda", torch.bfloat16):
                logits, memory = net.step(net.see(small, small if before is None else before), goal, last, memory)
            memory, before, last = memory.float(), small, g.pad.draw(logits.float())
            press = last.cpu().numpy()
            if t % 25 == 0:
                seen += [x.copy() for x in np.asarray(fleet.rgb)]
    fleet.close()
    x = torch.from_numpy(np.stack(seen)).to(dev).permute(0, 3, 1, 2).float() / 255
    x = torch.nn.functional.interpolate(x, size=(12, 16), mode="area").flatten(1)
    chosen, far = [0], torch.cdist(x, x[:1])[:, 0]
    while len(chosen) < many:
        chosen.append(int(far.argmax()))
        far = torch.minimum(far, torch.cdist(x, x[chosen[-1:]])[:, 0])
    return [seen[k] for k in chosen]


def main(a):
    run = ROOT / "runs/lab/reflex" / a.run
    run.mkdir(parents=True, exist_ok=True)
    seen = pictures(a.game, a.body, card=a.card)
    Image.fromarray(np.concatenate([np.concatenate(seen[k:k + 6], 1) for k in range(0, len(seen), 6)])).save(run / "deeds.png")
    said, dollars = ask(SYSTEM.format(verbs=VERBS, many=a.many), [game(a.game).booklet, "PICTURES from several first lives, in no order:", *seen], effort="medium")
    errands = list(dict.fromkeys(x.strip().lower() for x in said["errands"] if x.count(": ") == 1))[:a.many]
    (run / "deeds.json").write_text(json.dumps(errands, indent=1))
    print(a.game, len(errands), "errands,", f"${dollars:.2f}:", ", ".join(errands))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("game")
    p.add_argument("run")
    p.add_argument("--body", default="e1_67M")
    p.add_argument("--many", type=int, default=40)
    p.add_argument("--card", type=int, default=1)
    main(p.parse_args())
