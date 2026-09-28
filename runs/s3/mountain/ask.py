import json
import sys
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from couch.agent.s2 import S2

D, SRC = Path("runs/s3/mountain"), Path("runs/s3/climb")
LOOKS = ("THE MOUNTAIN: the huge landform in the middle of the level that rises far above everything else in tiers of green grass slopes and grey-brown rock cliffs, "
         "with a brown dirt path winding up its sides, up to a flat summit where King Bob-omb waits; from far away it is a big green-and-grey mound against the sky; from close by only its lower slopes and cliffs are visible, rising out of the top of the frame")
NOTS = ("a nearby grass ledge or cliff Mario stands beside, the brown mottled walls of the pit, the low hills or walls at the level's edge, the hills around the castle, a tree, "
        "a grey stone block, the white stone walls and barred gate of the Chain Chomp's area, the Chain Chomp's post or fence, a floating rock island, the sky or a cloud")
ASK = ("A frame from Super Mario 64, course Bob-omb Battlefield ({w}x{h}). The agent wants to walk to the foot of " + LOOKS + ".\n"
       "If that mountain is clearly visible, give mountain = ONE box [x1, y1, x2, y2] in pixels of this image around its visible part (the massive landform rising toward the summit), "
       "otherwise mountain = null. It is NOT " + NOTS + ".\n"
       "If the mountain is visible, also give foot = ONE box around where the mountain's base meets ground Mario could walk on (the strip where the flat ground ends and the mountain's slope "
       "or cliff begins), or foot = null if its foot is hidden (behind nearer terrain, walls or the frame edge). Give a box only if you are certain; guesses and tiny shapes you cannot "
       "identify get null. Name the visible evidence in a few words.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["mountain", "foot", "evidence"],
          "properties": {"mountain": {"type": ["array", "null"], "items": {"type": "number"}}, "foot": {"type": ["array", "null"], "items": {"type": "number"}}, "evidence": {"type": "string"}}}
CHECK = ("Two copies of the same Super Mario 64 frame ({w}x{h}), course Bob-omb Battlefield. The first is clean. On the second, another call drew a MAGENTA box it claims is around "
         "the big central mountain of the level, " + LOOKS + "{foot}\n"
         "Look at the whole clean frame. mountain = true only if the magenta box is around that big central mountain (not around something else, for example " + NOTS + ", or the SMALL dark-green pointed hill: a steep cone only a few times Mario's height standing alone on flat grass, often with a small red object on its tip, which from far away looks like a tiny mountain but is not the level's big mountain). "
         "foot = true only if there is a yellow box and it marks where that mountain's base meets ground Mario could walk on; false otherwise.")
FOOT = (". It also drew a YELLOW box it claims marks the mountain's foot: where the mountain's base meets ground Mario could walk on.")
NOFOOT = (". There is no yellow box.")
YES2 = {"type": "object", "additionalProperties": False, "required": ["mountain", "foot", "why"], "properties": {"mountain": {"type": "boolean"}, "foot": {"type": "boolean"}, "why": {"type": "string"}}}


def box(b):
    if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
        return None
    x1, y1, x2, y2 = min(max(b[0], 0), 640), min(max(b[1], 0), 480), min(max(b[2], 0), 640), min(max(b[3], 0), 480)
    return [x1, y1, x2, y2] if x2 > x1 + 1 and y2 > y1 + 1 else None


def drawn(frame, m, f):
    big = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_NEAREST)
    mark = big.copy()
    cv2.rectangle(mark, (int(m[0]), int(m[1])), (int(m[2]), int(m[3])), (255, 0, 255), 2)
    if f:
        cv2.rectangle(mark, (int(f[0]), int(f[1])), (int(f[2]), int(f[3])), (255, 255, 0), 2)
    return [big, mark]


def load(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


if __name__ == "__main__":
    n = int(sys.argv[1])
    names = [json.loads(l)["name"] for l in open(SRC / "labels.jsonl")][:n]
    done = {r["name"]: r for r in load(D / "asks.jsonl")}
    checked = {r["name"] for r in load(D / "checks.jsonl")}
    s2 = S2(log=str(D / "s2.jsonl"), workers=10, timeout=120)
    print("weekly", s2.weekly, flush=True)
    img = lambda name: cv2.imread(str(SRC / "frames" / name))[..., ::-1].copy()
    pend = {}

    def check(name, a):
        m, f = box(a.get("mountain")), box(a.get("foot"))
        if m:
            pend[s2.ask(CHECK.format(w=640, h=480, foot=FOOT if f else NOFOOT), drawn(img(name), m, f), schema=YES2, key=f"chk:{name}", scale=1)] = ("chk", name, (m, f))

    for name, r in done.items():
        if name not in checked and isinstance(r["answer"], dict):
            check(name, r["answer"])
    for name in names:
        if name not in done:
            pend[s2.ask(ASK.format(w=640, h=480), [img(name)], schema=SCHEMA, key=f"ask:{name}", scale=2)] = ("ask", name, None)
    na = nc = 0
    while pend:
        fin, _ = wait(list(pend), return_when=FIRST_COMPLETED)
        for fu in fin:
            kind, name, b = pend.pop(fu)
            try:
                a = fu.result()
            except Exception:
                a = None
            if kind == "ask":
                na += 1
                with open(D / "asks.jsonl", "a") as fh:
                    fh.write(json.dumps({"name": name, "answer": a}) + "\n")
                if isinstance(a, dict):
                    check(name, a)
            else:
                nc += 1
                with open(D / "checks.jsonl", "a") as fh:
                    fh.write(json.dumps({"name": name, "mountain": b[0], "foot": b[1], "answer": a}) + "\n")
            if (na + nc) % 50 == 0:
                print("asks", na, "checks", nc, "pending", len(pend), s2.stats(), flush=True)
    print("done", na, nc, s2.stats(), "weekly", s2.meter(), flush=True)
    s2.close()
