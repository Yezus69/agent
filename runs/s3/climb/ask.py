import json
import sys
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from couch.agent.director import YES, ringed
from couch.agent.s2 import S2

D = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/s3/climb")
M = {
    "bridge": ("the narrow bridge", "a narrow bridge spanning a gap or ditch (wooden planks; it may have railings), at the far side of the Chain Chomp's grassy area, leading toward the mountain",
               "the pit's brown mottled floor and walls, the orange-and-grey checkered elevator platform, the fence ring around the Chain Chomp's pen, a signpost, a grey stone block or wall, a dirt path lying on the ground"),
    "fenced_track": ("the fenced mountain track", "the dirt track (brown, often dark and cobbled) that climbs up along the side of the mountain, lined along its edge by a fence of short wooden posts, with the mountain slope or open sky beside it",
                     "the floor of the brown-walled pit (orange-brown mottled ground enclosed by tall mottled walls), the checkered elevator, the fence ring around the Chain Chomp's pen on flat grass, the iron bars of a cage or gate, a dirt path across flat grass with no fence beside it"),
    "iron_ball": ("an iron ball", "a large dark metal sphere, about as big as Mario or bigger, rolling down the mountain track (they come out of a dark opening in the slope)",
                  "the Chain Chomp (a black ball with eyes and a mouth of white teeth), the Chain Chomp's chain (a row of small dark round links), Bob-ombs (small black walking bombs with feet and a wind-up key), shadows, dark holes, rocks, trees"),
}
ASK = ("A frame from Super Mario 64, course Bob-omb Battlefield ({w}x{h}). The agent is looking for three landmarks of the route up the mountain. For each, if it is clearly visible in this frame, "
       "give ONE box [x1, y1, x2, y2] in pixels of this image around its most prominent visible instance, otherwise box null. Give a box only if you are certain; similar-looking things, "
       "tiny distant shapes you cannot identify and guesses get null. Name the visible evidence in a few words.\n" +
       "\n".join(f"- {k}: {v[1]}. It is NOT {v[2]}." for k, v in M.items()))
ONE = {"type": "object", "additionalProperties": False, "required": ["box", "evidence"], "properties": {"box": {"type": ["array", "null"], "items": {"type": "number"}}, "evidence": {"type": "string"}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(M), "properties": {k: ONE for k in M}}
CHECK = ("Two copies of the same Super Mario 64 frame ({w}x{h}), course Bob-omb Battlefield. The first is clean. The second has a thin magenta ring around a point that another call proposed as the bottom of {what}: {looks}.\n"
         "Look at the whole clean frame. Answer yes if the thing at the centre of the ring is that specific thing (or the spot right where it meets the ground). Answer no if it is a different object, "
         "for example {nots}, or if nothing like it is there.")


def box(a):
    b = a.get("box") if isinstance(a, dict) else None
    if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
        return None
    x1, y1, x2, y2 = min(max(b[0], 0), 640), min(max(b[1], 0), 480), min(max(b[2], 0), 640), min(max(b[3], 0), 480)
    return [x1, y1, x2, y2] if x2 > x1 + 1 and y2 > y1 + 1 else None


def load(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


if __name__ == "__main__":
    n = int(sys.argv[1])
    picks = json.load(open(D / "picks.json"))[:n]
    done = {r["name"] for r in load(D / "asks.jsonl")}
    checked = {(r["name"], r["marker"]) for r in load(D / "checks.jsonl")}
    s2 = S2(log=str(D / "s2.jsonl"), workers=10, timeout=120)
    print("weekly", s2.weekly, flush=True)
    img = lambda name: cv2.imread(str(D / "frames" / name))[..., ::-1].copy()
    pend = {}
    for r in load(D / "asks.jsonl"):
        for k in M:
            b = box(r["answer"].get(k) if isinstance(r["answer"], dict) else None)
            if b and (r["name"], k) not in checked:
                pt = ((b[0] + b[2]) / 4, b[3] / 2)
                pend[s2.ask(CHECK.format(w=640, h=480, what=M[k][0], looks=M[k][1], nots=M[k][2]), ringed(img(r["name"]), pt), schema=YES, key=f"chk:{r['name']}:{k}", scale=1)] = ("chk", r["name"], k, b)
    for p in picks:
        if p["name"] not in done:
            pend[s2.ask(ASK.format(w=640, h=480), [img(p["name"])], schema=SCHEMA, key=f"ask:{p['name']}", scale=2)] = ("ask", p["name"], None, None)
    na = nc = 0
    while pend:
        fin, _ = wait(list(pend), return_when=FIRST_COMPLETED)
        for f in fin:
            kind, name, k, b = pend.pop(f)
            try:
                a = f.result()
            except Exception:
                a = None
            if kind == "ask":
                na += 1
                with open(D / "asks.jsonl", "a") as fh:
                    fh.write(json.dumps({"name": name, "answer": a}) + "\n")
                for k in M:
                    b = box(a.get(k) if isinstance(a, dict) else None)
                    if b:
                        pt = ((b[0] + b[2]) / 4, b[3] / 2)
                        pend[s2.ask(CHECK.format(w=640, h=480, what=M[k][0], looks=M[k][1], nots=M[k][2]), ringed(img(name), pt), schema=YES, key=f"chk:{name}:{k}", scale=1)] = ("chk", name, k, b)
            else:
                nc += 1
                with open(D / "checks.jsonl", "a") as fh:
                    fh.write(json.dumps({"name": name, "marker": k, "box": b, "answer": a}) + "\n")
            if (na + nc) % 50 == 0:
                print("asks", na, "checks", nc, "pending", len(pend), s2.stats(), flush=True)
    print("done", na, nc, s2.stats(), "weekly", s2.meter(), flush=True)
    s2.close()
