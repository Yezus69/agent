import argparse
import collections
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.player import program, schema as pschema
from couch.agent.scorer import ROW
from couch.configs import load

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
FACTORS = [25] + [2] * len(BUTTONS)
OUT = Path("/home/yezus/agent/runs/s4")
KEYS = ("id", "phrase", "variants", "expect", "program", "cycles", "timeout_s")
HANDS = ("HOW YOUR BODIES USE THE CHAIN (without you): after entering the course a body heads for waypoint 1. A small pointer network, distilled from "
         "the local vision model's answers on earlier play, points on every fresh frame at the place named by the current waypoint's phrase (or one of "
         "its variants, chosen by a bandit that keeps the variants that get reached), and the body walks there. The local vision model looks at a fresh "
         "frame every 3 s and says whether Mario is at the current or the next waypoint; a second look 1 s later must agree, and only then does the body "
         "head for the next waypoint. A waypoint whose timeout runs out is tried again from wherever the body is. From now on, when the pointer network "
         "itself says the named place is not in view, the local vision model is asked instead: it points at the place when it sees it, or names a side "
         "to turn to; with no answer the body moves at random. A waypoint with a program holds the body there and fires the program once the vision "
         "model says Mario stands on top of the place. A death or an exit from the course restarts the chain at waypoint 1 after the next entry.")
LOOK = ("FRAMES OF YOUR OWN BODIES (attached, two sheets, three course lives each, one life per row): each row starts at the moment the vision model "
        "confirmed a body at fence_at_ramp and shows 8 frames 2 s apart (+0 s to +14 s). The small yellow circle is where the pointer was sending the "
        "body at that frame (no circle: it pointed nowhere). In none of these lives did a body reach post_center within 120 s of that moment. Some of "
        "these confirmations may be false: judge from the frames where each body really was.")
TASK = ("Rewrite the CHAIN for the same objective. (1) Insert 1 to 3 new waypoints between fence_at_ramp and post_center, so that a body that stands at "
        "fence_at_ramp is led step by step to post_center: each new waypoint must be a large, distinct object that is visible in these frames from "
        "where a body stands at the previous waypoint, so that the pointer can see it from there; give each a new unique id. (2) Keep every existing "
        "waypoint, with its id, in the same order; you may improve its phrase, variants, expect and timeout. (3) Rewrite post_center's program: the "
        "body jumps, then ground-pounds onto the place. (4) restart: a separate program, run by the hands when a life has stopped making progress, "
        "that exits the course through the game's pause menu, so the body leaves the course and starts the chain again after it re-enters. "
        "For each waypoint: id; phrase, ONE visually distinguishable destination as it looks on the screen AND the observable relation that completes "
        "it (such as feet on top of a platform, at the foot of a staircase), never a direction or unbounded terrain; variants, 1-3 other ways to say "
        "the same destination; expect, what the screen shows when the waypoint is reached and its program worked; program, the move to do there (an "
        "empty list when there is none); cycles, how many times in a row to run the program (1-8); timeout_s, the seconds a body may take from the "
        "previous waypoint before the attempt counts as failed (20-60). A program is up to 16 steps, each a stick direction as the controls of the "
        "brief define it (up = forward, away from the camera), a tilt (full or half), the buttons held during the step, and a duration in ticks of "
        "0.1 s (total at most 100 per cycle). Buttons listed in a step are held down for the whole step and the game counts that as ONE press; the "
        "same button in consecutive steps stays held; to press again put a step without it in between (ticks 1). Answer JSON only.")


def shape(n):
    step = pschema(BUTTONS)["properties"]["action"]["properties"]["program"]
    wp = {"type": "object", "properties": {"id": {"type": "string"}, "phrase": {"type": "string"}, "variants": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}, "expect": {"type": "string"},
                                           "program": step | {"maxItems": 16}, "cycles": {"type": "integer"}, "timeout_s": {"type": "number"}},
          "required": list(KEYS), "additionalProperties": False}
    return {"type": "object", "properties": {"objective": {"type": "string"}, "waypoints": {"type": "array", "items": wp, "minItems": n + 1, "maxItems": n + 3}, "restart": step | {"minItems": 1, "maxItems": 16}},
            "required": ["objective", "waypoints", "restart"], "additionalProperties": False}


def validate(old, new, between=("fence_at_ramp", "post_center")):
    ids, was = [w["id"] for w in new["waypoints"]], [w["id"] for w in old["waypoints"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate waypoint ids {ids}")
    if [i for i in ids if i in was] != was:
        raise ValueError(f"old ids {was} not kept in order: {ids}")
    added = [k for k, i in enumerate(ids) if i not in was]
    if not 1 <= len(added) <= 3:
        raise ValueError(f"{len(added)} waypoints added")
    if between[0] in was and between[1] in was and not all(ids.index(between[0]) < k < ids.index(between[1]) for k in added):
        raise ValueError(f"added waypoints {[ids[k] for k in added]} are not between {between}")
    if not new.get("restart") or not len(program(new["restart"], BUTTONS, FACTORS)):
        raise ValueError("no restart program")
    for w in new["waypoints"]:
        program(w.get("program") or [], BUTTONS, FACTORS)
    return [ids[k] for k in added]


def counts(runs, chain):
    per, life = collections.defaultdict(collections.Counter), collections.Counter()
    for run in runs:
        for line in open(run / "chain.jsonl"):
            r = json.loads(line)
            if r["kind"] == "draw":
                per[r["wp"]]["pursued"] += 1
            elif r["kind"] == "advance" and r["why"] in ("verified", "reached", "done"):
                per[r["wp"]]["reached"] += 1
            elif r["kind"] in ("timeout", "timeout_advance"):
                per[r["wp"]]["timed_out"] += 1
            elif r["kind"] in ("enter", "leave"):
                life[r["kind"]] += 1
    lines = [f"- course entries {life['enter']}; lives that ended by leaving the course (a fade out of it) {life['leave']}"]
    for w in chain["waypoints"]:
        c = per.get(w["id"], {})
        lines.append(f"- {w['id']}: pursued {c.get('pursued', 0)} times, confirmed reached {c.get('reached', 0)}, timed out (and tried again) {c.get('timed_out', 0)}")
    return "\n".join(lines)


def lives(run, arm="C", wp="fence_at_ramp", post="post_center", horizon=1200, span=160, filmed=16):
    bodies = set(json.load(open(run / "crl_arms.json"))["envs"][arm]) & set(range(filmed))
    rows = [json.loads(l) for l in open(run / "chain.jsonl")]
    reach = collections.defaultdict(list)
    for r in rows:
        if r["kind"] in ("advance", "arrived", "claim") and r.get("wp") == post:
            reach[r["env"]].append(r["tick"])
        if r["kind"] == "leave":
            reach[("leave", r["env"])].append(r["tick"])
    out = []
    for r in rows:
        b, t = r["env"], r["tick"]
        if r["kind"] == "advance" and r.get("why") == "verified" and r.get("wp") == wp and b in bodies:
            if not any(t < x <= t + horizon for x in reach[b]) and not any(t < x <= t + span for x in reach[("leave", b)]):
                out.append((b, t))
    return out


def frames(run, b, ticks):
    got = {}
    for f in sorted(glob.glob(str(run / "episodes" / f"e{b:02d}_*.npz"))):
        z = np.load(f)
        ft = z["film_tick"]
        if not len(ft) or ft[-1] < min(ticks) or ft[0] > max(ticks):
            continue
        off, jp = z["film_off"], z["film_jpg"]
        for t in ticks:
            k = np.searchsorted(ft, t)
            if k < len(ft) and ft[k] == t:
                got[t] = cv2.imdecode(jp[off[k]:off[k + 1]], cv2.IMREAD_COLOR)
    return [got.get(t) for t in ticks]


def goals(run, n):
    plan = np.fromfile(run / "plan.bin", ROW)
    plan = plan[:len(plan) // n * n].reshape(-1, n)
    return {int(r["tick"][0]): r for r in plan}


def sheet(run, picks, n, path, tag):
    plan, tiles = goals(run, n), []
    for j, (b, t) in enumerate(picks):
        ticks = [t + 20 * k for k in range(8)]
        for k, (tk, im) in enumerate(zip(ticks, frames(run, b, ticks))):
            im = cv2.resize(im, (320, 240)) if im is not None else np.zeros((240, 320, 3), np.uint8)
            g = plan.get(tk)
            if g is not None and g["i"][b] >= 0:
                cv2.circle(im, (int(g["gx"][b]), int(g["gy"][b])), 6, (0, 255, 255), 2)
            band = np.zeros((14, 320, 3), np.uint8)
            cv2.putText(band, f"life {tag}{j + 1}  +{2 * k}s", (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(np.vstack([band, im]))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


def pick(cands, k):
    out = list({b: (b, t) for b, t in reversed(cands)}.values())[::-1]
    return [out[i] for i in np.linspace(0, len(out) - 1, min(k, len(out))).round().astype(int)] if out else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/home/yezus/agent/runs/s3/x3C,/home/yezus/agent/runs/s3/x3D")
    ap.add_argument("--n", default="40,40")
    ap.add_argument("--chain", default="/home/yezus/agent/runs/s3/chain/chain.json")
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    runs, ns, here = [Path(r) for r in a.runs.split(",")], [int(x) for x in a.n.split(",")], OUT / "route"
    here.mkdir(parents=True, exist_ok=True)
    chain = json.loads(Path(a.chain).read_text())
    sheets, chosen = [], {}
    for j, (run, n) in enumerate(zip(runs, ns)):
        picks = pick(lives(run), 3)
        chosen[str(run)] = [list(map(int, p)) for p in picks]
        sheets.append(sheet(run, picks, n, here / f"sheet_{'AB'[j]}.jpg", "AB"[j]))
    current = {"objective": chain["objective"], "waypoints": [{k: w.get(k) for k in KEYS} for w in chain["waypoints"]]}
    text = (f"{load('sm64')['brief'].strip()}\n\n{HANDS}\n\nCURRENT CHAIN (written by you earlier from your own play):\n{json.dumps(current, indent=1)}\n\n"
            f"WHAT YOUR BODIES DID WITH IT (own counts from the run logs):\n{counts(runs, chain)}\n\n{LOOK}\n\n{TASK}")
    (here / "prompt.txt").write_text(text)
    (here / "lives.json").write_text(json.dumps(chosen))
    print(len(text), chosen, flush=True)
    if a.dry:
        return
    from couch.agent.s2 import S2
    s2 = S2(model=a.model, effort=a.effort, workers=1, limit=1, timeout=1200.0, log=str(here / "s2_raw.jsonl"), max_weekly=93)
    try:
        before, t0 = s2.meter(), time.time()
        ans = s2.ask(text, sheets, schema=shape(len(chain["waypoints"])), key="s4-route", scale=1).result()
        after = s2.meter()
    finally:
        s2.close()
    row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": a.model, "effort": a.effort, "weekly_before": before, "weekly_after": after, "secs": round(time.time() - t0, 1), "answer": ans}
    (here / "answer.json").write_text(json.dumps(row, indent=1))
    print(json.dumps({k: row[k] for k in ("weekly_before", "weekly_after", "secs")}), flush=True)
    added = validate(chain, ans)
    new = {"objective": ans["objective"], "restart": ans["restart"], "waypoints": [w | {"program": w["program"] or None} for w in ans["waypoints"]], "written": row["time"],
           "source": "thinker", "model": a.model, "previous": a.chain, "evidence": [str(r) for r in runs], "prompt": str(here / "prompt.txt"), "added": added}
    path = OUT / "chain.json"
    with open(path.with_suffix(".tmp"), "w") as fh:
        json.dump(new, fh, indent=1)
    os.replace(path.with_suffix(".tmp"), path)
    print("added", added, flush=True)


if __name__ == "__main__":
    main()
