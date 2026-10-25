import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.play import frame_at
from couch.agent.s2 import S2
from couch.configs import load

GOALS, OUT, ROOT = Path("/home/yezus/agent/runs/s5/goals"), Path("/home/yezus/agent/runs/s5/loopon"), Path("/home/yezus/agent")
DEV = {"approach_castle_door", "enter_the_castle"}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["star", "chain", "situational", "dropped"], "properties": {
    "star": {"type": "string"},
    "chain": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["goal", "intention"], "properties": {"goal": {"type": "string"}, "intention": {"type": "string"}}}},
    "situational": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["goal", "intention"], "properties": {"goal": {"type": "string"}, "intention": {"type": "string"}}}},
    "dropped": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["goal", "why"], "properties": {"goal": {"type": "string"}, "why": {"type": "string"}}}}}}


def tile(img, text):
    img = np.zeros((240, 320, 3), np.uint8) if img is None else cv2.resize(img, (320, 240))
    img = img.copy()
    cv2.rectangle(img, (0, 0), (320, 20), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def sheet(g):
    ex = g["exemplars"][:4]
    t = [tile(frame_at(ROOT / e["run"], int(e["body"]), int(e["tick"]), 5)[0], f"{g['name']} #{j + 1}") for j, e in enumerate(ex)]
    t += [tile(None, "")] * (4 - len(t))
    return np.concatenate([np.concatenate(t[:2], 1), np.concatenate(t[2:], 1)], 0)


def main():
    files = sorted(GOALS.glob("*.json"))
    sets = [(f.stem, g) for f in files if isinstance(g := json.loads(f.read_text()), dict) and "exemplars" in g and "name" in g]
    lines, frames = [], []
    for k, (slug, g) in enumerate(sets):
        notes = "; ".join(f"#{j + 1}: {e.get('note', '')}" for j, e in enumerate(g["exemplars"][:4]))
        lines.append(f"Image {k + 1}: goal \"{g['name']}\"{' [added by the developer: keep it or drop it]' if slug in DEV else ''}. Your notes on its moments: {notes}")
        frames.append(sheet(g))
        cv2.imwrite(str(OUT / f"chain_sheet_{k + 1:02d}.jpg"), cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR))
    brief = load("sm64")["brief"].strip()
    text = (f"{brief}\n\nYou are the player. Earlier, from films of your own play, you named goals for yourself; each image below shows up to four moments "
            "you chose for one goal (2x2), with your own notes. The agent's hands will be given these goals one at a time, in the order you choose, "
            "and will move on to the next goal when they sense they have arrived at the current one.\n\n" + "\n".join(lines) +
            "\n\nTask: (1) name the star you are going for first; (2) put your goals that are steps toward that star into 'chain', in the order the "
            "hands should pursue them from the moment the game starts outside the castle, each with a one-line intention (what reaching it is for); "
            "(3) put every other goal of yours into 'situational' with a one-line intention (when it matters); (4) you may put a goal marked "
            "[added by the developer] into 'dropped' with a reason, or keep it in the chain. Use the goal names exactly as written. Do not invent new goals.")
    s2 = S2(model="gpt-6.1-sol", effort="medium", log=str(OUT / "chain_s2_raw.jsonl"), workers=1, timeout=900.0, max_weekly=99)
    m0 = s2.meter()
    t0 = time.time()
    ans = s2.ask(text, frames, schema=SCHEMA, scale=1, key="chain").result()
    m1 = s2.meter()
    s2.close()
    names = {g["name"] for _, g in sets}
    used = [x["goal"] for x in (ans or {}).get("chain", []) + (ans or {}).get("situational", []) + (ans or {}).get("dropped", [])]
    out = {"model": "gpt-6.1-sol", "effort": "medium", "meter_before": m0, "meter_after": m1, "secs": round(time.time() - t0, 1), "prompt": text,
           "images": [str(OUT / f"chain_sheet_{k + 1:02d}.jpg") for k in range(len(sets))], "answer": ans,
           "check": {"unknown_names": sorted(set(used) - names), "missing_names": sorted(names - set(used)), "dropped_own": sorted({x["goal"] for x in (ans or {}).get("dropped", [])} - {g["name"] for s, g in sets if s in DEV})},
           "slugs": {g["name"]: s for s, g in sets}}
    (OUT / "chain.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "prompt"}, indent=1))


if __name__ == "__main__":
    main()
