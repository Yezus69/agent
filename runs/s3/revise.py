import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from couch.agent.director import ASK, SCHEMA
from couch.agent.s2 import S2
from scripts.film import decode

import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path("runs/s3")
EV = Path("runs/s1/ev/r5a/episodes")
pc, dt = json.load(open(R / "postcheck.json")), json.load(open(R / "dirtest.json"))
SHOW_POST, SHOW_PIT = [2, 7, 23, 35, 51, 17], [8, 11, 3]
CHECK_POST = [6, 10, 14, 56, 16, 43, 39, 22, 5, 29, 1, 9, 21, 24, 30, 33, 41, 49, 52, 57]
CHECK_PIT = [0, 1, 2, 4, 5, 6, 9, 10]
font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 18)


def post_frame(n):
    r = pc[n]
    z = np.load(EV / r["ep"])
    return decode(z["jpg"], z["off"], int(np.flatnonzero(z["tick"] == r["t"])[0]))


def pit_frame(n):
    z = np.load(dt[n]["episode"])
    return decode(z["jpg"], z["off"], dt[n]["index"])


def misses():
    tiles = []
    for n in SHOW_POST:
        im = Image.fromarray(post_frame(n)).resize((640, 480), Image.NEAREST)
        d = ImageDraw.Draw(im)
        a, b = np.array(pc[n]["post_base"]) * 2, np.array(pc[n]["post_top"]) * 2
        d.line([a[0] + 14, a[1], b[0] + 14, b[1]], fill=(0, 255, 0), width=4)
        tiles.append((im, f"STAKE (green bar beside it): you said null"))
    for n in SHOW_PIT:
        tiles.append((Image.fromarray(pit_frame(n)).resize((640, 480), Image.NEAREST), "PIT ELEVATOR: must stay null"))
    img = Image.new("RGB", (3 * 640, 3 * 510), (20, 20, 20))
    d = ImageDraw.Draw(img)
    for k, (im, lab) in enumerate(tiles):
        x, y = (k % 3) * 640, (k // 3) * 510
        img.paste(im, (x, y + 30))
        d.text((x + 6, y + 5), f"{chr(65 + k)}: {lab}", fill=(255, 255, 0), font=font)
    img.save(R / "misses.png")


def revise():
    r2 = json.load(open(R / "luna_r2.json"))
    ex = "\n".join(f"- {chr(65 + k)}: your evidence was: {pc[n]['answer']['evidence']}" for k, n in enumerate(SHOW_POST))
    text = f"""You wrote this Director task text for the agent's chosen star (Behind Chain Chomp's Gate):
---
{r2['task_text']}
---
It was measured with the Director prompt on the agent's own frames (telemetry used only to score):
- 60 frames where the Chain Chomp's stake is on screen (Mario 126-1197 units from it): you gave a point on 32, 27 of them within 20 px of the stake, 5 off it; 28 null.
  The previous task text (only 'ground-pound the wooden post that the Chain Chomp is chained to') got 44 of 60 within 20 px on the same frames.
- 16 pit frames: 0 false points (the previous text: 2, both on the elevator pole). Keep that.
The image shows six missed stake frames (A-F, green bar drawn beside the real stake) and three pit elevator frames (G-I) that must stay null.
Your stated reasons on the misses:
{ex}
In this game the chain is a row of large dark grey metal balls lying on the grass between the stake and the Chomp; the stake is a short thick brown wooden stake,
often with a red coin on its top, on green grass, often with the Chomp itself out of frame. The elevator pole stands in the brown-walled pit holding yellow-black
checkered platforms, with round black hubs on the pole.
Rewrite the task text so the Director points at the real stake in frames like A-F and stays null on G-I. Keep the rest of the star's steps. At most 900 characters."""
    (R / "prompt_r3.txt").write_text(text, encoding="utf-8")
    s2 = S2(log=str(R / "s2.jsonl"), timeout=900, workers=1)
    a = s2.ask(text, [R / "misses.png"], schema={"type": "object", "additionalProperties": False, "required": ["task_text", "what_changed"],
                                                "properties": {"task_text": {"type": "string"}, "what_changed": {"type": "string"}}}, effort="high", key="stars_r3").result(1000)
    s2.close()
    json.dump(a, open(R / "luna_r3.json", "w"), indent=1)
    print(json.dumps(a, indent=1), flush=True)
    return a["task_text"].strip()


def check(task):
    frames = [post_frame(n) for n in CHECK_POST] + [pit_frame(n) for n in CHECK_PIT]
    s2 = S2(log=str(R / "revise.s2.jsonl"), workers=6)
    futs = [s2.ask(ASK.format(task=task, notes="", w=640, h=480), [f], schema=SCHEMA, key=f"rc_{k}", scale=2) for k, f in enumerate(frames)]
    ans = []
    for f in futs:
        try:
            ans.append(f.result(300))
        except Exception:
            ans.append(None)
    print(json.dumps(s2.stats()))
    s2.close()

    def err(r, a):
        p = a.get("point") if isinstance(a, dict) else None
        if not (isinstance(p, list) and len(p) == 2):
            return None
        q, u, v = np.array(p, float) / 2, np.array(r["post_base"]), np.array(r["post_top"])
        t = np.clip(((q - u) @ (v - u)) / max((v - u) @ (v - u), 1e-6), 0, 1)
        return float(np.linalg.norm(q - (u + t * (v - u))))

    rows = []
    for k, n in enumerate(CHECK_POST):
        rows.append({"set": "post", "n": n, "dist": pc[n]["dist"], "r2_err": pc[n]["err"], "r3_err": err(pc[n], ans[k]), "r3": ans[k]})
    for k, n in enumerate(CHECK_PIT):
        a = ans[len(CHECK_POST) + k]
        rows.append({"set": "pit", "n": n, "r2_point": (dt[n]["multi"] or {}).get("point"), "r3_point": (a or {}).get("point") if isinstance(a, dict) else None, "r3": a})
    post = [r for r in rows if r["set"] == "post"]
    pit = [r for r in rows if r["set"] == "pit"]
    res = {"post_frames": len(post),
           "r2": {"within20": sum(r["r2_err"] is not None and r["r2_err"] < 20 for r in post), "off": sum(r["r2_err"] is not None and r["r2_err"] >= 20 for r in post), "null": sum(r["r2_err"] is None for r in post)},
           "r3": {"within20": sum(r["r3_err"] is not None and r["r3_err"] < 20 for r in post), "off": sum(r["r3_err"] is not None and r["r3_err"] >= 20 for r in post), "null": sum(r["r3_err"] is None for r in post)},
           "pit_frames": len(pit), "pit_points_r2": sum(r["r2_point"] is not None for r in pit), "pit_points_r3": sum(r["r3_point"] is not None for r in pit)}
    json.dump({"summary": res, "rows": rows}, open(R / "revise_check.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    misses()
    t = revise()
    (R / "task_multi_r3.txt").write_text(t + "\n", encoding="utf-8")
    check(t)
