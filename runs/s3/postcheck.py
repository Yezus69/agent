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
task = (R / "task_multi.txt").read_text().strip()
rows = json.load(open("runs/d1/postpoint.json"))


def segdist(p, a, b):
    t = np.clip(((p - a) @ (b - a)) / max((b - a) @ (b - a), 1e-6), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


frames = []
for r in rows:
    z = np.load(EV / r["ep"])
    frames.append(decode(z["jpg"], z["off"], int(np.flatnonzero(z["tick"] == r["t"])[0])))
s2 = S2(log=str(R / "postcheck.s2.jsonl"), workers=6)
futs = [s2.ask(ASK.format(task=task, notes="", w=640, h=480), [f], schema=SCHEMA, key=f"pc_{n}", scale=2) for n, f in enumerate(frames)]
out = []
for r, f in zip(rows, futs):
    try:
        a = f.result(300)
    except Exception as e:
        a = None
    p = a.get("point") if isinstance(a, dict) else None
    err = segdist(np.array(p, float) / 2, np.array(r["post_base"]), np.array(r["post_top"])) if isinstance(p, list) and len(p) == 2 else None
    out.append({"ep": r["ep"], "t": r["t"], "dist": r["dist"], "post_base": r["post_base"], "post_top": r["post_top"], "answer": a, "err": err, "e4_old_err": r["err"]})
json.dump(out, open(R / "postcheck.json", "w"), indent=1)
print(json.dumps(s2.stats()))
s2.close()
e = np.array([o["err"] for o in out if o["err"] is not None])
res = {"frames": len(out), "answered": sum(o["answer"] is not None for o in out), "pointed": len(e), "within20": int((e < 20).sum()), "off_post": int((e >= 20).sum()), "median_err": round(float(np.median(e)), 1) if len(e) else None,
       "verbs": {v: sum(isinstance(o["answer"], dict) and o["answer"].get("point") is not None and o["answer"].get("verb") == v for o in out) for v in ("go", "jump", "pound")}}
for lo, hi in ((0, 500), (500, 900), (900, 1300)):
    sel = [o for o in out if lo <= o["dist"] < hi]
    res[f"dist_{lo}_{hi}"] = {"n": len(sel), "pointed": sum(o["err"] is not None for o in sel), "within20": sum(o["err"] is not None and o["err"] < 20 for o in sel)}
json.dump(res, open(R / "postcheck_summary.json", "w"), indent=1)
print(json.dumps(res))
font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 14)
cols, w, h, top = 10, 320, 240, 20
img = Image.new("RGB", (cols * w, ((len(frames) + cols - 1) // cols) * (h + top)), (20, 20, 20))
d = ImageDraw.Draw(img)
for n, (f, o) in enumerate(zip(frames, out)):
    x, y = (n % cols) * w, (n // cols) * (h + top)
    img.paste(Image.fromarray(f), (x, y + top))
    a, b = o["post_base"], o["post_top"]
    d.line([x + a[0], y + top + a[1], x + b[0], y + top + b[1]], fill=(0, 255, 0), width=2)
    p = (o["answer"] or {}).get("point")
    if p:
        d.ellipse([x + p[0] / 2 - 6, y + top + p[1] / 2 - 6, x + p[0] / 2 + 6, y + top + p[1] / 2 + 6], outline=(0, 255, 255), width=2)
    d.text((x + 3, y + 2), f"{n} {o['dist']:.0f}u " + (f"{(o['answer'] or {}).get('verb')} err {o['err']:.0f}" if o["err"] is not None else "null"), fill=(255, 255, 0), font=font)
img.save(R / "postcheck.png")
