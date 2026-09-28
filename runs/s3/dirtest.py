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
GROUPS = {"pit": [39, 40, 41, 43, 44, 45, 46], "chomp": [3, 18], "field": [1, 7, 9, 23]}
TAKE = {"pit": 16, "chomp": 8, "field": 6}
TASKS = {"e4": Path("runs/d1/task_chomp.txt").read_text().strip(), "multi": (R / "task_multi.txt").read_text().strip()}
m = np.load(R / "reach_members.npz")
rng = np.random.default_rng(1)
frames, meta = [], []
for g, views in GROUPS.items():
    idx = np.flatnonzero(np.isin(m["view"], views))
    for j in rng.choice(idx, TAKE[g], replace=False):
        z = np.load(str(m["episode"][j]))
        frames.append(decode(z["jpg"], z["off"], int(m["index"][j])))
        meta.append({"group": g, "view": int(m["view"][j]), "episode": str(m["episode"][j]), "index": int(m["index"][j])})
s2 = S2(log=str(R / "dirtest.s2.jsonl"), workers=6)
futs = {(k, n): s2.ask(ASK.format(task=t, notes="", w=640, h=480), [f], schema=SCHEMA, key=f"dt_{k}_{n}", scale=2) for k, t in TASKS.items() for n, f in enumerate(frames)}
out = []
for n, f in enumerate(frames):
    row = dict(meta[n])
    for k in TASKS:
        try:
            row[k] = futs[(k, n)].result(300)
        except Exception as e:
            row[k] = {"error": str(e)}
    out.append(row)
json.dump(out, open(R / "dirtest.json", "w"), indent=1)
print(json.dumps(s2.stats()))
s2.close()
font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 16)
cols, w, h, top = 6, 640, 480, 44
img = Image.new("RGB", (cols * w, ((len(frames) + cols - 1) // cols) * (h + top)), (20, 20, 20))
d = ImageDraw.Draw(img)
for n, (f, row) in enumerate(zip(frames, out)):
    x, y = (n % cols) * w, (n // cols) * (h + top)
    img.paste(Image.fromarray(f).resize((w, h), Image.NEAREST), (x, y + top))
    d.text((x + 4, y + 2), f"{n} {row['group']} v{row['view']}", fill=(255, 255, 255), font=font)
    for k, col, dy in (("e4", (255, 60, 60), 2), ("multi", (0, 255, 255), 22)):
        a = row.get(k) or {}
        p = a.get("point") if isinstance(a, dict) else None
        d.text((x + 150, y + dy - 20 + 20), f"{k}: {a.get('verb', '') if p else 'null'} {str(a.get('target') or '')[:40] if p else ''}", fill=col, font=font)
        if isinstance(p, list) and len(p) == 2:
            d.ellipse([x + p[0] - 9, y + top + p[1] - 9, x + p[0] + 9, y + top + p[1] + 9], outline=col, width=3)
img.save(R / "dirtest.png")
for g in GROUPS:
    rows = [r for r in out if r["group"] == g]
    print(g, len(rows), {k: sum(isinstance(r.get(k), dict) and isinstance(r[k].get("point"), list) for r in rows) for k in TASKS})
