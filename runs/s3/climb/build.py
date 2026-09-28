import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/climb")
from ask import M, box, load
from scripts.film import sheet

D = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/s3/climb")
picks = {p["name"]: p for p in json.load(open(D / "picks.json"))}
asks = {r["name"]: r["answer"] for r in load(D / "asks.jsonl")}
checks = {(r["name"], r["marker"]): r["answer"] for r in load(D / "checks.jsonl")}
rows, counts = [], {k: {"asked": 0, "answered": 0, "proposed": 0, "checked": 0, "verified": 0} for k in M}
for name, a in asks.items():
    r = dict(picks.get(name, {"name": name}))
    r["answered"] = isinstance(a, dict)
    for k in M:
        counts[k]["asked"] += 1
        counts[k]["answered"] += r["answered"]
        b = box(a.get(k)) if r["answered"] else None
        c = checks.get((name, k))
        r[k] = None if b is None else [round(v / 2, 1) for v in b]
        r[k + "_evidence"] = (a.get(k) or {}).get("evidence") if r["answered"] else None
        r[k + "_checked"] = None if b is None else isinstance(c, dict)
        r[k + "_verified"] = None if b is None else bool(isinstance(c, dict) and c.get("yes") is True)
        r[k + "_why"] = c.get("why") if isinstance(c, dict) else None
        counts[k]["proposed"] += b is not None
        counts[k]["checked"] += bool(r[k + "_checked"])
        counts[k]["verified"] += bool(r[k + "_verified"])
    rows.append(r)
with open(D / "labels.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
json.dump(counts, open(D / "counts.json", "w"), indent=1)
print(json.dumps(counts, indent=1))


def draw(name, b, ok):
    f = cv2.imread(str(D / "frames" / name))[..., ::-1].copy()
    c = (0, 255, 0) if ok else (255, 0, 0)
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    cv2.rectangle(f, (x1, y1), (x2, y2), c, 1)
    cv2.circle(f, ((x1 + x2) // 2, y2), 15, (255, 0, 255), 1)
    return f


rng = np.random.default_rng(0)
for k in M:
    for tag, want in (("kept", True), ("rejected", False)):
        sel = [r for r in rows if r[k] is not None and r[k + "_checked"] and r[k + "_verified"] == want]
        sel = [sel[i] for i in sorted(rng.choice(len(sel), min(24, len(sel)), replace=False))] if sel else []
        if sel:
            sheet([draw(r["name"], r[k], want) for r in sel], [f"#{i} {r['name'][:22]}" for i, r in enumerate(sel)], D / f"sheet_{k}_{tag}.png", cols=6)
            json.dump([{"i": i, "name": r["name"], "box": r[k], "evidence": r[k + "_evidence"], "why": r[k + "_why"]} for i, r in enumerate(sel)], open(D / f"sheet_{k}_{tag}.json", "w"), indent=1)
