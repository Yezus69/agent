import json
import sys
from pathlib import Path

import numpy as np

for d in sys.argv[1:]:
    rows = []
    for s in sorted(Path(d).glob("s*")):
        if not (s / "telem.npy").exists():
            continue
        log = [json.loads(l) for l in open(s / "log.jsonl")]
        te = np.load(s / "telem.npy")
        lv = {int(k): v for k, v in json.load(open(s / "summary.json"))["first_tick_in_level"].items()}
        g = te[te[:, 1] == 16]
        first = lambda m: int(np.flatnonzero(m)[0]) if m.any() else None
        near = np.abs(g[:, 3]) < 2000
        dead = sum(r.get("event") == "life" for r in log)
        rows.append({"door": lv.get(6), "clean": lv.get(6) if not dead else None, "bridge": first((g[:, 4] > 700) & (g[:, 5] < 200) & near), "porch": first((g[:, 4] > 700) & (g[:, 5] < -1500) & near), "wet": float((g[:, 4] < -100).mean()), "deaths": dead})
    n = len(rows)
    mins = lambda k: [round(t / 600, 1) for t in sorted(r[k] for r in rows if r[k] is not None)]
    print(d, "n", n, "| bridge", len(mins("bridge")), mins("bridge"), "| porch", len(mins("porch")), mins("porch"), "| door", len(mins("door")), mins("door"), "| door without a death", len(mins("clean")), mins("clean"), "| wet", round(float(np.mean([r["wet"] for r in rows])), 2), "| deaths", sum(r["deaths"] for r in rows))
