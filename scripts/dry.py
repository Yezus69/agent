import json
import sys
from pathlib import Path

import numpy as np

# door reached or not, split by whether the run fell into water before it (telemetry, evaluation only)
for root in sys.argv[1:]:
    rows = []
    for d in sorted(Path(root).glob("s*")):
        if not (d / "telem.npy").exists():
            continue
        te = np.load(d / "telem.npy")
        door = json.load(open(d / "summary.json"))["first_tick_in_level"].get("6")
        g = te[te[:, 1] == 16]
        wet = np.flatnonzero(g[:, 4] < -100)
        rows.append((door, int(wet[0]) if len(wet) else None, sum('"option": "hazard"' in l for l in open(d / "log.jsonl")), sum('"option"' in l for l in open(d / "log.jsonl"))))
    dry = [r for r in rows if r[1] is None or (r[0] is not None and r[1] > r[0])]
    falls = sorted(r[1] for r in rows if r not in dry)
    print(f"{root} n {len(rows)} | doors {sum(r[0] is not None for r in rows)} | dry runs {len(dry)} with {sum(r[0] is not None for r in dry)} doors | wet runs {len(rows) - len(dry)} with {sum(r[0] is not None for r in rows if r not in dry)} doors | first fall at min {[round(f / 600, 1) for f in falls]} | hazard stops {sum(r[2] for r in rows)} of {sum(r[3] for r in rows)} options")
