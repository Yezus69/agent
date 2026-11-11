import json
import sys
from pathlib import Path

import numpy as np

# water episodes read from telemetry (evaluation only): out = on dry ground for at least 20 ticks in a row
for root in sys.argv[1:]:
    tot, dw, n_ent, land = 0, [], 0, []
    for d in sorted(Path(root).glob("s*")):
        if not (d / "telem.npy").exists():
            continue
        te = np.load(d / "telem.npy")
        y = te[te[:, 1] == 16][:, 4]
        wet = y < -100
        out = np.ones(len(y), bool)
        i = 0
        while i < len(y):
            if wet[i]:
                j = i
                while j < len(y) and (wet[j] or not (~wet[j:j + 20]).all() and j + 20 <= len(y)):
                    j += 1
                out[i:j] = False
                dw.append(j - i)
                n_ent += 1
                i = j
            else:
                i += 1
        tot += len(y)
        land.append(float(out.mean()))
    dw = np.array(dw) if dw else np.zeros(1)
    print(f"{root} | in water {1 - np.mean(land):.2f} of play | entries per 10 min {n_ent / tot * 6000:.1f} | stay pct 25/50/75/90 {np.percentile(dw, [25, 50, 75, 90]).astype(int).tolist()} max {int(dw.max())} | per seed on land {np.round(land, 2).tolist()}")
