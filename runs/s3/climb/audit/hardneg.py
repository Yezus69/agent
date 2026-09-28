import json
import sys
from collections import Counter
import cv2
import numpy as np
sys.path.insert(0, ".")
from scripts.film import sheet
D = "runs/s3/climb/"
found = json.load(open(D + "hard_found.json"))
files = json.load(open(D + "hard.json"))
rng = np.random.default_rng(0)
out = {}
for m, v in found.items():
    pick = [v[i] for i in rng.permutation(len(v))[:600]]
    lv, ys = [], []
    for e, i, p in pick:
        z = np.load(e)
        t = np.load(e.replace("/episodes/", "/eval_trace/"))
        k = min(int(z["tick"][i]), len(t["level"]) - 1)
        lv.append(int(t["level"][k]))
    out[m] = Counter(lv)
    print(m, "hard negs by telemetry level", Counter(lv).most_common(8))
    if m == "bridge":
        bob = [j for j, l in enumerate(lv) if l == 9]
        r2 = np.random.default_rng(3)
        sel = sorted(r2.choice(bob, min(24, len(bob)), replace=False)) if bob else []
        if sel:
            sheet([cv2.imread(files[m][j])[..., ::-1] for j in sel], [f"{k} {files[m][j][-8:-4]} p{pick[j][2]}" for k, j in enumerate(sel)], D + "audit/hard_bridge_in_bob.png", cols=6)
