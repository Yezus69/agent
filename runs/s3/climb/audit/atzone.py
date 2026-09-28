import json
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/climb")
sys.path.insert(0, "runs/s3/climb/audit")
from analyze import ray
from fires import floor, hit, zone
src = sys.argv[1] if len(sys.argv) > 1 else "runs/s3/climb/films_d1e4off.npz"
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
z = dict(np.load(src))
p = z["bridge_p"]
fire = p >= thr
run = np.zeros(len(p), int)
for j in range(len(p)):
    run[j] = run[j - 1] + 1 if fire[j] and j and z["ep"][j] == z["ep"][j - 1] else int(fire[j])
traces = {}
out = {}
for at in (0.0, 0.5, 1.0):
    c = Counter()
    for j in np.flatnonzero(run >= 2):
        ep = str(z["ep"][j])
        t = traces.setdefault(ep, np.load(ep.replace("/episodes/", "/eval_trace/")))
        k = min(int(z["tick"][j]), len(t["x"]) - 1)
        if t["level"][k] != 9:
            c[("offbob", "-")] += 1
            continue
        my = t["y"][k]
        mz = "plateau+" if my >= 650 else "bridgeA" if my >= 150 else "low"
        cam, d = ray(t["cam"][k].astype(float), t["focus"][k].astype(float), float(z["bridge_u"][j]), float(z["bridge_v"][j] - at * z["bridge_h"][j]))
        q, f = hit(cam, d)
        gz = "none" if q is None else "low" if f < 60 else "mid" if f < 650 else "plateau+"
        c[(mz, gz)] += 1
    out[str(at)] = {f"{a}->{b}": v for (a, b), v in sorted(c.items())}
print(json.dumps({"src": src, "thr": thr, "held_fires_by_mario_y_to_goal_floor": out}, indent=1))
