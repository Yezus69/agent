import json
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/climb")
sys.path.insert(0, "runs/s3/climb/audit")
from analyze import ray
from fires import hit
src, thr = sys.argv[1], float(sys.argv[2])
z = dict(np.load(src))
p = z["bridge_p"]
fire = p >= thr
run = np.zeros(len(p), int)
for j in range(len(p)):
    run[j] = run[j - 1] + 1 if fire[j] and j and z["ep"][j] == z["ep"][j - 1] else int(fire[j])
tr = {}
out = {}
for at in (0.0, 0.5, 1.0):
    c = Counter()
    for j in np.flatnonzero(run >= 2):
        ep = str(z["ep"][j])
        t = tr.setdefault(ep, np.load(ep.replace("/episodes/", "/eval_trace/")))
        k = min(int(z["tick"][j]), len(t["x"]) - 1)
        if t["level"][k] != 9:
            continue
        M = np.array([t["x"][k], t["y"][k], t["z"][k]], float)
        where = "plateau_height" if M[1] >= 650 else "bridgeA_height" if M[1] >= 150 else "low"
        cam, foc = t["cam"][k].astype(float), t["focus"][k].astype(float)
        f = (foc - cam) / np.linalg.norm(foc - cam)
        c0, d = ray(cam, foc, float(z["bridge_u"][j]), float(z["bridge_v"][j] - at * z["bridge_h"][j]))
        q, fl = hit(c0, d)
        if q is None:
            c[(where, "no_floor_hit")] += 1
            continue
        ahead = (q - cam) @ f - (M - cam) @ f
        c[(where, "behind" if ahead < -50 else "near(+-50)" if ahead < 50 else "ahead")] += 1
    out[str(at)] = {f"{a}:{b}": v for (a, b), v in sorted(c.items())}
print(json.dumps({"src": src, "thr": thr, "goal_depth_vs_mario": out}, indent=1))
