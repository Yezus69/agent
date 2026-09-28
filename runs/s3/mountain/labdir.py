import sys, os, json
import numpy as np
sys.path.insert(0, "runs/s3/climb")
from analyze import ray
sys.path.insert(0, "runs/s3/mountain")
sys.modules.pop("train", None)
from train import labels
K = np.array([1636, 4242, -5567.0])
R = labels()
out = {}
for st in ("pos", "mountain_no_foot", "rejected"):
    E, P, X = [], [], []
    for r in R:
        if r["state"] != st:
            continue
        p = r["src"].replace("/episodes/", "/eval_trace/")
        if not os.path.exists(p):
            continue
        t = np.load(p)
        k = min(r["tick"], len(t["x"]) - 1)
        if t["level"][k] != 9:
            continue
        m = r["mountain"]
        c, d = ray(t["cam"][k].astype(float), t["focus"][k].astype(float), (m[0] + m[2]) / 2, (m[1] + m[3]) / 2)
        a = np.degrees(np.arctan2(d[0], -d[2]))
        b = np.degrees(np.arctan2(K[0] - t["x"][k], -(K[2] - t["z"][k])))
        E.append(((a - b + 180) % 360) - 180)
        P.append(np.degrees(np.arcsin(d[1])))
        X.append((int(t["x"][k]), int(t["z"][k])))
    E = np.array(E)
    if len(E):
        print(st, len(E), "signed err 10/25/50/75/90", np.round(np.percentile(E, [10, 25, 50, 75, 90])).tolist(), "abs<=30", round(float((abs(E) <= 30).mean()), 2), "pitch50", round(float(np.median(P)), 1))
        out[st] = {"n": len(E), "signed_err_10_25_50_75_90": np.round(np.percentile(E, [10, 25, 50, 75, 90])).tolist(), "abs_le_30": round(float((abs(E) <= 30).mean()), 3), "abs_le_60": round(float((abs(E) <= 60).mean()), 3), "box_centre_pitch_deg_50": round(float(np.median(P)), 1), "rows": [[round(float(e)), x] for e, x in zip(E, X)]}
json.dump(out, open("runs/s3/mountain/label_directions.json", "w"))
