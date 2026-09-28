import json
import sys
from collections import Counter
import numpy as np
tag = sys.argv[1]
R = [r for r in json.load(open(f"runs/s3/climb/audit/fires_all_{tag}.json")) if r["run"] >= 2 and r["level"] == 9]
traces = {}


def proj(t, k, P, W=320, H=240, fov=45):
    cam, foc = t["cam"][k].astype(float), t["focus"][k].astype(float)
    f = foc - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = np.asarray(P, float) - cam
    fl = (H / 2) / np.tan(np.radians(fov / 2))
    z = d @ f
    return W / 2 + fl * (d @ r) / z, H / 2 - fl * (d @ u) / z, z


c = Counter()
for r in R:
    t = traces.setdefault(r["ep"], np.load(r["ep"].replace("/episodes/", "/eval_trace/")))
    k = min(r["tick"], len(t["x"]) - 1)
    mu, mv, mz = proj(t, k, r["mario"])
    where = "on_bridgeB" if r["mario"][1] >= 650 and r["mario"][0] < -1700 and r["mario"][2] < 1700 else "plateau" if r["mario"][1] >= 650 else "on_bridgeA_deck" if r["mario"][1] >= 150 else "low"
    if r["goal_xyz"]:
        gz = np.dot(np.asarray(r["goal_xyz"], float) - t["cam"][k], (t["focus"][k] - t["cam"][k]) / np.linalg.norm(t["focus"][k] - t["cam"][k]))
        rel = "behind" if gz < mz - 50 else "ahead"
    else:
        rel = "behind" if r["base"][1] > mv + 10 else "ahead?"
    c[(where, rel)] += 1
print(tag, sorted(c.items()))
