import glob
import numpy as np
from collections import Counter
pts = []
eps = Counter()
for r in ["runs/d1/e4/off", "runs/s3/dev1", "runs/s3/dev2", "runs/s3/dev3", "runs/s3/dev4", "runs/b2/p1"]:
    for f in sorted(glob.glob(r + "/eval_trace/*.npz")):
        t = np.load(f)
        b = (t["level"] == 9) & (t["x"] > -4000) & (t["x"] < -1500) & (t["z"] > -1500) & (t["z"] < 2500) & (t["y"] > 400)
        if b.any():
            eps[f] += int(b.sum())
            pts.append(np.stack([t["x"][b], t["y"][b], t["z"][b]], 1))
P = np.concatenate(pts)
print("frames y>400 in brB box", len(P), "episodes", len(eps))
c = Counter((int(x // 250 * 250), int(z // 250 * 250)) for x, y, z in P)
for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:25]:
    sel = P[(P[:, 0] // 250 * 250 == k[0]) & (P[:, 2] // 250 * 250 == k[1])]
    print(k, v, "y q10/50/90", np.percentile(sel[:, 1], [10, 50, 90]).round())
