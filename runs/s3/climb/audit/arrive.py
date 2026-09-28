import glob
from collections import Counter
import numpy as np
how = Counter()
ex = []
n = 0
for r in ["runs/d1/e4/off", "runs/s3/dev1", "runs/s3/dev2", "runs/s3/dev3", "runs/s3/dev4", "runs/b2/p1"]:
    for f in sorted(glob.glob(r + "/eval_trace/*.npz")):
        t = np.load(f)
        x, y, z, lv = t["x"], t["y"], t["z"], t["level"]
        bob = lv == 9
        if not bob.any():
            continue
        n += 1
        on = bob & (y >= 700) & (x > -1800) & (x < 2200) & (z > 200) & (z < 4300)
        if not on.any():
            how["never"] += 1
            continue
        k = int(np.argmax(on))
        back = [j for j in range(max(k - 300, 0), k) if bob[j]]
        pts = np.stack([x[back], y[back], z[back]], 1) if back else np.zeros((0, 3))
        elev = ((pts[:, 0] > 900) & (pts[:, 2] > 3500)).any()
        brb = ((pts[:, 0] < -1700) & (pts[:, 2] < 2200) & (pts[:, 1] > 350)).any()
        bra = ((pts[:, 0] > -2500) & (pts[:, 0] < -700) & (pts[:, 2] > 5000) & (pts[:, 1] > 200)).any()
        key = "elevator" if elev else "bridgeB_side" if brb else "bridgeA" if bra else "other"
        how[key] += 1
        if key == "other" and len(ex) < 5:
            ex.append((f, k, pts[-1].round().tolist() if len(pts) else None))
print("bob episodes", n, how)
print(ex)
A = 0
for r in ["runs/d1/e4/off", "runs/s3/dev1", "runs/s3/dev2", "runs/s3/dev3", "runs/s3/dev4", "runs/b2/p1"]:
    for f in sorted(glob.glob(r + "/eval_trace/*.npz")):
        t = np.load(f)
        b = (t["level"] == 9) & (t["x"] > -2400) & (t["x"] < -1000) & (t["z"] > 5100) & (t["z"] < 6000) & (t["y"] > 200)
        A += bool(b.any())
print("episodes on bridge A deck", A)
