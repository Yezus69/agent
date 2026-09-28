import glob
import numpy as np
c = {"bob": 0, "at_bridgeB_far_end": 0, "nw_y>900": 0, "y>1300": 0, "y>2000": 0}
for r in ["runs/d1/e4/off", "runs/s3/dev1", "runs/s3/dev2", "runs/s3/dev3", "runs/s3/dev4", "runs/b2/p1"]:
    for f in sorted(glob.glob(r + "/eval_trace/*.npz")):
        t = np.load(f)
        b = t["level"] == 9
        if not b.any():
            continue
        x, y, z = t["x"][b], t["y"][b], t["z"][b]
        c["bob"] += 1
        c["at_bridgeB_far_end"] += bool(((x < -2900) & (z < 500) & (y > 700)).any())
        c["nw_y>900"] += bool(((x < -2900) & (z < 0) & (y > 900)).any())
        c["y>1300"] += bool((y > 1300).any())
        c["y>2000"] += bool((y > 2000).any())
print(c)
