import json
import sys
from collections import Counter
import numpy as np
m = sys.argv[1] if len(sys.argv) > 1 else "bridge"
R = json.load(open(f"runs/s3/climb/audit/fires_all_{m}.json"))
H = [r for r in R if r["run"] >= 2 and r["goal_xyz"]]
for zn in ("bridge", "plateau", "ramp", "low", "high"):
    P = np.array([r["goal_xyz"] for r in H if r["goal_zone"] == zn])
    M = np.array([r["mario"] for r in H if r["goal_zone"] == zn])
    if len(P):
        c = Counter((int(x // 500 * 500), int(z // 500 * 500)) for x, y, z in P).most_common(5)
        print(zn, len(P), "goal cells500", c, "mario y q", np.percentile(M[:, 1], [10, 50, 90]).round())
