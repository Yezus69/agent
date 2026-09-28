import json, sys
from collections import defaultdict
sys.path.insert(0, "scripts")
from drills import rows, audit
import numpy as np
run = sys.argv[1]
rs = rows(run)
au = audit(run, rs)
by = defaultdict(list)
for x in au:
    if x["start"] >= 100:
        by[x["ep"]].append(x["arrived"])
hits = defaultdict(list)
for x in rs:
    hits[x["ep"]].append(x["how"] == "hit")
for ep in sorted(set(by) | set(hits)):
    print(f"episode round {ep}: telemetry arrival {np.mean(by[ep]) if by[ep] else float('nan'):.3f} (n {len(by[ep])})  self hit {np.mean(hits[ep]) if hits[ep] else float('nan'):.3f} (n {len(hits[ep])})")
