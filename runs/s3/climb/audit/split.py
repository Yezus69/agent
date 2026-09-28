import json
import zlib
from collections import Counter
import numpy as np

D = "runs/s3/climb/"
R = [json.loads(l) for l in open(D + "labels.jsonl")]
film_ep = lambda r: r["run"] == "d1e4off" and int(r["src"].split("/")[-1][1:3]) < 8
held = lambda s: zlib.crc32(s.encode()) % 5 == 0
H = {r["src"] for r in R if held(r["src"]) or film_ep(r)}
T = {r["src"] for r in R} - H
print("episodes train", len(T), "held", len(H), "overlap", len(T & H))
for m in ("bridge", "fenced_track", "iron_ball"):
    ver = [r for r in R if r[m + "_verified"]]
    print(m, "verified", len(ver), "held", sum(r["src"] in H for r in ver), Counter(r["run"] for r in ver), "episodes", len({r["src"] for r in ver}))
    print("  held pos srcs", Counter(r["src"] for r in ver if r["src"] in H))
    print("  train pos srcs top", Counter(r["src"] for r in ver if r["src"] not in H).most_common(6))
found = json.load(open(D + "hard_found.json"))
rng = np.random.default_rng(0)
for m, v in found.items():
    pick = [v[i] for i in rng.permutation(len(v))[:600]]
    eps = [p[0] for p in pick]
    heldset = [e for e in eps if held(e) or (e.startswith("runs/d1/e4/off") and int(e.split("/")[-1][1:3]) < 8)]
    print(m, "hard", len(pick), "from held-split episodes", len(heldset), "unique eps", len(set(eps)), Counter(e.split("/episodes")[0] for e in eps))
