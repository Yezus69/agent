import json
import sys
from pathlib import Path

import numpy as np

D = Path("runs/s3/climb")
n, thr, frac = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
rows = json.load(open(D / "pool.json"))
rng = np.random.default_rng(0)
seen, a, b = set(), [], []
for i in rng.permutation(len(rows)):
    key = (rows[i][1], rows[i][4] // 50)
    if key not in seen:
        seen.add(key)
        (a if rows[i][5] >= thr else b).append(i)
na = min(len(a), int(n * frac))
pick = [(i, "sky") for i in a[:na]] + [(i, "nosky") for i in b[:n - na]]
pick = [pick[i] for i in rng.permutation(len(pick))]
out = [None] * len(pick)
for j in sorted(range(len(pick)), key=lambda j: rows[pick[j][0]][1]):
    i, s = pick[j]
    run, src, kind, k, t, sky, grass = rows[i]
    if j == 0 or "z" not in dir() or zsrc != src:
        z, zsrc = np.load(src), src
    jp, off = (z["jpg"], z["off"]) if kind == "d" else (z["film_jpg"], z["film_off"])
    name = f"{j:05d}_{run}_{Path(src).stem}_{kind}{t:05d}.jpg"
    (D / "frames" / name).write_bytes(bytes(jp[off[k]:off[k + 1]]))
    out[j] = {"name": name, "run": run, "src": src, "kind": kind, "index": k, "tick": t, "sky": round(sky, 4), "grass": round(grass, 4), "stratum": s}
json.dump(out, open(D / "picks.json", "w"), indent=0)
json.dump({"pool": len(rows), "buckets_sky": len(a), "buckets_nosky": len(b), "thr": thr, "picked_sky": na, "picked_nosky": n - na}, open(D / "strata.json", "w"), indent=1)
print(len(rows), len(a), len(b), na, n - na)
