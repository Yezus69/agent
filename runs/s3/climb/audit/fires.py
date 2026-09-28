import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/climb")
from couch.agent.film import jpegs
from analyze import ray

D = Path("runs/s3/climb")
A = D / "audit"
G = np.load(A / "bobmap.npz")
LO, CNT, S = G["lo"], G["cnt"], int(G["S"])
n = LO.shape[0]


def floor(x, z):
    i, j = int((x + 8192) // S), int((z + 8192) // S)
    if 0 <= i < n and 0 <= j < n and CNT[i, j] >= 3:
        return LO[i, j]
    return np.nan


def hit(c, d, far=12000, step=25):
    for t in np.arange(step, far, step):
        p = c + t * d
        f = floor(p[0], p[2])
        if np.isfinite(f) and p[1] <= f + 30:
            return p, f
    return None, np.nan


def zone(y):
    return "none" if not np.isfinite(y) else "low" if y < 60 else "ramp" if y < 200 else "bridge" if y < 400 else "mid" if y < 700 else "plateau" if y < 900 else "high"


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "bridge"
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    src = sys.argv[4] if len(sys.argv) > 4 else str(D / "films_d1e4off.npz")
    tag = sys.argv[5] if len(sys.argv) > 5 else m
    z = dict(np.load(src))
    shown = {(r["ep"], r["film_i"]) for r in json.load(open(D / f"fires_{m}.json"))}
    p = z[f"{m}_p"]
    fire = p >= thr
    run = np.zeros(len(p), int)
    for j in range(len(p)):
        run[j] = run[j - 1] + 1 if fire[j] and j and z["ep"][j] == z["ep"][j - 1] else int(fire[j])
    traces = {}
    rows = []
    for j in np.flatnonzero(fire):
        ep = str(z["ep"][j])
        t = traces.setdefault(ep, np.load(ep.replace("/episodes/", "/eval_trace/")))
        k = min(int(z["tick"][j]), len(t["x"]) - 1)
        c, d = ray(t["cam"][k].astype(float), t["focus"][k].astype(float), float(z[f"{m}_u"][j]), float(z[f"{m}_v"][j]))
        q, f = hit(c, d) if t["level"][k] == 9 else (None, np.nan)
        rows.append({"j": int(j), "ep": ep, "film_i": int(z["i"][j]), "tick": int(z["tick"][j]), "p": round(float(p[j]), 3), "run": int(run[j]), "course": bool(z["course"][j]), "level": int(t["level"][k]),
                     "mario": [int(t["x"][k]), int(t["y"][k]), int(t["z"][k])], "mario_zone": zone(floor(t["x"][k], t["z"][k])) if t["level"][k] == 9 else "offbob", "goal_xyz": None if q is None else np.round(q).astype(int).tolist(), "goal_zone": zone(f),
                     "base": [round(float(z[f"{m}_u"][j]), 1), round(float(z[f"{m}_v"][j]), 1)], "h": round(float(z[f"{m}_h"][j]), 1), "shown": (ep, int(z["i"][j])) in shown})
    json.dump(rows, open(A / f"fires_all_{tag}.json", "w"))
    held = [r for r in rows if r["run"] >= 2]
    from collections import Counter
    print(m, "fires", len(rows), "held>=2", len(held))
    print(" mario_zone x goal_zone (held):", Counter((r["mario_zone"], r["goal_zone"]) for r in held).most_common(20))
    rng = np.random.default_rng(7)
    fresh = [r for r in rows if not r["shown"]]
    pick = [fresh[i] for i in sorted(rng.choice(len(fresh), min(N, len(fresh)), replace=False))]
    tiles = []
    for r in pick:
        f = np.ascontiguousarray(jpegs(np.load(r["ep"]), [r["film_i"]])[0][..., ::-1]).copy()
        u, v = int(r["base"][0]), int(r["base"][1])
        cv2.line(f, (u, v), (u, int(v - r["h"])), (0, 255, 255), 1)
        cv2.circle(f, (u, v), 7, (255, 0, 255), 2)
        cv2.putText(f, f"{len(tiles)} p{r['p']:.2f} r{r['run']} M{r['mario_zone'][:4]} G{r['goal_zone'][:4]}", (3, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(f)
    while len(tiles) % 8:
        tiles.append(np.zeros((240, 320, 3), np.uint8))
    cv2.imwrite(str(A / f"fresh_fires_{tag}.png"), np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)], 0))
    json.dump([dict(r, i=k) for k, r in enumerate(pick)], open(A / f"fresh_fires_{tag}.json", "w"), indent=0)
