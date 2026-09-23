import argparse
import glob
import json
from pathlib import Path

import numpy as np


def episode(path):
    t = np.load(path)
    lv, x, y, z, act, fl = t["level"], t["x"], t["y"], t["z"], t["action"], t["flags"]
    k = np.arange(0, len(x) - 10, 10)
    live = ((x[k] != 0) | (z[k] != 0)) & (lv[k] == lv[k + 10])
    d = np.hypot(x[k + 10] - x[k], z[k + 10] - z[k])
    course, grounds, castle = live & (lv[k] == 9), live & (lv[k] == 16), live & (lv[k] == 6)
    dead = (fl & 2) != 0
    return {"castle": float((lv == 6).any()), "course": float((lv == 9).any()), "course_s": float(course.sum()), "course_still_s": float((course & (d < 100)).sum()),
            "castle_s": float(castle.sum()), "castle_still_s": float((castle & (d < 100)).sum()), "grounds_s": float(grounds.sum()), "wet_s": float((grounds & ((act[k] & 0x1C0) == 0xC0)).sum()),
            "above600_s": float((course & (y[k] > 600)).sum()), "above1100_s": float((course & (y[k] > 1100)).sum()), "course_y_max": float(y[k][course].max()) if course.any() else 0.0,
            "deaths": float((dead[1:] & ~dead[:-1]).sum())}


def arm(run, min_ticks=3000):
    rows = [episode(p) for p in sorted(glob.glob(str(Path(run) / "eval_trace" / "e*_*.npz"))) if len(np.load(p)["x"]) >= min_ticks]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def summary(a):
    ratio = lambda n, d: float(a[n].sum() / max(a[d].sum(), 1))
    return {"episodes": len(a["castle"]), "castle": int(a["castle"].sum()), "course": int(a["course"].sum()), "course_minutes": round(float(a["course_s"].sum()) / 60, 1),
            "course_still": round(ratio("course_still_s", "course_s"), 3), "castle_still": round(ratio("castle_still_s", "castle_s"), 3), "grounds_wet": round(ratio("wet_s", "grounds_s"), 3),
            "above600_per_course_min": round(60 * ratio("above600_s", "course_s"), 2), "above1100_per_course_min": round(60 * ratio("above1100_s", "course_s"), 2),
            "episodes_above1100": int((a["course_y_max"] > 1100).sum()), "course_y_max": round(float(a["course_y_max"].max()), 0), "deaths": int(a["deaths"].sum())}


def boot(a, b, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda d, i: stat({k: v[i] for k, v in d.items()})
    diffs = [f(b, rng.integers(0, len(b["castle"]), len(b["castle"]))) - f(a, rng.integers(0, len(a["castle"]), len(a["castle"]))) for _ in range(n)]
    return round(float(stat(b) - stat(a)), 3), [round(float(v), 3) for v in np.percentile(diffs, [2.5, 97.5])]


STATS = {"castle_rate": lambda d: d["castle"].mean(), "course_rate": lambda d: d["course"].mean(),
         "course_still": lambda d: d["course_still_s"].sum() / max(d["course_s"].sum(), 1), "grounds_wet": lambda d: d["wet_s"].sum() / max(d["grounds_s"].sum(), 1),
         "above600_per_course_min": lambda d: 60 * d["above600_s"].sum() / max(d["course_s"].sum(), 1), "above600_s_per_episode": lambda d: d["above600_s"].mean()}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("others", nargs="*")
    a = p.parse_args()
    base = arm(a.base)
    out = {a.base: summary(base)}
    for o in a.others:
        other = arm(o)
        out[o] = summary(other) | {"vs_base": {k: boot(base, other, s) for k, s in STATS.items()}}
    print(json.dumps(out, indent=1))
