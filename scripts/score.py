import argparse
import glob
import json
from pathlib import Path

import numpy as np

GROUNDS, CASTLE, COURSE, FIRST_PERSON = 16, 6, 9, 0x0C000227


def episode(path, min_ticks):
    t = np.load(path)
    if len(t["level"]) < min_ticks or bool(t["censored"]):
        return None
    lv, a = t["level"], t["action"]
    dying = np.flatnonzero(np.diff(((t["flags"] & 2) != 0).astype(int)) == 1)
    first = lambda m: int(np.argmax(m)) if m.any() else -1
    castle, course = first(lv == CASTLE), first(lv == COURSE)
    cells = len({(int(l), int(x) // 500, int(z) // 500) for l, x, z in zip(lv, t["x"], t["z"])})
    return {"ticks": len(lv), "castle": castle >= 0, "door": castle >= 0 and not (dying < castle).any(), "course": course >= 0, "to_course": course, "cells": cells,
            "first_person": float((a == FIRST_PERSON).mean()), "deaths": len(dying), "stars": int(t["stars"].max() - t["stars"][0])}


def score(run):
    cfg = Path(run) / "args.json"
    full = json.loads(cfg.read_text())["episode_ticks"] if cfg.exists() else 1000
    eps = [e for e in (episode(f, int(0.9 * full)) for f in sorted(glob.glob(f"{run}/eval_trace/*.npz"))) if e]
    if not eps:
        return {"run": run, "episodes": 0}, []
    mean = lambda k: round(float(np.mean([e[k] for e in eps])), 3)
    to = [e["to_course"] for e in eps if e["course"]]
    return {"run": run, "episodes": len(eps), "castle": mean("castle"), "door": mean("door"), "course": mean("course"), "to_course_med": int(np.median(to)) if to else None,
            "cells": mean("cells"), "first_person": mean("first_person"), "deaths": mean("deaths"), "stars": sum(e["stars"] for e in eps)}, eps


def diff(a, b, key="course", n=10000, seed=0):
    x, y = np.array([e[key] for e in a], float), np.array([e[key] for e in b], float)
    rng = np.random.default_rng(seed)
    d = rng.choice(x, (n, len(x))).mean(1) - rng.choice(y, (n, len(y))).mean(1)
    return {"key": key, "diff": round(float(x.mean() - y.mean()), 3), "ci95": [round(float(v), 3) for v in np.percentile(d, [2.5, 97.5])]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--vs", help="control run: bootstrap CI of each run minus it")
    a = p.parse_args()
    ctl = score(a.vs)[1] if a.vs else []
    for r in a.runs:
        out, eps = score(r)
        if eps and ctl:
            out |= {"vs": [diff(eps, ctl, k) for k in ("castle", "door", "course")]}
        print(json.dumps(out))
