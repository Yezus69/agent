import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import episode

KING = np.array([1636, 4242, -5567])


def course(t):
    lv = t["level"]
    m = (lv == 9) & (np.convolve(lv != 9, np.ones(30), "full")[:len(lv)] == 0)
    return np.stack([t["x"], t["y"], t["z"]], 1), m


def canyon(p):
    return (p[:, 0] < -1300) & (p[:, 2] < -1500) & (p[:, 1] < 700)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--window", type=float, default=20)
    ap.add_argument("--min-ticks", type=int, default=1500)
    a = ap.parse_args()
    for run in map(Path, a.runs):
        paths = sorted((run / "eval_trace").glob("e*_*.npz"), key=lambda q: q.stat().st_mtime)
        if not paths:
            continue
        t0 = min(q.stat().st_mtime for q in paths) - 60 * 15
        rows = []
        for q in paths:
            t = np.load(q)
            if len(t["x"]) < a.min_ticks:
                continue
            p, m = course(t)
            e = episode(q)
            cells = {tuple(c) for c in np.floor(p[m] / 500).astype(int).tolist()}
            rows.append({"w": int((q.stat().st_mtime - t0) / 60 // a.window), "course": bool(m.any()), "cells": cells, "canyon": float(canyon(p[m]).mean()) if m.any() else np.nan,
                         "king": float(np.linalg.norm(p[m] - KING, axis=1).min()) if m.any() else np.nan, "y": float(p[m, 1].max()) if m.any() else np.nan,
                         "route": e["route_min"], "deaths": e["deaths"], "minutes": float(m.sum()) / 600})
        out = {"run": str(run), "windows": []}
        for w in sorted({r["w"] for r in rows}):
            b = [r for r in rows if r["w"] == w]
            c = [r for r in b if r["course"]]
            out["windows"].append({"window": w, "episodes": len(b), "course": len(c), "course_minutes": round(sum(r["minutes"] for r in c), 1),
                                   "cells_union": len(set().union(*[r["cells"] for r in c])) if c else 0, "cells_per_episode": round(float(np.median([len(r["cells"]) for r in c])), 1) if c else None,
                                   "king_min_median": round(float(np.nanmedian([r["king"] for r in c])), 0) if c else None, "king_best": round(float(np.nanmin([r["king"] for r in c])), 0) if c else None,
                                   "y_max": round(float(np.nanmax([r["y"] for r in c])), 0) if c else None, "above2000": sum(r["y"] > 2000 for r in c),
                                   "route_best": round(float(min(r["route"] for r in c)), 0) if c else None, "canyon_share": round(float(np.nanmean([r["canyon"] for r in c])), 3) if c else None,
                                   "deaths": int(sum(r["deaths"] for r in b))})
        xl = run / "explore.jsonl"
        if xl.exists():
            L = [json.loads(l) for l in xl.read_text().splitlines() if l.strip()]
            res = {"attempts": len(L), "reached": sum(r["reached"] is True for r in L), "failed": sum(r["reached"] is False for r in L), "censored": sum(r["reached"] is None for r in L)}
            ver, dist = 0, []
            for r in L:
                if r["reached"] is not True:
                    continue
                ev = run / "eval_graph" / f"evalpos_{r['graph']}.npy"
                tr = run / "eval_trace" / f"e{r['env']:02d}_{r['episode']:05d}.npz"
                if not ev.exists() or not tr.exists():
                    continue
                pos, t = np.load(ev), np.load(tr)
                k = min(r["end"], len(t["x"]) - 1)
                d = float(np.linalg.norm(pos[r["target"]] - np.array([t["x"][k], t["y"][k], t["z"][k]])))
                dist.append(d)
            res |= {"verified_checked": len(dist), "verified_within_800": int(np.sum(np.array(dist) < 800)), "reach_dist_median": round(float(np.median(dist)), 0) if dist else None,
                    "route_seconds_median": round(float(np.median([(r["end"] - r["start"]) / 10 for r in L if r["reached"] is True])), 1) if res["reached"] else None}
            out["explore"] = res
        print(json.dumps(out))
