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
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--point", help="x,y,z: closest approach per course episode and the share within --radius (evaluation only)")
    ap.add_argument("--radius", type=float, default=600)
    a = ap.parse_args()
    point = np.array([float(v) for v in a.point.split(",")]) if a.point else None
    for run in map(Path, a.runs):
        paths = sorted((q for q in (run / "eval_trace").glob("e*_*.npz") if a.parity is None or int(q.stem[1:3]) % 2 == a.parity), key=lambda q: q.stat().st_mtime)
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
                         "route": e["route_min"], "deaths": e["deaths"], "minutes": float(m.sum()) / 600, "star": bool(t["stars"].max() > t["stars"][0]),
                         "point": float(np.linalg.norm(p[m] - point, axis=1).min()) if point is not None and m.any() else np.nan,
                         "high": bool(((np.linalg.norm(p[m] - point, axis=1) < 1500) & (p[m, 1] > 700)).any()) if point is not None and m.any() else False})
        out = {"run": str(run), "windows": []}
        for w in sorted({r["w"] for r in rows}):
            b = [r for r in rows if r["w"] == w]
            c = [r for r in b if r["course"]]
            out["windows"].append({"window": w, "episodes": len(b), "course": len(c), "course_minutes": round(sum(r["minutes"] for r in c), 1),
                                   "cells_union": len(set().union(*[r["cells"] for r in c])) if c else 0, "cells_per_episode": round(float(np.median([len(r["cells"]) for r in c])), 1) if c else None,
                                   "king_min_median": round(float(np.nanmedian([r["king"] for r in c])), 0) if c else None, "king_best": round(float(np.nanmin([r["king"] for r in c])), 0) if c else None,
                                   "y_max": round(float(np.nanmax([r["y"] for r in c])), 0) if c else None, "above2000": sum(r["y"] > 2000 for r in c),
                                   "route_best": round(float(min(r["route"] for r in c)), 0) if c else None, "canyon_share": round(float(np.nanmean([r["canyon"] for r in c])), 3) if c else None,
                                   "deaths": int(sum(r["deaths"] for r in b)), "stars": int(sum(r["star"] for r in b)),
                                   "point_min_median": round(float(np.nanmedian([r["point"] for r in c])), 0) if c and point is not None else None,
                                   "point_within": int(sum(r["point"] < a.radius for r in c)) if point is not None else None,
                                   "point_high": int(sum(r["high"] for r in c)) if point is not None else None})
        print(json.dumps(out))
