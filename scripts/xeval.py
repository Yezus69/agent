import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import episode

KING = np.array([1636, 4242, -5567])


def course(t):
    lv = t["level"]
    m = (lv == 9) & (np.convolve(lv != 9, np.ones(30), "full")[:len(lv)] == 0)
    return np.stack([t["x"], t["y"], t["z"]], 1), m


def canyon(p):
    return (p[:, 0] < -1300) & (p[:, 2] < -1500) & (p[:, 1] < 700)


def load(path, cache):
    if path not in cache:
        cache[path] = np.load(path) if path.suffix in (".npz", ".npy") else torch.load(path, weights_only=False)
    return cache[path]


def spot(ks, k, cache):
    s = load(Path(ks["names"][ks["src"][k]].replace("episodes", "eval_trace")), cache)
    i = min(int(ks["tick"][k]), len(s["x"]) - 1)
    return np.array([s["x"][i], s["y"][i], s["z"][i]])


def attempts(run, L, near=800):
    cache, rows, nodes = {}, [], []
    for r in L:
        gp, tr = run / "eval_graph" / f"graph_{r['graph']}.pt", run / "eval_trace" / f"e{r['env']:02d}_{r['episode']:05d}.npz"
        if not gp.exists() or not tr.exists():
            continue
        if "keysrc" not in load(gp, cache):
            ev = run / "eval_graph" / f"evalpos_{r['graph']}.npy"
            if r["reached"] is True and ev.exists():
                t, k = load(tr, cache), min(r["end"], len(load(tr, cache)["x"]) - 1)
                nodes.append(float(np.linalg.norm(load(ev, cache)[r["target"]] - np.array([t["x"][k], t["y"][k], t["z"][k]]))))
            continue
        ks, t = load(gp, cache)["keysrc"], load(tr, cache)
        j, b = r["route"]
        pj, pb = spot(ks, j, cache), spot(ks, b, cache)
        lo, hi = min(r["start"], len(t["x"]) - 1), min(r["end"] + (50 if r["reached"] is not None else 0), len(t["x"]) - 1)
        live = np.stack([t["x"][lo:hi + 1], t["y"][lo:hi + 1], t["z"][lo:hi + 1]], 1)
        d = np.where(t["level"][lo:hi + 1] == 9, np.linalg.norm(live - pb, axis=1), np.inf)
        if not np.isfinite(d[0]):
            continue
        e = min(r["end"], len(t["x"]) - 1)
        rows.append({"control": r.get("control", False), "reached": r["reached"], "verified": bool(d.min() < near), "start_err": float(np.linalg.norm(live[0] - pj)), "disp": float(np.linalg.norm(pb - pj)),
                     "secs": b - j, "took": (r["end"] - r["start"]) / 10, "claim_ok": bool(np.linalg.norm(np.array([t["x"][e], t["y"][e], t["z"][e]]) - pb) < near), "closer": float(d[0] - d.min()), "d0": float(d[0])})
    res = {"attempts": len(L), "reached": sum(r["reached"] is True for r in L), "failed": sum(r["reached"] is False for r in L), "censored": sum(r["reached"] is None for r in L), "checked": len(rows)}
    if nodes:
        res["node_reached_checked"], res["node_reached_within_800"], res["node_reach_dist_median"] = len(nodes), int(np.sum(np.array(nodes) < near)), round(float(np.median(nodes)), 0)
    for name, sel in (("real", lambda r: not r["control"]), ("control", lambda r: r["control"])):
        R = [r for r in rows if sel(r)]
        F = [r for r in R if r["disp"] >= 1000 and r["start_err"] < 1000 and r["d0"] >= near and 20 <= r["secs"] <= 60]
        if not R:
            continue
        res[name] = {"n": len(R), "censored": sum(r["reached"] is None for r in R), "verified": round(float(np.mean([r["verified"] for r in R])), 3), "n_far": len(F), "verified_far": round(float(np.mean([r["verified"] for r in F])), 3) if F else None,
                     "claimed": sum(r["reached"] is True for r in R), "claim_precision": round(float(np.mean([r["claim_ok"] for r in R if r["reached"] is True])), 3) if any(r["reached"] is True for r in R) else None,
                     "disp_median": round(float(np.median([r["disp"] for r in R])), 0), "start_err_median": round(float(np.median([r["start_err"] for r in R])), 0),
                     "secs_median": float(np.median([r["secs"] for r in R])), "took_median": float(np.median([r["took"] for r in R])), "closer_median": round(float(np.median([r["closer"] for r in F])), 0) if F else None}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--window", type=float, default=20)
    ap.add_argument("--min-ticks", type=int, default=1500)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    a = ap.parse_args()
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
            out["explore"] = attempts(run, [json.loads(l) for l in xl.read_text().splitlines() if l.strip()])
        print(json.dumps(out))
