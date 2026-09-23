import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch


def pos(src, i):
    z = np.load(src)
    t = np.load(src.replace("episodes", "eval_trace"))
    k = np.minimum(z["tick"][i], len(t["x"]) - 1)
    return np.stack([t["x"][k], t["y"][k], t["z"][k]], -1)


def route_pos(R, k):
    n = R["nodes"][k]
    out = np.zeros((len(n), 3))
    for v in np.unique(n[:, 0]):
        m = n[:, 0] == v
        out[m] = pos(R["src"][v], n[m, 1])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--near", type=float, default=1000)
    p.add_argument("--base")
    p.add_argument("--version", type=int, default=0)
    a = p.parse_args()
    body = Path(a.run) / "mind" / "body"
    R = torch.load(body / "routes.pt", weights_only=False)
    if a.version:
        R = torch.load(body / f"routes_v{a.version:03d}.pt", weights_only=False)
    ends = [route_pos(R, k)[-1] if "nodes" in R else pos(m["src"], m["end"]) for k, m in enumerate(R["meta"])]
    if "nodes" in R:
        for k in range(len(R["meta"])):
            P, n = route_pos(R, k), R["nodes"][k]
            cut = np.flatnonzero(n[1:, 0] != n[:-1, 0])
            print(json.dumps({"route": k, "end": np.round(ends[k]).tolist(), "splice_max": round(float(np.linalg.norm(P[cut + 1] - P[cut], axis=1).max())) if len(cut) else 0, "splices": len(cut)}))
    rows = []
    for q in sorted(glob.glob(str(Path(a.run) / "episodes" / "e*_*.npz"))):
        if Path(q).stem.count("."):
            continue
        z = np.load(q)
        if "route" not in z.files:
            continue
        t = np.load(q.replace("episodes", "eval_trace"))
        r, tick = z["route"], z["tick"]
        if a.version and "rv" in z.files:
            r = np.where(z["rv"] == a.version, r, -1)
        on = np.flatnonzero(r >= 0)
        for s in np.split(on, np.flatnonzero((np.diff(on) > 1) | (np.diff(r[on]) != 0)) + 1) if len(on) else []:
            k = int(r[s[0]])
            lo, hi = int(tick[s[0]]), min(int(tick[min(s[-1] + 30, len(tick) - 1)]), len(t["x"]) - 1)
            P = np.stack([t["x"][lo:hi], t["y"][lo:hi], t["z"][lo:hi]], 1)
            d = np.linalg.norm(P - ends[k], axis=1)
            hit = np.flatnonzero(d < a.near)
            rows.append({"ep": Path(q).stem, "route": k, "len": len(R["g"][k]), "ptr_max": int(z["ptr"][s].max()), "sim_med": round(float(np.median(z["sim"][s])), 3), "closest": round(float(d.min())),
                         "reach_s": round(hit[0] / 10, 1) if len(hit) else None, "route_s": R["meta"][k]["seconds"], "follow_why": round(float((z["why"][s] == 4).mean()), 2)})
    for row in rows:
        print(json.dumps(row))
    if a.base:
        hits, n = np.zeros(len(ends)), 0
        for q in sorted(glob.glob(str(Path(a.base) / "eval_trace" / "e*_*.npz"))):
            t = np.load(q)
            c = t["level"] == 9
            if c.sum() < 100:
                continue
            n += 1
            P = np.stack([t["x"][c], t["y"][c], t["z"][c]], 1)
            hits += [bool((np.linalg.norm(P - e, axis=1) < a.near).any()) for e in ends]
        print(json.dumps({"base_course_episodes": n, "base_reach_rate_per_route": np.round(hits / max(n, 1), 3).tolist(), "base_mean": round(float(hits.mean() / max(n, 1)), 3)}))
    n = len(rows)
    reach = [r for r in rows if r["reach_s"] is not None]
    print(json.dumps({"visits": n, "reached": len(reach), "rate": round(len(reach) / max(n, 1), 3), "done_frac_median": round(float(np.median([r["ptr_max"] / r["len"] for r in rows])), 2) if rows else None,
                      "closest_median": round(float(np.median([r["closest"] for r in rows]))) if rows else None, "time_ratio_median": round(float(np.median([r["reach_s"] / max(r["route_s"], 1) for r in reach])), 2) if reach else None}))
