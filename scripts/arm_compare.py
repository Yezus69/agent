import argparse
import json
from pathlib import Path

import numpy as np


def windows(paths, half):
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        ws = d["windows"]
        if half:
            ws = [w for w in ws if w["from_tick"] >= d["ticks"] / 2]
        out += [(w["course_bh"], w["pounds"], w["within_300_pct_of_course"] * w["course_bh"] / 100.0, w.get("stake_top_episodes", 0)) for w in ws if w["course_bh"] > 0]
    return np.array(out, np.float64).reshape(-1, 4)


def totals(paths):
    t = {"course_bh": 0.0, "pounds": 0, "releases": 0, "two_pounds": 0, "bh_within_300": 0.0, "bh_within_1000": 0.0, "release_to_star_s": []}
    for p in paths:
        d = json.loads(Path(p).read_text())
        t["course_bh"] += d["course_body_h"]
        t["pounds"] += d["pound_landings_on_post"]
        t["releases"] += d["pounds"].get("lives_with_3", 0)
        t["two_pounds"] += d["pounds"].get("lives_with_2", 0)
        pct = d["course_time_pct_by_distance_to_post"]
        t["bh_within_300"] += d["course_body_h"] * sum(pct[k] for k in ("0-60", "60-150", "150-300")) / 100.0
        t["bh_within_1000"] += d["course_body_h"] * sum(pct[k] for k in ("0-60", "60-150", "150-300", "300-600", "600-1000")) / 100.0
        t["release_to_star_s"] += [round(r["seconds_after"], 1) for r in d.get("after_release", []) if r.get("ended_by") == "star"]
    t["share_within_300"] = round(t["bh_within_300"] / max(t["course_bh"], 1e-9), 4)
    t["share_within_1000"] = round(t["bh_within_1000"] / max(t["course_bh"], 1e-9), 4)
    return t


def rate(W, j):
    return W[:, j].sum() / max(W[:, 0].sum(), 1e-9)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--half", type=int, default=0, help="only the windows in the second half of each run's ticks")
    ap.add_argument("--n", type=int, default=10000)
    a = ap.parse_args()
    A, B = windows(a.a, a.half), windows(a.b, a.half)
    rng = np.random.default_rng(0)
    out = {"windows": [len(A), len(B)], "totals": [totals(a.a), totals(a.b)]}
    for j, name in ((1, "pounds_per_course_bh"), (2, "near_post_share"), (3, "stake_top_per_course_bh")):
        boot = []
        for _ in range(a.n):
            ra, rb = A[rng.integers(0, len(A), len(A))], B[rng.integers(0, len(B), len(B))]
            boot.append(rate(ra, j) / max(rate(rb, j), 1e-9))
        lo, hi = np.quantile(boot, [0.05, 0.95])
        out[name] = {"a": round(rate(A, j), 4), "b": round(rate(B, j), 4), "ratio": round(rate(A, j) / max(rate(B, j), 1e-9), 3), "ci90": [round(float(lo), 3), round(float(hi), 3)]}
    print(json.dumps(out, indent=1))
