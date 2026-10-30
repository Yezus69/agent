import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import HIGH, LAND, POST, SUMMIT, stage
from supply import load


def entries(run, bin_ticks):
    D = load(run)
    S = stage(D["level"], D["pos"])
    into = lambda k: (S[1:] == k) & (S[:-1] != k) & (S[:-1] > 0)
    T = len(S) - 1
    nb = T // bin_ticks
    cut = lambda m: m[:nb * bin_ticks].reshape(nb, bin_ticks, -1).sum(1)
    return cut(into(4)), cut(into(3)), S


def visits(run):
    from landings import telemetry
    D = telemetry(run)
    S = stage(D["level"], D["pos"])
    T, n = S.shape
    ok = (D["action"] != 0) & (np.abs(D["pos"]).sum(-1) > 0)
    out = []
    for i in range(n):
        on = np.flatnonzero((S[:, i] >= 4) & ok[:, i])
        for seg in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) else []:
            if len(seg) < 30:
                continue
            p = D["pos"][seg, i]
            low = np.flatnonzero(p[:, 1] <= LAND)
            out.append((int(seg[0]), float(np.hypot(p[:, 0] - p[0, 0], p[:, 2] - p[0, 2]).max()), float(np.linalg.norm(p - np.array(SUMMIT), axis=1).min()),
                        float(np.hypot(p[:, 0] - POST[0], p[:, 2] - POST[1]).min()), float(p[low[0]:, 1].max()) if len(low) else np.nan))
    return np.array(out).reshape(-1, 5), T


def depth(arms, rng):
    res, V = {}, {}
    for name, run in arms:
        v, T = visits(run)
        V[name] = (v, T)
        th = [v[(v[:, 0] >= T * k / 3) & (v[:, 0] < T * (k + 1) / 3)] for k in range(3)]
        q = lambda x, c, f: round(float(f(x[:, c]))) if len(x) else None
        res[name] = {"visits_by_third": [len(x) for x in th], "from_landing_median": [q(x, 1, np.median) for x in th], "from_landing_q90": [q(x, 1, lambda y: np.quantile(y, 0.9)) for x in th],
                     "summit_closest_median": [q(x, 2, np.median) for x in th], "summit_closest_min": [q(x, 2, np.min) for x in th],
                     "post_closest_min": [q(x, 3, np.min) for x in th], "high_q90": [q(x[~np.isnan(x[:, 4])], 4, lambda y: np.quantile(y, 0.9)) for x in th],
                     "high_1600": [int((x[:, 4] >= HIGH).sum()) for x in th]}
    (u, _), (o, _) = arms[0], arms[1]
    last = lambda name, c: V[name][0][V[name][0][:, 0] >= V[name][1] * 2 / 3][:, c]
    for key, c, sign in (("D1_from_landing", 1, 1), ("D1_summit", 2, -1)):
        a, b = last(u, c), last(o, c)
        if len(a) and len(b):
            d = np.array([sign * (np.median(a[rng.integers(0, len(a), len(a))]) - np.median(b[rng.integers(0, len(b), len(b))])) for _ in range(2000)])
            res[key] = {"last_third_median": [round(float(np.median(a))), round(float(np.median(b)))], "improvement_ci90": [round(float(np.quantile(d, q_))) for q_ in (0.05, 0.95)],
                        "pass": bool(np.quantile(d, 0.05) > 0)}
    return res


def slope(y):
    x = np.arange(len(y)) - (len(y) - 1) / 2
    return float((x * (y - y.mean())).sum() / (x ** 2).sum())


def boot(E, f, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = E.shape[1]
    return np.array([f(E[:, rng.integers(0, m, m)]) for _ in range(n)])


def fisher_greater(a, n1, b, n2):
    tot, k = a + b, n1 + n2
    den = math.comb(k, tot)
    return sum(math.comb(n1, x) * math.comb(n2, tot - x) for x in range(a, min(n1, tot) + 1)) / den


def reads(watch, arm):
    rows = [json.loads(x) for x in open(Path(watch) / "watch.jsonl")] if (Path(watch) / "watch.jsonl").exists() else []
    return sorted([r for r in rows if r["arm"] == arm and r.get("rc") == 0], key=lambda r: r["updates"])


def main():
    ap = argparse.ArgumentParser(description="evaluation only: does the learning curve keep rising (K1, training course entries per block from telemetry) and do frozen reads beat the comparison arm (K2)")
    ap.add_argument("--arms", required=True, help="name=run,name=run; the first is tested against the second")
    ap.add_argument("--watch", required=True)
    ap.add_argument("--base", type=int, default=26, help="regression line: course entries before a first death over the last four reads, of 192")
    ap.add_argument("--bin", type=int, default=6000)
    ap.add_argument("--depth", type=int, default=0, help="1: also course depth per training visit (furthest from the entry, closest to the post, climb), by thirds, and D1 (first arm's last-third median furthest distance above the second's)")
    a = ap.parse_args()
    arms = [x.split("=") for x in a.arms.split(",")]
    out, E = {}, {}
    for name, run in arms:
        bob, room, S = entries(run, a.bin)
        E[name] = bob
        nb = len(bob)
        sl = boot(bob, lambda e: slope(e.sum(1)))
        out[name] = {"blocks": nb, "course_entries_by_block": bob.sum(1).tolist(), "room_entries_by_block": room.sum(1).tolist(),
                     "course_slope_per_block": round(slope(bob.sum(1)), 3), "course_slope_ci90": [round(float(np.quantile(sl, q)), 3) for q in (0.05, 0.95)],
                     "room_slope_per_block": round(slope(room.sum(1)), 3)}
        R = reads(a.watch, name)
        last = R[-4:]
        out[name] |= {"reads": len(R), "frozen_course_by_read": [r["BoB_before_death"] for r in R], "frozen_castle_by_read": [r["castle_before_death"] for r in R],
                      "frozen_room_by_read": [r["painting room_before_death"] for r in R], "frozen_deaths_by_read": [r["deaths"] for r in R],
                      "frozen_castle_seconds_by_read": [r["castle_seconds_median"] for r in R],
                      "last4_course": sum(r["BoB_before_death"] for r in last), "last4_bodies": sum(r["bodies"] for r in last)}
    (u, _), (o, _) = arms[0], arms[1]
    m = min(len(E[u]), len(E[o]))
    third = m - max(1, m // 3)
    eu, eo = E[u][third:m], E[o][third:m]
    rng = np.random.default_rng(1)
    diff = np.array([eu[:, rng.integers(0, eu.shape[1], eu.shape[1])].sum() - eo[:, rng.integers(0, eo.shape[1], eo.shape[1])].sum() for _ in range(2000)])
    k1a = out[u]["course_slope_ci90"][0] > 0
    k1b = float(np.quantile(diff, 0.05)) > 0
    p = fisher_greater(out[u]["last4_course"], out[u]["last4_bodies"], out[o]["last4_course"], out[o]["last4_bodies"]) if out[u]["last4_bodies"] and out[o]["last4_bodies"] else None
    k2 = out[u]["last4_bodies"] >= 192 and out[u]["last4_course"] >= a.base and p is not None and p < 0.05
    out["K1"] = {"slope_ci_above_0": k1a, "last_third_blocks": [third, m], "last_third_course": [int(eu.sum()), int(eo.sum())],
                 "diff_ci90": [round(float(np.quantile(diff, q)), 1) for q in (0.05, 0.95)], "diff_ci_above_0": k1b, "pass": k1a and k1b}
    out["K2"] = {"last4": [out[u]["last4_course"], out[o]["last4_course"]], "bodies": [out[u]["last4_bodies"], out[o]["last4_bodies"]], "base": a.base,
                 "fisher_one_sided_p": round(p, 5) if p is not None else None, "pass": bool(k2)}
    out["pass"] = out["K1"]["pass"] and out["K2"]["pass"]
    if a.depth:
        out["depth"] = depth(arms, np.random.default_rng(2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
