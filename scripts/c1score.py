import argparse
import json
import math
from pathlib import Path

import numpy as np

import senses
from ladder import score as ladder

HZ = 10.0


def fisher(a, n1, c, n2):
    K, N = a + c, n1 + n2
    pmf = lambda x: math.comb(K, x) * math.comb(N - K, n1 - x) / math.comb(N, n1)
    return float(sum(pmf(x) for x in range(a, min(K, n1) + 1)))


def perm(x, y, B=20000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng, z, d = np.random.default_rng(seed), np.r_[x, y], x.mean() - y.mean()
    hits = sum((lambda p: z[p[:len(x)]].mean() - z[p[len(x):]].mean())(rng.permutation(len(z))) >= d for _ in range(B))
    return (hits + 1) / (B + 1)


def own(runs, c):
    out = []
    for run in runs:
        n, count, tick, flag, tok, dark = senses.store(Path(run) / "store")
        for i in range(n):
            ev, lives, _ = senses.own(count, flag, tok, i, c, None, dark)
            per = [sum(1 for x in ev if x.get("paid") and x.get("life") == lf) for lf in lives]
            out.append(float(np.mean(per)) if per else 0.0)
    return out


def arm(runs, frontier, c):
    s, L = ladder([str(r) for r in runs], hours="wall")
    reach = [any(x["deepest"] >= frontier for x in b) for b in L]
    life = {k: [sum(x["deepest"] >= frontier for b in L for x in b if x["kind"] == k), sum(x["kind"] == k for b in L for x in b)] for k in ("power-on", "respawn")}
    dm = []
    for b in L:
        d, m = 0, 0.0
        for x in b:
            if frontier in x["first"]:
                m += x["first"][frontier] / HZ / 60
                break
            m += (x["end"] - x["start"]) / HZ / 60
            d += x["why"] == "death"
        dm.append((d, m))
    return {"summary": s, "reach": reach, "life": life, "deaths_minutes": dm, "arrivals_per_life": own(runs, c)}


def ratio(a, b, B=4000, seed=1):
    a, b, rng = np.asarray(a, float), np.asarray(b, float), np.random.default_rng(seed)
    rate = lambda x: x[:, 0].sum() / max(x[:, 1].sum(), 1e-9)
    r = [rate(a[rng.integers(0, len(a), len(a))]) / max(rate(b[rng.integers(0, len(b), len(b))]), 1e-9) for _ in range(B)]
    return round(rate(a) / max(rate(b), 1e-9), 4), [round(float(np.percentile(r, 5)), 4), round(float(np.percentile(r, 95)), 4)]


def main():
    ap = argparse.ArgumentParser(description="Q2 C1's pre-registered verdict (lab/QUESTION.md, 'The primary and the evaluator'; telemetry for evaluation only)")
    ap.add_argument("--learn", nargs="+", required=True)
    ap.add_argument("--control", nargs="+", required=True)
    ap.add_argument("--frozen", nargs="+", required=True)
    ap.add_argument("--frontier", type=int, default=3, help="ladder stage: 3 = the painting room (R045)")
    ap.add_argument("--c", type=float, default=0.1252)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = {k: arm(getattr(a, k), a.frontier, a.c) for k in ("learn", "control", "frozen")}
    hits = {k: (int(sum(v["reach"])), len(v["reach"])) for k, v in A.items()}
    p = {k: fisher(*hits["learn"], *hits[k]) for k in ("control", "frozen")}
    rate = {k: {c: round(x[0] / max(x[1], 1), 4) for c, x in v["life"].items()} for k, v in A.items()}
    per_life = all(rate["learn"][c] > rate["frozen"][c] for c in ("power-on", "respawn"))
    dr, ci = ratio(A["learn"]["deaths_minutes"], A["frozen"]["deaths_minutes"])
    arr = {k: round(float(np.mean(v["arrivals_per_life"])), 4) for k, v in A.items()}
    parr = {k: perm(A["learn"]["arrivals_per_life"], A[k]["arrivals_per_life"]) for k in ("control", "frozen")}
    primary = all(x < 0.05 for x in p.values()) and per_life and not ci[0] > 1
    out = {"frontier": a.frontier, "reach": hits, "fisher_one_sided": {k: round(v, 5) for k, v in p.items()}, "per_life_rate": rate, "per_life_rule": per_life,
           "deaths_per_min_before_frontier_ratio_learn_over_frozen": dr, "ci90": ci, "deaths_rule": not ci[0] > 1, "primary_pass": primary,
           "distinct_paid_arrivals_per_life": arr, "permutation_p_learn_greater": {k: round(v, 5) for k, v in parr.items()},
           "b1": primary and all(v < 0.05 for v in parr.values()), "ladder": {k: v["summary"] for k, v in A.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "ladder"}))


if __name__ == "__main__":
    main()
