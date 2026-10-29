import argparse
import json
import math
from pathlib import Path

KEYS = ("castle_before_death", "painting room_before_death", "BoB_before_death", "deaths")


def minutes(arm):
    pts = []
    for line in open(Path(arm) / "log.jsonl"):
        r = json.loads(line)
        if "tick" in r:
            pts.append((r["updates"], r["minutes"]))
    return pts


def at(pts, u):
    if not pts:
        return None
    best = min(pts, key=lambda p: abs(p[0] - u))
    return round(best[1], 1)


def results(watch_log):
    return [json.loads(x) for x in open(watch_log).read().splitlines() if x.startswith('{"arm"')]


def fisher_greater(a, n, b, m):
    lg = lambda k: math.lgamma(k + 1)
    tot, K = n + m, a + b
    def p(x):
        return math.exp(lg(K) + lg(tot - K) + lg(n) + lg(m) - lg(tot) - lg(x) - lg(K - x) - lg(n - x) - lg(m - K + x))
    return sum(p(x) for x in range(a, min(K, n) + 1) if K - x <= m)


def main():
    ap = argparse.ArgumentParser(description="evaluation only: per-checkpoint frozen reads of squirrel_watch with each checkpoint's training minute")
    ap.add_argument("watch_log")
    ap.add_argument("--arms", required=True, help="name=arm_dir,...")
    ap.add_argument("--from-min", type=float, default=30.0)
    a = ap.parse_args()
    out, R = {}, results(a.watch_log)
    for spec in a.arms.split(","):
        name, d = spec.split("=")
        pts = minutes(d)
        rows = []
        for r in (x for x in R if x["arm"] == name and x.get("rc") == 0):
            rows.append({"u": r["updates"], "min": at(pts, r["updates"]), **{k: r.get(k) for k in KEYS}, "bob_far_median": r.get("bob", {}).get("far_median"),
                         "bob_climb_max": r.get("bob", {}).get("climb_max"), "bodies": r["bodies"]})
        rows.sort(key=lambda x: x["u"])
        late = [x for x in rows if x["min"] is not None and x["min"] >= a.from_min]
        last4 = rows[-4:]
        out[name] = {"reads": rows, "late": {"reads": len(late), "bob": sum(x["BoB_before_death"] for x in late), "n": sum(x["bodies"] for x in late)},
                     "last4": {k: sum(x[k] for x in last4) for k in KEYS} | {"n": sum(x["bodies"] for x in last4)}}
    for r in (x for x in R if x["arm"].endswith("_start")):
        out[r["arm"]] = {k: r.get(k) for k in KEYS} | {"bodies": r["bodies"]}
    names = [s.split("=")[0] for s in a.arms.split(",")]
    if len(names) == 2 and all(n in out for n in names):
        x, y = out[names[0]]["late"], out[names[1]]["late"]
        out["test"] = {"ratio": round((x["bob"] / max(1, x["n"])) / max(1e-9, y["bob"] / max(1, y["n"])), 2) if y["bob"] else None,
                       "fisher_one_sided_p": round(fisher_greater(x["bob"], x["n"], y["bob"], y["n"]), 4)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
