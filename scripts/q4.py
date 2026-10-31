import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keeps import fisher_greater, slope
from ladder import HIGH, bob
from landings import telemetry


def reads(watch, arm=None):
    p = Path(watch) / "watch.jsonl"
    R = [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []
    return sorted([r for r in R if r.get("rc") == 0 and (arm is None or r["arm"] == arm)], key=lambda r: (r["arm"], r["updates"]))


def bodies(watch, r, key="high"):
    run = Path(watch) / f"read_{r['arm']}_u{r['updates']}"
    run = run if (run / "telem").exists() else Path(str(run) + "_retry")
    return [x is not None and x[key] is not None and x[key] >= HIGH for x in bob(telemetry(run))]


def arm(watch, name, last=4, primary="high"):
    R = reads(watch, name)
    E = {k: [bodies(watch, r, k) for r in R] for k in ("high", "mount")}
    for k in E:
        for r, e in zip(R, E[k], strict=True):
            r[f"{k}_1600_before_death"], row = sum(e), r.get(f"{k}_1600_before_death")
            if row is not None and row != sum(e):
                raise SystemExit(f"read {r['arm']} u{r['updates']}: watch row {k} {row} vs telemetry {sum(e)}")
    tail = R[-last:]
    keys = ("high_1600_before_death", "mount_1600_before_death", "BoB_before_death", "castle_before_death", "painting room_before_death", "deaths")
    out = {"reads": len(R), "updates": [r["updates"] for r in R], **{f"{k}_by_read": [r.get(k) for r in R] for k in keys},
           **{f"{k}_by_read": [r["bob"].get(k) for r in R] for k in ("high_median", "high_max", "summit_median", "bodies_summit_5000", "post_min")},
           "last": {k: sum(r.get(k, 0) for r in tail) for k in keys} | {"bodies": sum(r["bodies"] for r in tail)}}
    return out, np.array(E[primary], float)


def main():
    ap = argparse.ArgumentParser(description="evaluation only: Q4's exit test on frozen reads - bodies above y 1,600 after the landing before a first death, learn vs frozen and control, slope, no-regression")
    ap.add_argument("--watch", required=True, help="C1's watcher directory (arms learn and control)")
    ap.add_argument("--frozen", required=True, help="the frozen copy's watcher directory (Q4-C0-reads: every read in it is q4_parent)")
    ap.add_argument("--learn", default="learn")
    ap.add_argument("--control", default="control")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min", type=int, default=8, help="the card's least count of learn's primary on the last four reads (C1 8, C2 9)")
    ap.add_argument("--primary", choices=("high", "mount"), default="high", help="high: Q4 as ratified (above y 1,600 anywhere in the course); mount: above y 1,600 within 5,000 of the summit plateau")
    a = ap.parse_args()
    L, E = arm(a.watch, a.learn, primary=a.primary)
    C, _ = arm(a.watch, a.control)
    F, _ = arm(a.frozen, None, last=10 ** 6)
    p = f"{a.primary}_1600_before_death"
    lp, cp, fp = L["last"][p], C["last"][p], F["last"][p]
    n, nc, nf = L["last"]["bodies"], C["last"]["bodies"], F["last"]["bodies"]
    rng = np.random.default_rng(0)
    sl = np.array([slope(E[:, rng.integers(0, E.shape[1], E.shape[1])].sum(1)) for _ in range(a.boot)]) if len(E) > 2 else np.zeros(1)
    reg = {k: fisher_greater(F["last"][k], nf, L["last"][k], n) for k in ("BoB_before_death", "castle_before_death")}
    t = {"learn_last4": [lp, n], "control_last4": [cp, nc], "frozen": [fp, nf], "at_least_min": [a.min, lp >= a.min],
         "p_vs_frozen": round(fisher_greater(lp, n, fp, nf), 5), "p_vs_control": round(fisher_greater(lp, n, cp, nc), 5),
         "slope_per_read": round(slope(E.sum(1)), 4) if len(E) > 2 else None, "slope_ci90": [round(float(np.quantile(sl, q)), 4) for q in (0.05, 0.95)],
         "regression_p": {k: round(v, 5) for k, v in reg.items()}}
    t["pass"] = bool(t["at_least_min"][1] and t["p_vs_frozen"] < 0.05 and t["p_vs_control"] < 0.05 and t["slope_ci90"][0] > 0 and all(v >= 0.05 for v in reg.values()))
    print(json.dumps({"learn": L, "control": C, "frozen": F, "exit": t}, indent=1))


if __name__ == "__main__":
    main()
