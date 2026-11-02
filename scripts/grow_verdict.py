import argparse
import json
import sys
from pathlib import Path

from math import comb

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pooled(run, seeds, arm):
    tot = {}
    for s in seeds:
        p = Path(run) / f"watch_s{s}" / "grow_read.json"
        if not p.exists():
            continue
        rows = json.load(open(p))
        keys = sorted([k for k in rows if k.startswith(f"read_{arm}_u")], key=lambda k: int(k.rsplit("_u", 1)[1].removesuffix("_retry")))
        if not keys:
            continue
        r = rows[keys[-1]]
        for k, v in r.items():
            if isinstance(v, (int, float)) and v is not None:
                tot[k] = tot.get(k, 0) + v
        tot["reads"] = tot.get("reads", 0) + 1
    return tot


def one_sided(a, n_a, b, n_b):
    k, n = a + b, n_a + n_b
    return sum(comb(n_a, x) * comb(n_b, k - x) for x in range(a, min(n_a, k) + 1)) / comb(n, k)


def main():
    ap = argparse.ArgumentParser(description="a pre-registered verdict from frozen reads (evaluation-only telemetry): the learn arm against every other arm")
    ap.add_argument("run")
    ap.add_argument("--seeds", default="9001,9002,9003,9004")
    ap.add_argument("--learn", default="learn")
    ap.add_argument("--against", default="habit,control", help="arms the learn arm must beat on the primary")
    ap.add_argument("--base", default="habit", help="the arm whose castle-before-first-death the learn arm must keep (0.85 of it)")
    ap.add_argument("--primary", default="bodies_frontier")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    names = [a.learn] + [x for x in a.against.split(",") if x]
    arms = {k: pooled(a.run, seeds, k) for k in names}
    out = {"arms": arms}
    L = arms[a.learn]
    if L and all(arms[k] for k in names):
        n = lambda x: x.get("bodies", 0)
        out["primary"] = {k: f"{v.get(a.primary, 0)}/{n(v)}" for k, v in arms.items()}
        for k in names[1:]:
            out[f"p_{a.learn}_vs_{k}"] = one_sided(int(L.get(a.primary, 0)), n(L), int(arms[k].get(a.primary, 0)), n(arms[k]))
        B = arms.get(a.base) or pooled(a.run, seeds, a.base)
        out[f"castle_ratio_{a.learn}_vs_{a.base}"] = round(L.get("castle_before_death", 0) / max(B.get("castle_before_death", 1), 1), 3)
        out["verdict_primary"] = all(out[f"p_{a.learn}_vs_{k}"] < 0.05 for k in names[1:]) and out[f"castle_ratio_{a.learn}_vs_{a.base}"] >= 0.85
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
