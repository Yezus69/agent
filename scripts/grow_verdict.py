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
    ap = argparse.ArgumentParser(description="G1-run's pre-registered verdict from the frozen reads (evaluation-only telemetry)")
    ap.add_argument("run")
    ap.add_argument("--seeds", default="9001,9002,9003,9004")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    arms = {k: pooled(a.run, seeds, k) for k in ("habit", "learn", "control")}
    out = {"arms": arms}
    L, H, C = arms["learn"], arms["habit"], arms["control"]
    if L and H and C:
        n = lambda x: x.get("bodies", 0)
        out["primary"] = {k: f"{v.get('bodies_within_300', 0)}/{n(v)}" for k, v in arms.items()}
        out["p_learn_vs_habit"] = one_sided(L["bodies_within_300"], n(L), H["bodies_within_300"], n(H))
        out["p_learn_vs_control"] = one_sided(L["bodies_within_300"], n(L), C["bodies_within_300"], n(C))
        out["castle_ratio_learn_vs_habit"] = round(L.get("castle_before_death", 0) / max(H.get("castle_before_death", 1), 1), 3)
        out["verdict_primary"] = out["p_learn_vs_habit"] < 0.05 and out["p_learn_vs_control"] < 0.05 and out["castle_ratio_learn_vs_habit"] >= 0.85
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
