import argparse
import json
from pathlib import Path

import numpy as np

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")


def corr(u, v):
    return float(np.corrcoef(u, v)[0, 1]) if len(u) > 2 and np.std(u) > 0 and np.std(v) > 0 else 0.0


def boot(f, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.array([f(rng.integers(n, size=n)) for _ in range(B)])
    return [round(float(np.quantile(vals, q)), 4) for q in (0.025, 0.975)]


def kl(p0, b0, p1, b1):
    st = (p1 * (np.log(p1) - np.log(p0))).sum(-1)
    bt = (b1 * (np.log(b1) - np.log(b0)) + (1 - b1) * (np.log(1 - b1) - np.log(1 - b0))).sum(-1)
    return st + bt


def main():
    ap = argparse.ArgumentParser(description="reads credit_offline.py arms: alignment of held-out decision changes with their 1-s height gain (telemetry, evaluation only)")
    ap.add_argument("--arms", required=True, help="name=dir,...")
    ap.add_argument("--at", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = dict(x.split("=") for x in a.arms.split(","))
    res, deltas = {}, {}
    for name, d in arms.items():
        d = Path(d)
        picks = json.load(open(d / "picks.json"))
        p0, p1 = np.load(d / "probe_0.npz"), np.load(d / f"probe_{a.at}.npz")
        r = {}
        for z in ("route", "hill", "castle"):
            if f"{z}_logp" not in p0:
                continue
            dy = np.array([v[2] for v in picks[z]])
            dl = p1[f"{z}_logp"] - p0[f"{z}_logp"]
            ex = dy - dy.mean()
            kz = kl(p0[f"{z}_stick"], p0[f"{z}_buttons"], p1[f"{z}_stick"], p1[f"{z}_buttons"])
            r[z] = {"n": int(len(dl)), "align": round(corr(dl, ex), 4), "align_ci95": boot(lambda i: corr(dl[i], ex[i]), len(dl)), "dlogp_mean": round(float(dl.mean()), 4),
                    "kl_mean": round(float(kz.mean()), 5), "ent0": round(float(p0[f"{z}_ent"].mean()), 4), "ent1": round(float(p1[f"{z}_ent"].mean()), 4),
                    "buttons0": dict(zip(BUTTONS, p0[f"{z}_buttons"].mean(0).round(4).tolist())), "buttons1": dict(zip(BUTTONS, p1[f"{z}_buttons"].mean(0).round(4).tolist())),
                    "up_share_gain": round(float(dl[dy > 50].mean() - dl[dy <= 50].mean()), 4) if (dy > 50).any() and (dy <= 50).any() else None}
            deltas[(name, z)] = (dl, ex)
        res[name] = r
    if "pawr" in arms:
        res["contrast"] = {}
        for other in [x for x in arms if x != "pawr"]:
            dl, ex = deltas[("pawr", "route")]
            do, eo = deltas[(other, "route")]
            n = min(len(dl), len(do))
            res["contrast"][f"pawr_minus_{other}_route"] = {"diff": round(corr(dl, ex) - corr(do, eo), 4),
                                                           "ci95": boot(lambda i: corr(dl[i], ex[i]) - corr(do[i], eo[i]), n)}
            res["contrast"][f"castle_kl_ratio_pawr_over_{other}"] = round(res["pawr"]["castle"]["kl_mean"] / max(res[other]["castle"]["kl_mean"], 1e-9), 3)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
