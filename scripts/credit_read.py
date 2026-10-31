import argparse
import json
from pathlib import Path

import numpy as np

from credit_offline import row_off, telem_chunks

from couch.agent.land import auc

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
    ap.add_argument("--run", default="", help="with --horizon: the replay's run, whose telemetry gives each pick's height change over --horizon ticks (evaluation only)")
    ap.add_argument("--horizon", type=int, default=0, help="score by the height change over this many ticks instead of the 1-s change stored with the picks")
    a = ap.parse_args()
    arms = dict(x.split("=") for x in a.arms.split(","))
    tel = None
    if a.horizon:
        off = row_off(a.run)
        k0, lv, pos, _, _ = telem_chunks(a.run)

        def tel(r, b):
            j = r - off - 1 - k0
            seg = pos[j:j + a.horizon + 1, b]
            ok = j + a.horizon < len(lv) and (lv[j:j + a.horizon + 1, b] == lv[j, b]).all() and np.linalg.norm(np.diff(seg, axis=0), axis=1).max() < 500
            return float(seg[-1, 1] - seg[0, 1]) if ok else np.nan
    res, deltas = {}, {}
    for name, d in arms.items():
        d = Path(d)
        picks = json.load(open(d / "picks.json"))
        p0, p1 = np.load(d / "probe_0.npz"), np.load(d / f"probe_{a.at}.npz")
        r = {}
        for z in ("route", "hill", "castle"):
            if f"{z}_logp" not in p0:
                continue
            dy = np.array([tel(int(v[0]), int(v[1])) for v in picks[z]]) if tel else np.array([v[2] for v in picks[z]])
            keep = np.isfinite(dy)
            dl, dy = (p1[f"{z}_logp"] - p0[f"{z}_logp"])[keep], dy[keep]
            ex = dy - dy.mean()
            kz = kl(p0[f"{z}_stick"], p0[f"{z}_buttons"], p1[f"{z}_stick"], p1[f"{z}_buttons"])[keep]
            r[z] = {"n": int(len(dl)), "align": round(corr(dl, ex), 4), "align_ci95": boot(lambda i: corr(dl[i], ex[i]), len(dl)), "dlogp_mean": round(float(dl.mean()), 4),
                    "kl_mean": round(float(kz.mean()), 5), "ent0": round(float(p0[f"{z}_ent"].mean()), 4), "ent1": round(float(p1[f"{z}_ent"].mean()), 4),
                    "buttons0": dict(zip(BUTTONS, p0[f"{z}_buttons"].mean(0).round(4).tolist())), "buttons1": dict(zip(BUTTONS, p1[f"{z}_buttons"].mean(0).round(4).tolist())),
                    "up_share_gain": round(float(dl[dy > 50].mean() - dl[dy <= 50].mean()), 4) if (dy > 50).any() and (dy <= 50).any() else None}
            deltas[(name, z)] = (dl, ex)
        if "prehit_logp" in p0 and "calm_logp" in p0:
            dh, dc = p1["prehit_logp"] - p0["prehit_logp"], p1["calm_logp"] - p0["calm_logp"]
            units = np.array([v[2] for v in picks["prehit"]])
            n = min(len(dh), len(dc))
            r["hits"] = {"prehit": int(len(dh)), "calm": int(len(dc)), "dlogp_prehit": round(float(dh.mean()), 4), "dlogp_calm": round(float(dc.mean()), 4),
                         "aversion": round(float(dh.mean() - dc.mean()), 4), "aversion_ci95": boot(lambda i: float(dh[i].mean() - dc[i].mean()), n),
                         "align_units": round(corr(np.r_[dh, dc], -np.r_[units, np.zeros(len(dc))]), 4),
                         "buttons_prehit0": dict(zip(BUTTONS, p0["prehit_buttons"].mean(0).round(4).tolist())), "buttons_prehit1": dict(zip(BUTTONS, p1["prehit_buttons"].mean(0).round(4).tolist()))}
            for hd in ("value", "pot", "danger"):
                if f"prehit_{hd}" in p1:
                    g0, g1 = p0[f"prehit_{hd}"].mean() - p0[f"calm_{hd}"].mean(), p1[f"prehit_{hd}"].mean() - p1[f"calm_{hd}"].mean()
                    r["hits"][f"{hd}_prehit_minus_calm"] = [round(float(g0), 4), round(float(g1), 4)]
                    r["hits"][f"{hd}_auc_calm_over_prehit"] = [auc(np.r_[p0[f"calm_{hd}"], p0[f"prehit_{hd}"]], np.r_[np.ones(len(p0[f"calm_{hd}"]), bool), np.zeros(len(p0[f"prehit_{hd}"]), bool)]),
                                                               auc(np.r_[p1[f"calm_{hd}"], p1[f"prehit_{hd}"]], np.r_[np.ones(len(p1[f"calm_{hd}"]), bool), np.zeros(len(p1[f"prehit_{hd}"]), bool)])]
            deltas[(name, "hits")] = (dh, dc)
        res[name] = r
    res["contrast"] = {}
    ctl = [x for x in arms if x == "base" or x.startswith("shuffled")]
    for arm in [x for x in arms if x not in ctl]:
        for other in ctl:
            dl, ex = deltas[(arm, "route")]
            do, eo = deltas[(other, "route")]
            n = min(len(dl), len(do))
            res["contrast"][f"{arm}_minus_{other}_route"] = {"diff": round(corr(dl, ex) - corr(do, eo), 4), "ci95": boot(lambda i: corr(dl[i], ex[i]) - corr(do[i], eo[i]), n)}
            res["contrast"][f"castle_kl_ratio_{arm}_over_{other}"] = round(res[arm]["castle"]["kl_mean"] / max(res[other]["castle"]["kl_mean"], 1e-9), 3)
            if (arm, "hits") in deltas and (other, "hits") in deltas:
                (ah, ac), (oh, oc) = deltas[(arm, "hits")], deltas[(other, "hits")]
                m = min(len(ah), len(ac))
                res["contrast"][f"{arm}_minus_{other}_aversion"] = {"diff": round(float((ah.mean() - ac.mean()) - (oh.mean() - oc.mean())), 4),
                                                                   "ci95": boot(lambda i: float((ah[i].mean() - ac[i].mean()) - (oh[i].mean() - oc[i].mean())), m)}
        b0, b1 = sum(res[arm]["route"]["buttons0"].values()), sum(res[arm]["route"]["buttons1"].values())
        res["contrast"][f"{arm}_route_button_sum"] = [round(b0, 4), round(b1, 4), round(b1 / max(b0, 1e-9), 3)]
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
