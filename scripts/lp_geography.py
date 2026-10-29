import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import stage
from landings import telemetry

ZONES = ("grounds", "door", "castle", "painting room", "BoB", "lawn", "other")


def main():
    ap = argparse.ArgumentParser(description="where a live run's written-back learning-progress rewards landed, by the evaluator's telemetry (evaluation only; reads files)")
    ap.add_argument("run", help="an arm directory holding learner_replay.npz, telem/ and log.jsonl")
    a = ap.parse_args()
    run = Path(a.run)
    z = np.load(run / "learner_replay.npz")
    r, f, act, tR = z["r"], z["f"], z["a"], int(z["t"])
    c, n = f.shape
    D = telemetry(run)
    T = len(D["level"])
    ticks0 = tR - T
    rows = np.arange(max(tR - c, ticks0 + 1), tR)
    tk = rows - ticks0 - 1
    s = rows % c
    rr, aa = r[s], act[s]
    lv, pos, ac = D["level"][tk], D["pos"][tk], D["action"][tk].astype(np.int64)
    valid = (ac != 0) & (np.abs(pos).sum(-1) > 0)
    st = stage(lv, pos)
    zone = np.where(lv == 9, np.where(st == 5, 5, 4), np.where(lv == 6, np.where(st == 3, 3, 2), np.where(lv == 16, np.where(st == 1, 1, 0), 6)))
    zone = np.where(valid, zone, -1)
    water = valid & ((ac & 0x1C0) == 0x0C0)
    obj = valid & (((ac & 0x1C0) == 0x180) | ((ac & 0x1FF) == 0x03C) | ((ac & 0x1C0) == 0x100))
    lp = np.where((rr > 0) & (rr < 0.05), rr, 0.0)
    third = np.minimum(2, 3 * (rows - rows[0]) // max(1, len(rows)))[:, None] * np.ones((1, n), int)
    out = {"rows": int(len(rows)), "bodies": int(n), "lp_rows": int((lp > 0).sum()), "lp_sum": round(float(lp.sum()), 3), "zones": {}}
    for name, m in ({zn: zone == j for j, zn in enumerate(ZONES)} | {"water": water, "dry": valid & ~water, "object_dialog": obj, "all": valid}).items():
        out["zones"][name] = {"tick_share": round(float(m.sum() / max(valid.sum(), 1)), 4), "lp_per_1000_ticks": round(1000 * float(lp[m].sum()) / max(int(m.sum()), 1), 4),
                              "by_third": [round(1000 * float(lp[m & (third == k)].sum()) / max(int((m & (third == k)).sum()), 1), 4) for k in range(3)]}
    cam = aa[..., 4:8].any(-1) & valid
    out["camera_tick_lp_per_1000"] = round(1000 * float(lp[cam].sum()) / max(int(cam.sum()), 1), 4)
    dead = rr <= -0.5
    near = np.zeros_like(dead)
    for k in range(0, 51):
        near[:len(near) - k] |= dead[k:]
    out["before_death_50_ticks"] = {"tick_share": round(float(near.mean()), 4), "lp_per_1000_ticks": round(1000 * float(lp[near].sum()) / max(int(near.sum()), 1), 4),
                                    "elsewhere_lp_per_1000_ticks": round(1000 * float(lp[~near].sum()) / max(int((~near).sum()), 1), 4), "deaths": int(dead.sum())}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
