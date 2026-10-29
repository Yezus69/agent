import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import stage
from landings import telemetry

ZONES = ("grounds", "door", "castle", "painting room", "BoB", "lawn", "other")


def pays(run):
    fs = sorted(glob.glob(str(Path(run) / "pays" / "p*.npz")))
    if not fs:
        return None
    zs = [np.load(f) for f in fs]
    return {k: np.concatenate([z[k] for z in zs]) for k in ("tick", "body", "pay", "count")}


def audit(run, last_min=0.0):
    D, P = telemetry(run), pays(run)
    if D is None or P is None:
        return {"run": str(run), "pays": 0}
    T, n = D["level"].shape
    lo = max(0, T - int(last_min * 60 * 10 * 32 / n)) if last_min else 0
    lv, pos, ac = D["level"][lo:], D["pos"][lo:], D["action"][lo:].astype(np.int64)
    valid = (ac != 0) & (np.abs(pos).sum(-1) > 0)
    st = stage(lv, pos)
    zone = np.where(lv == 9, np.where(st == 5, 5, 4), np.where(lv == 6, np.where(st == 3, 3, 2), np.where(lv == 16, np.where(st == 1, 1, 0), 6)))
    zone = np.where(valid, zone, -1)
    water = valid & (lv == 16) & ((ac & 0x1C0) == 0x0C0)
    k = (P["tick"] >= lo) & (P["tick"] < T)
    t, b, v = P["tick"][k] - lo, P["body"][k].astype(int), P["pay"][k]
    pz, pw = zone[t, b], water[t, b]
    out = {"run": str(run), "ticks": int(T - lo), "pays": int(len(v)), "pay_sum": round(float(v.sum()), 3),
           "water": {"tick_share": round(float(water.sum() / max(valid.sum(), 1)), 4), "pay_sum_share": round(float(v[pw].sum() / max(v[pz >= 0].sum(), 1e-9)), 4)}, "zones": {}}
    for j, name in enumerate(ZONES):
        m = zone == j
        out["zones"][name] = {"tick_share": round(float(m.sum() / max(valid.sum(), 1)), 4), "pays": int((pz == j).sum()),
                              "pay_per_1000_ticks": round(1000 * float(v[pz == j].sum()) / max(int(m.sum()), 1), 3)}
    return out


def main():
    ap = argparse.ArgumentParser(description="where the place drive paid in a live run, by the evaluator's telemetry (evaluation only; reads files, never reaches the agent)")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--last-min", type=float, default=0.0, help="only the last this many wall minutes (approximate, from ticks)")
    a = ap.parse_args()
    for r in a.runs:
        print(json.dumps(audit(r, a.last_min)))


if __name__ == "__main__":
    main()
