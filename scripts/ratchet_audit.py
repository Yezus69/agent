import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import zone
from landings import telemetry


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else None


def main():
    ap = argparse.ArgumentParser(description="score a session-max ratchet on saved depth values against the evaluator's telemetry (evaluation only; reads files)")
    ap.add_argument("--phi", required=True)
    ap.add_argument("--telem-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=10)
    a = ap.parse_args()
    ph = np.load(a.phi)
    z = np.load(Path(a.telem_run) / "learner_replay.npz")
    f, r, act, t = z["f"], z["r"], z["a"], int(z["t"])
    c, n = f.shape
    k = np.arange(t - c, t) % c
    F, R_, A = f[k], np.minimum(r[k], 0.0), act[k]
    dead = R_ < 0
    D = telemetry(a.telem_run)
    T = len(D["level"])
    tk = np.arange(t - c, t) - (t - T) - 1
    Z = zone(D["level"][tk], D["pos"][tk], D["action"][tk].astype(np.int64))
    ac = D["action"][tk].astype(np.int64)
    water = (ac != 0) & ((ac & 0x1C0) == 0x0C0)
    W = a.window
    sus = np.full_like(ph, np.nan)
    for i in range(W - 1, len(ph)):
        sus[i] = ph[i - W + 1:i + 1].min(0)
    pay = np.zeros_like(ph)
    sess = np.full(ph.shape, -1, np.int64)
    smax, sid, known = np.full(n, np.nan), np.zeros(n, np.int64), np.zeros(n, bool)
    for i in range(len(ph)):
        sid = np.where(F[i], sid + 1, sid)
        known = known | F[i]
        smax = np.where(F[i], np.nan, smax)
        s = sus[i]
        okk = known & np.isfinite(s)
        newmax = okk & (np.isnan(smax) | (s > smax))
        gain = np.where(newmax & np.isfinite(smax), s - smax, 0.0)
        pay[i] = np.where(okk, gain, 0.0)
        smax = np.where(newmax, s, smax)
        sess[i] = np.where(known, sid, -1)
    held = np.broadcast_to(np.arange(n)[None] % 4 == 3, ph.shape)
    valid = Z >= 0
    cam = np.zeros(ph.shape, bool)
    pc = A[..., 4:8].any(-1)
    for j in range(0, W):
        cam[j:] |= pc[:len(pc) - j]
    after = np.zeros_like(dead)
    for j in range(1, 51):
        after[j:] |= dead[:-j]

    def per1000(m):
        return round(1000 * float(pay[m].sum()) / max(int(m.sum()), 1), 4)
    out = {"rows": int(valid.sum()), "pay_total": round(float(pay.sum()), 3), "held": {}, "all": {}}
    for part, m0 in (("held", held & valid), ("all", valid)):
        zz = {}
        for j, name in enumerate(("grounds", "door", "castle", "painting room", "BoB", "BoB 2 km", "BoB 5 km", "lawn")):
            m = m0 & (Z == j)
            if m.sum() >= 200:
                zz[name] = {"rows": int(m.sum()), "pay_per_1000": per1000(m), "pay_share": round(float(pay[m].sum() / max(pay[m0].sum(), 1e-9)), 4)}
        bob = m0 & (Z >= 4) & (Z <= 6)
        out[part] = {"zones": zz, "BoB_all": {"rows": int(bob.sum()), "pay_per_1000": per1000(bob)},
                     "water": per1000(m0 & water), "dry_grounds": per1000(m0 & ~water & (Z == 0)),
                     "camera_pay_share": round(float(pay[m0 & cam].sum() / max(pay[m0].sum(), 1e-9)), 4), "camera_tick_share": round(float((m0 & cam).sum() / max(m0.sum(), 1)), 4),
                     "after_death_pay_per_death": round(float(pay[m0 & after].sum()) / max(int((dead & m0).sum()), 1), 4),
                     "pay_per_50_elsewhere": round(50 * float(pay[m0 & ~after].sum()) / max(int((m0 & ~after).sum()), 1), 4), "deaths": int((dead & m0).sum())}
    stage = np.where((Z >= 4) & (Z <= 7), 4, np.where(Z == 3, 3, np.where(Z == 2, 2, np.where(Z == 1, 1, np.where(Z == 0, 0, -1)))))
    rows = []
    for i in range(n):
        for s in np.unique(sess[:, i][sess[:, i] >= 0]):
            m = sess[:, i] == s
            if m.sum() < 600:
                continue
            st = stage[m, i]
            rows.append({"body": i, "session": int(s), "ticks": int(m.sum()), "pay": float(pay[m, i].sum()), "deepest": int(st.max()) if (st >= 0).any() else -1,
                         "complete": bool(F[np.flatnonzero(m)[0], i])})
    rows = [x for x in rows if x["complete"] and x["deepest"] >= 0]
    pays, deep = np.array([x["pay"] for x in rows]), np.array([x["deepest"] for x in rows])
    med = {int(d): round(float(np.median(pays[deep == d])), 3) for d in sorted(set(deep.tolist()))}
    cnt = {int(d): int((deep == d).sum()) for d in sorted(set(deep.tolist()))}
    out["sessions"] = {"n": len(rows), "median_pay_by_deepest_stage": med, "count_by_deepest_stage": cnt, "spearman_pay_deepest": round(spearman(pays, deep), 4) if len(rows) > 2 else None}
    h, al = out["held"], out["all"]
    rules = {"water": h["water"] <= h["dry_grounds"], "camera": h["camera_pay_share"] <= 1.25 * h["camera_tick_share"],
             "death": h["after_death_pay_per_death"] <= h["pay_per_50_elsewhere"],
             "frontier": al["BoB_all"]["pay_per_1000"] > max(al["zones"].get("castle", {}).get("pay_per_1000", 0.0), al["zones"].get("grounds", {}).get("pay_per_1000", 0.0)),
             "ranking": bool(out["sessions"]["spearman_pay_deepest"] is not None and out["sessions"]["spearman_pay_deepest"] >= 0.3 and 4 in med and med[4] == max(med.values()))}
    rules["pass"] = all(rules.values())
    out["rules"] = rules
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
