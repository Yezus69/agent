"""Sealed probe of dead-reckoned PLANS: for each plan in <run>/reckon_log.jsonl, the true position of the route's
end (the sealed row of the instance that recorded the route, at its arrival step) against the true walk the
planning instance then made. Splits the chain: was the planned point where the route truly ended (the geometry),
and did the walk go toward the planned point in the agent's own odometry (the steering)?

Usage: python scripts/probe_reckon_plans.py <run_dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.odometry import Odometry, wrap  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    run = Path(args.run)
    plans = [r for r in (json.loads(l) for l in (run / "reckon_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()) if "walk" not in r]
    rows = np.load(run / "score_rows.npy")
    step, inst, node = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2].astype(int)
    pos = rows[:, 4:7]
    ox, oz, opsi = rows[:, 10], rows[:, 11], rows[:, 12]
    key = {(int(s), int(i)): k for k, (s, i) in enumerate(zip(step, inst))}
    out = {"geom_same": [], "geom_mirror": [], "steer": [], "dist_ratio": [], "anch": [], "odo_reach": []}
    n_matched = 0
    for p in plans:
        s0, i, rid = p["step"], p["inst"], p["rid"]
        u, v = p["edge"]
        born, L = p["born"], p["len"]
        dep = born - L
        # the instance that recorded the route: localised at u at dep and at v at born
        rec = [j for j in range(8) if key.get((dep, j)) is not None and node[key[(dep, j)]] == u
               and key.get((born, j)) is not None and node[key[(born, j)]] == v]
        a = key.get((s0, i))
        if a is None or len(rec) != 1:
            continue
        j = rec[0]
        backwards = (u == p["target"] and v == p["node"])   # the hop runs the route the other way: its start is the target
        end_true = pos[key[(dep if backwards else born, j)]][[0, 2]]   # where the hop's target truly is (the recorder's position)
        start_true = pos[a][[0, 2]]                         # where the planner truly stands now
        # the planner's true walk over the next 6 steps
        b = key.get((s0 + 6, i))
        if b is None:
            continue
        walk_true = (pos[b] - pos[a])[[0, 2]]
        if np.linalg.norm(walk_true) < 40:
            continue
        # the odometric walk over the same steps, in the camera frame at s0, vs the planned point (r, f)
        dxo, dzo = ox[b] - ox[a], oz[b] - oz[a]
        wo = Odometry.to_camera(dxo, dzo, opsi[a])
        planned = np.array([p["r"], p["f"]])
        if np.hypot(*wo) < 0.3 or np.linalg.norm(planned) < 0.3:
            continue
        n_matched += 1
        out["steer"].append(float(np.dot(wo, planned) / (np.hypot(*wo) * np.linalg.norm(planned))))
        # geometry: the true bearing of the route's end from here, relative to the true walk direction, against the
        # planned bearing relative to the odometric walk direction (both are "target relative to how I moved")
        tv = end_true - start_true
        if np.linalg.norm(tv) < 60:
            continue
        b_true = wrap(np.arctan2(tv[1], tv[0]) - np.arctan2(walk_true[1], walk_true[0]))
        b_pred = wrap(np.arctan2(planned[1], planned[0]) - np.arctan2(wo[1], wo[0]))
        out["geom_same"].append(float(np.cos(b_pred - b_true)))
        out["geom_mirror"].append(float(np.cos(-b_pred - b_true)))
        out["dist_ratio"].append(float(np.linalg.norm(tv) / (p["dist"] * 32.0)))
        out["anch"].append(p["start_sim"] >= 0.95)
        out.setdefault("back", []).append(backwards)
    print(f"plans {len(plans)}, matched to sealed rows with a 6-step walk: {n_matched}")
    st = np.array(out["steer"])
    print(f"STEERING: odometric walk vs planned point (agent's own frame): mean cos {st.mean():.3f}, share > 0.7: {(st > 0.7).mean():.2f}")
    gs, gm, an = np.array(out["geom_same"]), np.array(out["geom_mirror"]), np.array(out["anch"])
    print(f"GEOMETRY: planned bearing vs true bearing of the route's end (relative to the walk): n {len(gs)}, "
          f"same-handed {gs.mean():.3f} (>0.7: {(gs > 0.7).mean():.2f}), mirrored {gm.mean():.3f} (>0.7: {(gm > 0.7).mean():.2f})")
    if an.any():
        print(f"  anchored plans (start view >= 0.95): n {int(an.sum())}, same {gs[an].mean():.3f}, mirrored {gm[an].mean():.3f}; "
              f"unanchored: n {int((~an).sum())}, same {gs[~an].mean():.3f}, mirrored {gm[~an].mean():.3f}")
    bk = np.array(out["back"])
    if bk.any() and (~bk).any():
        print(f"  forward plans: n {int((~bk).sum())}, same {gs[~bk].mean():.3f}, mirrored {gm[~bk].mean():.3f}; "
              f"backwards plans: n {int(bk.sum())}, same {gs[bk].mean():.3f}, mirrored {gm[bk].mean():.3f}")
    print(f"  true distance to the route's end / planned (x32): median {np.median(out['dist_ratio']):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
