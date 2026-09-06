"""Sealed probe of recorded route geometry: does a route's stored displacement match the walk it recorded?

Reads <run>/routes/routes.npz (per route: edge, born = the arrival step, the presses, the displacement in the
departure camera frame, the departure and arrival headings) and <run>/score_rows.npy (per step on legs, every 5th
step otherwise: step, inst, node, level, x, y, z). A route's departure step is born - len(presses); the instance is
the one localised at the route's start node at that step. Compared per route:
  * magnitude: |true xz displacement| / (|stored displacement| x 32 units per full-stick decision);
  * turn: the angle between the walk's first true step and its true net displacement, against the same angle in
    the odometry (the stored displacement against the first press's stick direction) - a rotation-invariant
    check of the walk's shape, mirror-tolerant.
Usage: python scripts/probe_routes.py <run_dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.actions import N64_ACTIONS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    run = Path(args.run)
    z = np.load(run / "routes" / "routes.npz")
    rows = np.load(run / "score_rows.npy")
    step, inst, node = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2].astype(int)
    pos = rows[:, 4:7]
    key = {(int(s), int(i)): k for k, (s, i) in enumerate(zip(step, inst))}
    lens = z["lens"]
    offs = np.concatenate([[0], np.cumsum(lens)])
    acts = z["acts"]
    vec = N64_ACTIONS.axis_vectors()
    mags, turns_true, turns_odo, n_found = [], [], [], 0
    for k in range(len(z["ids"])):
        if int(z["frame"][k]) < 0:
            continue
        u, v = z["edge"][k]
        born, L = int(z["born"][k]), int(lens[k])
        dep = born - L
        # the instance: localised at u at the departure step and at v at the arrival step
        cand = [i for i in range(8) if key.get((dep, i)) is not None and node[key[(dep, i)]] == u
                and key.get((born, i)) is not None and node[key[(born, i)]] == v]
        if len(cand) != 1:
            continue
        i = cand[0]
        a, b = key[(dep, i)], key[(born, i)]
        d_true = (pos[b] - pos[a])[[0, 2]]
        n_true = np.linalg.norm(d_true)
        disp = z["disp"][k]
        n_odo = np.linalg.norm(disp)
        if n_true < 30 or n_odo < 0.3:
            continue
        n_found += 1
        mags.append(n_true / (n_odo * 32.0))
        # first step of the walk: true (needs the next step's row) and odometric (the first press's stick)
        nxt = key.get((dep + 1, i))
        first = acts[offs[k]][0]
        if nxt is not None and first > 0:
            d1 = (pos[nxt] - pos[a])[[0, 2]]
            if np.linalg.norm(d1) > 10:
                t_true = np.angle(np.exp(1j * (np.arctan2(d_true[1], d_true[0]) - np.arctan2(d1[1], d1[0]))))
                s1 = vec[first]                                   # (right, forward) of the first press
                t_odo = np.angle(np.exp(1j * (np.arctan2(disp[1], disp[0]) - np.arctan2(s1[1], s1[0]))))
                turns_true.append(t_true)
                turns_odo.append(t_odo)
    if not mags:
        print("no routes could be matched to sealed rows")
        return 0
    mags = np.array(mags)
    print(f"routes matched to the sealed track: {n_found} (of {int((z['frame'] >= 0).sum())} with geometry)")
    print(f"magnitude: true / (stored x 32): median {np.median(mags):.2f}, IQR {np.percentile(mags, 25):.2f}-{np.percentile(mags, 75):.2f}")
    if turns_true:
        tt, to = np.array(turns_true), np.array(turns_odo)
        for sgn, name in ((1, "same handedness"), (-1, "mirrored")):
            e = np.abs(np.angle(np.exp(1j * (sgn * to - tt))))
            print(f"turn (net displacement vs first step), {name}: n {len(e)}, median |err| {np.degrees(np.median(e)):.1f} deg, "
                  f"share < 30 deg {(e < np.deg2rad(30)).mean():.2f}; |true turn| median {np.degrees(np.median(np.abs(tt))):.1f}, "
                  f"|odometric| {np.degrees(np.median(np.abs(to))):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
