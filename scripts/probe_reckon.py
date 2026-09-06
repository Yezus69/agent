"""Sealed per-walk probe for dead-reckoned hops: did each reckoned walk head for its goal?

Reads <run>/score_rows.npy (per step on legs: step, inst, node, level, x, y, z, goal, kind, odometry frame, x, z,
heading, speed). A reckoned walk is a maximal run of consecutive steps of one instance with kind // 10 == 3 and one
goal node. For each walk: the true net displacement over the walk against the true direction to the goal node's
centroid at its start (cosine), the straightness (net / path length), the walk's length, and - where the walk
declared arrival (a kind // 10 == 4 row follows) - the true distance to the goal then.

Usage: python scripts/probe_reckon.py <run_dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    rows = np.load(Path(args.run) / "score_rows.npy")
    step, inst, node, level, x, y, z, goal, kind = rows[:, :9].T
    step, inst, node, level, goal, kind = (a.astype(int) for a in (step, inst, node, level, goal, kind))
    pos = np.stack([x, y, z], 1)
    cent = {}
    for key in set(zip(node[node >= 0], level[node >= 0])):
        m = (node == key[0]) & (level == key[1])
        if m.sum() >= 3:
            cent[key] = pos[m].mean(0)
    order = np.lexsort((step, inst))
    walks = []
    for i in np.unique(inst):
        idx = order[inst[order] == i]
        st, gl, kd, ps, lv = step[idx], goal[idx], kind[idx], pos[idx], level[idx]
        a = 0
        while a < len(idx):
            if kd[a] // 10 != 3 or gl[a] < 0:
                a += 1
                continue
            b = a
            while b + 1 < len(idx) and st[b + 1] == st[b] + 1 and kd[b + 1] // 10 == 3 and gl[b + 1] == gl[a]:
                b += 1
            key = (int(gl[a]), int(lv[a]))
            if key in cent and b - a >= 3 and (lv[a] != 16 or ps[a][1] >= -100):
                c = cent[key]
                to_goal = (c - ps[a])[[0, 2]]
                d0 = np.linalg.norm(to_goal)
                net = (ps[b] - ps[a])[[0, 2]]
                path = float(np.sum(np.linalg.norm(np.diff(ps[a:b + 1, [0, 2]], axis=0), axis=1)))
                n = np.linalg.norm(net)
                arrived = b + 1 < len(idx) and st[b + 1] == st[b] + 1 and kd[b + 1] // 10 == 4
                d_end = np.linalg.norm((c - ps[b])[[0, 2]])
                if d0 > 100 and path > 30:
                    walks.append((float(net @ to_goal / max(1e-6, n * d0)), float(n / max(1e-6, path)), b - a + 1, d0, d_end, arrived,
                                  float(n)))
            a = b + 1
    if not walks:
        print("no reckoned walks in the rows")
        return 0
    w = np.array(walks, dtype=float)
    cos, straight, length, d0, d_end, arrived, net = w.T
    print(f"reckoned walks {len(w)}: median length {np.median(length):.0f} decisions, net displacement median {np.median(net):.0f} units, "
          f"straightness median {np.median(straight):.2f}")
    print(f"direction of the net displacement vs the goal at the start: mean cos {cos.mean():.3f}, median {np.median(cos):.3f}, "
          f"share > 0.7: {(cos > 0.7).mean():.2f}, share < -0.7: {(cos < -0.7).mean():.2f}")
    for lo, hi in ((3, 8), (8, 16), (16, 40), (40, 10_000)):
        m = (length >= lo) & (length < hi)
        if m.sum() >= 5:
            print(f"  walks of {lo}-{hi} decisions: n {int(m.sum())}, cos mean {cos[m].mean():.3f}, straightness {np.median(straight[m]):.2f}, "
                  f"goal distance at start median {np.median(d0[m]):.0f}, at end {np.median(d_end[m]):.0f}")
    closer = d_end < d0
    print(f"walks that ended closer to the goal than they started: {closer.mean():.2f}; median change {np.median(d_end - d0):+.0f} units")
    ar = arrived > 0.5
    if ar.any():
        print(f"walks that declared arrival at their point: {int(ar.sum())}; true distance to the goal then: median {np.median(d_end[ar]):.0f} units, "
              f"share < 300: {(d_end[ar] < 300).mean():.2f}, < 600: {(d_end[ar] < 600).mean():.2f}; goal distance at their start median {np.median(d0[ar]):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
