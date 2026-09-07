"""Sealed probe for a navigation-by-sight run: what the body actually did during each destination.

Joins <run>/visible/goals.jsonl (the agent's own account: outcome, decisions, the destination's screen path) with
<run>/score_rows.npy (owner telemetry the agent never reads: step, inst, level, x, y, z, arm every 5 steps).
Per outcome and per arm (servo or pilot): how many, how long, how far the body walked (path) and got (net), and
how often an "arrived" goal came with no real motion at all (a false arrival). Nothing here feeds back into the agent.

Usage: python scripts/probe_nav.py runs/agent/<run>
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(run: Path) -> int:
    goals = [json.loads(l) for l in (run / "visible" / "goals.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = np.load(run / "score_rows.npy")
    by_inst: dict[int, np.ndarray] = {}
    for i in np.unique(rows[:, 1]).astype(int):
        r = rows[rows[:, 1] == i]
        by_inst[i] = r[np.argsort(r[:, 0])]
    per = defaultdict(list)
    print(f"{run.name}: {len(goals)} destinations, {len(rows)} sealed rows")
    for g in goals:
        r = by_inst.get(int(g["inst"]))
        if r is None:
            continue
        s0, s1 = g["step"] - g["decisions"], g["step"]
        seg = r[(r[:, 0] >= s0) & (r[:, 0] <= s1)]
        key = (g["outcome"], g.get("arm", "servo"))
        if len(seg) < 2:
            per[key].append((g["decisions"], 0.0, 0.0))
            continue
        xz = seg[:, [3, 5]]
        path = float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum())
        net = float(np.linalg.norm(xz[-1] - xz[0]))
        per[key].append((g["decisions"], path, net))
    print(f"{'outcome':10s} {'arm':6s} {'n':>4s} {'decisions':>10s} {'path units':>11s} {'net units':>10s} {'no motion':>10s}")
    for (k, arm), v in sorted(per.items(), key=lambda kv: -len(kv[1])):
        a = np.array(v, dtype=float)
        print(f"{k:10s} {arm:6s} {len(v):4d} {np.median(a[:, 0]):10.0f} {np.median(a[:, 1]):11.0f} {np.median(a[:, 2]):10.0f} "
              f"{np.mean(a[:, 2] < 60):10.2f}")
    # the whole life: where the body went
    for i, r in by_inst.items():
        xz = r[:, [3, 5]]
        path = float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum())
        far = float(np.linalg.norm(xz - xz[0], axis=1).max())
        scenes = [int(x) for x in np.unique(r[:, 2])]
        print(f"instance {i}: path {path:.0f} units, farthest from start {far:.0f}, scenes {scenes}, "
              f"y range {r[:, 4].min():.0f}..{r[:, 4].max():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
