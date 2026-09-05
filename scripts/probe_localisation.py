"""Sealed probe: how well does the pixel atlas localise, judged by telemetry the agent never saw?

Reads <run>/score_rows.npy written by the Scoreboard (step, inst, node, level, x, y, z every 5 steps)
and reports, per the design gates:
  * localised share: fraction of rows with a node (belief above threshold)
  * within-600: fraction of localised rows whose node's telemetry centroid lies within 600 units
  * purity: fraction of localised rows whose node's majority level matches the row's level
  * spread: share of nodes whose 90th-percentile distance to their centroid exceeds 1,500 units
Usage: python scripts/probe_localisation.py <run_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(run: str) -> dict:
    rows = np.load(Path(run) / "score_rows.npy")
    step, inst, node, level, x, y, z = rows.T
    node = node.astype(int)
    level = level.astype(int)
    pos = np.stack([x, y, z], 1)
    loc = node >= 0
    out = {"rows": int(len(rows)), "localised": float(loc.mean())}
    if loc.sum() == 0:
        return out
    ids = np.unique(node[loc])
    cent = {}
    maj = {}
    spread_bad = 0
    for j in ids:
        m = node == j
        p = pos[m]
        c = p.mean(0)
        cent[j] = c
        lv = level[m]
        maj[j] = int(np.bincount(lv - lv.min()).argmax() + lv.min())
        d = np.linalg.norm(p - c, axis=1)
        if len(d) >= 5 and np.percentile(d, 90) > 1500:
            spread_bad += 1
    d = np.array([np.linalg.norm(pos[k] - cent[node[k]]) for k in np.nonzero(loc)[0]])
    pur = np.array([maj[node[k]] == level[k] for k in np.nonzero(loc)[0]])
    out.update({"nodes_seen": int(len(ids)), "within_600": float((d < 600).mean()), "within_1000": float((d < 1000).mean()),
                "median_dist": float(np.median(d)), "purity": float(pur.mean()), "spread_over_1500": spread_bad / max(1, len(ids)),
                "levels": {int(k): int(v) for k, v in zip(*np.unique(level, return_counts=True))}})
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
