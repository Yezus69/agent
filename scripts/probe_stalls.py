"""Sealed probe: when the atlas node does not change for a while, is Mario standing still (a pilot
problem) or walking inside one big node (an atlas problem)?

Reads <run>/score_rows.npy (step, inst, node, level, x, y, z every 5 steps) and, for every run of
consecutive rows of one instance with the same localised node, reports the world distance covered.
Usage: python scripts/probe_stalls.py <run_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(run: str) -> dict:
    rows = np.load(Path(run) / "score_rows.npy")
    step, inst, node, level, x, y, z = rows.T
    out = {}
    spans = []           # (decisions, distance moved, net displacement)
    for i in np.unique(inst):
        m = inst == i
        s, n, p = step[m], node[m].astype(int), np.stack([x[m], y[m], z[m]], 1)
        order = np.argsort(s)
        s, n, p = s[order], n[order], p[order]
        k = 0
        while k < len(n):
            j = k
            while j + 1 < len(n) and n[j + 1] == n[k] and s[j + 1] - s[j] <= 10:
                j += 1
            if n[k] >= 0 and j > k:
                seg = p[k:j + 1]
                path = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
                net = float(np.linalg.norm(seg[-1] - seg[0]))
                spans.append((float(s[j] - s[k]), path, net))
            k = j + 1
    spans = np.array(spans) if spans else np.zeros((0, 3))
    out["same_node_spans"] = int(len(spans))
    for lo in (30, 60):
        sel = spans[spans[:, 0] >= lo]
        if len(sel):
            out[f"spans_ge_{lo}"] = {"count": int(len(sel)), "median_path_units": float(np.median(sel[:, 1])),
                                     "median_net_units": float(np.median(sel[:, 2])),
                                     "share_net_lt_150": float((sel[:, 2] < 150).mean()),
                                     "share_net_gt_600": float((sel[:, 2] > 600).mean())}
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
