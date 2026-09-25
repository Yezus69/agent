import argparse
import json
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=8)
    a = p.parse_args()
    S, D = [], []
    for q in sorted(x for r in a.runs for x in (Path(r) / "episodes").glob("e??_?????.npz")):
        h = q.parent.parent / "hindsight" / q.name
        if not h.exists():
            continue
        z, h = np.load(q), np.load(h)
        if "feet" not in h.files or "film_babble" not in z.files:
            continue
        pad, bab, feet, ok = z["film_pad"], z["film_babble"], h["feet"], h["ok"]
        rows = h["rows"]
        rows = rows[(rows[:, 1] == a.k) & (rows[:, 5] <= 30)]
        st = pad[:, 0].astype(int)
        for s, g in zip(rows[:, 0].astype(int), rows[:, 2:4]):
            if s + a.k < len(st) and bab[s] and ok[s] and (st[s:s + a.k] == st[s]).all() and not pad[s:s + a.k, 1:].any():
                S.append(st[s])
                D.append(g - feet[s])
    S, D = np.array(S), np.array(D)
    table = np.zeros((25, 2), np.float32)
    n = np.zeros(25, int)
    for s in range(25):
        m = S == s
        n[s] = m.sum()
        if n[s]:
            table[s] = np.median(D[m], 0)
    table -= table[12]
    np.save(a.out, table)
    print(json.dumps({"segments": len(S), "per_stick": n.tolist(), "table": np.round(table, 2).tolist()}))
