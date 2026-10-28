import argparse
import glob
from pathlib import Path

import cv2
import numpy as np


def frames(run):
    for f in sorted(glob.glob(str(Path(run) / "archive" / "a*.npz"))):
        with np.load(f) as z:
            jpg, off, n = z["jpg"], z["off"], int(z["n"])
            t0 = int(Path(f).stem[1:])
            for k in range(len(off) - 1):
                yield t0 + k // n, k % n, jpg[off[k]:off[k + 1]]


def main():
    ap = argparse.ArgumentParser(description="contact sheet of a squirrel read: one row per body, columns evenly spaced in time")
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=8)
    a = ap.parse_args()
    rows = {}
    for t, i, j in frames(a.run):
        rows.setdefault(i, {})[t] = j
    if not rows:
        raise SystemExit("no archive")
    T0, T = min(min(r) for r in rows.values()), max(max(r) for r in rows.values())
    picks = np.linspace(T0, T, a.cols).astype(int)
    out = []
    for i in sorted(rows):
        tiles = []
        for p in picks:
            t = min(rows[i], key=lambda u: abs(u - p))
            im = cv2.imdecode(np.frombuffer(rows[i][t], np.uint8), cv2.IMREAD_COLOR)
            cv2.putText(im, f"b{i} {(t - T0) / 600:.1f}m", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            tiles.append(im)
        out.append(np.concatenate(tiles, 1))
    cv2.imwrite(a.out, np.concatenate(out, 0))
    print(a.out)


if __name__ == "__main__":
    main()
