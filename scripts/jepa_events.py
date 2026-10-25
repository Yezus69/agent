import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from couch.agent.archive import DEBOUNCE, Run, stores
from couch.agent.wm import EVDIR

HOLD, BACK = 10, 100


def changes(v):
    idx = np.flatnonzero(v >= 0)
    if len(idx) < 2:
        return []
    x = v[idx]
    ch = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1]
    keep = np.diff(np.r_[ch, len(x)]) >= DEBOUNCE
    if not keep.any():
        return []
    vals, st = x[ch[keep]], idx[ch[keep]]
    m = np.r_[True, vals[1:] != vals[:-1]]
    vals, st = vals[m], np.r_[st[m], len(v)]
    out = []
    for i in range(1, len(vals)):
        j = i + 1
        back = False
        while j < len(vals) and st[j] - st[i] <= BACK:
            back |= vals[j] == vals[i - 1]
            j += 1
        out.append((int(st[i]), int(vals[i] - vals[i - 1]), bool(st[i] - st[i - 1] >= HOLD and st[i + 1] - st[i] >= HOLD and not back and st[i] + BACK < len(v))))
    return out


def one(root):
    run = Run(root, settle=0)
    R, n = run.R, run.n
    out = np.zeros((R, n), np.uint8)
    for b in range(n):
        hud = run.hud(np.arange(R), b).astype(np.int64)
        for j, sign in ((0, -1), (1, 1), (2, 1)):
            for r, d, ok in changes(hud[:, j + 1]):
                out[r, b] |= (1 << j) if ok and np.sign(d) == sign else (1 << (3 + j)) if not ok else 0
    f = Path(EVDIR) / (str(run.root).split("/runs/")[1].replace("/", "_") + ".bin")
    out.tofile(f)
    return str(f), R, [int(((out >> k) & 1).sum()) for k in range(6)]


def main():
    Path(EVDIR).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(11) as ex:
        for f, R, c in ex.map(one, (stores() if len(sys.argv) < 2 else [Path(x) for x in sys.argv[1].split(",")])):
            print(f, R, "stable lives/coins/stars", c[:3], "unstable", c[3:], round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
