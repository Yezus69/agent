import json
import sys
from pathlib import Path

import numpy as np

ACTS = {"walking": (0x04000440,), "pound": (0x008008A9, 0x0080023C), "idle": (0x0C400201, 0x0C400205), "first_person": (0x0C000227,), "crouch": (0x0C008220, 0x0C008221, 0x0C008222, 0x04008448),
        "jump": (0x03000880,)}
NAMES = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")


def load(run):
    zs = [np.load(f) for f in sorted(Path(run).glob("telem/t*.npz"))]
    D = {c: np.concatenate([z[c] for z in zs]) for c in ("level", "pos", "action")}
    A = np.concatenate([np.load(f)["act"] for f in sorted(Path(run).glob("archive/a*.npz"))])
    T = min(len(A), len(D["level"]))
    return {c: v[:T] for c, v in D.items()}, A[:T]


def window(D, A, lo, hi, span=300):
    lv, pos, act, pad = D["level"][lo:hi], D["pos"][lo:hi], D["action"][lo:hi], A[lo:hi]
    xz = pos[..., [0, 2]].astype(np.float64)
    step = np.linalg.norm(xz[1:] - xz[:-1], axis=-1)
    c = (lv[1:] == 9) & (lv[:-1] == 9) & (step < 150)
    if c.sum() < 1000:
        return None
    net, path = [], []
    for b in range(lv.shape[1]):
        for s in range(0, len(step) - span, span):
            if c[s:s + span, b].all():
                net.append(np.linalg.norm(xz[s + span, b] - xz[s, b]))
                path.append(step[s:s + span, b].sum())
    a1, p1 = act[1:], pad[1:]
    change = (p1[1:] != p1[:-1]).any(-1)
    out = {"course_bh": round(float(c.sum() / 36000), 2), "still": round(float((step[c] < 1).mean()), 3), "speed": round(float(step[c].mean()), 1),
           "net30_mean": round(float(np.mean(net)), 0) if net else None, "net30_median": round(float(np.median(net)), 0) if net else None,
           "straight30": round(float(np.sum(net) / max(np.sum(path), 1.0)), 3) if net else None,
           "hold_ticks": round(float(len(change) / max(change.mean(0).sum() * len(change), 1) * lv.shape[1]), 2),
           "acts": {k: round(float(np.isin(a1[c], v).mean()), 3) for k, v in ACTS.items()},
           "press": {n: round(float((p1[..., 1 + j][c] > 0).mean()), 3) for j, n in enumerate(NAMES)}, "stick_still": round(float((p1[..., 0][c] == 12).mean()), 3)}
    return out


def read(run, win_min=15):
    D, A = load(run)
    W = int(win_min * 600)
    rows = [dict(from_min=round(lo / 600, 1), **w) for lo in range(0, len(A) - 600, W) if (w := window(D, A, lo, lo + W)) is not None]
    return {"run": str(run), "ticks": int(len(A)), "all": window(D, A, 0, len(A)), "curve": rows}


if __name__ == "__main__":
    print(json.dumps([read(r) for r in sys.argv[1:]], indent=1))
