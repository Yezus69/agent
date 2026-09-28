import glob
import sys

import numpy as np
from PIL import Image

CELL, LO = 50.0, -8500.0
N = 340


def heightfield(globs=("runs/**/eval_trace/*.npz",)):
    ys, keys = [], []
    for g in globs:
        for p in glob.glob(g, recursive=True):
            try:
                t = dict(np.load(p))
            except Exception:
                continue
            if not all(q in t for q in ("level", "action", "x", "y", "z")) or t["x"].ndim != 1:
                continue
            m = (t["level"] == 9) & ((t["action"] & 0x800) == 0) & (t["y"] > -2000)
            if not m.any():
                continue
            i = ((t["x"][m] - LO) // CELL).astype(int)
            j = ((t["z"][m] - LO) // CELL).astype(int)
            ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
            keys.append(i[ok] * N + j[ok])
            ys.append(t["y"][m][ok])
    k, y = np.concatenate(keys), np.concatenate(ys)
    cnt = np.bincount(k, minlength=N * N).reshape(N, N)
    hf = np.full(N * N, -np.inf)
    np.maximum.at(hf, k, y)
    hf = hf.reshape(N, N)
    for _ in range(2):
        u = ~np.isfinite(hf)
        pad = np.pad(hf, 1, constant_values=-np.inf)
        nb = np.max([pad[1 + a:N + 1 + a, 1 + b:N + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
        hf[u] = nb[u]
    from scipy import ndimage
    lab, n = ndimage.label(~np.isfinite(hf))
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    for c in range(1, n + 1):
        if c in edge:
            continue
        m = lab == c
        ring = ndimage.binary_dilation(m) & ~m
        hf[m] = hf[ring].max()
    return hf


def occluded(hf, cam, P, near_target=80.0, near_cam=60.0, margin=15.0, step=20.0):
    d = P - cam
    L = np.linalg.norm(d)
    s = np.arange(near_cam, L, step) / L
    pts = cam[None] + s[:, None] * d[None]
    far = np.hypot(pts[:, 0] - P[0], pts[:, 2] - P[2]) > near_target
    pts = pts[far]
    i = ((pts[:, 0] - LO) // CELL).astype(int)
    j = ((pts[:, 2] - LO) // CELL).astype(int)
    ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
    return bool((hf[i[ok], j[ok]] > pts[ok, 1] + margin).any())


if __name__ == "__main__":
    hf = heightfield()
    np.save("runs/s3/s2prec/heightfield.npy", hf)
    known = np.isfinite(hf)
    print("known cells", int(known.sum()), "y range", float(hf[known].min()), float(hf[known].max()))
    img = np.zeros((N, N, 3), np.uint8)
    v = np.clip((hf - (-500)) / 4500, 0, 1)
    img[known] = (np.stack([v, v, v], -1)[known] * 255).astype(np.uint8)
    img[~known] = (40, 0, 0)
    i, j = int((260 - LO) // CELL), int((1920 - LO) // CELL)
    img[i - 2:i + 3, j - 2:j + 3] = (0, 255, 0)
    Image.fromarray(img).resize((N * 2, N * 2), Image.NEAREST).save(sys.argv[1])
    print("post cell", hf[i, j], "neighbourhood", np.round(hf[i - 3:i + 4, j - 3:j + 4]).tolist())
