import glob
import json
import cv2
import numpy as np

X, Y, Z, A = [], [], [], []
for r in ["runs/d1/e4/off", "runs/s3/dev1", "runs/s3/dev2", "runs/s3/dev3", "runs/s3/dev4", "runs/b2/p1"]:
    for f in sorted(glob.glob(r + "/eval_trace/*.npz")):
        t = np.load(f)
        b = t["level"] == 9
        X.append(t["x"][b]); Y.append(t["y"][b]); Z.append(t["z"][b]); A.append(t["action"][b])
X, Y, Z, A = (np.concatenate(v).astype(float) for v in (X, Y, Z, A))
print("bob frames", len(X), "x", X.min(), X.max(), "z", Z.min(), Z.max(), "y pct", np.percentile(Y, [1, 10, 50, 90, 99]))
S = 100
ix, iz = ((X + 8192) // S).astype(int), ((Z + 8192) // S).astype(int)
n = 16384 // S
lo = np.full((n, n), np.nan)
cnt = np.zeros((n, n), int)
order = np.lexsort((Y, iz, ix))
key = ix * n + iz
k, first, c = np.unique(key[order], return_index=True, return_counts=True)
for kk, f0, cc in zip(k, first, c):
    ys = Y[order][f0:f0 + cc]
    lo[kk // n, kk % n] = np.percentile(ys, 20)
    cnt[kk // n, kk % n] = cc
np.savez("runs/s3/climb/audit/bobmap.npz", lo=lo, cnt=cnt, S=S)
img = np.zeros((n, n, 3), np.uint8)
v = np.isfinite(lo)
norm = np.clip((lo - (-600)) / (4400 + 600), 0, 1)
col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
img[v] = col[v]
img = cv2.resize(img.transpose(1, 0, 2).copy(), (n * 5, n * 5), interpolation=cv2.INTER_NEAREST)
P = {"spawn": (-6558, 6464), "post": (260, 1920), "gate": (1456, 446), "elev": (1612, 4611), "king": (1636, -5567), "brA": (-983, 5666), "brB": (-1931, 1397)}
for name, (x, z) in P.items():
    u, w = int((x + 8192) / S * 5), int((z + 8192) / S * 5)
    cv2.circle(img, (u, w), 8, (255, 255, 255), 2)
    cv2.putText(img, name, (u + 10, w), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
for yv in range(-600, 4401, 500):
    pass
cv2.imwrite("runs/s3/climb/audit/bobmap.png", img)
for name, (x, z) in P.items():
    i, j = int((x + 8192) // S), int((z + 8192) // S)
    blk = lo[max(i - 3, 0):i + 4, max(j - 3, 0):j + 4]
    print(name, "floor20 around", np.round(np.nanpercentile(blk, [0, 50, 100])) if np.isfinite(blk).any() else None, "count", cnt[max(i - 3, 0):i + 4, max(j - 3, 0):j + 4].sum())
