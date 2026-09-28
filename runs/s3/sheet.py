import glob
import json
import sys

sys.path.insert(0, ".")
from couch.agent.hud import Reader
from scripts.film import decode, sheet

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

rd = Reader("runs/t1/hud/reader.pt", device="cpu")
rows, feats = [], []
for f in sorted(glob.glob("runs/d1/e4/off/episodes/*.npz")):
    z = np.load(f)
    fr = np.stack([decode(z["jpg"], z["off"], i) for i in range(len(z["tick"]))])
    r = rd(fr)
    inside = (r["scene"] == 2) & r["course"] & ~r["black"] & ~r["text"]
    run, start = 0, None
    for i in range(len(fr)):
        run = run + 1 if inside[i] else 0
        if run == 1:
            start = i
        if run >= 3:
            rows.append((f.replace("\\", "/"), i, int(z["tick"][i]), int(z["tick"][i] - z["tick"][start])))
            feats.append(cv2.resize(cv2.GaussianBlur(fr[i][40:], (9, 9), 0), (32, 22), interpolation=cv2.INTER_AREA).ravel() / 255.0)
print(len(rows), "in-course decision frames from", len({r[0] for r in rows}), "episodes")
X = PCA(64, random_state=0).fit_transform(np.array(feats, np.float32))
km = KMeans(240, n_init=2, random_state=0).fit(X)
med = []
for c in range(240):
    m = np.flatnonzero(km.labels_ == c)
    med.append((m[np.argmin(((X[m] - km.cluster_centers_[c]) ** 2).sum(1))], m))
C = np.array([X[j] for j, m in med])
size = np.array([len(m) for j, m in med])
chosen = [int(size.argmax())]
d = ((C - C[chosen[0]]) ** 2).sum(1)
while len(chosen) < 48:
    k = int(np.argmax(d * (size >= 8)))
    chosen.append(k)
    d = np.minimum(d, ((C - C[k]) ** 2).sum(1))
owner = np.argmin(((C[:, None] - C[chosen][None]) ** 2).sum(-1), 1)
pick = []
for n, c in enumerate(chosen):
    j = med[c][0]
    m = np.concatenate([med[q][1] for q in np.flatnonzero(owner == n)])
    pick.append((float(np.median([rows[k][3] for k in m])), len(m) / len(rows), len({rows[k][0] for k in m}), rows[j]))
order = np.argsort([p[0] for p in pick], kind="stable")
np.savez("runs/s3/reach_members.npz", episode=np.array([r[0] for r in rows]), index=np.array([r[1] for r in rows]), tick=np.array([r[2] for r in rows]), view=np.argsort(order)[owner[km.labels_]])
pick.sort(key=lambda p: p[0])
frames = []
for med, share, eps, (f, i, t, s) in pick:
    z = np.load(f)
    frames.append(decode(z["jpg"], z["off"], i))
sheet(frames, [f"#{k} {100 * share:.1f}% {eps}ep ~{med / 10:.0f}s" for k, (med, share, eps, r) in enumerate(pick)], "runs/s3/reach_sheet.png")
json.dump([{"k": k, "share": round(share, 4), "episodes": eps, "median_since_entry": med, "episode": f, "index": i, "tick": t} for k, (med, share, eps, (f, i, t, s)) in enumerate(pick)], open("runs/s3/reach_sheet.json", "w"), indent=0)
