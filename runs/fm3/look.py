import sys

import cv2
import numpy as np
import torch

from couch.agent.forward import Forward, ahead, context, pads, query
from couch.agent.hindsight import frames

net, shuf, base = Forward.load(sys.argv[1]), Forward.load(sys.argv[2]), Forward.load("runs/b1/fm2/forward.pt")
rng = np.random.default_rng(5)
rows = []
for name in ("e20_00000", "e21_00001", "e22_00000", "e23_00002", "e20_00002", "e22_00001"):
    e = dict(np.load(f"runs/b2/cache/p2_{name}.npz"))
    fr = frames(np.load(f"runs/b2/p2/episodes/{name}.npz"))
    n, seen = len(e["pad"]), e["feet"][:, 2] >= 0.5
    ok = [t for t in range(4, n - 42) if seen[t - 3:t + 41].all() and (e["dark"][t:t + 41] >= 20).all()]
    for t in rng.choice(ok, 2, replace=False):
        f = e["feet"][t, :2]
        q = e["goal"][t, :2].astype(np.float64) if e["goal"][t, 0] >= 0 else np.array([rng.uniform(8, 312), rng.uniform(48, 232)])
        tr = ahead(e, t, q, 40)
        c, qq, ch = [torch.as_tensor(x, device="cuda")[None] for x in (context(e, t), query(e, t, q), pads(e["pad"][t:t + 40]))]
        q0 = torch.as_tensor((q - f).astype(np.float32), device="cuda")[None]
        with torch.no_grad():
            p = net(c, qq, ch, q0)[0].cpu().numpy()
            ps = shuf(c, qq, ch[:, torch.randperm(40)], q0)[0].cpu().numpy()
            pb = base(c, qq, ch[:, :20], q0)[0].cpu().numpy()
        tiles = []
        for k in (0, 10, 20, 30, 40):
            im = cv2.resize(np.ascontiguousarray(fr[t + k][..., ::-1]), (640, 480), interpolation=cv2.INTER_NEAREST)
            P = lambda x, col, r=6: cv2.circle(im, (int(2 * x[0]), int(2 * x[1])), r, col, 2)
            if k == 0:
                P(q, (0, 255, 255), 9)
                P(f, (0, 255, 0))
            else:
                P(tr[k - 1], (0, 255, 255), 9)
                P(e["feet"][t + k, :2], (0, 255, 0))
                P(tr[k - 1] - p[k - 1], (0, 0, 255))
                P(tr[k - 1] - ps[k - 1], (255, 128, 0))
                if k <= 20:
                    P(tr[k - 1] - pb[k - 1], (255, 0, 255))
            cv2.putText(im, f"p2_{name} t={t}+{k}", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(im)
        rows.append(np.concatenate(tiles, 1))
sheet = np.concatenate(rows, 0)
cv2.imwrite(sys.argv[3], cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA))
