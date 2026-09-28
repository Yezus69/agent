import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from couch.agent.forward import Forward, ahead, context, pads, query
from couch.agent.hindsight import frames

RUNS = {"b3": "runs/s3/b3", "b4": "runs/s3/b4", "b5": "runs/s3/b5", "b6": "runs/s3/b6", "b7": "runs/s3/b7", "b8": "runs/s3/b8"}

if __name__ == "__main__":
    rows_path, fm4, fm3, out = sys.argv[1:5]
    new, old = Forward.load(fm4), Forward.load(fm3)
    rows = [json.loads(l) for l in open(rows_path)]
    rng = np.random.default_rng(3)
    pick = []
    for cond in (lambda r: r["sight"] and r["landed"], lambda r: r["sight"] and not r["landed"], lambda r: r["landed"], lambda r: not r["landed"]):
        c = [r for r in rows if cond(r) and r not in pick]
        pick += [c[i] for i in rng.permutation(len(c))[:2]]
    pick = pick[:8]
    tiles_all = []
    for r in pick:
        e = dict(np.load(f"runs/s3/cache/{r['file']}"))
        run, stem = r["file"].split("_", 1)
        fr = frames(np.load(f"{RUNS[run]}/episodes/{Path(stem).stem}.npz"))
        t = r["t"]
        f, q = e["feet"][t, :2], e["goal"][t, :2].astype(np.float64)
        tr = ahead(e, t, q, 40)
        c, qq, ch = [torch.as_tensor(x, device="cuda")[None] for x in (context(e, t), query(e, t, q), pads(e["pad"][t:t + 40]))]
        q0 = torch.as_tensor((q - f).astype(np.float32), device="cuda")[None]
        with torch.no_grad():
            pn, po = new(c, qq, ch, q0)[0].cpu().numpy(), old(c, qq, ch, q0)[0].cpu().numpy()
        tiles = []
        for k in (0, 6, 13, 20, 30, 40):
            im = cv2.resize(np.ascontiguousarray(fr[t + k][..., ::-1]), (640, 480), interpolation=cv2.INTER_NEAREST)
            P = lambda x, col, rad=6: cv2.circle(im, (int(2 * x[0]), int(2 * x[1])), rad, col, 2)
            if k == 0:
                P(q, (0, 255, 255), 9)
                P(f, (0, 255, 0))
            else:
                P(tr[k - 1], (0, 255, 255), 9)
                P(e["feet"][t + k, :2], (0, 255, 0))
                P(tr[k - 1] - pn[k - 1], (0, 0, 255))
                P(tr[k - 1] - po[k - 1], (255, 0, 255))
            lab = f"{r['file'][:12]} t={t}+{k} {'pound' if r['verb'] == 2 else 'jump'}{' sight' if r['sight'] else ''}" if k == 0 else f"+{k}"
            if k == 40:
                lab = f"landed={r['landed']} best={r['best']:.0f} fm4={r.get('fm4', 0):.0f} fm3={r.get('fm3', 0):.0f}"
            cv2.putText(im, lab, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(im)
        tiles_all.append(np.concatenate(tiles, 1))
    sheet = np.concatenate(tiles_all, 0)
    cv2.imwrite(out, cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA))
