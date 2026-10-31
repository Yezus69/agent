import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from credit_offline import telem_chunks
from hurt import HELD, UNITS, Run, truth

from couch.agent.squirrel import GRID, Health


def main():
    ap = argparse.ArgumentParser(description="reads a fitted health sense's weights: which part of the frame it uses (gradient saliency and occlusion) and its held-out accuracy (telemetry, evaluation only)")
    ap.add_argument("--head", required=True)
    ap.add_argument("--run", default="Q4-pay/20261031-035531/learn")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, out = torch.device(a.device), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = Health(UNITS).to(dev).eval()
    head.load_state_dict(torch.load(a.head, map_location=dev, weights_only=False)["health"])
    run, rng = Run(a.run), np.random.default_rng(0)
    tel = telem_chunks(run.dir)
    rows, bodies, levels = [], [], []
    while len(rows) < a.n:
        b = int(rng.choice(HELD))
        r = int(rng.integers(run.t - run.c, run.t))
        w = truth(tel, [r - run.off - 1], b)[0][0]
        if w >= 0:
            rows.append(r)
            bodies.append(b)
            levels.append(int(w))
    x = torch.as_tensor(np.stack([np.asarray(run.x[r % run.c, b]) for r, b in zip(rows, bodies, strict=True)]), device=dev)
    y = np.array(levels)
    units = torch.arange(UNITS + 1, device=dev, dtype=torch.float32)

    def expect(xx):
        p = head(xx).float().softmax(-1)
        return (p[..., :UNITS + 1] * units).sum(-1)
    with torch.no_grad():
        pred = torch.cat([head(x[s:s + 512]).float()[..., :UNITS + 1].argmax(-1) for s in range(0, len(x), 512)]).cpu().numpy()
    acc = float((pred == y).mean())
    per = {int(k): round(float((pred[y == k] == k).mean()), 4) for k in range(UNITS + 1) if (y == k).any()}
    sal = torch.zeros(GRID, device=dev)
    for s in range(0, len(x), 256):
        xf = x[s:s + 256].float().requires_grad_(True)
        g, = torch.autograd.grad(expect(xf).sum(), xf)
        sal += (g * xf).abs().sum(-1).sum(0)
    sal = (sal / sal.sum()).cpu().numpy()
    occ = np.zeros((GRID[0] - 2, GRID[1] - 2))
    with torch.no_grad():
        for i in range(GRID[0] - 2):
            for j in range(GRID[1] - 2):
                xo = x.clone()
                xo[:, i:i + 3, j:j + 3] = 0
                po = torch.cat([head(xo[s:s + 1024]).float()[..., :UNITS + 1].argmax(-1) for s in range(0, len(xo), 1024)]).cpu().numpy()
                occ[i, j] = acc - float((po == y).mean())
    top = np.dstack(np.unravel_index(np.argsort(-sal.ravel())[:6], sal.shape))[0].tolist()
    oi, oj = np.unravel_index(np.argmax(occ), occ.shape)
    res = {"head": a.head, "frames": len(y), "held_bodies": list(HELD), "accuracy": round(acc, 4), "accuracy_by_level": per, "levels": np.bincount(y, minlength=UNITS + 1).tolist(),
           "saliency_top_patches_row_col": top, "saliency_share_top6": round(float(np.sort(sal.ravel())[-6:].sum()), 4),
           "occlusion_worst_window_row_col": [int(oi), int(oj)], "occlusion_worst_drop": round(float(occ.max()), 4), "occlusion_median_drop": round(float(np.median(occ)), 4)}
    (out / "look.json").write_text(json.dumps(res, indent=1) + "\n")
    t0 = int(rows[int(np.argmin(y))] - run.off - 1) // 10 * 10
    b0 = bodies[int(np.argmin(y))]
    key = next(((t, b0) for t in range(t0, t0 - 400, -10) if (t, b0) in run.where), None)
    img = run.frames([key])[key] if key else np.zeros((192, 256, 3), np.uint8)
    hm = cv2.resize((sal / sal.max() * 255).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    over = (0.55 * img + 0.45 * cv2.applyColorMap(hm, cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
    om = cv2.resize((np.clip(occ / max(occ.max(), 1e-9), 0, 1) * 255).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    pane = np.concatenate([img, over, cv2.applyColorMap(om, cv2.COLORMAP_JET)[..., ::-1]], 1)
    cv2.imwrite(str(out / "look.jpg"), np.ascontiguousarray(pane[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
