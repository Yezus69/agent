import glob
import io
from pathlib import Path

import cv2
import numpy as np
import torch

RING = np.array([[-14, 0], [14, 0], [-8, 8], [8, 8]], np.float32)


def frames(z):
    off, jp = z["film_off"], z["film_jpg"]
    return np.stack([cv2.imdecode(jp[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1] for i in range(len(off) - 1)])


def batched():
    import inspect
    import textwrap

    from cotracker.models.core.cotracker import cotracker3_online as m

    src = textwrap.dedent(inspect.getsource(m.CoTrackerThreeOnline.forward_window)).replace("coords.view(B * S, N, 2)", "coords.reshape(B * S, N, 2)")
    ns = {}
    exec(src, vars(m), ns)
    m.CoTrackerThreeOnline.forward_window = ns["forward_window"]


class Tracker:
    def __init__(self, device="cuda"):
        from cotracker.predictor import CoTrackerOnlinePredictor

        batched()

        ck = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--cotracker3/snapshots/*/scaled_online.pth"))[0]
        self.m = CoTrackerOnlinePredictor(checkpoint=ck).to(device).eval()
        self.dev = device

    @torch.no_grad()
    def __call__(self, video, queries):
        v = torch.as_tensor(video, device=self.dev).permute(0, 1, 4, 2, 3).float()
        q = torch.as_tensor(queries, device=self.dev).float()
        s = self.m.step
        T = v.shape[1]
        pad = (-(T - s)) % s if T > s else s - T
        v = torch.cat([v, v[:, -1:].expand(-1, pad, -1, -1, -1)], 1) if pad else v
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.m(v, is_first_step=True, queries=q)
            for i in range(0, v.shape[1] - s, s):
                tr, vis = self.m(v[:, i:i + 2 * s])
        return tr[:, :T].float().cpu().numpy(), vis[:, :T].float().cpu().numpy()


def label(video, feet, ok, tracker, horizon=50, every=3, chunk=96, batch=8):
    T = len(video)
    rev = video[::-1]
    starts = list(range(0, max(T - horizon, 1), chunk - horizon))
    jobs = []
    for c in starts:
        e = min(c + chunk, T)
        qs = [(r, (T - 1 - r)) for r in range(c, min(c + chunk - horizon, e)) if (T - 1 - r) % every == 0 and ok[T - 1 - r]]
        if qs:
            jobs.append((c, e, qs))
    out = []
    for b in range(0, len(jobs), batch):
        grp = jobs[b:b + batch]
        n = max(len(q) for _, _, q in grp) * len(RING)
        L = max(e - c for c, e, _ in grp)
        vids = np.zeros((len(grp), L, *video.shape[1:]), np.uint8)
        Q = np.zeros((len(grp), n, 3), np.float32)
        for j, (c, e, qs) in enumerate(grp):
            vids[j, :e - c] = rev[c:e]
            vids[j, e - c:] = rev[e - 1]
            pts = np.array([[r - c, *(feet[t] + d)] for r, t in qs for d in RING], np.float32)
            pts[:, 1] = pts[:, 1].clip(0, video.shape[2] - 1)
            pts[:, 2] = pts[:, 2].clip(0, video.shape[1] - 1)
            Q[j, :len(pts)] = pts
            Q[j, len(pts):] = pts[-1]
        tr, vis = tracker(vids, Q)
        for j, (c, e, qs) in enumerate(grp):
            for m, (r, t) in enumerate(qs):
                sl = slice(m * len(RING), (m + 1) * len(RING))
                for k in range(3, horizon + 1):
                    ri = r - c + k
                    if ri >= e - c or t - k < 0:
                        break
                    p = tr[j, ri, sl]
                    g = np.median(p, 0)
                    out.append((t - k, k, g[0], g[1], float(vis[j, ri, sl].mean()), float(np.abs(p - g).max())))
    return np.array(out, np.float32).reshape(-1, 6)
