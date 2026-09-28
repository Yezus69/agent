import json
import sys
import time

import numpy as np
import torch

from couch.agent.planner import Planner

pl = Planner(1, sys.argv[1], ("A", "B", "Z", "C_LEFT", "C_RIGHT"))
net, g = pl.net, torch.Generator(device="cuda").manual_seed(0)
C, Q, Q0 = torch.randn(24, 1227, device="cuda", generator=g), torch.randn(24, 292, device="cuda", generator=g), torch.randn(24, 2, device="cuda", generator=g) * 50


@torch.no_grad()
def call():
    for j, v in enumerate(("go", "jump", "pound")):
        idx, P, late, kinds, now = pl.cands[v]
        s = slice(8 * j, 8 * j + 8)
        pred = net(C[s], Q[s], P.repeat(8, 1, 1), Q0[s]).view(8, len(idx), pl.k, 2)
        torch.hypot(pred[..., 0], 2.0 * pred[..., 1]).masked_fill(late, float("inf")).min(-1).values.cpu()


ts = []
for r in range(60):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    call()
    ts.append(time.perf_counter() - t0)
ts = np.array(ts[10:]) * 1e3
print(json.dumps({"model": sys.argv[1], "k": pl.k, "g": net.cfg["g"], "candidates_24_envs": 8 * sum(len(pl.cands[v][0]) for v in pl.cands), "net_ms_p50": round(float(np.median(ts)), 2), "net_ms_p10": round(float(np.percentile(ts, 10)), 2), "net_ms_p90": round(float(np.percentile(ts, 90)), 2)}))
