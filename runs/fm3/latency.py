import json
import sys
import time

import numpy as np
import torch

from couch.agent.forward import Forward
from couch.agent.planner import Planner

path, n = sys.argv[1], 24
if path.startswith("random"):
    path = sys.argv[2]
    Forward(1227, 292, k=int(sys.argv[1][6:])).save(path)
pl = Planner(n, path, ("A", "B", "Z", "C_LEFT", "C_RIGHT"))
rng = np.random.default_rng(0)
frames = (rng.random((n, 240, 320, 3)) * 255).astype(np.uint8)
pad = np.zeros((n, 6), np.int64)
pad[:, 0] = 12
tok = torch.randn(n, 15, 20, 32, device="cuda").half()
act = torch.zeros(n, 6, dtype=torch.long, device="cuda")
d, seen = np.zeros(n, bool), np.ones(n, bool)
fu, fv = rng.uniform(100, 220, n), rng.uniform(120, 200, n)
for t in range(4):
    pl.observe(frames, fu, fv, seen, pad, d)
goals = [np.array([rng.uniform(20, 300), rng.uniform(60, 220)]) for _ in range(n)]
verbs = [("go", "jump", "pound")[i % 3] for i in range(n)]


def timed(r=80):
    plan, obs = [], []
    for _ in range(r):
        pl.left[:] = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pl(act, tok, goals, verbs)
        torch.cuda.synchronize()
        plan.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        pl.observe(frames, fu, fv, seen, pad, d)
        obs.append(time.perf_counter() - t0)
    return np.array(plan[10:]) * 1e3, np.array(obs[10:]) * 1e3


plan, obs = timed()
ctx = {i: pl.context(i, t) for i, t in enumerate(tok.float().cpu().numpy())}
pl.context = lambda i, t: ctx[i]
model, _ = timed()
print(json.dumps({"model": sys.argv[-1], "k": pl.k, "programs": len(pl.progs), "envs": n, "plan_ms_p50": round(float(np.median(plan)), 2), "plan_ms_p90": round(float(np.percentile(plan, 90)), 2),
                  "plan_without_context_ms_p50": round(float(np.median(model)), 2), "plan_without_context_ms_p90": round(float(np.percentile(model, 90)), 2), "observe_ms_p50": round(float(np.median(obs)), 2)}))
