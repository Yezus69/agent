import argparse
import json
import time

import numpy as np
import torch

from couch.agent.learn import Learner, load
from couch.agent.policy import cem
from couch.agent.wm import FACT, TICK, Model, padvec


def batch(B, T, dev):
    g = torch.Generator().manual_seed(0)
    pad = torch.stack([torch.randint(0, 25, (B, T), generator=g), *[torch.randint(0, 2, (B, T), generator=g) for _ in range(8)]], -1)
    hud = torch.stack([torch.full((B, T), -1), torch.full((B, T), 4), torch.randint(0, 3, (B, T), generator=g).cummax(1).values, torch.zeros(B, T, dtype=torch.long)], -1).short()
    return {"tokens": torch.randint(-127, 128, (B, T, 15, 20, 64), dtype=torch.int8, generator=g), "pad": pad, "cam": torch.randn(B, T, 3, generator=g), "hud": hud, "term": torch.zeros(B, T, dtype=torch.bool)}


def sync(dev):
    torch.cuda.synchronize(dev)
    return time.time()


def updates(dev, B, T, n=30):
    torch.cuda.reset_peak_memory_stats(dev)
    lr = Learner(Model(), None, dev, batch=B, seq=T - 150, every=0)
    bt = {k: v.to(dev) for k, v in batch(B, T, dev).items()}
    for _ in range(5):
        lr.update(bt)
    t0 = sync(dev)
    for _ in range(n):
        lr.update(bt)
    ups = n / (sync(dev) - t0)
    t0 = sync(dev)
    for _ in range(3):
        lr.teach(bt)
    teach = (sync(dev) - t0) / 3
    return {"batch": B, "ticks": T, "updates_per_s": round(ups, 2), "teach_s": round(teach, 3), "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
            "params_model": sum(p.numel() for p in lr.model.parameters()), "params_policy": sum(p.numel() for p in lr.policy.parameters())}


@torch.no_grad()
def plans(dev, setting, reps=3):
    md = Model().to(dev).eval()
    out = []
    for N in (1, 8, 40):
        for h in (10, 20, 50):
            z = torch.randn(N, md.ctx, md.d, device=dev)
            a = padvec(torch.zeros(N, md.ctx, 9, dtype=torch.long, device=dev))
            g = torch.randn(N, md.d - md.v, device=dev)
            S, E, it = setting
            with torch.autocast("cuda", torch.bfloat16):
                cem(md, z, a, g, h, 1, S=S, E=E, iters=it, space=md.place)
                t0 = sync(dev)
                for _ in range(reps):
                    cem(md, z, a, g, h, 1, S=S, E=E, iters=it, space=md.place)
                ms = (sync(dev) - t0) / reps * 1000
            out.append({"bodies": N, "horizon_ticks": h, "samples": S, "elites": E, "iters": it, "ms_per_plan_batch": round(ms, 1), "ms_per_body": round(ms / N, 1)})
    return out


@torch.no_grad()
def act(dev, n=40, ticks=300):
    ag = load("init", n, FACT, dev)
    rng = np.random.default_rng(0)
    tok = rng.integers(-127, 128, (n, 15, 20, 64), dtype=np.int8)
    thumb, hud = np.zeros((n, 72, 96, 3), np.uint8), np.full((n, 4), -1, np.int16)
    goal, left = np.zeros((n, ag.model.d - ag.model.v), np.float32), np.r_[np.full(n // 2, 50), np.zeros(n - n // 2)].astype(np.int64)
    pad, first, lat = np.zeros((n, 9), np.int64), np.ones(n, bool), []
    for i in range(ticks + 20):
        t0 = time.perf_counter()
        h, z = ag.observe(tok, thumb, hud, pad, first)
        d = ag.act(h, z, goal, left)
        a = d.sample()
        p = d.log_prob(a)
        pad, _ = a.cpu().numpy(), p.cpu().numpy()
        if i >= 20:
            lat.append((time.perf_counter() - t0) * 1000)
        first[:] = False
    return {"bodies": n, "ticks": ticks, "p50_ms": round(float(np.percentile(lat, 50)), 2), "p99_ms": round(float(np.percentile(lat, 99)), 2), "max_ms": round(float(np.max(lat)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device(a.device)
    res = {"device": torch.cuda.get_device_name(dev), "updates": [updates(dev, 32, 200), updates(dev, 16, 200), updates(dev, 8, 200)],
           "plan_search": plans(dev, (300, 30, 10)), "plan_distill_setting": plans(dev, (128, 16, 4)), "observe_act": [act(dev, n) for n in (1, 8, 40)]}
    print(json.dumps(res, indent=1), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
