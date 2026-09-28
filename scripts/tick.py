import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from couch.agent.film import jpegs
from couch.agent.forward import pads
from couch.agent.planner import Planner
from couch.agent.policy import Policy
from couch.agent.signals import Eyes, warm
from couch.agent.spot import Spot

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT")


def candidates(pl, n, k, rng):
    base = np.stack([pads(p) for p in pl.progs])[:, :k]
    base = base[rng.permutation(len(base))[:n]]
    extra = base[rng.integers(len(base), size=max(0, n - len(base)))].copy()
    extra[..., :2] = np.clip(extra[..., :2] + rng.normal(0, 0.5, extra[..., :2].shape).round() / 2, -1, 1)
    return torch.as_tensor(np.concatenate([base, extra])[:n], dtype=torch.float32, device=pl.dev)


def trainer(dev):
    from couch.agent.forward import Forward
    net = Forward(1227, 292, k=40, heads=5).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-4)
    c, q, a, q0 = torch.randn(1024, 1227, device=dev), torch.randn(1024, 292, device=dev), torch.randn(1024, 40, 7, device=dev), torch.randn(1024, 2, device=dev)
    while True:
        tr, e = net(c, q, a, q0, ev=True)
        loss = tr.square().mean() + e.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--film", default="runs/s3/b6/episodes/e20_00000.npz")
    p.add_argument("--policy", default="runs/s3/d5/policy.pt")
    p.add_argument("--feet", default="runs/s2/spot/mario_v2.pt")
    p.add_argument("--m", default="runs/e1/m1/forward.pt")
    p.add_argument("--ticks", type=int, default=3000)
    p.add_argument("--agents", type=int, default=1)
    p.add_argument("--cands", type=int, default=256)
    p.add_argument("--hz", type=float, default=10.0)
    p.add_argument("--stages", action="store_true", help="synchronize between stages to time each (adds sync overhead)")
    p.add_argument("--busy", action="store_true", help="run a training loop on the same GPU in a background process")
    p.add_argument("--warm", action="store_true", help="keep the GPU clock up with a small background kernel stream")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev, n = "cuda", a.agents
    if a.busy:
        import multiprocessing as mp
        mp.set_start_method("spawn")
        mp.Process(target=trainer, args=(dev,), daemon=True).start()
    if a.warm:
        warm(dev)
    frames = jpegs(np.load(a.film))
    eyes, net, feet = Eyes(dev, (240, 320), batch_size=n), Policy.load(a.policy, dev), Spot(a.feet, dev)
    pl = Planner(n, a.m, BUTTONS, device=dev)
    P = candidates(pl, a.cands, pl.k, np.random.default_rng(0)).repeat(n, 1, 1)
    h, prev = None, torch.zeros(n, 6, dtype=torch.long, device=dev)
    prev[:, 0] = 12
    goal = [np.array([200.0, 120.0])] * n
    rows, t_next, d = [], time.perf_counter(), np.zeros(n, bool)
    sync = torch.cuda.synchronize if a.stages else (lambda: None)
    for i in range(a.ticks):
        t_next += 1 / a.hz
        while time.perf_counter() < t_next:
            time.sleep(max(0.0, min(0.002, t_next - time.perf_counter())))
        x = np.stack([frames[(i + 97 * j) % len(frames)] for j in range(n)])
        s = [time.perf_counter()]
        patches, _ = eyes(x)
        tok = net.tokens(patches)
        sync()
        s.append(time.perf_counter())
        st, bt, _, h = net.step(tok, prev, None, h)
        pad = Policy.sample(st, bt, 0)
        pf, base, _ = feet(patches)
        pad_np, fb, pf = pad.cpu().numpy(), base.float().cpu().numpy(), pf.float().cpu().numpy()
        s.append(time.perf_counter())
        pl.observe(list(x), fb[:, 0], fb[:, 1], pf >= 0.5, pad_np, d)
        s.append(time.perf_counter())
        run = [j for j in range(n) if pl.ready(j)]
        if run and pl.net.cfg.get("heads"):
            tk = tok.float().cpu().numpy()
            C = torch.as_tensor(np.stack([pl.context(j, tk[j]) for j in run]), device=dev)
            Q, Q0 = pl.query(tk[run], run, goal)
            _, e = pl.net(C, Q, P[:len(run) * a.cands], Q0, ev=True)
            e[..., 0].mean(0).view(len(run), -1).argmax(1).cpu()
        s.append(time.perf_counter())
        prev = pad
        rows.append({"total": s[-1] - s[0], "actor": s[2] - s[0], "eyes": s[1] - s[0], "flow": s[3] - s[2], "m": s[4] - s[3], "late": s[0] - t_next, "planned": len(run)})
    kept = rows[50:]
    res = {"args": vars(a), "ticks": len(kept), "planned_ticks": int(sum(r["planned"] > 0 for r in kept)), "m_ready_50ms": round(float(np.mean([r["total"] <= 0.05 for r in kept])), 4)}
    for k in ("total", "actor", "eyes", "flow", "m", "late"):
        v = np.array([r[k] for r in kept]) * 1000
        res[k] = {q: round(float(np.percentile(v, p)), 2) for q, p in (("p50", 50), ("p90", 90), ("p99", 99), ("p999", 99.9), ("max", 100))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
