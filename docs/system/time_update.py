import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from couch.agent.replay import Tokens
from couch.agent.squirrel import GRID, STICK, K, Squirrel
from couch.perception.encoder import Eyes

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
rng = np.random.default_rng(0)
B, T, N = 32, 64, 20
dev = torch.device("cuda:1")
torch.cuda.set_device(dev)
ag = Squirrel(32, dev, seed=0, beta=0.01, ratio=16, cap=32 * 300, batch=B, seq=T, sil=0.05, stick=0.75, contrast=1.0, goal_p=0.25, mc=1.0)
ag.pawr, ag.pawr_k, ag.pawr_warm, ag.pain_k, ag.pain_c, ag.pain_out, ag.ps_delta = 0.05, 30, 0, 10, 10.0, True, 2.0
ag.pot_n.fill_(10)


def fake():
    a = np.zeros((B, T, 8), np.uint8)
    a[..., 0] = rng.integers(0, STICK, (B, T))
    a[..., 1:] = rng.random((B, T, 7)) < 0.05
    r = np.zeros((B, T), np.float32)
    r[rng.random((B, T)) < 0.005] = 0.5
    return (rng.integers(-60, 60, (B, T, *GRID, K), dtype=np.int8), a, r, np.zeros((B, T), bool), rng.random((B, T)).astype(np.float32), rng.random((B, T)) < 0.75,
            np.zeros((B, T), bool), np.zeros((B, T), np.float32))


class Pairs:
    def __init__(self, n=64):
        x = lambda: rng.integers(-60, 60, (n, 32, *GRID, K), dtype=np.int8)
        self.b = (x(), np.zeros((n, 32, 8), np.uint8), np.zeros((n, 32), bool), x(), np.zeros((n, 32, 8), np.uint8), np.zeros((n, 32), bool),
                  (rng.random(n) < 0.5).astype(np.float32), rng.normal(size=n).astype(np.float32))

    def sample(self, rng_, n=64):
        return self.b


acc = defaultdict(float)


def timed(name, fn):
    def w(*args, **kw):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out = fn(*args, **kw)
        torch.cuda.synchronize(dev)
        acc[name] += time.perf_counter() - t0
        return out
    return w


so = ag.step_opt
ag.step_opt = lambda name, loss, *more: timed("backward+step " + name, so)(name, loss, *more)
for m in ("observe_seq", "contrast", "reach_loss", "pawr_targets", "ac_step"):
    setattr(ag, m, timed(m, getattr(ag, m)))
J, batches = Pairs(), [fake() for _ in range(4)]
for k in range(5):
    ag.train_step(batches[k % 4], log=False)
    ag.ps_step(J)
acc.clear()
torch.cuda.synchronize(dev)
t0 = time.perf_counter()
for k in range(N):
    ag.train_step(batches[k % 4], log=False)
torch.cuda.synchronize(dev)
out = {"update_ms": round((time.perf_counter() - t0) / N * 1000, 1)} | {k: round(v / N * 1000, 1) for k, v in sorted(acc.items(), key=lambda kv: -kv[1])}
acc.clear()
t0 = time.perf_counter()
for k in range(N):
    ag.ps_step(J)
torch.cuda.synchronize(dev)
out |= {"ps_step_ms": round((time.perf_counter() - t0) / N * 1000, 1), "ps_parts": {k: round(v / N * 1000, 1) for k, v in acc.items()}}
d0 = torch.device("cuda:0")
torch.cuda.set_device(d0)
eyes, tok = Eyes(d0, batch_size=32), Tokens().to(d0)
tok.load_state_dict({k[7:]: v for k, v in torch.load(ROOT / "runs/n5/start.pt", map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
act, frames, first = Squirrel(32, d0, seed=0, learn=False, stick=0.75), rng.integers(0, 255, (32, 240, 320, 3), dtype=np.uint8), np.zeros(32, bool)
for _ in range(5):
    act.observe(tok.encode(eyes(frames)[0]), np.zeros(32, np.float32), first)
    act.act()
torch.cuda.synchronize(d0)
t0 = time.perf_counter()
for _ in range(50):
    p = eyes(frames)[0]
torch.cuda.synchronize(d0)
t1 = time.perf_counter()
for _ in range(50):
    act.observe(tok.encode(p), np.zeros(32, np.float32), first)
    act.act()
    act.progress(torch.cat([act.h, act.z], -1))
torch.cuda.synchronize(d0)
out |= {"dinov3_32_frames_ms": round((t1 - t0) / 50 * 1000, 2), "tokens_wm_actor_sense_ms": round((time.perf_counter() - t1) / 50 * 1000, 2)}
print(json.dumps(out, indent=1))
