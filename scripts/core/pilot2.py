"""CONTRACT — P1-LEARN part 2: the screen-goal Pilot (chassis +
golden test; servo-report recommendation, Asav's "solve the core
problem" ruling).

Weak link (b) from the servo probes: terrain traversal dominates
200-tick outcomes (negative medians BOTH arms). The learned fix is a
Pilot conditioned on SCREEN-COORDINATE goals — the only goal encoding
that has ever shown a live steering differential (servo report, 5/5
measures) — trained by weighted BC on pursuit data, outcome-weighted
(hindsight: pursuits that approached teach; pursuits that regressed
decline to teach — no negative gradients, I4 intact).

Goal encoding (9 dims): [present, col L/C/R one-hot, row T/M/B
one-hot, col_cont, row_cont in [-1,1]] — from the distilled detector
(point_distill.py) live, from re-labeled frames offline.

DATA CONTRACT (for the NEXT authorized live run — servo2-style):
records per tick: feat [384] + detector cell + chunk/step + ring-2
audit arrays. THIS module is built and golden-tested BEFORE that run
exists so the data lands on a proven consumer (the overnight rule).

WIRING GATE (pre-registered; unchanged from P1-SERVO): the learned
policy must beat the scripted servo on the SAME SL bars live
(SL1 CI>0, SL2 median>=150u, SL3 >=30% at 400u), scripted-servo as
the measured baseline arm. Offline acceptance here: the golden test
(tests/test_pilot2.py) — high held accuracy with TRUE screen goals,
chance with SHUFFLED — the plumbing check that outlives any corpus.

Run: .venv/Scripts/python.exe scripts/core/tests/test_pilot2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_actions import N_CHUNKS  # noqa: E402

GOAL_DIM = 9
MODE_DIM = 8
N_MODES = 2
SEED = 20260808


def encode_screen_goal(cell: int) -> np.ndarray:
    """cell 0-8 (3x3, row-major) or 9=absent -> 9-dim goal vector."""
    g = np.zeros(GOAL_DIM, np.float32)
    if cell >= 9 or cell < 0:
        return g
    r, c = divmod(cell, 3)
    g[0] = 1.0
    g[1 + c] = 1.0
    g[4 + r] = 1.0
    g[7] = (c - 1)          # col_cont
    g[8] = (r - 1)          # row_cont
    return g


class Pilot2(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.mode_emb = nn.Embedding(N_MODES, MODE_DIM)
        in_dim = 384 + GOAL_DIM + MODE_DIM
        self.norm = nn.LayerNorm(in_dim)
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_CHUNKS)
        self.hidden = hidden

    def forward_seq(self, feat, goal, mode):
        x = torch.cat([feat, goal, self.mode_emb(mode)], dim=-1)
        out, _ = self.gru(self.enc(self.norm(x)))
        return self.head(out)

    def forward_step(self, feat, goal, mode, h):
        x = torch.cat([feat, goal, self.mode_emb(mode)], dim=-1)
        out, h = self.gru(self.enc(self.norm(x))[:, None], h)
        return self.head(out[:, 0]), h


def train_pilot2(pursuits: list[dict], device, steps=3000, batch=48,
                 window=64, seed=SEED, log=print):
    """pursuits: {feat [T,384] f32, cell [T] int (0-8/9), chunk [T],
    step [T], weight float}. Weighted BC at boundary ticks; 3-way
    pursuit split; report held true-vs-shuffled-goal accuracy."""
    rng = np.random.Generator(np.random.PCG64(seed))
    tr = [p for i, p in enumerate(pursuits) if i % 5 > 1]
    va = [p for i, p in enumerate(pursuits) if i % 5 == 1] or tr
    ev = [p for i, p in enumerate(pursuits) if i % 5 == 0] or va
    if not tr:
        tr = list(pursuits)
    torch.manual_seed(seed)
    model = Pilot2().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3,
                           weight_decay=1e-4)

    def sample(pool, n):
        F, G, Y, W = [], [], [], []
        while len(F) < n:
            p = pool[int(rng.integers(0, len(pool)))]
            T = len(p["feat"])
            if T < 8:
                continue
            s = int(rng.integers(0, max(1, T - window)))
            e = min(s + window, T)
            f = np.zeros((window, 384), np.float32)
            g = np.zeros((window, GOAL_DIM), np.float32)
            y = np.full(window, -1, np.int64)
            f[:e - s] = p["feat"][s:e]
            for i in range(e - s):
                g[i] = encode_screen_goal(int(p["cell"][s + i]))
            m = (np.asarray(p["step"][s:e]) == 0) \
                & (np.asarray(p["chunk"][s:e]) >= 0)
            y[:e - s][m] = np.asarray(p["chunk"][s:e], np.int64)[m]
            F.append(f)
            G.append(g)
            Y.append(y)
            W.append(float(p.get("weight", 1.0)))
        return (np.stack(F), np.stack(G), np.stack(Y),
                np.array(W, np.float32))

    def loss_of(F, G, Y, W, shuffle=False, prm=None):
        Ft = torch.tensor(F, device=device)
        Gt = torch.tensor(G, device=device)
        if shuffle:
            Gt = Gt[torch.tensor(prm.permutation(len(G)),
                                 device=device)]
        Yt = torch.tensor(Y, device=device)
        Wt = torch.tensor(W, device=device)[:, None].expand_as(Yt)
        mode = torch.zeros(Yt.shape, dtype=torch.long, device=device)
        logits = model.forward_seq(Ft, Gt, mode)
        flat = logits.reshape(-1, N_CHUNKS)
        lab = Yt.reshape(-1)
        m = lab >= 0
        if not m.any():
            return None, None
        ce = nn.functional.cross_entropy(flat[m], lab[m],
                                         reduction="none")
        w = Wt.reshape(-1)[m]
        acc = (flat[m].argmax(-1) == lab[m]).float().mean()
        return (ce * w).sum() / (w.sum() + 1e-8), float(acc)

    va_batch = sample(va, 256)
    best, best_state, patience = float("inf"), None, 0
    for step in range(steps):
        F, G, Y, W = sample(tr, batch)
        model.train()
        loss, _ = loss_of(F, G, Y, W)
        if loss is None:
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                vl, _ = loss_of(*va_batch)
            vl = float(vl) if vl is not None else float("inf")
            if vl < best - 1e-4:
                best, patience = vl, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= 8:
                    log(f"  early stop {step + 1}")
                    break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    ev_batch = sample(ev, 512)
    prm = np.random.Generator(np.random.PCG64(seed + 9))
    with torch.no_grad():
        _, acc_true = loss_of(*ev_batch)
        _, acc_shuf = loss_of(*ev_batch, shuffle=True, prm=prm)
    report = {"held_acc_true": acc_true, "held_acc_shuffled": acc_shuf,
              "goal_gain": (acc_true - acc_shuf)
              if None not in (acc_true, acc_shuf) else None,
              "n_pursuits": [len(tr), len(va), len(ev)]}
    return model, report
