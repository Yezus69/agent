import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import ground
from couch.agent.motor import soft

DEV = "cuda:2" if torch.cuda.device_count() > 2 else "cpu"


def test_point_is_the_cell_centre_x_right_y_down():
    p = torch.zeros(1, 300)
    p[0, 3 * 20 + 7] = 1
    assert ground.point(p)[0].tolist() == [7 * 16 + 8, 3 * 16 + 8]
    px = torch.tensor([[300.0, 10.0], [41.0, 200.0]])
    assert soft(px).argmax(1).tolist() == [0 * 20 + 18, 12 * 20 + 2]
    assert (ground.point(soft(px)) - px).norm(dim=1).max() < 8


def synthetic(n, seed):
    g = np.random.default_rng(seed)
    X = g.integers(-8, 9, (n, 1, 15, 20, 64)).astype(np.int8)
    va, vb = np.zeros(64, np.int8), np.zeros(64, np.int8)
    va[:8], vb[8:16] = 60, 60
    ea, eb = F.normalize(torch.randn(2, 256, generator=torch.Generator().manual_seed(0)), dim=1)
    Y, P = np.zeros((n, 2), np.float32), torch.zeros(n, 256)
    for i in range(n):
        ca, cb = g.choice(300, 2, replace=False)
        X[i, 0, ca // 20, ca % 20] += va
        X[i, 0, cb // 20, cb % 20] += vb
        c, e = (ca, ea) if g.random() < 0.5 else (cb, eb)
        Y[i] = [c % 20 * 16 + 8, c // 20 * 16 + 8]
        P[i] = F.normalize(e + 0.1 * torch.randn(256, generator=torch.Generator().manual_seed(i)), dim=0)
    return torch.as_tensor(X), P, torch.as_tensor(Y)


def test_head_reads_the_phrase_and_the_shuffled_control_cannot():
    torch.set_num_threads(4)
    X, P, Y = (v.to(DEV) for v in synthetic(600, 1))
    tr, te = torch.arange(500, device=DEV), torch.arange(500, 600, device=DEV)
    hits = {}
    for m in ("head", "shuffled"):
        net, feat = ground.fit(X[tr], P[tr], Y[tr], 0, shuffle=m == "shuffled", steps=300)
        hits[m] = float(((ground.predict(net, feat.on(X), P, te) - Y[te]).norm(dim=1) <= ground.HIT).float().mean())
        if m == "head":
            swap = te[torch.randperm(len(te), generator=torch.Generator().manual_seed(3)).to(DEV)]
            hits["swap"] = float(((ground.predict(net, feat.on(X), P, te, swap) - Y[te]).norm(dim=1) <= ground.HIT).float().mean())
    assert hits["head"] >= 0.85, hits
    assert hits["shuffled"] <= 0.7, hits
    assert hits["swap"] <= 0.75, hits


def test_pairs_are_consecutive_answers_of_one_body_within_the_gap():
    ex = [{"arm": "r", "body": 0, "t": 100}, {"arm": "r", "body": 0, "t": 300}, {"arm": "r", "body": 1, "t": 320}, {"arm": "r", "body": 0, "t": 700}, {"arm": "q", "body": 0, "t": 350}]
    V = F.normalize(torch.ones(5, 4), dim=1)
    assert ground.pairs(ex, V) == [(0, 1)]
    V[1] = F.normalize(torch.tensor([1.0, 0, 0, 0]), dim=0)
    assert ground.pairs(ex, V) == []


class Fake:
    def __init__(self, R=60):
        self.tok = np.zeros((R, 1, 15, 20, 64), np.int8)
        self.pad = np.zeros((R, 1, 9), np.int8)
        self.flag = np.zeros((R, 1), np.uint8)
        for t in range(R):
            self.tok[t, 0, 0, 0, 0], self.pad[t, 0, 0] = t, t


class Rec:
    def __init__(self):
        self.seen = []

    def carry(self, px, a, b, prev):
        self.seen.append((int(a[0, 0, 0, 0]), int(b[0, 0, 0, 0]), int(prev[0, 0, 0]), int(prev[0, 1, 0])))
        return px + torch.tensor([1.0, 0.0]), torch.ones(px.shape[:2])


def test_carry_steps_every_tick_with_the_previous_two_pads():
    ex = [{"arm": "r", "body": 0, "t": 10, "x": 50.0, "y": 60.0}, {"arm": "r", "body": 0, "t": 25, "x": 0.0, "y": 0.0}]
    rec = Rec()
    xy, vis, cut = ground.carry(rec, {"r": Fake()}, ex, [(0, 1)], "cpu")
    assert rec.seen == [(t - 1, t, t - 2, t - 1) for t in range(11, 26)]
    assert xy[0].tolist() == [65.0, 60.0] and vis[0] == 1.0 and not cut[0]
