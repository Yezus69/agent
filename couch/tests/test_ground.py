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
