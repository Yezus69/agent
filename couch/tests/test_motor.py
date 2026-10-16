import numpy as np
import torch

from couch.agent.motor import Chunks, Labels, Planner, onehot

FACT = [25] + [2] * 8


def test_chunks_hold_one_stick_cell_per_segment_and_stay_in_range():
    s = Chunks(3, FACT, 0).seq(64, 20)
    assert s.shape == (64, 20, 9)
    assert (s[..., 0] >= 0).all() and (s[..., 0] < 25).all() and set(np.unique(s[..., 1:])) <= {0, 1}
    runs = [(np.diff(r) != 0).sum() + 1 for r in s[..., 0]]
    assert np.mean(runs) < 6


def test_chunk_steps_continue_the_same_segments():
    c = Chunks(2, FACT, 1)
    a = np.stack([c.step() for _ in range(30)])
    assert ((np.diff(a[:, 0, 0]) != 0).sum()) < 10


class Linear:
    factors = FACT

    def rollout(self, tok3, prev, foot3, futs):
        cell = futs[..., 0]
        v = torch.stack([(cell % 5 - 2).float(), -(cell // 5 - 2).float()], -1) * 3
        return foot3[:, -1, None, None, :2] + v.cumsum(2)


def test_the_planner_pushes_the_stick_toward_the_goal():
    p = Planner(2, Chunks(2, FACT, 2), samples=256)
    foot3 = torch.tensor([[160.0, 200.0, 1, 1, 0]]).repeat(2, 3, 1)
    goals = torch.tensor([[260.0, 200.0], [160.0, 100.0]])
    pads = p(Linear(), [0, 1], None, None, foot3, goals)
    assert pads[0, 0] % 5 - 2 > 0
    assert pads[1, 0] // 5 - 2 > 0


class Shift:
    def __init__(self, d):
        self.d = d

    def carry(self, px, a, b, prev):
        return px + self.d, None


def test_online_labels_recover_the_foot_motion_relative_to_the_scene():
    n, dev = 2, torch.device("cpu")
    L = Labels(n, FACT, dev, ring=64, k=4)
    flow = Shift(torch.tensor([-2.0, 0.0]))
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    pads = torch.full((n, 9), 0)
    for t in range(12):
        foot = torch.tensor([[160.0, 180.0, 1, 1, 0]]).repeat(n, 1)
        L.step(flow, tok3, None, foot, pads)
    y = L.y[2]
    ok = torch.isfinite(y[..., 0])
    assert ok.any()
    k = torch.arange(1, 5)[None].expand(n, -1)[ok].float()
    assert torch.allclose(y[ok][:, 0], 2 * k, atol=1e-4)
    assert torch.allclose(y[ok][:, 1], torch.zeros_like(k), atol=1e-4)


def test_onehot_matches_the_factor_layout():
    p = torch.tensor([[24, 1, 0, 0, 0, 0, 0, 0, 1]])
    o = onehot(p, FACT)
    assert o.shape == (1, 41) and o[0, 24] == 1 and o[0, 26] == 1 and o[0, 40] == 1
