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
        return px + self.d, torch.ones(px.shape[:-1])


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


def test_press_holds_the_named_button_three_ticks_and_never_touches_the_stick():
    from couch.agent.motor import Press
    p = Press(2)
    p.set(0, 0)
    p.set(1, 2)
    has, out = np.array([True, True]), []
    for t in range(5):
        pads = np.zeros((2, 9), np.int64)
        pads[:, 0] = 22
        gap = np.array([30.0, 100.0])
        out.append(p(pads, has, gap).copy())
    a = np.stack(out)
    assert (a[..., 0] == 22).all()
    assert a[:4, 0, 1].tolist() == [1, 1, 1, 0] and a[:, 0, 2:].sum() == 0
    assert a[:, 1, 1:].sum() == 0


def test_a_new_goal_mid_press_waits_for_its_own_target():
    from couch.agent.motor import Press
    p = Press(1)
    p.set(0, 0)
    pads = np.zeros((1, 9), np.int64)
    p(pads, np.array([True]), np.array([10.0]))
    p.set(0, 2)
    pads = np.zeros((1, 9), np.int64)
    p(pads, np.array([True]), np.array([100.0]))
    assert pads[0, 3] == 0


def test_answers_are_carried_from_the_asked_frame_to_now_and_dropped_when_gone():
    from couch.agent.motor import Asks, GRID
    a = Asks(2, torch.device("cpu"))
    a.seed(0)
    a.update(GRID[None].repeat(2, 1, 1) + torch.tensor([10.0, -4.0]), torch.ones(2, 300))
    q = a.map(0, 150, 100)
    assert torch.allclose(q, torch.tensor([160.0, 96.0]))
    assert a.map(1, 150, 100) is None
    a.void(np.array([True, False]))
    assert a.map(0, 150, 100) is None
    a.seed(1)
    a.update(a.pts, torch.zeros(2, 300))
    assert a.map(1, 150, 100) is None


def test_online_labels_never_straddle_an_episode_reset():
    n, dev = 1, torch.device("cpu")
    L = Labels(n, FACT, dev, ring=64, k=4)
    flow = Shift(torch.tensor([-2.0, 0.0]))
    tok3 = torch.zeros(n, 3, 15, 20, 64, dtype=torch.int8)
    pads = torch.zeros(n, 9, dtype=torch.long)
    for t in range(14):
        foot = torch.tensor([[160.0 + (100 if t >= 6 else 0), 180.0, 1, 1, 0]])
        L.step(flow, tok3, None, foot, pads, torch.tensor([t == 6]))
    for s0 in range(2, 6):
        for k in range(1, 5):
            y = L.y[s0, 0, k - 1]
            assert torch.isnan(y).all() == (s0 + k >= 6)


class Instant:
    def __init__(self):
        self.calls = 0

    def ask(self, text, frames, **k):
        from concurrent.futures import Future
        self.calls += 1
        f = Future()
        f.set_result({"where": "here", "target": "there", "x": 10, "y": 20, "reach": "walk", "edge": "none", "press": "none"})
        return f


def test_the_pointer_does_not_ask_again_in_the_call_that_answered():
    import cv2
    from couch.agent.review import Pointer
    s2 = Instant()
    p = Pointer(s2, "BRIEF", "OBJ", 1, ["A"])
    j = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    for t in range(151):
        p.offer([j])
        out = p(t, np.array([True]))
    assert s2.calls == 1 and out[0] is None
    p.offer([j])
    out = p(151, np.array([True]))
    assert out[0] is not None and s2.calls == 1


class FixedHead:
    def point(self, tok):
        k = torch.tensor([5, 302])[: len(tok)]
        return k, torch.tensor([[88.0, 24.0], [0.0, 0.0]])[: len(tok)]


def test_the_proposer_points_at_once_and_turns_edges_into_edge_answers():
    from couch.agent.motor import Proposer
    p = Proposer(FixedHead(), 2)
    p.tok3 = torch.zeros(2, 3, 15, 20, 64, dtype=torch.int8)
    out = p(0, np.array([True, True]))
    assert out[0] == ("goal", 88.0, 24.0, "walk", -1) and out[1] == ("edge", "top")
    assert p(1, np.array([True, True])) == [None, None]
