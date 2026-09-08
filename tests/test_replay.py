"""The replay: windows inside segments, hindsight screen goals through the homography chain, tiers, weights."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.replay import KIND_REACH, Replay  # noqa: E402

KIND_ENTER = 1   # the first program of an adapter: a door walked into


def _fill(rp: Replay, steps: int, *, cut_at: dict | None = None, pan: float = 0.0, walk: float = 0.0,
          feat_of=None, feet_start=(0.3, 0.7), nan_h_every: int | None = None):
    """Frames whose background pans by ``pan`` per step (H is a pure translation) while the feet walk by ``walk``."""
    N = rp.N
    feet = np.tile(np.array(feet_start, np.float32), (N, 1))
    for s in range(steps):
        if cut_at:
            for i, at in cut_at.items():
                if s == at:
                    rp.new_segment(i)
        H = np.tile(np.array([[1, 0, -pan], [0, 1, 0], [0, 0, 1]], np.float32), (N, 1, 1))
        if nan_h_every and s % nan_h_every == 0:
            H[:] = np.nan
        feat = np.full((N, rp.D), s / 1000.0, np.float32) if feat_of is None else feat_of(s)
        act = np.stack([np.array([1 + s % 8, (s // 3) % 2]) for _ in range(N)])
        rp.add(feat, np.full((N, 45, 80, 3), s % 255, np.uint8), act, feet.copy(), H, np.full((N, 2), np.nan), np.ones(N))
        feet[:, 0] += walk
        if (s + 1) % rp.L == 0:
            for i in range(N):
                rp.offer_reservoir(i)


def test_ring_windows_stay_inside_segments_and_time():
    N = 3
    rp = Replay(N, 8, 2, ring_steps=60, window_len=16, reservoir_windows=0, valued_windows=0)
    _fill(rp, 55, cut_at={1: 30})
    s = rp.sample(64, 6, k_min=2, k_max=8, mix=(1.0, 0.0, 0.0))
    assert s is not None and len(s.rows) >= 32
    assert np.all(rp.step[s.rows[:, 1:]] == rp.step[s.rows[:, :-1]] + 1)
    assert np.all(rp.segment[s.rows] == rp.segment[s.rows[:, :1]])
    assert np.all(rp.inst[s.rows] == rp.inst[s.rows[:, :1]])
    k = s.k_rem[:, -1]
    goal_rows, ok = rp.advance(s.rows[:, -1], k)
    assert ok.all() and np.all(rp.segment[goal_rows] == rp.segment[s.rows[:, 0]])
    for b in range(len(s.rows)):
        for t in range(6):
            for m in range(4):
                if s.act_mask[b, t, m]:
                    assert rp.step[s.act_rows[b, t, m]] == rp.step[s.rows[b, t]] + m
                    assert t + m < 5 + k[b]           # the action at the goal frame is never a target
    i1 = rp.inst[s.rows[:, 0]] == 1
    assert not np.any((rp.step[s.rows[i1, 0]] < 30) & (rp.step[goal_rows[i1]] >= 30))
    ok = s.prev[:, 0] != s.rows[:, 0]
    assert np.all(rp.step[s.prev[ok, 0]] == rp.step[s.rows[ok, 0]] - 1)


def test_hindsight_goal_is_the_future_feet_carried_back_through_the_homographies():
    rp = Replay(1, 4, 2, ring_steps=400, window_len=16, reservoir_windows=0, valued_windows=0)
    _fill(rp, 200, pan=0.002, walk=0.003)
    s = rp.sample(16, 4, k_min=5, k_max=5, mix=(1.0, 0.0, 0.0))
    assert s is not None and s.goal_ok.all()
    for b in range(len(s.rows)):
        for t in range(4):
            k = s.k_rem[b, t]
            # the feet walked 0.003 per step and the picture panned 0.002 per step: in frame t the place the
            # feet reach k steps later lies 0.005 * k to the right of the feet now
            np.testing.assert_allclose(s.goal[b, t], rp.feet[s.rows[b, t]] + [0.005 * k, 0.0], atol=1e-4)
    assert (s.kind == KIND_REACH).all()


def test_missing_homographies_are_a_still_camera_up_to_a_limit():
    rp = Replay(1, 4, 2, ring_steps=400, window_len=16, reservoir_windows=0, valued_windows=0)
    _fill(rp, 200, pan=0.002, walk=0.003, nan_h_every=3)
    r0 = np.array([rp.row_of(0, 40)])
    goal, ok = rp.backproject(r0, T=2, ks=np.array([2]))        # at most one missing fit in two steps
    assert ok.all()
    goal, ok = rp.backproject(r0, T=2, ks=np.array([12]))       # four missing fits in twelve: unusable
    assert not ok.any()
    unknown = Replay(1, 4, 2, ring_steps=100, window_len=16, reservoir_windows=0, valued_windows=0)
    for s in range(50):
        unknown.add(np.zeros((1, 4), np.float32), np.zeros((1, 45, 80, 3), np.uint8), np.zeros((1, 2)),
                    np.full((1, 2), np.nan), np.tile(np.eye(3, dtype=np.float32), (1, 1, 1)), np.full((1, 2), np.nan), np.zeros(1))
    assert unknown.sample(8, 4, k_min=2, k_max=4, mix=(1.0, 0.0, 0.0)) is None   # an unknown body is never a goal


def test_reservoir_keeps_every_place_and_valued_windows_end_at_the_event():
    N = 2
    rp = Replay(N, 4, 2, ring_steps=400, window_len=16, reservoir_windows=12, valued_windows=4, per_place_cap=2)
    rng = np.random.default_rng(0)
    protos = rng.normal(size=(6, 4)).astype(np.float32)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    # instance 0 stays in place 0, instance 1 walks through places 1..5 (one per 80 steps)
    _fill(rp, 400, feat_of=lambda s: np.stack([protos[0], protos[1 + s // 80]]))
    assert len(rp.res_by_place) >= 6
    assert all(len(v) <= 2 for v in rp.res_by_place.values())
    assert len(rp.res_used) <= 12
    objective = np.array([[0.7, 0.4]], np.float32)
    rp.objective[rp.row_of(1, 0)] = objective
    slot = rp.pin_valued(1, "door", KIND_ENTER)
    assert slot is not None
    rows = rp._slot_rows(slot)
    assert rp.step[rows.stop - 1] == rp.written - 1 and rp.inst[rows.stop - 1] == 1
    s = rp.sample(16, 4, k_min=4, k_max=8, mix=(0.0, 0.0, 1.0))
    assert s is not None and np.all(s.source == 2) and np.all(s.kind == KIND_ENTER)
    # an enter window's goal is the objective walked into, at the rows that carried one
    assert np.all(s.goal_ok[:, -1])
    s2 = rp.sample(16, 4, k_min=4, k_max=8, mix=(0.0, 1.0, 0.0))
    assert s2 is not None and np.all(s2.source == 1)
    slots = (s2.rows[:, 0] - rp.R) // rp.L
    goal_rows, _ = rp.advance(s2.rows[:, -1], s2.k_rem[:, -1])
    assert np.all((goal_rows - rp.R) // rp.L == slots)
    assert rp.unpin_valued(slot) and not rp.val_used


def test_valence_weights_both_ways():
    N = 2
    rp = Replay(N, 4, 2, ring_steps=100, window_len=8, reservoir_windows=0, valued_windows=0)
    _fill(rp, 40, cut_at={0: 36})
    assert rp.mark_valence(0, 1.0, span=10) == 4                 # the segment after the cut has 4 rows
    assert rp.mark_valence(1, -1.0, span=10) == 10
    s = rp.sample(64, 4, k_min=1, k_max=2, mix=(1.0, 0.0, 0.0))
    assert s is not None
    inst = rp.inst[s.rows[:, 0]]
    assert s.weight.max() <= 4.0 and (s.weight[inst == 0] >= 0.25).all()
    assert (s.weight[inst == 1] == 0.0).any()                    # the decisions before a setback are not imitated
