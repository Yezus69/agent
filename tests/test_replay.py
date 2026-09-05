"""The tiered features-only replay: ring windows, reservoir, valued store, chunk masks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.replay import Replay  # noqa: E402


def _fill(rp: Replay, steps: int, cut_at: dict | None = None, node_of=None):
    N = rp.N
    for s in range(steps):
        if cut_at:
            for i, at in cut_at.items():
                if s == at:
                    rp.new_segment(i)
        feat = np.full((N, rp.D), s / 1000.0, np.float32)
        thumb = np.full((N, 45, 80, 3), s % 255, np.uint8)
        act = np.stack([np.array([s % 9, (s // 3) % 2]) for _ in range(N)])
        node = np.array([node_of(i, s) if node_of else i for i in range(N)])
        rp.add(feat, thumb, act, node, np.zeros(N, np.uint8), np.full(N, -1), np.zeros(N))
        if (s + 1) % rp.L == 0:
            for i in range(N):
                rp.offer_reservoir(i)


def test_ring_windows_stay_inside_segments_and_time():
    N = 3
    rp = Replay(N, 8, 2, ring_steps=60, window_len=16, reservoir_windows=0, valued_windows=0)
    _fill(rp, 55, cut_at={1: 30})
    s = rp.sample(64, 6, k_min=2, k_max=8, mix=(1.0, 0.0, 0.0))
    assert s is not None and len(s.rows) >= 32
    # rows advance one step at a time within one instance and one segment
    assert np.all(rp.step[s.rows[:, 1:]] == rp.step[s.rows[:, :-1]] + 1)
    assert np.all(rp.segment[s.rows] == rp.segment[s.rows[:, :1]])
    assert np.all(rp.inst[s.rows] == rp.inst[s.rows[:, :1]])
    # goals lie past the window end, in order, in the same segment, the last one exactly k away
    k = s.k_rem[:, -1]
    assert np.all(rp.step[s.goal_rows[:, 2]] == rp.step[s.rows[:, -1]] + k)
    assert np.all(rp.step[s.goal_rows[:, 0]] <= rp.step[s.goal_rows[:, 1]])
    assert np.all(rp.segment[s.goal_rows] == rp.segment[s.rows[:, :1]])
    # chunk rows never cross the goal and are masked past it
    for b in range(len(s.rows)):
        for t in range(6):
            for m in range(4):
                if s.act_mask[b, t, m]:
                    assert rp.step[s.act_rows[b, t, m]] == rp.step[s.rows[b, t]] + m
                    assert t + m <= 5 + k[b]
    # instance 1 windows never straddle its cut at step 30
    i1 = rp.inst[s.rows[:, 0]] == 1
    assert not np.any((rp.step[s.rows[i1, 0]] < 30) & (rp.step[s.goal_rows[i1, 2]] >= 30))
    # prev is the row before, or the row itself at a segment start
    ok = s.prev[:, 0] != s.rows[:, 0]
    assert np.all(rp.step[s.prev[ok, 0]] == rp.step[s.rows[ok, 0]] - 1)


def test_reservoir_keeps_every_node_and_valued_windows_end_at_the_event():
    N = 2
    rp = Replay(N, 4, 2, ring_steps=200, window_len=16, reservoir_windows=12, valued_windows=4, per_node_cap=2)
    # instance 0 spends its life at node 0, instance 1 walks nodes 1..5 (one per 40 steps)
    _fill(rp, 400, node_of=lambda i, s: 0 if i == 0 else 1 + (s // 80))
    assert set(rp.res_by_node) >= {0, 1, 2, 3, 4, 5}
    assert all(len(v) <= 2 for v in rp.res_by_node.values())
    assert len(rp.res_used) <= 12
    # a valued window ends at the latest row of the instance
    slot = rp.pin_valued(1, "star")
    assert slot is not None
    rows = rp._slot_rows(slot)
    assert rp.step[rows.stop - 1] == rp.written - 1 and rp.inst[rows.stop - 1] == 1
    assert rp.val_count["star"] == 1
    s = rp.sample(16, 4, k_min=4, k_max=8, mix=(0.0, 0.0, 1.0))
    assert s is not None and np.all(s.source == 2)
    # the last goal of a valued sample is the event row (the end of its window)
    assert np.all(rp.step[s.goal_rows[:, 2]] == rp.written - 1)
    # a window sample from the reservoir stays inside its slot
    s2 = rp.sample(16, 4, k_min=4, k_max=8, mix=(0.0, 1.0, 0.0))
    assert s2 is not None and np.all(s2.source == 1)
    slots = (s2.rows[:, 0] - rp.R) // rp.L
    assert np.all((s2.goal_rows[:, 2] - rp.R) // rp.L == slots)


def test_valence_and_weights():
    N = 2
    rp = Replay(N, 4, 2, ring_steps=100, window_len=8, reservoir_windows=0, valued_windows=0)
    _fill(rp, 40, cut_at={0: 36})
    assert rp.mark_valence(0, 1.0, span=10) == 4
    assert rp.mark_valence(1, 1.0, span=10) == 10
    assert rp.valence[rp.row_of(1, 0)] == pytest.approx(1.0)
    s = rp.sample(32, 4, k_min=1, k_max=2, mix=(1.0, 0.0, 0.0))
    assert s is not None
    assert s.weight.min() >= 1.0 and s.weight.max() <= 4.0
    assert s.weight.max() > 1.0                    # some windows touch the credited rows
