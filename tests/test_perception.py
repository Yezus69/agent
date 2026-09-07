"""Delayed visual observations retain causal evidence across camera regimes."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.ground import Motion  # noqa: E402
from agent.perception import VisualHistory  # noqa: E402


def body(feet=(0.5, 0.7), fixed=False):
    return SimpleNamespace(box=np.array([0.4, 0.4, 0.6, feet[1]]), feet=np.array(feet),
                           known=True, fresh=True, fixed=fixed)


def append(history, step, *, cut=False, actor=None):
    rgb = np.full((12, 20, 3), step, np.uint8)
    gray = rgb[:, :, 0]
    history.append(step, rgb, gray, Motion(np.eye(3), cut=cut), actor or body())


def test_history_owns_immutable_snapshots_of_every_input():
    history = VisualHistory()
    rgb = np.arange(720, dtype=np.uint8).reshape(12, 20, 3)
    gray = rgb[:, :, 0]  # non-contiguous input, with a shared caller-owned buffer
    actor = body()
    motion = Motion(np.eye(3), tracked=20, inliers=18, ratio=0.9, still=True)
    expected_rgb, expected_gray = rgb.copy(), gray.copy()
    history.append(5, rgb, gray, motion, actor)
    frame = history.get(5)
    rgb.fill(0)
    actor.box.fill(0)
    actor.feet.fill(0)
    actor.known = actor.fresh = False
    actor.fixed = True
    motion.H.fill(0)
    motion.cut = True
    motion.tracked = 0
    np.testing.assert_array_equal(frame.rgb, expected_rgb)
    np.testing.assert_array_equal(frame.gray, expected_gray)
    np.testing.assert_array_equal(frame.box, [0.4, 0.4, 0.6, 0.7])
    np.testing.assert_array_equal(frame.feet, [0.5, 0.7])
    np.testing.assert_array_equal(frame.motion.H, np.eye(3))
    np.testing.assert_array_equal(frame.motion.carry([0.2, 0.3]), [0.2, 0.3])
    assert frame.known and frame.fresh and not frame.fixed
    assert frame.motion.tracked == 20 and frame.motion.ok and not frame.motion.cut
    for value in (frame.rgb, frame.gray, frame.box, frame.feet, frame.motion.H):
        assert value.flags.c_contiguous and not value.flags.writeable
        with pytest.raises(ValueError):
            value.flat[0] = 1
        with pytest.raises(ValueError):
            value.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        frame.known = False
    with pytest.raises(AttributeError):
        frame.motion.cut = True


def test_retained_history_is_bounded_and_expired_sources_are_rejected():
    history = VisualHistory(capacity=3)
    for step in range(6):
        append(history, step)
    assert len(history) == 3
    assert history.get(2) is None
    assert history.since(2, 5) is None
    assert [frame.step for frame in history.since(3, 5)] == [4, 5]
    np.testing.assert_array_equal(history.get(3).rgb, np.full((12, 20, 3), 3))


def test_since_requires_exact_contiguous_timestamps():
    history = VisualHistory()
    for step in (10, 11, 13, 14):
        append(history, step)
    assert history.since(10, 14) is None
    assert history.since(12, 14) is None
    assert [frame.step for frame in history.since(13, 14)] == [14]


def test_cut_breaks_reconciliation_but_a_source_in_the_new_scene_is_valid():
    history = VisualHistory()
    append(history, 10)
    append(history, 11, cut=True)
    append(history, 12)
    assert history.since(10, 11) is None
    assert history.since(10, 12) is None
    assert [frame.step for frame in history.since(11, 12)] == [12]


def test_zero_latency_needs_a_real_source_and_future_requests_are_rejected():
    history = VisualHistory()
    assert history.since(5, 5) is None
    append(history, 5)
    assert history.since(5, 5) == []
    assert history.since(5, 6) is None
    assert history.since(6, 5) is None
    assert history.since(6, 6) is None
    assert history.since(4, 4) is None


@pytest.mark.parametrize("fixed", [False, True])
def test_retrack_replaces_only_body_evidence_without_mutating_old_readers(fixed):
    history = VisualHistory(capacity=2)
    append(history, 10)
    append(history, 11)
    old = history.get(10)
    corrected = body((0.3, 0.8), fixed=fixed)
    updated = history.retrack(10, corrected)
    corrected.feet.fill(0)
    assert history.get(10) is updated
    assert updated.rgb is old.rgb and updated.gray is old.gray and updated.motion is old.motion
    assert updated.fixed is fixed
    np.testing.assert_array_equal(updated.feet, [0.3, 0.8])
    np.testing.assert_array_equal(old.feet, [0.5, 0.7])
    assert [frame.step for frame in history.since(10, 11)] == [11]
    append(history, 12)
    assert history.get(10) is None  # retracking did not change the eviction order
    assert history.retrack(10, body()) is None
    assert len(history) == 2


def test_unknown_body_and_missing_motion_fit_remain_explicit():
    history = VisualHistory()
    actor = SimpleNamespace(box=None, feet=None, known=False, fresh=False, fixed=False)
    rgb = np.zeros((12, 20, 3), np.uint8)
    history.append(0, rgb, rgb[:, :, 0], Motion(None, failed=True), actor)
    frame = history.get(0)
    assert frame.box is None and frame.feet is None
    assert not frame.known and not frame.fresh and not frame.motion.ok
    assert frame.motion.failed and frame.motion.H is None


def test_clear_and_invalid_append_do_not_silently_mix_observation_order():
    history = VisualHistory()
    append(history, 2)
    for step in (2, 1):
        with pytest.raises(ValueError, match="increasing"):
            append(history, step)
    assert history.get(2).step == 2
    history.clear()
    assert len(history) == 0 and history.get(2) is None
    append(history, 0)
    assert history.since(0, 0) == []


@pytest.mark.parametrize("capacity", [0, -1, 1.5])
def test_invalid_capacity_cannot_create_unbounded_or_empty_history(capacity):
    with pytest.raises(ValueError, match="positive integer"):
        VisualHistory(capacity)
