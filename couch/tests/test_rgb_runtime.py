from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from couch.runtime.actor import Actor


class RecordingTracker:
    def __init__(self):
        self.calls = []
        self.clear()

    def clear(self):
        self.calls.append(("clear",))
        self.tf, self.area_hist = np.zeros(8, np.float32), np.zeros(50, np.float32)
        self.active, self.reacquired, self.changed, self.confidence = False, False, False, 0.0
        self.box = None

    def set(self, rgb, box, tick):
        self.calls.append(("set", tick, rgb.copy(), np.asarray(box).copy()))
        self.active, self.box = True, np.asarray(box).copy()
        self.tf[:3] = [self.box[1] / 1000, self.box[0] / 1000, 0.1]
        self.confidence = 1.0

    def update(self, rgb, tick):
        self.calls.append(("update", tick, rgb.copy()))
        if self.active:
            self.tf[0] += 0.01
            self.area_hist = np.roll(self.area_hist, -1)
            self.area_hist[-1] = self.tf[2]
        return self.tf


def fake_actor():
    actor = Actor.__new__(Actor)
    actor.rgb_tracker, actor.rgb_pending = RecordingTracker(), None
    actor.rgb_frames = deque(maxlen=5)
    actor.kernel = SimpleNamespace(h=dict(rgb_state=torch.zeros(16), rgb_hist=torch.zeros(50)))
    return actor


def frames(actor, ticks):
    actor.rgb_frames.extend((t, np.full((2, 3, 3), t, np.uint8)) for t in ticks)


def test_delayed_rgb_box_replays_exact_raw_source_through_present():
    actor = fake_actor()
    frames(actor, range(10, 14))
    box = np.array([200, 300, 600, 700])
    actor.queue_rgb(box, 11)
    box[:] = 0
    assert not actor.rgb_tracker.active
    actor.apply_rgb()
    calls = actor.rgb_tracker.calls
    assert [c[:2] for c in calls[1:]] == [("clear",), ("set", 11), ("update", 12), ("update", 13)]
    np.testing.assert_array_equal(calls[2][2], actor.rgb_frames[1][1])
    np.testing.assert_array_equal(calls[2][3], [200, 300, 600, 700])
    state = actor.kernel.h["rgb_state"].numpy()
    np.testing.assert_allclose(state[:3], [0.32, 0.2, 0.1])
    assert state[8] == state[13] == 1 and actor.rgb_pending is None
    np.testing.assert_array_equal(actor.kernel.h["rgb_hist"], actor.rgb_tracker.area_hist)
    before = len(calls)
    actor.apply_rgb()
    assert len(calls) == before


@pytest.mark.parametrize("ticks", [[], [12, 13], [10, 12, 13]])
def test_rgb_rejects_missing_source_or_noncontiguous_history(ticks):
    actor = fake_actor()
    actor.rgb_tracker.set(np.zeros((2, 3, 3), np.uint8), [100, 200, 300, 400], 9)
    frames(actor, ticks)
    actor.queue_rgb([200, 300, 600, 700], 10)
    actor.apply_rgb()
    assert not actor.rgb_tracker.active and not actor.kernel.h["rgb_state"].any()
    assert not any(c[0] == "set" and c[1] == 10 for c in actor.rgb_tracker.calls)


def test_rgb_reset_discards_pending_and_source_history():
    actor = fake_actor()
    frames(actor, range(10, 14))
    actor.queue_rgb([200, 300, 600, 700], 10)
    actor.map, actor.ledger, actor.manager, actor.tracker = Mock(cur=1), Mock(), Mock(), Mock()
    actor.t, actor.lf, actor.macro, actor.neutral = 14, np.zeros(16), [], np.zeros(15)
    actor.hz, actor.cfg = 10, dict(runtime={})
    actor.reset_event()
    assert not actor.rgb_frames and actor.rgb_pending is None and not actor.rgb_tracker.active
    frames(actor, [14, 15])
    actor.queue_rgb([200, 300, 600, 700], 10)
    actor.apply_rgb()
    assert not actor.rgb_tracker.active


def test_tick_copies_old_rgb_endpoint_before_applying_queued_goal():
    class StopTick(Exception):
        pass

    actor = fake_actor()
    frames(actor, [18, 19])
    actor.rgb_tracker.set(actor.rgb_frames[-1][1], [100, 200, 300, 400], 19)
    actor.queue_rgb([600, 700, 800, 900], 19)
    actor.error, actor.t, actor.hz, actor.tick_ns = None, 20, 10, 100_000_000
    actor.prev_ns, actor.prev_id, actor.lag_prev, actor.dominant = None, -1, 0, 0.8
    actor.applies, actor.actions, actor.neutral = [], {}, np.zeros(15, np.int16)
    actor.map, actor.verifier, actor.teacher = SimpleNamespace(cur=1), SimpleNamespace(), True
    frame = SimpleNamespace(capture_ns=2_000_000_000, frame_id=60, rgb=np.full((2, 3, 3), 20, np.uint8))
    actor.adapter = SimpleNamespace(get_frame=lambda: frame, acks=lambda: [])
    actor.calibrate, actor.ingest = Mock(), Mock()
    actor.hud = SimpleNamespace(current=Mock(side_effect=StopTick))
    with pytest.raises(StopTick) as stopped:
        actor.tick()
    trace = stopped.value.__traceback__
    while trace.tb_frame.f_code is not Actor.tick.__code__:
        trace = trace.tb_next
    prior = trace.tb_frame.f_locals["rgb_prior"]
    assert trace.tb_frame.f_locals["rgb_prior_active"] == 1
    np.testing.assert_allclose(prior[:3], [0.21, 0.1, 0.1])
    np.testing.assert_allclose(actor.kernel.h["rgb_state"][:3], [0.71, 0.6, 0.1])
    actor.rgb_tracker.tf[:] = 0
    np.testing.assert_allclose(prior[:3], [0.21, 0.1, 0.1])
