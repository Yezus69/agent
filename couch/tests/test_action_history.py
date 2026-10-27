import json

import numpy as np
import pytest

from couch.adapter.history import History, RECORD
from couch.adapter.sm64 import stick_xy
from couch.agent import play
from couch.agent.outcome import correspondence, measure
from couch.agent.motor import Store
from couch.tests.test_body import FACT, Eyes, Hud, Tokens, make
from couch.tests.test_play_learner import Env


def write(path, records):
    path.write_bytes(b"".join(RECORD.pack(b"S64A", 6, 56, frame, seq, start, end, sent, 0, 0, button, 0)
                              for frame, seq, start, end, sent, button in records))
    return History(path, [stick_xy(i) for i in range(25)], [0x8000])


def records():
    return [(1, 1, 10, 15, 1, 0), (2, 2, 40, 45, 20, 0x8000), (3, 3, 70, 75, 50, 0), (4, 3, 160, 165, 50, 0)]


def test_all_native_actions_survive_skipped_rgb_and_old_pad_tail(tmp_path):
    h = write(tmp_path / "boot.rt6", records())
    assert not h.read(1, 15, 1)["complete"]
    got = h.read(3, 75, 3)
    assert got["complete"] and got["from_ns"] == 15 and got["to_ns"] == 75
    assert [r["pad"] for r in got["segments"]] == [[12, 0], [12, 1], [12, 0]]
    assert [r["duration_ns"] for r in got["segments"]] == [25, 30, 5]
    assert [r["iterations"] for r in got["segments"]] == [0, 1, 1]
    assert sum(r["duration_ns"] for r in got["segments"]) == 60


def test_held_pad_duration_uses_next_actual_boundary(tmp_path):
    h = write(tmp_path / "boot.rt6", records())
    h.read(3, 75, 3)
    got = h.read(4, 165, 3)
    assert [r["duration_ns"] for r in got["segments"]] == [85, 5]
    assert sum(r["iterations"] for r in got["segments"]) == 1
    assert all(r["seq"] == 3 for r in got["segments"])
    assert not h.read(4, 165, 3)["complete"]
    assert h.read(4, 165, 3)["segments"] == []


@pytest.mark.parametrize("fault", ["missing", "partial", "sequence", "time", "capture", "ack", "version", "buttons", "jump", "zero", "held_pad", "held_sent"])
def test_corruption_cannot_attest_complete_history(tmp_path, fault):
    rs = records()
    if fault == "missing":
        rs.pop(1)
    if fault == "sequence":
        rs[2] = (3, 1, 70, 75, 50, 0)
    if fault == "time":
        rs[2] = (3, 3, 44, 75, 40, 0)
    if fault == "buttons":
        rs[2] = (3, 3, 70, 75, 50, 1)
    if fault == "jump":
        rs[1] = (2, 3, 40, 45, 20, 0x8000)
    if fault == "zero":
        rs[0] = (1, 0, 10, 15, 1, 0)
    if fault == "held_pad":
        rs[2] = (3, 2, 70, 75, 20, 0)
    if fault == "held_sent":
        rs[2] = (3, 2, 70, 75, 30, 0x8000)
    path = tmp_path / "boot.rt6"
    h = write(path, rs)
    if fault == "partial":
        path.write_bytes(path.read_bytes()[:2 * RECORD.size + 4])
    if fault == "version":
        raw = bytearray(path.read_bytes())
        raw[5] = 5
        path.write_bytes(raw)
    with pytest.raises(ValueError):
        h.read(3, 76 if fault == "capture" else 75, 4 if fault == "ack" else 3)


def test_new_process_has_no_cross_generation_continuity(tmp_path):
    one = write(tmp_path / "one.rt6", records())
    one.read(2, 45, 2)
    two = write(tmp_path / "two.rt6", records())
    assert not two.read(3, 75, 3)["complete"]
    assert two.read(4, 165, 3)["generation"] != one.read(3, 75, 3)["generation"]
    assert (tmp_path / "one.rt6").exists()


def test_selected_frame_bounds_history_and_no_evaluator_fields(tmp_path):
    h = write(tmp_path / "boot.rt6", records())
    h.read(1, 15, 1)
    got = h.read(2, 45, 2)
    assert got["to_frame"] == 2 and max(r["capture_ns"] for r in got["segments"]) == 45
    assert set(got["segments"][0]) == {"frame", "seq", "applied_ns", "capture_ns", "client_ns", "pad", "start_ns", "end_ns", "duration_ns", "iterations"}


def test_production_loop_records_mixed_history_without_latest_pad_credit(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "Eyes", Eyes)
    a, _ = make(tmp_path, n=1, think=False)
    got, consumed = [], []
    original = a.acknowledge

    def acknowledge(t, pads, continuous):
        original(t, pads, continuous)
        got.append(continuous.copy())

    a.acknowledge = acknowledge
    a.acknowledge_intervals = lambda t, history: consumed.append((t, history))

    class Mixed(Env):
        def executed_actions(self):
            return self.sent[-1].copy()

        def submitted_sequences(self):
            return np.array([len(self.sent)])

        def frame_times_ns(self):
            return np.array([len(self.sent) * 100000000])

        def stats(self):
            return {"applied_action_seq": np.array([len(self.sent)]), "frame_age_ms": np.zeros(1)}

        def deadline_stats(self):
            return {"tick_hz": 10}

        def action_intervals_complete(self):
            return np.array([True])

        def action_intervals(self):
            end = int(self.frame_times_ns()[0])
            pad = self.sent[-1][0].tolist()
            other = pad.copy()
            other[1] = 1 - other[1]
            return [{"complete": True, "from_ns": end - 100000000, "to_ns": end, "generation": "test",
                     "segments": [{"pad": other, "duration_ns": 60000000}, {"pad": pad, "duration_ns": 40000000}]}]

    env = Mixed(tmp_path, 1, 15)
    store = Store(tmp_path / "store", 1, FACT)
    play.live(env, tmp_path, 1, Tokens(), a, Hud(), store=store, film=0, device="cpu")
    assert consumed and len(consumed) == len(got)
    assert not any(bool(r[0]) for r in got)
    rows = [json.loads(line) for line in (tmp_path / "action_intervals.jsonl").read_text().splitlines()]
    assert len(rows) == len(got) and all(len(r["intervals"][0]["segments"]) == 2 for r in rows)


def test_visual_rejection_is_not_overridden_by_coordinates():
    answer = {"valid": False, "reference": "uncertain", "frames": [{"index": 0, "body": [1, 2, 11, 12], "target": [20, 20]}]}
    assert not measure(answer, 1, 320, 240)["valid"]
    answer["valid"] = True
    answer["frames"][0]["target"] = None
    assert not measure(answer, 1, 320, 240)["valid"]


@pytest.mark.parametrize("fault", ["frame", "nan", "outside", "reversed"])
def test_malformed_visual_geometry_fails_closed(fault):
    row = {"index": 0, "body": [1, 2, 11, 12], "target": [20, 20]}
    if fault == "frame":
        row["index"] = 1
    if fault == "nan":
        row["target"][0] = float("nan")
    if fault == "outside":
        row["target"][0] = 321
    if fault == "reversed":
        row["body"] = [11, 2, 1, 12]
    with pytest.raises(ValueError):
        measure({"valid": True, "reference": "visible point", "frames": [row]}, 1, 320, 240)


@pytest.mark.parametrize("fault", ["none", "occluded", "wrong_point", "shifted_frame"])
def test_pixel_correspondence_falsifies_inferred_reference(fault):
    rng = np.random.default_rng(404)
    first = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    frames = [first, np.roll(first, (2, 24), (0, 1)), np.roll(first, (4, 48), (0, 1))]
    rows = [{"index": i, "target": [40 + 24 * i, 40 + 2 * i]} for i in range(3)]
    if fault == "occluded":
        frames[0] = frames[0].copy()
        frames[0][28:53, 28:53] = 255
    if fault == "wrong_point":
        rows[1]["target"] = [64, 62]
    if fault == "shifted_frame":
        frames[1], frames[2] = frames[2], frames[1]
    result = correspondence({"valid": True, "frames": rows}, frames)
    assert result["valid"] == (fault == "none")
