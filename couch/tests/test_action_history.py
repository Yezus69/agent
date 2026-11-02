
import pytest

from couch.adapter.history import History, RECORD
from couch.adapter.sm64 import stick_xy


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


