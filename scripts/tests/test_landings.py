import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("landings", Path(__file__).resolve().parents[1] / "landings.py")
L = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(L)

WALK, IDLE, JUMP, LAND, FREEFALL, KB, SWIM, GRAB, CLIMB = 0x04000440, 0x0C400201, 0x03000880, 0x04000470, 0x0100088C, 0x010208B0, 0x300024D0, 0x0800034B, 0x0000054C


def quad(x0, x1, y0, y1, z0=-1000.0, z1=1000.0):
    a, b, c, d = (x0, y0, z0), (x0, y0, z1), (x1, y1, z1), (x1, y1, z0)
    return [[a, b, c], [a, c, d]]


def body(seq, level=16):
    act = np.array([a for a, _, _ in seq], np.int64)
    pos = np.array([(x, y, 0.0) for _, x, y in seq], np.float32)
    return np.full(len(seq), level), pos, act, np.full(len(seq), 0x880)


def run(seq, tris, level=16):
    lv, pos, act, hp = body(seq, level)
    return L.jumps(lv, pos, act, hp, {level: L.Mesh(tris)})


def leap(h, hold, x1=100.0, after=None):
    up = [(WALK, -200.0 + 20 * i, 0.0) for i in range(3)]
    arc = [(JUMP, -140.0 + 40 * i, y) for i, y in enumerate((25.0, 60.0, h + 30, h + 40, h + 20, h + 5))]
    top = [(LAND if i == 0 else IDLE, x1, h) for i in range(hold)]
    return up + arc + top + (after or [(FREEFALL, x1 + 300, h - 50), (WALK, x1 + 400, 0.0)] + [(WALK, x1 + 400, 0.0)] * 70)


STEP = lambda h: quad(-2000, 0, 0, 0) + quad(0, 400, h, h)


@pytest.mark.parametrize("h,hold,ok", [(61, 6, True), (59, 6, False), (100, 5, True), (100, 4, False)])
def test_step_rise_and_hold_boundaries(h, hold, ok):
    r = run(leap(h, hold), STEP(h))
    assert len(r) == 1 and r[0]["landing"]["surface"] == "step"
    assert r[0]["success"] is ok


def test_uphill_slope_is_not_a_step():
    r = run(leap(100, 8, x1=200.0), quad(-2000, 0, 0, 0) + quad(0, 400, 0, 200))
    assert r[0]["landing"]["rise"] >= 60 and r[0]["landing"]["surface"] == "ground" and not r[0]["success"]


def test_flat_top_reached_over_a_steep_bank_is_not_a_step():
    bank = quad(-2000, 0, 0, 0) + quad(0, 25, 0, 150) + quad(25, 400, 150, 150)
    cliff = quad(-2000, 0, 0, 0) + quad(0, 400, 150, 150)
    assert not run(leap(150, 8), bank)[0]["success"]
    assert run(leap(150, 8), cliff)[0]["success"]


def test_object_landing_and_the_stake():
    ground = quad(-4000, 4000, 0, 0)
    r = run(leap(200, 6), ground)
    assert r[0]["landing"]["surface"] == "object" and r[0]["success"]
    seq = [(a, x + 260.0, y + 768.0) for a, x, y in leap(205, 6, x1=0.0)]
    lv, pos, act, hp = body(seq, 9)
    pos[:, 2] = 1920.0
    s = L.jumps(lv, pos, act, hp, {9: L.Mesh(quad(-4000, 4000, 768, 768))})
    assert s[0]["landing"]["stake"] and s[0]["near_stake"] and not s[0]["success"]


def test_lift_ridden_without_a_jump_is_no_attempt():
    assert run([(IDLE, 0.0, 10.0 * i) for i in range(40)], quad(-4000, 4000, 0, 0)) == []


def test_hop_on_a_rising_lift_is_not_a_success():
    ride = [(IDLE, 0.0, 200.0 + 15 * i) for i in range(6)]
    hop = [(JUMP, 0.0, 300.0 + y) for y in (30.0, 50.0, 55.0, 45.0, 30.0)]
    back = [(IDLE, 0.0, 350.0 + 15 * i) for i in range(8)]
    r = run(ride + hop + back + [(IDLE, 0.0, 470.0)] * 70, quad(-4000, 4000, 0, 0))
    assert r[0]["landing"]["rise"] >= 60 and r[0]["landing"]["lift_hop"] and not r[0]["success"]


def test_knockbacks_falls_and_water_jumps_are_not_attempts():
    seq = [(WALK, 0.0, 0.0), (KB, 10.0, 20.0), (KB, 20.0, 10.0), (WALK, 30.0, 0.0), (FREEFALL, 40.0, -10.0), (WALK, 50.0, -20.0), (SWIM, 60.0, -300.0), (JUMP, 70.0, -250.0), (WALK, 80.0, 0.0)]
    assert run(seq + [(WALK, 90.0, 0.0)] * 70, quad(-4000, 4000, 0, 0)) == []


def test_ledge_grab_and_climb_onto_a_step():
    up = [(WALK, -100.0 + 20 * i, 0.0) for i in range(3)]
    air = [(JUMP, -40.0, 30.0), (JUMP, -20.0, 60.0), (GRAB, -5.0, 40.0), (GRAB, -5.0, 40.0), (CLIMB, -5.0, 40.0), (CLIMB, -5.0, 40.0)]
    top = [(IDLE, 30.0, 200.0)] * 6
    r = run(up + air + top + [(WALK, 40.0, 200.0)] * 70, STEP(200))
    assert r[0]["success"] and r[0]["landing"]["ledge"]


def test_blank_frame_in_flight_and_censoring():
    seq = leap(100, 6)[:6] + [(0, 0.0, 0.0)] + [(WALK, 0.0, 0.0)] * 80
    r = run(seq, STEP(100))
    assert r[0]["end"] == "lost" and not r[0]["success"] and not r[0]["censored"]
    tail = run(leap(100, 6)[:7], STEP(100))
    assert tail[0]["censored"] and L.rate(tail)["attempts"] == 0


def test_the_real_course_mesh_holds_the_floor_under_the_stake():
    h, ny = L.Mesh.level(9).floor([260.0], [2100.0], [900.0])
    assert h[0] == pytest.approx(768.0) and ny[0] == pytest.approx(1.0)


def test_wall_hours_scale_the_last_logged_minute_to_the_telemetry(tmp_path):
    (tmp_path / "log.jsonl").write_text('{"minutes": 1.0, "tick": 500, "start_tick": 0}\n{"minutes": 2.0, "tick": 1000, "start_tick": 0}\n')
    assert L.wall(tmp_path, 1200, 16) == pytest.approx(16 * 2.0 / 60 * 1.2)


TEL = np.dtype([("level", "<i2"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("action", "<u4"), ("health", "<i2")])


def feed(stream, seq, level=16):
    out = []
    for t, (a, x, y) in enumerate(seq):
        out += stream.step(t, np.array([(level, x, y, 0.0, a, 0x880)], TEL))
    return out


def test_stream_emits_each_resolved_attempt_once_as_the_offline_scorer_does():
    s = L.Stream(1, "on")
    s.meshes = {16: L.Mesh(STEP(100))}
    seq = leap(100, 6)
    assert feed(s, seq) == [(0, r["tick"], r["success"]) for r in run(seq, STEP(100)) if not r["censored"]] == [(0, 3, True)]


def test_stream_shuffled_keeps_the_rate_but_not_the_link(monkeypatch):
    monkeypatch.setattr(L, "jumps", lambda lv, pos, act, hp, meshes, body: [{"tick": int(k), "censored": False, "success": bool(act[k] == 2)} for k in np.flatnonzero(act > 0)])
    seq = [((2 if (t // 5) % 4 == 0 else 1) if t % 5 == 0 else 0, 0.0, 0.0) for t in range(4000)]
    true = [(0, o, s) for _, o, s in feed(L.Stream(1, "on"), seq)]
    shuf = feed(L.Stream(1, "shuffled", seed=3), seq)
    assert [o for _, o, _ in shuf] == [o for _, o, _ in true]
    assert abs(np.mean([s for _, _, s in shuf]) - np.mean([s for _, _, s in true])) < 0.05
    assert np.mean([a == b for (_, _, a), (_, _, b) in zip(shuf, true) if b]) < 0.5
