import math

import numpy as np
import pytest

from couch.adapter import make
from couch.adapter.base import STICK
from couch.adapter.doom import BUTTONS, LOOK, MOVE, STRAFE, TELEM, TURN, Doom, action
from couch.configs import load

CFG = load("doom")["adapter"]


def pad(cell=12, *on):
    return [cell] + [int(b in on) for b in BUTTONS]


@pytest.fixture
def solo(tmp_path):
    g = Doom(7, CFG | {"bots": 0}, ini=tmp_path / "_vizdoom.ini")
    yield g
    g.close()


def run(g, p, k):
    t, dones = g.g.get_episode_time(), [g.step(p) for _ in range(k)]
    return g.row(), g.g.get_episode_time() - t, dones


def test_pad_mapping():
    assert action(pad()) == [0, 0, 0, 0, 0, 0, 0]
    assert action(pad(STICK["forward"]))[:3] == [MOVE[2], 0, 0] and action(pad(STICK["back"]))[0] == -MOVE[2]
    assert action(pad(STICK["half_forward"]))[0] == MOVE[1] == MOVE[2] / 2 and math.isclose(TURN[1], TURN[2] / 4, rel_tol=1e-3)
    assert action(pad(STICK["right"]))[:2] == [0, TURN[2]] and action(pad(STICK["half_left"]))[:2] == [0, -TURN[1]]
    fr = action(pad(STICK["forward_right"]))
    assert math.isclose(fr[0], MOVE[2] / 2 ** 0.5) and math.isclose(fr[1], TURN[2] / 2 ** 0.5)
    assert action(pad(12, "C_LEFT"))[2] == -STRAFE and action(pad(12, "C_RIGHT"))[2] == STRAFE and action(pad(12, "C_LEFT", "C_RIGHT"))[2] == 0
    assert action(pad(12, "C_UP"))[3] == LOOK and action(pad(12, "C_DOWN"))[3] == -LOOK
    assert action(pad(12, "A"))[4:] == [1, 0, 0] and action(pad(12, "B"))[4:] == [0, 1, 0] and action(pad(12, "Z"))[4:] == [0, 0, 1]
    assert action(pad(12, "START")) == action(pad())
    assert action([12, 1], ("Z",))[6] == 1 and action([12, 1, 1], ("START", "A"))[4:] == [1, 0, 0]


def test_pad_moves_the_marine(solo):
    a, tics, _ = run(solo, pad(), 10)
    assert tics == 35
    b, _, _ = run(solo, pad(STICK["forward"]), 10)
    th = math.radians(a["angle"])
    assert (b["x"] - a["x"]) * math.cos(th) + (b["y"] - a["y"]) * math.sin(th) > 100
    c, _, _ = run(solo, pad(STICK["right"]), 4)
    assert (c["angle"] - b["angle"]) % 360 > 180
    d, _, _ = run(solo, pad(12, "C_UP"), 4)
    assert d["pitch"] < c["pitch"]
    e, _, _ = run(solo, pad(12, "C_RIGHT"), 10)
    th = math.radians(d["angle"])
    assert (e["x"] - d["x"]) * math.sin(th) - (e["y"] - d["y"]) * math.cos(th) > 50


def test_match_timeout_restarts(tmp_path):
    g = Doom(3, CFG | {"bots": 1, "minutes": 1 / 60}, ini=tmp_path / "_vizdoom.ini")
    try:
        _, _, dones = run(g, pad(), 25)
        assert dones.index(True) == 9 and sum(dones) == 2 and g.match == 2
        assert g.row()["tick"] < 35 and g.frame().shape == (240, 320, 3)
    finally:
        g.close()


def test_death_respawns(tmp_path):
    g = Doom(5, CFG | {"bots": 1}, ini=tmp_path / "_vizdoom.ini")
    try:
        g.g.send_game_command("kill")
        r, _, dones = run(g, pad(), 1)
        assert r["dead"] == 1 and r["health"] <= 0 and not dones[0]
        _, _, dones = run(g, pad(), 30)
        r = g.row()
        assert sum(dones) == 1 and r["dead"] == 0 and r["health"] == 100 and r["life"] == 1 and g.match == 0
    finally:
        g.close()


def test_parallel_fleet(tmp_path):
    env = make("doom", 3, tmp_path, 11, shards=2, bots=2)
    try:
        assert env.n == 3 and env.factors == [25] + [2] * 8 and env.frame_hw == (240, 320) and len(env.procs) == 2
        f = env.step(np.tile(pad(), (3, 1)))
        assert f.shape == (3, 240, 320, 3) and f.dtype == np.uint8 and env.dones().all()
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = np.concatenate([rng.integers(0, 25, (3, 1)), rng.integers(0, 2, (3, 8))], 1)
            env.send(p)
            f = env.recv().copy()
        t = env.telem()
        assert t.dtype == TELEM and t.shape == (3,) and (t["tick"] == 1 + 21 * 35 // 10).all() and (t["match"] == 0).all()
        assert len({(float(x), float(y)) for x, y in zip(t["x"], t["y"])}) == 3 and not (f[0] == f[1]).all()
        assert env.live().all() and env.latency_ms() is None
    finally:
        env.close()
    assert not any(p.is_alive() for p in env.procs)
