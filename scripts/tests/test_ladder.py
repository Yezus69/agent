import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SPEC = importlib.util.spec_from_file_location("ladder", Path(__file__).resolve().parents[1] / "ladder.py")
L = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(L)

WALK, KO, DEAD = 0x04000440, 0x00020461, 0x00021316
GROUNDS = (16, (-1200.0, 300.0, 4200.0))
DOOR = (16, (0.0, 300.0, -3155.0))
LOBBY = (6, (0.0, 300.0, 0.0))
ROOM = (6, (-3122.0, 300.0, -793.0))
BOB = (9, (-4000.0, 300.0, 6000.0))
LAWN = (9, (260.0, 770.0, 1920.0))
BLANK = (0, (0.0, 0.0, 0.0))
SELECT = (9, (0.0, 0.0, 0.0))


def play(*segments):
    rows = [(lv, p, hp, a) for (lv, p), k, hp, a in segments for _ in range(k)]
    level = np.array([r[0] for r in rows])
    pos = np.array([r[1] for r in rows], np.float32)
    hp = np.array([r[2] for r in rows])
    act = np.array([r[3] for r in rows], np.int64)
    return level, pos, hp, act


def test_a_walk_in_is_one_power_on_life_and_blank_frames_do_not_split_it():
    lv = play((GROUNDS, 30, 0x880, WALK), (DOOR, 10, 0x880, WALK), (BLANK, 3, 0, 0), (LOBBY, 20, 0x880, WALK), (ROOM, 10, 0x880, WALK), (SELECT, 50, 0, 0), (BOB, 40, 0x880, WALK))
    out = L.lives(*lv)
    assert len(out) == 1 and out[0]["kind"] == "power-on" and out[0]["deepest"] == 4
    assert out[0]["first"][2] == 43 and out[0]["first"][3] == 63 and out[0]["first"][4] == 123


def test_a_grounds_death_then_the_castle_is_a_respawn_life_not_a_walk_in():
    lv = play((GROUNDS, 30, 0x880, WALK), (GROUNDS, 5, 0x180, KO), (GROUNDS, 5, 0xFF, DEAD), (BLANK, 3, 0, 0), (DOOR, 20, 0x880, WALK), (LOBBY, 20, 0x880, WALK))
    out = L.lives(*lv)
    assert [x["kind"] for x in out] == ["power-on", "respawn"]
    assert out[0]["deepest"] == 0 and out[0]["death_level"] == 16 and out[1]["deepest"] == 2


def test_a_restart_starts_a_new_power_on_life():
    lv = play((GROUNDS, 30, 0x880, WALK), (LOBBY, 30, 0x880, WALK), (GROUNDS, 30, 0x880, WALK))
    out = L.lives(*lv, restarts=[60])
    assert [x["kind"] for x in out] == ["power-on", "power-on"] and out[0]["why"] == "restart" and out[1]["deepest"] == 0


def test_a_painting_room_jump_that_reaches_bob_within_3_s_is_a_success_and_others_are_not():
    from landings import Mesh
    JUMP = 0x03000880
    lv = play((ROOM, 20, 0x880, WALK), (ROOM, 5, 0x880, JUMP), (ROOM, 25, 0x880, WALK), (ROOM, 10, 0x880, JUMP), (SELECT, 10, 0, 0), (BOB, 20, 0x880, WALK),
              (LOBBY, 10, 0x880, WALK), (LOBBY, 5, 0x880, JUMP), (LOBBY, 20, 0x880, WALK))
    level, pos, hp, act = lv
    D = {"level": level[:, None], "pos": pos[:, None], "health": hp[:, None], "action": act[:, None]}
    out = L.painting(D, 0, Mesh.level(6))
    assert [(j["tick"], j["bob"], j["lag"]) for j in out] == [(20, False, None), (50, True, 10)]
