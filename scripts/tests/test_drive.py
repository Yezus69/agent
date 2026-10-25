import importlib.util
from pathlib import Path

import numpy as np
import torch

SPEC = importlib.util.spec_from_file_location("drive", Path(__file__).resolve().parents[1] / "drive.py")
drive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(drive)

TEL = np.dtype([("level", "<i2"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("health", "<i2"), ("action", "<u4"), ("stars", "<i2")])
BLANK = (0, 0.0, 0.0, 0.0, 0, 0, 0)
DOOR = (16, 0.0, 800.0, -3155.0, 0x880, 0x04000440, 0)
LOBBY = (6, 0.0, 300.0, 0.0, 0x880, 0x04000440, 0)
PAINTING = (6, -3122.0, 300.0, -793.0, 0x880, 0x04000440, 0)
COURSE = (9, -4000.0, 300.0, 6000.0, 0x880, 0x04000440, 0)
POST = (9, 260.0, 770.0, 1920.0, 0x880, 0x04000440, 0)
HURT = (9, -4000.0, 300.0, 6000.0, 0x180, 0x00020461, 0)
DEAD = (9, -4000.0, 300.0, 6000.0, 0xFF, 0x00021316, 0)
MOAT = (16, -2000.0, -200.0, 0.0, 0x10D, 0x300032C4, 0)
DROWNED = (16, -2000.0, -200.0, 0.0, 0xFF, 0x300032C4, 0)


def play(tmp_path, ticks):
    route = drive.Route(tmp_path, len(ticks[0]))
    for row in ticks:
        route(np.array(list(row), TEL), None, np.ones(len(row), bool), torch.zeros(len(row), 2), None)
    return route


def test_blank_transition_frames_are_not_deaths(tmp_path):
    r = play(tmp_path, [(BLANK,), (BLANK,), (DOOR,), (BLANK,), (LOBBY,), (PAINTING,), (BLANK,), (BLANK,), (COURSE,), (POST,)])
    assert not r.died[0]
    assert r.clean[0] == 5 and r.best[0] == 5


def test_a_real_death_freezes_before_death(tmp_path):
    r = play(tmp_path, [(DOOR,), (LOBBY,), (PAINTING,), (COURSE,), (HURT,), (DEAD,), (DEAD,), (BLANK,), (PAINTING,), (BLANK,), (COURSE,), (POST,)])
    assert r.died[0]
    assert r.clean[0] == 4 and r.best[0] == 5


def test_drowning_is_a_death(tmp_path):
    r = play(tmp_path, [(DOOR, DOOR), (MOAT, DOOR), (DROWNED, DOOR), (BLANK, BLANK), (LOBBY, LOBBY)])
    assert r.died.tolist() == [True, False]
    assert r.clean.tolist() == [1, 2]
