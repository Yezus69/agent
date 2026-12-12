import numpy as np
import pytest

from couch.adapter.base import CELLS, STICK, stick_dir
from scripts.motion_challenge import MotionChallenge, rotation_table


def test_rotations_preserve_tilt_and_rest():
    ids = np.arange(CELLS)
    lookup = rotation_table(np.array([0, 90, -90, 180]))
    np.testing.assert_array_equal(lookup[0], ids)
    xy = np.array([stick_dir(c) for c in ids])
    for row in lookup:
        np.testing.assert_array_equal(xy[row, 2], xy[:, 2])
    assert lookup[:, STICK["forward"]].tolist() == [22, 10, 14, 2]
    assert (lookup[:, STICK["center"]] == STICK["center"]).all()


def test_matched_assignment_independent_onset_and_live_requests():
    test = MotionChallenge(7, 2, 2, [90], 2, 0)
    ready = np.array([True, False, True, True])
    pads = np.array([[22, 1], [14, 0], [12, 0], [22, 0]], np.uint8)
    test.apply(10, pads, ready)
    assert test.onset.tolist() == [10, -1, -1, 10]
    assert pads.tolist() == [[10, 1], [14, 0], [12, 0], [10, 0]]
    for tick in [11, 12]:
        pads[:] = [14, 1]
        test.apply(tick, pads, np.ones(4, bool))
    assert pads.tolist() == [[14, 1], [22, 1], [22, 1], [14, 1]]
    assert test.count.tolist() == [2, 2, 2, 2]


def test_blinded_delay_precedes_turn():
    test = MotionChallenge(13, 8, 3, [-45, 45], 1, 7)
    assert sorted(test.delays[:8]) == list(range(8))
    for x in [test.angles, test.delays]:
        np.testing.assert_array_equal(x, np.tile(x[:8], 3))
    pads = np.empty((24, 2), dtype=np.uint8)
    for tick in range(9):
        pads[:] = [22, 1]
        test.apply(tick, pads, np.ones(24, bool))
        assert (pads[test.delays > tick] == [12, 0]).all()
        assert (pads[test.delays < tick] == [22, 1]).all()
        assert (pads[test.delays == tick, 0] != 22).all()
    assert (test.count == 1).all()


def test_bad_protocol():
    with pytest.raises(ValueError):
        MotionChallenge(1, 4, 1, [180], 0, 0)


def test_no_motion_or_zero_rotation_is_not_exposure():
    test = MotionChallenge(91, 2, 1, [0], 5, 0)
    x = np.array([[12, 0], [20, 1]], dtype=np.uint8)
    test.apply(0, x, np.ones(2, dtype=bool))
    assert test.onset.tolist() == [-1, 0]
    assert test.count.tolist() == [0, 0]
    assert x.tolist() == [[12, 0], [20, 1]]
