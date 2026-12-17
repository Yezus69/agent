import numpy as np
import pytest

from scripts.repair import align, score, split
from scripts.repair_play import BUTTONS, interventions
from scripts.repair_review import indices, windows


def test_shared_clock_and_sustained_break():
    source = np.arange(36, dtype=np.uint8).reshape(12, 3)
    target = np.vstack([source[:2], source[4:]])
    assert align(source, target) == (4, 2, 8)
    assert split(np.array([0.0, 0.1, 0.0, 0.8, 0.9])) == 3


def test_half_stride_ties_keep_distinct_frames():
    ticks = np.arange(2, 34, 4)
    np.testing.assert_array_equal(indices(ticks, 4), np.arange(8))
    np.testing.assert_array_equal(indices(ticks + 1, 4), np.arange(1, 9))
    np.testing.assert_array_equal(indices(ticks, 1), ticks)


def test_same_end_controls_and_allowance():
    ref = np.eye(6)
    scrambled = ref[[0, 4, 3, 2, 1, 5]]
    still = np.repeat(ref[-1:], 6, axis=0)
    samples = np.stack(
        [np.vstack([ref, ref[:2]]), np.vstack([ref[-2:], ref])]
        + [np.vstack([ref[-1:], x, ref[:1]]) for x in [scrambled, still]]
    )
    result = score(windows(samples), ref, [0.1, 0.1])
    assert result["hit"].tolist() == [True, True, False, False]
    assert result["last"].all()
    assert result["shift"][:2].tolist() == [-1, 1]


def test_window_must_fit_and_use_valid_controls(tmp_path):
    path = tmp_path / "window.npz"
    pads = np.zeros((7, 4, 1 + len(BUTTONS)), dtype=np.uint8)
    np.savez(path, pads=pads, start=3, source=1)
    assert interventions(path, 7)[:2] == (3, 1)
    with pytest.raises(ValueError, match="window"):
        interventions(path, 6)
    pads[-1, -1, -1] = 2
    np.savez(path, pads=pads, start=3, source=1)
    with pytest.raises(ValueError, match="control"):
        interventions(path, 7)
