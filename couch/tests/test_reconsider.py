import numpy as np
import pytest
import torch

from couch.brain.reconsider import classify
from scripts.fit_reconsider import conflict, separate


def test_gate_precedes_first_control_difference():
    base = np.array([[12, 0], [12, 1], [12, 1]], dtype=np.uint8)
    changed = base.copy()
    changed[2, 1] = 0
    early = np.array([[[0], [1], [2]], [[3], [4], [8]], [[100], [150], [230]]], dtype=np.uint8)
    tick, state = separate(early, np.array([0, 0, 1]), np.arange(3), conflict(base, changed))
    assert tick == 1
    torch.testing.assert_close(classify(early[tick], state), torch.tensor([0, 0, 1]))


def test_reject_missing_contrast():
    x = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="indistinguishable"):
        separate(x, [0, 1], np.arange(2), 1)
    with pytest.raises(ValueError, match="no observations"):
        separate(x, [0, 1], np.arange(2), 0)
    with pytest.raises(ValueError, match="missing action"):
        conflict(x[0], x[1])
