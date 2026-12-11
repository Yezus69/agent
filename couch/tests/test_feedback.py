import numpy as np
import pytest

from scripts.feedback import Shifted, shifted


def test_replay_moves_whole_executed_sequences_between_starts(tmp_path):
    pads = np.arange(24, dtype=np.uint8).reshape(4, 3, 2)
    tape = tmp_path / "tape.npz"
    np.savez(tape, pad=pads, intended=np.zeros_like(pads))
    control = Shifted(tape, buttons=("A",))
    control.reset(3)
    replay = np.stack([control.act(None, None) for _ in pads])
    np.testing.assert_array_equal(replay, pads[:, [2, 0, 1]])
    with pytest.raises(ValueError):
        control.reset(2)
    with pytest.raises(ValueError):
        shifted(pads[:, :1])
