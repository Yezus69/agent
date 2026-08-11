"""GOLDEN — rl.actions: the factored action space round-trips exactly.

A silent mis-mapping here would mean the learner's action head 3 drives
a different button than the one it is credited with, and no loss curve
would ever show it. So the round-trip is checked over the WHOLE space.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.actions import (  # noqa: E402
    N64_ACTION_SPEC, ActionSpec, factored_to_indices, indices_to_factored)
from sm64rl.env.actions import (  # noqa: E402
    ACTION_HEAD_CARDINALITIES, ACTION_HEAD_NAMES)
from sm64rl.env.env_pool import ControllerState  # noqa: E402


def test_spec_matches_the_substrate() -> None:
    assert N64_ACTION_SPEC.head_names == tuple(ACTION_HEAD_NAMES)
    assert N64_ACTION_SPEC.cardinalities == tuple(
        ACTION_HEAD_CARDINALITIES[name] for name in ACTION_HEAD_NAMES)
    assert N64_ACTION_SPEC.n_heads == 6
    assert N64_ACTION_SPEC.onehot_dim == 25 + 2 + 2 + 2 + 2 + 5


def test_full_roundtrip_over_the_whole_space() -> None:
    spec = N64_ACTION_SPEC
    seen = 0
    for stick in range(spec.cardinalities[0]):
        for a in range(2):
            for b in range(2):
                for z in range(2):
                    for start in range(2):
                        for c in range(spec.cardinalities[5]):
                            indices = np.array([stick, a, b, z, start, c],
                                               dtype=np.int64)
                            action = indices_to_factored(indices)
                            back = factored_to_indices(action)
                            assert (back == indices).all(), (indices, back)
                            # and the native controller encoding survives
                            control = ControllerState.from_factored_action(
                                action.as_dict())
                            assert -128 <= control.stick_x <= 127
                            assert 0 <= control.buttons <= 0xFFFF
                            seen += 1
    assert seen == 25 * 2 * 2 * 2 * 2 * 5 == 2000


def test_onehot_layout() -> None:
    spec = N64_ACTION_SPEC
    indices = np.array([[3, 1, 0, 1, 0, 4]], dtype=np.int64)
    onehot = spec.onehot(indices)
    assert onehot.shape == (1, spec.onehot_dim)
    assert onehot.sum() == spec.n_heads
    offsets, offset = [], 0
    for cardinality in spec.cardinalities:
        offsets.append(offset)
        offset += cardinality
    for head, index in enumerate(indices[0]):
        assert onehot[0, offsets[head] + index] == 1.0
    batched = spec.onehot(np.zeros((2, 5, spec.n_heads), dtype=np.int64))
    assert batched.shape == (2, 5, spec.onehot_dim)


def test_neutral_and_uniform() -> None:
    spec = N64_ACTION_SPEC
    neutral = indices_to_factored(spec.neutral())
    assert neutral.as_native_controller() == (0, 0, 0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        indices = spec.uniform(rng)
        assert all(0 <= indices[h] < spec.cardinalities[h]
                   for h in range(spec.n_heads))
        indices_to_factored(indices)


def test_spec_validation() -> None:
    try:
        ActionSpec(("a", "b"), (2,))
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched spec accepted")
    try:
        ActionSpec(("a",), (1,))
    except ValueError:
        return
    raise AssertionError("degenerate head accepted")


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_actions")
