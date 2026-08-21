"""GOLDEN — mind.obs: the deployment contract's ONE observation shape.

The property this file exists to defend is not the arithmetic; it is
that the vector a training row carries and the vector an acting decision
carries are DRAWN FROM ONE DISTRIBUTION. Measured at HEAD 96fc95c, three
channels of the goal-meta block told the model which one it was in:

  vec[42] (hindsight source)  1 on ~80% of training rows,
                              0.0000 across all 153,140 acted rows
  vec[44] (novelty source)    ~0 training, 0.96 acting
  vec[48] (goal age)          pinned to 0 in training, rising in the wild

A model that can read its own distribution off an input channel is not
being evaluated on what it was trained for. L-71 retires the source
one-hots entirely (where a goal came from is not a fact the policy
should behave differently about) and makes the age honest on both sides.

CPU-only, no torch, no emulator.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from mind.obs import (  # noqa: E402
    ACTION_DIM, GOAL_META_DIM, MEMORY_DIM, VEC_ACT, VEC_DIM, VEC_EVENTS,
    VEC_GOAL, VEC_MEMORY, VEC_REWARD, build_vec, goal_meta,
    goal_meta_hindsight, onehot_action, symlog)

SOURCES = ("hindsight", "reasoner", "novelty", "frontier", "ring",
           "portal", "", "anything-at-all")


def test_the_goal_source_is_not_encoded() -> None:
    """L-71: no channel may distinguish training from acting."""

    blocks = [goal_meta(True, source, 50) for source in SOURCES]
    reference = blocks[0]
    for source, block in zip(SOURCES, blocks):
        assert np.array_equal(block, reference), (
            f"source {source!r} leaves a fingerprint in the goal block: "
            f"the model can read whether it is training or acting")
    assert np.array_equal(goal_meta_hindsight(50), reference), (
        "the block a relabelled row trains under differs from the block "
        "an acted decision carries")
    assert not blocks[0][1:7].any(), "slots 1..6 must be reserved zeros"
    assert blocks[0][0] == 1.0
    print("PASS the goal source is not encoded (L-71)")


def test_goal_age_is_honest_on_both_sides() -> None:
    ages = [goal_meta_hindsight(t)[7] for t in (0, 10, 100, 999, 5000)]
    assert ages == sorted(ages), ages
    assert ages[0] == 0.0 and ages[-1] == 1.0        # clamped at 1000
    assert abs(ages[2] - 0.1) < 1e-6
    assert goal_meta(True, "novelty", 100)[7] == ages[2], (
        "an acted goal's age and a relabelled goal's age are the same "
        "quantity measured the same way")
    print("PASS goal age is honest on both sides")


def test_no_goal_is_all_zero() -> None:
    block = goal_meta(False, "ring", 900)
    assert block.shape == (GOAL_META_DIM,) and not block.any()
    print("PASS a goalless decision carries an all-zero goal block")


def test_build_vec_lays_the_contract_out_exactly() -> None:
    indices = (7, 1, 0, 1, 0)
    events = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    memory = np.linspace(-1.0, 1.0, MEMORY_DIM).astype(np.float32)
    vec = build_vec(indices, -5.0, events, goal_meta(True, "ring", 200),
                    memory)
    assert vec.shape == (VEC_DIM,) and vec.dtype == np.float32
    assert np.array_equal(vec[VEC_ACT], onehot_action(indices))
    assert vec[VEC_ACT].sum() == 5.0 and ACTION_DIM == 36
    assert abs(float(vec[VEC_REWARD]) - symlog(-5.0)) < 1e-6
    assert np.array_equal(vec[VEC_EVENTS], events)
    assert np.array_equal(vec[VEC_MEMORY], memory)
    assert float(vec[VEC_GOAL][0]) == 1.0
    # first step of an episode: no previous action exists
    fresh = build_vec(None, 0.0, events, goal_meta(False, "", 0), memory)
    assert not fresh[VEC_ACT].any()
    print("PASS build_vec lays the contract out exactly")


def test_bad_blocks_are_refused() -> None:
    events = np.zeros(4, dtype=np.float32)
    memory = np.zeros(MEMORY_DIM, dtype=np.float32)
    good = goal_meta(True, "ring", 0)
    for kwargs in ({"events": np.zeros(3, dtype=np.float32)},
                   {"goal": np.zeros(7, dtype=np.float32)},
                   {"memory": np.zeros(MEMORY_DIM + 1, dtype=np.float32)}):
        call = {"prev_action_indices": None, "prev_reward": 0.0,
                "events": events, "goal": good, "memory": memory}
        call.update(kwargs)
        try:
            build_vec(**call)
        except ValueError:
            continue
        raise AssertionError(f"accepted a malformed block: {list(kwargs)}")
    try:
        onehot_action((25, 0, 0, 0, 0))       # stick has 25 categories
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an out-of-range head index")
    print("PASS malformed blocks are refused")


if __name__ == "__main__":
    test_the_goal_source_is_not_encoded()
    test_goal_age_is_honest_on_both_sides()
    test_no_goal_is_all_zero()
    test_build_vec_lays_the_contract_out_exactly()
    test_bad_blocks_are_refused()
    print("ALL PASS mind obs")
