"""GOLDEN — rl.goals: a goal is a picture, and hindsight makes the data.

Two properties are load-bearing here.

TELESCOPING. The goal term is potential-based with a shaping discount of
1, so a window that wanders out and comes back must be worth exactly the
per-decision step cost and nothing else. Every dense signal this program
built before was farmable in some direction (standing still paid, aiming
paid, falling paid), and each one cost a night of GPU time to find out.

HINDSIGHT NEEDS NO HISTORY. `test_cold_start_needs_no_history` builds a
relabeller with an empty bank, no reachability metric, and one window of
made-up states, and requires a usable goal and a dense reward out of it.
On a fresh game that is the whole situation, and a component that
silently requires a corpus is rejected in review.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.goals import (  # noqa: E402
    Goal, GoalBank, GoalPotential, HindsightRelabeler)

SIZE = 16


def _image(value: int) -> np.ndarray:
    return np.full((SIZE, SIZE, 3), value % 256, dtype=np.uint8)


def _state(x: float, y: float = 0.0, z: float = 0.0,
           scene=(16, 1)) -> GameState:
    return GameState(valid=True, position=(x, y, z), counters=(0,),
                     scene=tuple(scene), alive=True, frozen=False,
                     in_world=True)


def _goal(x: float, scene=(16, 1), source: str = "novelty") -> Goal:
    return Goal(pixels=_image(int(x) % 200), position=(x, 0.0, 0.0),
                scene=tuple(scene), source=source)


def test_goal_rejects_anything_that_is_not_an_image() -> None:
    for bad in (np.zeros((SIZE, SIZE, 3), dtype=np.float32),
                np.zeros((SIZE, SIZE), dtype=np.uint8),
                [[0]]):
        try:
            Goal(pixels=bad, position=(0.0,), scene=(1,), source="novelty")
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"accepted a non-image goal: {type(bad)}")
    for missing in ({"position": ()}, {"source": ""}):
        kwargs = {"pixels": _image(1), "position": (0.0,), "scene": (1,),
                  "source": "novelty", **missing}
        try:
            Goal(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted a goal missing {list(missing)}")


def test_goal_bank_round_trip_and_eviction() -> None:
    bank = GoalBank(SIZE, capacity=3)
    for index in range(3):
        assert bank.add(_goal(index * 100.0)) == index
    assert len(bank) == 3
    # Full: the oldest NON-reasoner goal goes, because a proposed goal is
    # scarcer than one the agent minted for itself.
    bank.goals[1] = Goal(pixels=bank.image(1), position=(100.0, 0.0, 0.0),
                         scene=(16, 1), source="reasoner")
    bank.add(_goal(999.0))
    assert len(bank) == 3
    assert any(g.source == "reasoner" for g in bank.goals), \
        "eviction threw away the reasoner's goal first"

    with tempfile.TemporaryDirectory() as directory:
        bank.save(Path(directory))
        restored = GoalBank.load(Path(directory))
    assert restored is not None and len(restored) == len(bank)
    assert restored.goals[0].position == bank.goals[0].position
    assert np.array_equal(restored.image(0), bank.image(0))


def test_potential_falls_back_to_euclidean_without_a_metric() -> None:
    potential = GoalPotential(metric=None, fallback_scale=100.0)
    assert potential.learned is False
    goal = _goal(1000.0)
    near, far = _state(900.0), _state(0.0)
    assert potential.value(near, goal) > potential.value(far, goal)
    assert abs(potential.value(far, goal) + 10.0) < 1e-6

    # Two rooms are not two views of one coordinate frame. Without a
    # learned metric there is no honest cross-scene number, so the
    # potential goes FLAT rather than inventing one.
    elsewhere = _state(0.0, scene=(6, 1))
    assert potential.value(elsewhere, goal) == 0.0

    assert potential.reached(_state(1000.0), goal, 150.0) is True
    assert potential.reached(_state(700.0), goal, 150.0) is False
    assert potential.reached(_state(1000.0, scene=(6, 1)), goal, 150.0) is False


def _relabeler(fraction: float = 1.0, capacity: int = 32,
               **kwargs) -> HindsightRelabeler:
    return HindsightRelabeler(
        n_envs=2, capacity=capacity, channels=3,
        potential=GoalPotential(metric=None, fallback_scale=100.0),
        bank=GoalBank(SIZE, capacity=8), goal_bonus=10.0, goal_radius=150.0,
        progress_weight=1.0, step_cost=0.002, clip=20.0,
        fraction=fraction, seed=0, **kwargs)


def test_hindsight_picks_a_goal_the_window_actually_reached() -> None:
    relabeler = _relabeler()
    length = 16
    # Steps of 200 units against a 150-unit arrival radius, so the ONLY
    # state inside the radius is the goal's own -- otherwise arrival is
    # legitimately paid one step early and the assertion below is wrong
    # about the mechanism rather than about the code.
    for slot in range(length):
        relabeler.record(0, slot, _state(slot * 200.0),
                         base_reward=-0.002)
    rows = np.arange(length, dtype=np.int64)[None, :]
    is_first = np.zeros((1, length), dtype=bool)
    is_first[0, 0] = True
    answer = relabeler.relabel(np.array([0]), rows, is_first)

    goal_row = int(answer["goal_row"][0])
    assert goal_row >= length // 2, (
        "a hindsight goal must come from the BACK of the window, or most of "
        "the window is not 'before' it and the shaping term shapes nothing")
    assert bool(answer["relabelled"][0]) is True
    assert bool(answer["terminal"][0, goal_row]), \
        "the step the goal was taken from IS the step it is reached at"
    assert answer["terminal"][0].sum() == 1, "arrival is paid once"
    assert float(answer["reward"][0, goal_row]) > 9.0, "no arrival bonus"


def test_a_loop_is_worth_exactly_the_step_cost() -> None:
    """Out and back must telescope to zero progress. This is the whole
    reason the shaping discount is 1.0 (see rl.reward's measurement)."""

    relabeler = _relabeler(fraction=0.0)
    bank = relabeler.bank
    reference = bank.add(_goal(5000.0))
    walk = list(range(8)) + list(range(8))[::-1]
    for slot, step in enumerate(walk):
        relabeler.record(0, slot, _state(step * 100.0),
                         goal_ref=reference, base_reward=-0.002)
    rows = np.arange(len(walk), dtype=np.int64)[None, :]
    is_first = np.zeros((1, len(walk)), dtype=bool)
    is_first[0, 0] = True
    answer = relabeler.relabel(np.array([0]), rows, is_first)
    assert int(answer["goal_row"][0]) == -1, "kept the stored goal, as asked"

    total = float(answer["reward"][0].sum())
    expected = -0.002 * len(walk)
    assert abs(total - expected) < 1e-3, (
        f"a loop earned {total:.4f}, not the step cost {expected:.4f}: the "
        f"goal term is farmable by pacing")

    # And a one-way approach earns the change in potential, no more.
    for slot in range(len(walk)):
        relabeler.record(1, slot, _state(slot * 100.0),
                         goal_ref=reference, base_reward=-0.002)
    straight = relabeler.relabel(np.array([1]), rows, is_first)
    gain = float(straight["reward"][0].sum()) + 0.002 * len(walk)
    assert abs(gain - (len(walk) - 1) * 100.0 / 100.0) < 1e-2, gain


def test_relabelling_keeps_what_the_environment_paid() -> None:
    """THE STAR MUST SURVIVE HINDSIGHT. Measured 2026-08-12, adversarial
    review of the goal stack, reproduced end to end.

    `_reward_series` composed a reward out of three terms -- the step
    cost, goal shaping, and the arrival bonus -- and the learner used it
    for EVERY sampled sequence, not only the relabelled ones. Everything
    else the environment paid was stored in replay and then thrown away:
    the progress counter (on this game's adapter that is the STAR, the
    only channel the mission's objective ever fires), the death penalty,
    the scene-discovery bonus, novelty. `is_terminal` was overwritten too,
    so a death was neither costly nor absorbing.

    An episode that took a star at step 5 (+10) and died at step 7 (-1)
    reached the learner as eight copies of the step cost, with no
    terminal anywhere. The cheapest behaviour under the reward it
    actually optimised was to die immediately.

    Relabelling changes what the agent was TRYING to do. It must not
    change what happened to it.
    """

    length, star_at, death_at = 12, 5, 7
    rows = np.arange(length, dtype=np.int64)[None, :]
    is_first = np.zeros((1, length), dtype=bool)
    is_first[0, 0] = True

    def series(with_events: bool):
        # Two relabellers at the SAME seed draw the same hindsight goal,
        # so the difference between the two series is exactly the events.
        relabeler = _relabeler(fraction=1.0)
        for slot in range(length):
            base, terminated = -0.002, False
            if with_events and slot == star_at:
                base += 10.0                   # a progress counter moved
            if with_events and slot == death_at:
                base -= 1.0                    # and then it died
                terminated = True
            relabeler.record(0, slot, _state(slot * 200.0), goal_ref=-1,
                             base_reward=base, terminated=terminated)
        answer = relabeler.relabel(np.array([0]), rows, is_first)
        assert bool(answer["relabelled"][0]), "hindsight did not fire"
        return answer

    lived, happened = series(False), series(True)
    difference = happened["reward"][0] - lived["reward"][0]

    assert abs(float(difference[star_at]) - 10.0) < 1e-4, (
        f"the star reached the learner as {float(difference[star_at]):.3f} "
        f"instead of +10: hindsight discarded the only channel this game's "
        f"objective ever fires")
    assert abs(float(difference[death_at]) + 1.0) < 1e-4, (
        f"dying reached the learner as {float(difference[death_at]):.3f} "
        f"instead of -1: the cheapest behaviour under a reward that does "
        f"not charge for death is to die immediately")
    assert bool(happened["terminal"][0, death_at]), (
        "a death is not terminal after relabelling, so the learner "
        "bootstraps straight through it")
    assert not bool(lived["terminal"][0, death_at]), (
        "the control window is terminal there too; the test is not "
        "measuring what it claims to")


def test_cold_start_needs_no_history() -> None:
    """An empty bank, no metric, one window: still a goal and a gradient."""

    relabeler = _relabeler()
    assert len(relabeler.bank) == 0
    assert relabeler.potential.learned is False
    length = 12
    for slot in range(length):
        relabeler.record(0, slot, _state(slot * 50.0),
                         base_reward=-0.002)
    rows = np.arange(length, dtype=np.int64)[None, :]
    is_first = np.zeros((1, length), dtype=bool)
    is_first[0, 0] = True
    answer = relabeler.relabel(np.array([0]), rows, is_first)
    assert int(answer["goal_row"][0]) >= 0
    reward = answer["reward"][0]
    assert float(reward[1:].sum()) > 0.0, (
        "hindsight produced no gradient from the agent's own trajectory; on "
        "a fresh game that is the only data there is")
    assert relabeler.report()["relabels"] == 1


def test_invalid_steps_are_skipped_not_scored() -> None:
    relabeler = _relabeler()
    length = 10
    for slot in range(length):
        relabeler.record(0, slot, GameState.invalid())
    rows = np.arange(length, dtype=np.int64)[None, :]
    is_first = np.zeros((1, length), dtype=bool)
    answer = relabeler.relabel(np.array([0]), rows, is_first)
    assert int(answer["goal_row"][0]) == -1
    assert float(np.abs(answer["reward"]).sum()) == 0.0


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_goals")
