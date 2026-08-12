"""GOLDEN — rl.reward: the generic primitives, including the property
that makes potential-based shaping safe.

The telescoping check is the important one: summing gamma*Phi(s') - Phi(s)
over any loop that returns to its start must be (nearly) zero, so no
policy can farm the shaping term by pacing back and forth.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.adapter import GameState  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.reward import (  # noqa: E402
    NoveltyCounts, RewardEngine, RewardSpec, SceneCounts, Target, distance)

SCENE = (16, 1)


def state(x, y=0.0, z=0.0, *, alive=True, stars=0, scene=SCENE,
          valid=True, in_world=True, frozen=False) -> GameState:
    return GameState(valid=valid, position=(x, y, z), counters=(stars,),
                     scene=scene, alive=alive, frozen=frozen,
                     in_world=in_world)


def spec(**kwargs) -> RewardSpec:
    config = Config(**kwargs)
    return RewardSpec.from_config(config)


def bare() -> RewardSpec:
    """No step cost, no novelty: isolate one term at a time."""

    return spec(reward_step_cost=0.0, reward_novelty_weight=0.0)


def test_distance() -> None:
    assert distance((0.0, 0.0, 0.0), (3.0, 4.0, 0.0)) == 5.0
    try:
        distance((0.0,), (0.0, 0.0))
    except ValueError:
        return
    raise AssertionError("mismatched widths accepted")


def test_progress_sign_and_scale() -> None:
    engine = RewardEngine(bare())
    target = Target(position=(1000.0, 0.0, 0.0), scene=SCENE, source="test")
    engine.begin(state(0.0), target)
    toward = engine.step(state(100.0))
    assert toward.reward > 0.0, toward
    engine.begin(state(0.0), target)
    away = engine.step(state(-100.0))
    assert away.reward < 0.0, away


def test_shaping_telescopes_over_a_loop() -> None:
    """Walk out and back: the shaping terms must cancel.

    This is the property that makes potential-based shaping unfarmable.
    At gamma == 1 the cancellation is exact; below it the residual is
    bounded by (1 - gamma) * sum |Phi(s_t)|, which is checked too rather
    than papered over with a magic tolerance.
    """

    import dataclasses

    target = Target(position=(2000.0, 0.0, 0.0), scene=SCENE, source="test")
    path = [0.0, 250.0, 700.0, 1200.0, 700.0, 250.0, 0.0]

    exact = dataclasses.replace(bare(), gamma=1.0)
    engine = RewardEngine(exact)
    engine.begin(state(path[0]), target)
    total = sum(engine.step(state(x)).reward for x in path[1:])
    assert abs(total) < 1e-9, total

    discounted = bare()
    engine = RewardEngine(discounted)
    engine.begin(state(path[0]), target)
    total = sum(engine.step(state(x)).reward for x in path[1:])
    bound = (1.0 - discounted.gamma) * sum(
        abs(engine.potential(state(x))) for x in path[:-1])
    assert abs(total) <= bound + 1e-9, (total, bound)
    assert bound < 0.1, bound


def test_death_counter_and_scene_semantics() -> None:
    engine = RewardEngine(bare())
    engine.begin(state(0.0), None)
    outcome = engine.step(state(0.0, alive=False))
    assert outcome.terminated and not outcome.truncated
    assert outcome.reason == "death"
    assert outcome.reward < 0.0

    engine = RewardEngine(bare())
    engine.begin(state(0.0), None)
    outcome = engine.step(state(0.0, stars=1))
    assert outcome.terminated and outcome.reason == "counter"
    assert outcome.reward > 0.0

    # Entering a scene the agent has not been in is a SCORED terminal
    # success, not a silent truncation. Before this, the stack paid
    # nothing for the only channel that says "somewhere structurally
    # new", and measured zero scene changes in 30 minutes of practice.
    scenes = SceneCounts()
    engine = RewardEngine(bare(), scenes=scenes)
    engine.begin(state(0.0), None)
    outcome = engine.step(state(0.0, scene=(6, 1)))
    assert outcome.terminated and not outcome.truncated
    assert outcome.reason == "scene_advance"
    assert outcome.components["scene"] == Config().reward_scene_bonus

    # ... and it DECAYS with familiarity, so a doorway cannot be farmed.
    engine.begin(state(0.0), None)
    again = engine.step(state(0.0, scene=(6, 1)))
    assert again.components["scene"] < outcome.components["scene"]
    assert abs(again.components["scene"]
               - Config().reward_scene_bonus / math.sqrt(2)) < 1e-6
    for _ in range(98):
        engine.begin(state(0.0), None)
        late = engine.step(state(0.0, scene=(6, 1)))
    assert late.components["scene"] < 0.11 * Config().reward_scene_bonus

    # Leaving the world entirely (a game over) is not progress: cut, unscored.
    engine = RewardEngine(bare(), scenes=SceneCounts())
    engine.begin(state(0.0), None)
    outcome = engine.step(state(0.0, scene=(1, 0), in_world=False))
    assert outcome.truncated and not outcome.terminated
    assert outcome.reason == "scene_exit"
    assert "scene" not in outcome.components


def test_reaching_the_target_is_a_one_shot_success() -> None:
    """The reach task's success bit -- what M1 is measured on.

    Arrival pays ONCE and, by default, does not end the episode: the
    nominated target is a place to act from, and terminating there would
    stop the agent a stride short of what it was sent to do. Paying per
    step instead would be straightforwardly farmable by standing still.
    """

    engine = RewardEngine(bare())
    target = Target(position=(1000.0, 0.0, 0.0), scene=SCENE, source="t")
    engine.begin(state(0.0), target)
    near_miss = engine.step(state(1000.0 - Config().target_reached_radius - 1))
    assert not near_miss.terminated and near_miss.reason != "target"
    arrival = engine.step(state(1000.0 - 10.0))
    assert arrival.reason == "target" and engine.reached_target
    assert not arrival.terminated
    assert arrival.components["target"] == Config().reward_target_bonus
    loitering = engine.step(state(1000.0 - 10.0))
    assert "target" not in loitering.components, "target bonus is farmable"
    # ... and it still terminates for anyone who asks it to.
    engine = RewardEngine(spec(reward_step_cost=0.0,
                               reward_novelty_weight=0.0,
                               terminate_on_target=True))
    engine.begin(state(0.0), target)
    assert engine.step(state(1000.0)).terminated

    # no target -> no target terminal, however far the agent walks
    engine = RewardEngine(bare())
    engine.begin(state(0.0), None)
    assert engine.step(state(1000.0)).reason == ""

    # a target in another scene is not reachable by coincidence
    engine = RewardEngine(bare())
    engine.begin(state(0.0), Target((0.0, 0.0, 0.0), (6, 1), "elsewhere"))
    outcome = engine.step(state(0.0))
    assert outcome.reason != "target"


def test_death_at_the_target_still_reads_as_death() -> None:
    engine = RewardEngine(bare())
    target = Target(position=(100.0, 0.0, 0.0), scene=SCENE, source="t")
    engine.begin(state(0.0), target)
    outcome = engine.step(state(100.0, alive=False))
    assert outcome.terminated and outcome.reason == "death"


def test_flags_can_disable_termination() -> None:
    engine = RewardEngine(spec(reward_step_cost=0.0,
                               reward_novelty_weight=0.0,
                               terminate_on_death=False,
                               terminate_on_scene_change=False,
                               terminate_on_target=False,
                               terminate_on_counter=False))
    engine.begin(state(0.0), None)
    outcome = engine.step(state(0.0, alive=False, scene=(6, 1), stars=1))
    assert not outcome.terminated and not outcome.truncated


def test_invalid_and_first_samples_score_nothing() -> None:
    engine = RewardEngine(spec())
    engine.begin(state(0.0), None)
    assert engine.step(GameState.invalid()).reward == 0.0
    engine = RewardEngine(spec())
    engine.begin(GameState.invalid(), None)
    assert engine.step(state(0.0)).reason == "first"


def test_step_cost_and_clip() -> None:
    engine = RewardEngine(spec(reward_novelty_weight=0.0))
    engine.begin(state(0.0), None)
    outcome = engine.step(state(0.0))
    assert outcome.reward == -Config().reward_step_cost

    engine = RewardEngine(spec(reward_novelty_weight=0.0,
                               reward_counter_bonus=1e6,
                               reward_clip=7.0))
    engine.begin(state(0.0), None)
    assert engine.step(state(0.0, stars=1)).reward == 7.0


def test_novelty_decays_with_revisits() -> None:
    counts = NoveltyCounts(cell=100.0)
    first = counts.visit(state(0.0))
    second = counts.visit(state(10.0))     # same cell
    third = counts.visit(state(500.0))     # new cell
    assert first == 1.0 and second < first and third == 1.0
    assert counts.cells == 2


def test_target_requires_provenance() -> None:
    for bad in ({"position": (), "scene": SCENE, "source": "x"},
                {"position": (0.0,), "scene": SCENE, "source": ""}):
        try:
            Target(**bad)
        except ValueError:
            continue
        raise AssertionError(f"bad target accepted: {bad}")


def test_closest_distance_tracks_best_approach() -> None:
    engine = RewardEngine(bare())
    target = Target(position=(1000.0, 0.0, 0.0), scene=SCENE, source="t")
    engine.begin(state(0.0), target)
    for x in (200.0, 600.0, 900.0, 400.0):
        engine.step(state(x))
    assert abs(engine.closest_distance - 100.0) < 1e-6, engine.closest_distance


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_reward")
