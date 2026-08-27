"""Behavioral tests for the portable reward engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from mind.config import MindConfig  # noqa: E402
from rl.adapter import GameState  # noqa: E402
from rl.goals import Goal, GoalPotential  # noqa: E402
from rl.reward import (  # noqa: E402
    NoveltyCounts,
    RewardEngine,
    RewardSpec,
    SceneCounts,
    potential_shaping,
)
from rl.view import VIEW_DIM  # noqa: E402

SCENE = (16, 1)
OTHER_SCENE = (6, 1)
VIEW_AXIS = 5


def view_at(value: float) -> np.ndarray:
    view = np.zeros(VIEW_DIM, dtype=np.float32)
    view[VIEW_AXIS] = np.float32(value)
    return view


def state(
    *,
    scene=SCENE,
    alive=True,
    stars=0,
    valid=True,
    in_world=True,
    view_value=None,
) -> GameState:
    return GameState(
        valid=valid,
        position=(0.0, 0.0, 0.0),
        counters=(stars,),
        scene=scene,
        alive=alive,
        frozen=False,
        in_world=in_world,
        view=None if view_value is None else view_at(view_value),
    )


def goal(value: float, *, scene=SCENE, deck=None) -> Goal:
    return Goal(
        pixels=np.zeros((8, 8, 3), dtype=np.uint8),
        scene=scene,
        source="hindsight",
        view=view_at(value),
        deck=deck,
    )


class StubMetric:
    """A deterministic temporal metric over the test view line."""

    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.scenes = self
        self._ids: dict[tuple, int] = {}

    def lookup(self, scene) -> int:
        key = tuple(scene)
        return self._ids.setdefault(key, len(self._ids))

    def distance(self, views, scene_ids, goal_views, goal_scene_ids):
        views = np.atleast_2d(np.asarray(views, dtype=np.float32))
        target = np.asarray(goal_views[0], dtype=np.float32)
        distances = 10.0 * np.linalg.norm(views - target[None, :], axis=1)
        distances = distances.astype(np.float64)
        distances[np.asarray(scene_ids) != int(goal_scene_ids[0])] = np.nan
        return distances


def spec(**overrides) -> RewardSpec:
    defaults = {
        "reward_step_cost": 0.0,
        "reward_novelty_weight": 0.0,
    }
    return RewardSpec.from_config(MindConfig(**(defaults | overrides)))


def potential(metric=None) -> GoalPotential:
    return GoalPotential(metric or StubMetric(), reach_scale=10.0)


def test_potential_shaping_is_exact_and_telescopes() -> None:
    assert potential_shaping(-3.0, -3.0) == 0.0
    assert potential_shaping(-3.0, -2.0) == 1.0
    assert potential_shaping(-2.0, -3.0) == -1.0
    path = (-5.0, -3.0, -1.0, -4.0, -5.0)
    assert sum(potential_shaping(a, b) for a, b in zip(path, path[1:])) == 0.0


def test_campaign_counts_track_novelty_and_scene_history() -> None:
    novelty = NoveltyCounts()
    # A first sighting pays nothing: a place is not a place until it is
    # re-identified, or churned water views become a novelty fountain.
    assert novelty.visit((1, 2)) == 0.0
    assert np.isclose(novelty.visit((1, 2)), 1 / np.sqrt(2))
    assert np.isclose(novelty.visit((1, 2)), 1 / np.sqrt(3))
    assert len(novelty.counts) == 1

    scenes = SceneCounts()
    assert scenes.enter(SCENE) == 1
    assert scenes.enter(SCENE) == 2
    assert scenes.enter(OTHER_SCENE) == 1
    assert scenes.scenes == 2
    assert scenes.meta()["order"] == [list(SCENE), list(OTHER_SCENE)]
    # note() registers a scene without counting an entry, so a leg start
    # inside a scene never devalues the doorway that leads to it.
    scenes.note((9, 1))
    assert scenes.scenes == 3 and scenes.counts[(9, 1)] == 0
    assert scenes.enter((9, 1)) == 1


def test_counter_death_and_scene_events_score_and_terminate() -> None:
    counter = RewardEngine(spec())
    counter.begin(state())
    out = counter.step(state(stars=1))
    assert out.reward == 50.0
    assert out.terminated and out.reason == "counter"

    death = RewardEngine(spec())
    death.begin(state())
    out = death.step(state(alive=False))
    assert out.reward == -5.0
    assert out.terminated and out.reason == "death"

    scenes = SceneCounts()
    advance = RewardEngine(spec(), scenes=scenes)
    advance.begin(state())
    out = advance.step(state(scene=OTHER_SCENE))
    assert out.reward == 15.0
    # A crossing is the mission's best event: it pays and PLAYS ON, so
    # the new scene is experienced instead of teleported away from.
    assert not out.terminated and not out.truncated
    assert out.reason == "scene_advance"
    assert out.components["scene_entries"] == 1.0


def test_a_doorway_pays_discoveries_and_starves_oscillation() -> None:
    scenes = SceneCounts()
    engine = RewardEngine(
        spec(terminate_on_scene_change=False),
        scenes=scenes,
    )
    # Ring-start legs get no spawn exemption: the dwell gate is the law.
    engine.spawn_leg = False
    engine.begin(state())
    # The start scene is where the campaign has lived so far.
    for _ in range(40):
        engine.step(state())
    first = engine.step(state(scene=OTHER_SCENE))
    assert first.components["scene"] == 15.0
    assert first.components["scene_new"] == 1.0
    # Walking straight back OUT is a regression into the lived-in scene:
    # no pay, no discovery mark — and re-crossing forward inside the
    # same leg is a paid pair already, so it pays nothing either.
    back = engine.step(state(scene=SCENE))
    assert "scene" not in back.components and "scene_new" not in back.components
    repeat = engine.step(state(scene=OTHER_SCENE))
    assert "scene" not in repeat.components
    assert repeat.components["scene_repeat"] == 1.0

    # A new leg re-opens the pair, and the crossing still points at the
    # less-lived scene, so it pays again — decayed by its entry count.
    engine.begin(state())
    for _ in range(40):
        engine.step(state())
    later = engine.step(state(scene=OTHER_SCENE))
    assert np.isclose(later.components["scene"], 15 / np.sqrt(3))
    assert "scene_new" not in later.components
    # Depth is DISCOVERY ORDER, so heavy residence in the far scene
    # never flips the doorway's direction: going deeper keeps paying
    # (decayed by count), coming home never does.
    for _ in range(200):
        engine.step(state(scene=OTHER_SCENE))
    engine.begin(state())
    stale = engine.step(state(scene=OTHER_SCENE))
    assert np.isclose(stale.components["scene"], 15 / np.sqrt(4))
    home = engine.step(state(scene=SCENE))
    assert "scene" not in home.components
    # Leg starts registered the start scene without counting entries into
    # it: only the one real crossing back into SCENE is on the books.
    assert scenes.counts[SCENE] == 2   # the one back-crossing plus the home leg


def test_spawn_legs_pay_the_exam_route_at_full_strength() -> None:
    """A spawn-origin leg's first crossing pays undecayed past the
    dwell gate — the spawn-to-frontier demonstration must keep feeding
    the clone — while its later and repeat crossings follow the law."""

    scenes = SceneCounts()
    engine = RewardEngine(spec(terminate_on_scene_change=False),
                          scenes=scenes)
    # Make both scenes long-lived, OTHER_SCENE much-entered.
    engine.spawn_leg = False
    engine.begin(state())
    for _ in range(500):
        engine.step(state())
    for _ in range(200):
        engine.step(state(scene=OTHER_SCENE))
    for k in range(9):
        engine.begin(state())
        engine.step(state(scene=OTHER_SCENE))
    # A spawn leg still pays its first crossing, at FULL strength.
    engine.spawn_leg = True
    engine.begin(state())
    for _ in range(40):
        engine.step(state())
    first = engine.step(state(scene=OTHER_SCENE))
    assert first.components["scene"] == 15.0, first.components
    # Walking back out and re-crossing pays nothing more this leg.
    engine.step(state(scene=SCENE))
    again = engine.step(state(scene=OTHER_SCENE))
    assert "scene" not in again.components
    print("PASS spawn legs pay the exam route at full strength")


def test_crossings_play_through_and_the_flag_restores_termination() -> None:
    scenes = SceneCounts()
    engine = RewardEngine(spec(), scenes=scenes)
    engine.begin(state())
    new = engine.step(state(scene=(9, 1)))
    assert not new.terminated and not new.truncated
    known = engine.step(state(scene=SCENE))
    assert not known.terminated and not known.truncated

    legacy = RewardEngine(spec(terminate_on_scene_change=True),
                          scenes=SceneCounts())
    legacy.begin(state())
    assert legacy.step(state(scene=(9, 1))).terminated
    legacy.begin(state())
    assert not legacy.step(state(scene=(9, 1))).terminated


def test_scene_exit_truncates_and_flags_can_disable_termination() -> None:
    exiting = RewardEngine(spec())
    exiting.begin(state())
    out = exiting.step(state(scene=(), in_world=False))
    assert out.truncated and out.reason == "scene_exit"

    engine = RewardEngine(
        spec(
            terminate_on_counter=False,
            terminate_on_scene_change=False,
            terminate_on_death=False,
        )
    )
    engine.begin(state())
    assert not engine.step(state(stars=1)).terminated
    assert not engine.step(state(scene=OTHER_SCENE, stars=1)).terminated
    assert not engine.step(
        state(scene=OTHER_SCENE, stars=1, alive=False)
    ).terminated


def test_invalid_first_external_and_clipping_behavior() -> None:
    engine = RewardEngine(spec(reward_clip=3.0, reward_step_cost=1.0))
    assert engine.step(state(valid=False)).reason == "invalid"
    assert engine.step(state()).reason == "first"

    engine.add_external_bonus(2.5)
    out = engine.step(state())
    assert out.reward == 1.5
    assert out.components["external"] == 2.5
    assert engine.step(state()).reward == -1.0
    assert engine.step(state(stars=1)).reward == 3.0


def test_novelty_only_uses_the_callers_visual_place_key() -> None:
    novelty = NoveltyCounts()
    engine = RewardEngine(
        spec(reward_novelty_weight=2.0),
        novelty=novelty,
    )
    engine.begin(state())
    assert "novelty" not in engine.step(state()).components
    assert engine.step(state(), place_key=(7,)).components["novelty"] == 0.0
    assert np.isclose(
        engine.step(state(), place_key=(7,)).components["novelty"],
        np.sqrt(2),
    )
    assert np.isclose(
        engine.step(state(), place_key=(7,)).components["novelty"],
        2.0 / np.sqrt(3),
    )


def test_goal_shaping_needs_a_goal_and_a_ready_metric() -> None:
    with_goal_only = RewardEngine(spec())
    with_goal_only.begin(state(view_value=3.0), goal=goal(0.0))
    assert "goal_progress" not in with_goal_only.step(
        state(view_value=2.0)
    ).components

    unready = StubMetric(ready=False)
    engine = RewardEngine(spec(), goal_potential=potential(unready))
    engine.begin(state(view_value=3.0), goal=goal(0.0))
    out = engine.step(state(view_value=2.0))
    assert out.components["goal_progress"] == 0.0
    assert out.reward == 0.0


def test_goal_progress_telescopes_in_view_space() -> None:
    engine = RewardEngine(spec(), goal_potential=potential())
    engine.begin(state(view_value=3.0), goal=goal(0.0))
    approach = engine.step(state(view_value=2.0))
    stand = engine.step(state(view_value=2.0))
    retreat = engine.step(state(view_value=3.0))
    assert approach.components["goal_progress"] == 1.0
    assert stand.components["goal_progress"] == 0.0
    assert retreat.components["goal_progress"] == -1.0
    assert sum(step.reward for step in (approach, stand, retreat)) == 0.0


def test_arrival_matches_the_goal_deck_and_pays_once() -> None:
    deck = np.stack((view_at(0.0), view_at(2.0)))
    engine = RewardEngine(
        spec(terminate_on_goal=True),
        goal_potential=potential(),
    )
    engine.begin(state(view_value=4.0), goal=goal(0.0, deck=deck))
    arrived = engine.step(state(view_value=2.0))
    assert arrived.components["goal"] == 10.0
    assert arrived.terminated and arrived.reason == "goal"
    again = engine.step(state(view_value=0.0))
    assert "goal" not in again.components
    assert engine.closest_goal_distance == 0.0


def test_other_scene_is_unmeasurable_and_never_arrives() -> None:
    engine = RewardEngine(spec(), goal_potential=potential())
    engine.begin(state(view_value=3.0), goal=goal(0.0))
    out = engine.step(state(scene=OTHER_SCENE, view_value=0.0))
    assert "goal" not in out.components
    assert "goal_progress" not in out.components
    assert engine.closest_goal_distance == 3.0


def test_metric_regime_change_reanchors_without_fake_progress() -> None:
    metric = StubMetric(ready=False)
    engine = RewardEngine(spec(), goal_potential=potential(metric))
    engine.begin(state(view_value=4.0), goal=goal(0.0))
    metric.ready = True
    swap = engine.step(state(view_value=3.0))
    assert "goal_progress" not in swap.components
    after = engine.step(state(view_value=2.0))
    assert after.components["goal_progress"] == 1.0


def test_clipped_goal_progress_carries_until_the_loop_repays() -> None:
    engine = RewardEngine(
        spec(reward_clip=3.0),
        goal_potential=potential(),
    )
    engine.begin(state(view_value=0.0), goal=goal(200.0))
    total = sum(
        engine.step(state(view_value=value)).components["goal_progress"]
        for value in (2.0, 4.0, 6.0, 8.0, 10.0)
    )
    total += engine.step(state(view_value=0.0)).components["goal_progress"]
    assert engine.goal_carry < 0.0
    for _ in range(4):
        total += engine.step(state(view_value=0.0)).components["goal_progress"]
    assert total == 0.0
    assert engine.goal_carry == 0.0


if __name__ == "__main__":
    for name, function in sorted(globals().copy().items()):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_reward")
