"""GOLDEN — rl.reward: the generic primitives, including the property
that makes potential-based shaping safe.

The telescoping check is the important one: summing gamma*Phi(s') - Phi(s)
over any loop that returns to its start must be (nearly) zero, so no
policy can farm the shaping term by pacing back and forth. It is checked
twice below, once for the TARGET term and once for the GOAL term, because
they are the same shaping over two different distances and a defect in
either costs a night of GPU time to discover in a run.

The goal half also carries a hazard the target half never had: its
distance is a LEARNED metric that retrains live (rl.reach), so the ruler
itself can change between two decisions of one episode. Everything from
`test_a_change_of_ruler_is_not_progress` down is about that.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.goals import Goal, GoalPotential  # noqa: E402
from rl.reward import (  # noqa: E402
    NoveltyCounts, RewardEngine, RewardSpec, SceneCounts, Target, distance)

SCENE = (16, 1)


def state(x, y=0.0, z=0.0, *, alive=True, stars=0, scene=SCENE,
          valid=True, in_world=True, frozen=False) -> GameState:
    return GameState(valid=valid, position=(x, y, z), counters=(stars,),
                     scene=scene, alive=alive, frozen=frozen,
                     in_world=in_world)


def goal(x, y=0.0, z=0.0, *, scene=SCENE, source="hindsight") -> Goal:
    """A goal the engine can measure. The picture is never read here --
    that half goes to the policy (rl.ring2), not to the reward."""

    return Goal(pixels=np.zeros((8, 8, 3), dtype=np.uint8),
                position=(x, y, z), scene=scene, source=source, label="g")


class TrainableRuler:
    """A reachability metric that finishes training MID-EPISODE.

    `ready` is the flag `GoalPotential.learned` reads. Distances here are
    |dx| / 10 "decisions", so the SAME geometry reports a wildly different
    number the moment the flag flips -- which is the point: the difference
    across the flip is a change of ruler, not travel.
    """

    def __init__(self, ready: bool = False) -> None:
        self.ready = ready
        self.scenes = self          # the metric owns its own scene table

    def lookup(self, scene) -> int:
        return 0                    # one row for every scene

    def distance(self, from_positions, from_scenes, to_positions, to_scenes):
        a = np.asarray(from_positions, dtype=np.float64)
        b = np.asarray(to_positions, dtype=np.float64)
        return np.linalg.norm(a - b, axis=1) / 10.0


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


def test_a_doorway_pays_once_per_leg() -> None:
    """L-73: a crossing is progress the first time, a tic thereafter.

    Measured LIVE on run5 (2026-08-21, stopped at minute 16): with
    re-entries non-terminal, two envs shuttled across the castle
    threshold every 2-4 seconds and drove scene_entries from 1 to 13 in
    ninety seconds. The 1/sqrt(entries) decay bounds the SCORE -- and
    economy_report certified it -- while doing nothing about the RATE:
    at the 13th entry a crossing still paid 4.2 against a step cost of
    0.002, every two seconds, with the agent going nowhere. L-25's
    sixth conviction: a signal is satisfied by the cheapest means.
    """

    inside, outside = (6, 1), (16, 1)
    scenes = SceneCounts()
    engine = RewardEngine(bare(), scenes=scenes)
    engine.begin(state(0.0, scene=outside), None)

    paid, repeats = [], 0
    for i in range(6):                       # three round trips
        where = inside if i % 2 == 0 else outside
        step = engine.step(state(10.0 * i, scene=where))
        assert step.reason == "scene_advance", "a crossing is still a crossing"
        if "scene" in step.components:
            paid.append(round(step.components["scene"], 3))
        else:
            repeats += 1
            assert step.components.get("scene_repeat") == 1.0
            assert "scene" not in step.components, \
                "a repeat crossing must not pay for crossing"

    assert len(paid) == 2, f"paid {len(paid)} times for two doorways: {paid}"
    assert repeats == 4, repeats
    # Under the old rule all six crossings paid; the shuttle's whole
    # yield is now the two first-crossings and nothing more.
    assert sum(paid) < 3.0 * min(paid), \
        f"the shuttle still out-earns two honest crossings: {paid}"
    # a NEW leg may earn each doorway again -- entering is still progress
    engine.begin(state(0.0, scene=outside), None)
    again = engine.step(state(1.0, scene=inside))
    assert "scene" in again.components and again.components["scene"] > 0.0
    print(f"PASS a doorway pays once per leg (2 paid, {repeats} repeats free)")


def test_shaping_gamma_pays_nothing_for_standing_still() -> None:
    """The defect this knob closes, measured on the previous settings.

    F = g*Phi(s') - Phi(s) with Phi = -d/scale and g < 1 leaves a term
    (1-g)*d/scale that is paid EVERY DECISION FOR DOING NOTHING and grows
    with distance from the target. At the old defaults (gamma .997,
    scale 500) and the real 8079-unit spawn-to-door distance that was
    +0.048 per decision -- the size of the entire novelty bonus, pointing
    the wrong way.
    """

    target = Target((0.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")
    far = state(8079.0)

    old = RewardEngine(spec(reward_step_cost=0.0, reward_novelty_weight=0.0,
                            reward_shaping_gamma=0.997,
                            reward_progress_scale=500.0))
    old.begin(far, target)
    still = old.step(far)
    assert still.components["progress"] > 0.045
    assert abs(still.components["progress"]
               - (8079 / 500) * (1.0 - 0.997)) < 1e-6

    fixed = RewardEngine(spec(reward_step_cost=0.0, reward_novelty_weight=0.0,
                              reward_progress_scale=500.0))
    fixed.begin(far, target)
    assert abs(fixed.step(far).components["progress"]) < 1e-9

    # ... and real approach still pays exactly the change in potential.
    fixed.begin(state(1000.0), target)
    gained = sum(fixed.step(state(x)).components["progress"]
                 for x in (900.0, 800.0, 700.0))
    assert abs(gained - 300.0 / 500.0) < 1e-9
    # A loop is still worth exactly nothing.
    loop = sum(fixed.step(state(x)).components["progress"]
               for x in (800.0, 900.0, 700.0))
    assert abs(loop) < 1e-9


def test_displacement_ratchet_pays_for_locomotion_only_once() -> None:
    """The term the previous mechanism's post-mortem asked for in writing.

    A visual potential at distance is an ORIENTATION signal and an agent
    satisfies it by aiming (measured: 0 scene advances, exploration
    halved, |corr(potential, position)| <= 0.095). This pays for the one
    thing a camera cannot fake -- getting further from where the episode
    started -- and pays for each metre exactly once, so pacing earns
    nothing on the way back.
    """

    engine = RewardEngine(spec(reward_step_cost=0.0,
                               reward_novelty_weight=0.0,
                               reward_displacement_weight=1.0,
                               reward_progress_scale=100.0))
    engine.begin(state(0.0), None)
    out = engine.step(state(300.0))
    assert abs(out.components["displacement"] - 3.0) < 1e-9

    # Further out: only the NEW ground is paid for.
    out = engine.step(state(500.0))
    assert abs(out.components["displacement"] - 2.0) < 1e-9

    # Back toward the start, then out again to the old record: nothing.
    total = 0.0
    for x in (400.0, 200.0, 0.0, 200.0, 400.0, 500.0):
        total += engine.step(state(x)).components.get("displacement", 0.0)
    assert total == 0.0

    # A full there-and-back loop earns exactly the outbound leg, never
    # more -- which is the same non-farmable property potential-based
    # shaping has, obtained by monotonicity instead of by telescoping.
    engine2 = RewardEngine(spec(reward_step_cost=0.0,
                                reward_novelty_weight=0.0,
                                reward_displacement_weight=1.0,
                                reward_progress_scale=100.0))
    engine2.begin(state(0.0), None)
    earned = 0.0
    for x in [100.0 * i for i in range(1, 9)] + [100.0 * i
                                                 for i in range(7, -1, -1)]:
        earned += engine2.step(state(x)).components.get("displacement", 0.0)
    assert abs(earned - 8.0) < 1e-9

    # Off by default: the control arm must be able to run without it.
    off = RewardEngine(bare())
    off.begin(state(0.0), None)
    assert "displacement" not in off.step(state(900.0)).components


def test_the_locomotion_term_stands_down_for_a_target_or_a_goal() -> None:
    """Undirected locomotion is satisfied by the CHEAPEST locomotion.

    Left running beside the shaping term it pays the same for travel in
    every direction while the target pays for one, and there are many
    wrong directions. Measured 2026-08-12: five hours of it taught the
    agent to fall in the moat -- the twelve closest states it ever
    reached were all 964 units BELOW the door, in the water, because
    falling is the cheapest travel a 3D game sells. Same shape as the
    orientation signal an agent satisfies by aiming.

    A GOAL stands it down for the identical reason: the moat was
    undirected travel beating a directed signal, and which of the two
    directed signals is running makes no difference to that argument.
    """

    settings = dict(reward_step_cost=0.0, reward_novelty_weight=0.0,
                    reward_displacement_weight=1.0,
                    reward_progress_scale=100.0)
    target = Target((0.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")

    chasing = RewardEngine(spec(**settings))
    chasing.begin(state(8000.0), target)
    out = chasing.step(state(8300.0))                 # travelled, wrong way
    assert "displacement" not in out.components
    assert out.components["progress"] < 0.0           # ... and paid for it

    exploring = RewardEngine(spec(**settings))
    exploring.begin(state(8000.0), None)
    assert exploring.step(state(8300.0)).components["displacement"] > 0.0

    # Losing the target mid-episode hands the ratchet back: crossing into
    # a known scene with nothing to chase is exactly the cold start again.
    chasing.retarget(None)
    assert chasing.step(state(8700.0)).components["displacement"] > 0.0

    # A GOAL is a directed signal too, and stands the ratchet down the
    # same way -- otherwise the goal arm inherits the moat.
    conditioned = RewardEngine(
        spec(**settings),
        goal_potential=GoalPotential(None, fallback_scale=100.0))
    conditioned.begin(state(8000.0), None, goal(0.0))
    out = conditioned.step(state(8300.0))            # travelled, wrong way
    assert "displacement" not in out.components, (
        "the ratchet ran beside a goal: undirected travel is satisfied by "
        "the cheapest travel a 3D game sells, which is falling")
    assert out.components["goal_progress"] < 0.0
    conditioned.set_goal(None)
    assert conditioned.step(state(8700.0)).components["displacement"] > 0.0


def test_a_known_scene_is_walked_through_not_stopped_at() -> None:
    """Discovery ends an episode; the tenth trip through the same door
    must not, or a scene graph can never be climbed past its first rung.

    The failure this guards is subtle: the fall-through that truncates on
    a scene change would otherwise cut the episode anyway, one decision
    after the engine decided to play on.
    """

    scenes = SceneCounts()
    engine = RewardEngine(bare(), scenes=scenes)

    engine.begin(state(0.0), None)
    first = engine.step(state(10.0, scene=(6, 1)))
    assert first.terminated and first.reason == "scene_advance"

    engine.begin(state(0.0), None)
    second = engine.step(state(10.0, scene=(6, 1)))
    assert not second.terminated and not second.truncated
    assert second.reason == "scene_advance"
    assert second.components["scene"] > 0.0
    # The ratchet re-anchors in the new room rather than crediting the
    # jump between two coordinate frames as travel.
    assert engine.origin == (10.0, 0.0, 0.0) and engine.origin_scene == (6, 1)
    assert engine.scene_legs == 1
    # Chaining onward inside ONE episode is the point.
    third = engine.step(state(20.0, scene=(9, 1)))
    assert third.terminated and third.reason == "scene_advance"

    # The old behaviour is still available, and still terminates.
    strict = RewardEngine(spec(terminate_on_new_scene_only=False),
                          scenes=scenes)
    strict.begin(state(0.0), None)
    assert strict.step(state(10.0, scene=(6, 1))).terminated


def test_retarget_hands_an_episode_the_new_room_s_target() -> None:
    engine = RewardEngine(bare(), scenes=SceneCounts())
    here = Target((100.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")
    there = Target((500.0, 0.0, 0.0), (6, 1), "portal:6-1>9-1")
    engine.begin(state(0.0), here)
    engine.step(state(60.0))
    assert engine.reached_target                     # inside 150 of `here`
    engine.step(state(0.0, scene=(6, 1)))            # first visit: terminal
    engine.retarget(there)
    assert engine.target is there
    assert not engine.reached_target                 # a new target, new bit
    assert abs(engine.closest_distance - 500.0) < 1e-6
    # And the arrival bonus is payable again, for the NEW target.
    out = engine.step(state(480.0, scene=(6, 1)))
    assert out.components.get("target") == engine.spec.target_bonus
    engine.retarget(None)
    assert engine.target is None and engine.closest_distance == float("inf")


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


# ---------------------------------------------------------------------
# THE GOAL TERM
#
# The general case the three mechanisms above it are instances of: the
# same potential-based shaping, over a distance that becomes expected
# DECISIONS the moment rl.reach trains and is Euclidean -- the portal
# potential exactly -- until then. What is tested here is what the ENGINE
# does with it: what it pays, what it suppresses, and what it refuses to
# pay twice. The potential's own arithmetic lives in test_rl_goals.
# ---------------------------------------------------------------------
def test_the_goal_term_needs_both_a_goal_and_a_potential() -> None:
    """Every arm that predates goals must reproduce line for line.

    The term gates on the PAIR rather than on a weight, so a run with no
    goal machinery in it computes exactly the reward it computed before
    goals existed. That is what makes a with/without comparison
    attributable to the goal instead of to a config drift.
    """

    euclidean = GoalPotential(None, fallback_scale=100.0)

    def silent(potential, target, what: str) -> None:
        engine = RewardEngine(bare(), goal_potential=potential)
        engine.begin(state(0.0), None, target)
        out = engine.step(state(100.0))
        assert "goal_progress" not in out.components, (
            f"the goal term shaped with {what}: every pre-goal arm's reward "
            f"just changed under it and no A/B against them is readable")
        assert "goal" not in out.components, (
            f"an arrival bonus was paid with {what} to measure it against")

    silent(None, None, "neither")
    silent(euclidean, None, "a potential but no goal")
    silent(None, goal(1000.0), "a goal but no potential")


def test_a_loop_through_the_goal_potential_telescopes() -> None:
    """Out and back is worth exactly the step cost, and nothing else.

    Every dense signal this program built before was farmable in some
    direction -- standing still paid (shaping_gamma below 1), aiming paid
    (the prominence field), falling paid (the ratchet beside a target) --
    and each one cost a night of GPU time to find out. At shaping_gamma
    1 the sum telescopes exactly, so only NET APPROACH pays.
    """

    potential = GoalPotential(None, fallback_scale=100.0)
    engine = RewardEngine(bare(), goal_potential=potential)
    where = goal(1000.0)

    engine.begin(state(0.0), None, where)
    toward = engine.step(state(100.0))
    assert abs(toward.components["goal_progress"] - 1.0) < 1e-9, toward
    away = engine.step(state(0.0))
    assert abs(away.components["goal_progress"] + 1.0) < 1e-9, away

    engine.begin(state(0.0), None, where)
    loop = sum(engine.step(state(x)).components["goal_progress"]
               for x in (200.0, 500.0, 900.0, 500.0, 200.0, 0.0))
    assert abs(loop) < 1e-9, (
        f"a walk out and back earned {loop}: the goal term is farmable by "
        f"pacing, which is the cheapest thing a policy can learn to do")

    engine.begin(state(8079.0), None, where)
    standing = engine.step(state(8079.0)).components["goal_progress"]
    assert abs(standing) < 1e-12, (
        f"standing 8079 units from the goal paid {standing} a decision -- "
        f"the shaping_gamma defect, reintroduced on the goal term")


def test_arrival_is_a_state_space_fact_paid_once_per_goal() -> None:
    """The success bit every posterior and every relabel is built on.

    Measured in the adapter's STATE space on purpose: a learned metric
    with a bug could declare arrival anywhere. Paid once per GOAL rather
    than once per episode, because an episode handed a second picture has
    done two things, not one.
    """

    potential = GoalPotential(None, fallback_scale=100.0)
    engine = RewardEngine(bare(), goal_potential=potential)
    engine.begin(state(0.0), None, goal(1000.0))
    near = engine.step(state(1000.0 - Config().goal_reached_radius - 1.0))
    assert "goal" not in near.components and not engine.reached_goal
    arrival = engine.step(state(990.0))
    assert arrival.components["goal"] == Config().reward_goal_bonus
    assert arrival.reason == "goal" and engine.reached_goal
    assert not arrival.terminated, (
        "arrival ended the episode: a goal is a place to act FROM by "
        "default, exactly as a nominated target is")
    loitering = engine.step(state(990.0))
    assert "goal" not in loitering.components, (
        "the arrival bonus is payable twice -- standing on the goal is then "
        "the highest-scoring policy there is")
    assert abs(engine.closest_goal_distance - 10.0) < 1e-6

    engine.set_goal(goal(2000.0))
    assert not engine.reached_goal, (
        "a second goal inherited the first one's success bit; the Director "
        "would read one arrival as two and the episode as twice as good")
    assert engine.closest_goal_distance == 1010.0
    assert engine.step(state(1990.0)).components["goal"] > 0.0


def test_a_goal_in_another_room_is_flat_not_wrong() -> None:
    """With no learned metric there is no honest cross-scene number.

    Two rooms are not two views of one coordinate frame. The potential
    returns NaN, the engine pays zero -- and, the part that actually
    costs something if it breaks, ARRIVAL is scene-checked, so an agent
    standing on the goal's coordinates in the wrong room has achieved
    nothing and must not be recorded as having achieved it.
    """

    potential = GoalPotential(None, fallback_scale=100.0)
    engine = RewardEngine(bare(), goal_potential=potential)
    engine.begin(state(0.0), None, goal(0.0, scene=(6, 1)))
    for x in (100.0, 400.0, 50.0):
        out = engine.step(state(x))
        paid = out.components.get("goal_progress", 0.0)
        assert paid == 0.0, (
            f"walking around a DIFFERENT room paid {paid} toward the goal: "
            f"two coordinate frames were subtracted from each other")
    assert not engine.reached_goal, (
        "arrival fired on the goal's coordinates in the wrong scene")
    assert engine.closest_goal_distance == float("inf")


def test_a_change_of_ruler_is_not_progress() -> None:
    """rl.reach trains ONLINE (every 20 vec-steps, on by default), so the
    metric can go from not-ready to ready between two decisions of one
    episode.

    Phi is -d/scale in both regimes, but d means different things -- world
    units before, expected DECISIONS after -- and the difference across
    the swap is not travel. Here it would enter the sum as -71 against the
    +1 a real decision of walking pays: an episode's worth of reward,
    handed out at an arbitrary moment, for standing still.
    """

    metric = TrainableRuler(ready=False)
    potential = GoalPotential(metric, reach_scale=1.0, fallback_scale=100.0)
    engine = RewardEngine(bare(), goal_potential=potential)
    engine.begin(state(0.0), None, goal(1000.0))
    walked = engine.step(state(100.0)).components["goal_progress"]
    assert abs(walked - 1.0) < 1e-9, walked

    metric.ready = True                    # d is now DECISIONS, |dx| / 10
    swap = engine.step(state(200.0))
    assert "goal_progress" not in swap.components, (
        f"the ruler changed under a running episode and the difference was "
        f"paid as travel: {swap.components.get('goal_progress')}")

    after = engine.step(state(300.0))
    assert abs(after.components["goal_progress"] - 10.0) < 1e-9, (
        "a suppressed decision left a debt behind: goal_phi must re-anchor "
        "in the new units, so the swap costs exactly one decision of shaping")


def test_a_clipped_goal_jump_pays_itself_back() -> None:
    """A learned metric is a NETWORK, and a network can step.

    The clip bounds one decision, but a naive clip is FARMABLE: take the
    gain in full underneath it, then provoke a jump and have the loss
    clipped away. The carry hands the clipped remainder to the following
    decisions, so the exploit repays every unit it took -- and the
    remainder is SETTLED when the episode closes, or an agent banks the
    unpaid half simply by ending on the debt.
    """

    import dataclasses

    metric = TrainableRuler(ready=True)              # d = |dx| / 10
    potential = GoalPotential(metric, reach_scale=1.0)
    clipped = dataclasses.replace(bare(), goal_clip=3.0)

    engine = RewardEngine(clipped, goal_potential=potential)
    engine.begin(state(0.0), None, goal(1000.0))
    total = sum(engine.step(state(x)).components["goal_progress"]
                for x in (20.0, 40.0, 60.0, 80.0, 100.0))   # +2 each, under
    assert abs(total - 10.0) < 1e-9, total
    total += engine.step(state(0.0)).components["goal_progress"]   # the snap
    assert engine.goal_carry < 0.0, (
        "a clipped loss vanished instead of being carried: gain slowly under "
        "the clip, snap away once, keep the difference forever")
    for _ in range(4):
        total += engine.step(state(0.0)).components["goal_progress"]
    assert abs(total) < 1e-9, (
        f"the round trip banked {total} through the clip; the goal term only "
        f"telescopes if the clipped remainder is paid back")
    assert engine.goal_carry == 0.0

    engine.begin(state(0.0), None, goal(1000.0))
    engine.step(state(500.0))                        # raw +50, clipped to +3
    assert engine.goal_carry > 0.0
    out = engine.step(state(500.0, scene=(1, 0), in_world=False))
    assert out.truncated and "goal_carry" in out.components, (
        "the episode closed holding an unpaid remainder: provoke a jump, end "
        "on the debt, and the clipped half is never given back")
    assert engine.goal_carry == 0.0


def test_a_goal_and_a_target_are_not_alternatives() -> None:
    """A target is a coordinate the reward side picked; a goal is a
    picture the POLICY is shown as well. An episode may carry either,
    both, or neither, and the two terms are SUMMED, not chosen between.
    """

    potential = GoalPotential(None, fallback_scale=100.0)
    engine = RewardEngine(bare(), goal_potential=potential)
    engine.begin(state(0.0), Target((1000.0, 0.0, 0.0), SCENE, "portal:x"),
                 goal(-1000.0))
    out = engine.step(state(100.0))
    assert out.components["progress"] > 0.0          # toward the target
    assert out.components["goal_progress"] < 0.0     # away from the goal
    assert abs(out.reward - (out.components["progress"]
                             + out.components["goal_progress"])) < 1e-9, (
        "one shaping term overwrote the other; an episode carrying both "
        "would silently be shaped by only one of them")


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_reward")
