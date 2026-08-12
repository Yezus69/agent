"""GOLDEN — rl.vecenv: the per-instance phase machine, on a fake fleet.

The real fleet is native processes; this drives the same code with a
scripted pool so every branch that is rare live -- a process restart
mid-episode, a savestate restore, a reset script that fails -- is
exercised every time the suite runs.

This module is also where a GOAL is split in two and sent opposite ways:
the PIXELS ride inside `PolicyObservation` (the only reason a goal is
legal in ring 1 at all) and the ring-2 STATE goes to the reward engine.
Nothing downstream can put them back together, so keeping them consistent
is this module's job and the goal tests below are all one law: the
observation, the reward and the `goal_ref` reported for one decision
describe ONE goal.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.goals import Goal, GoalPotential  # noqa: E402
from rl.ring2 import PolicyObservation, Ring2Error  # noqa: E402
from rl.vecenv import (  # noqa: E402
    PHASE_ANCHOR, PHASE_DEAD, PHASE_DONE, PHASE_LOAD, PHASE_PLAY,
    EpisodeStart, VecEnv, downscale)

SCENE = (16, 1)


@dataclass
class FakeResult:
    instance_id: int
    generation: int
    loss_mask: float
    pixels: object
    restarted: bool = False
    replacement_boot_lineage_id: object = None
    controller_state: object = None
    environment_seed: int = 0
    boot_lineage_id: object = None


def FakeTelem(level=1, area=1, x=0.0, y=0.0, z=0.0, stars=0, death=False,
              paused=False, frame=0) -> bytes:
    """Real TELEMv1 wire bytes, so the fleet exercises the real parser."""

    import struct

    from sm64rl.env.telemetry import (
        TELEMV1_FLAG_DEATH_ANIM, TELEMV1_FLAG_PAUSED)

    flags = (TELEMV1_FLAG_PAUSED if paused else 0) \
        | (TELEMV1_FLAG_DEATH_ANIM if death else 0)
    return struct.Struct("<IhhBBhfff").pack(
        frame, level, area, flags, 0, stars, x, y, z)


class FakePool:
    """A scripted fleet. `script(step, index)` returns a FakeTelem or None."""

    def __init__(self, size, telemetry_callback, script):
        self.size = size
        self.tap = telemetry_callback
        self.script = script
        self.step_index = 0
        self.generation = [0] * size
        self.restart_next: set[int] = set()
        self.saved: dict[int, bytes] = {}
        self.loads: list[tuple[int, bytes]] = []
        self.closed = False

    def start(self):
        return self

    def close(self):
        self.closed = True

    def step(self, controls):
        assert len(controls) == self.size
        results = []
        for index in range(self.size):
            telem = self.script(self.step_index, index)
            restarted = index in self.restart_next
            if restarted:
                self.generation[index] += 1
            if telem is None:
                results.append(FakeResult(index, self.generation[index], 0.0,
                                          None, restarted=restarted,
                                          replacement_boot_lineage_id=(
                                              object() if restarted else None)))
                continue
            self.tap(index, None, telem)
            results.append(FakeResult(
                index, self.generation[index], 1.0,
                np.full((240, 320, 3), index + 1, dtype=np.uint8),
                restarted=restarted,
                replacement_boot_lineage_id=object() if restarted else None))
        self.restart_next.clear()
        self.step_index += 1
        return tuple(results)

    def capture_slot(self, index):
        payload = f"state-{index}-{self.step_index}".encode()
        self.saved[index] = payload
        return payload

    def restore_slot(self, index, payload):
        self.loads.append((index, payload))


class ScriptAdapter:
    """Adapter over the fake telemetry -- same shape as the SM64 one."""

    name = "fake"
    counter_names = ("stars",)
    channel_names = ("x", "y", "z")

    def __init__(self, config):
        self.config = config

    def read(self, sample):
        if not sample.valid:
            return GameState.invalid()
        return GameState(
            valid=True, position=(sample.x, sample.y, sample.z),
            counters=(sample.star_count,),
            scene=(sample.level_id, sample.area_id),
            alive=not sample.is_death_anim, frozen=sample.is_paused,
            in_world=sample.level_id >= 4)

    def new_reset_script(self, config):
        return FakeReset()


class FakeReset:
    """In the world after two decisions; can be told to fail."""

    def __init__(self, fail=False):
        self.fail = fail
        self.reset()

    def reset(self):
        self._done = False
        self._failed = False
        self._ticks = 0
        self.resets = getattr(self, "resets", -1) + 1

    @property
    def done(self):
        return self._done

    @property
    def failed(self):
        return self._failed

    @property
    def ticks(self):
        return self._ticks

    def report(self):
        return {"ticks": self._ticks, "resets": self.resets}

    def act(self, state):
        from rl.games.sm64 import NEUTRAL_ACTION
        self._ticks += 1
        if self.fail:
            self._failed = True
            self._done = True
        elif state.valid and state.in_world:
            self._done = True
        return NEUTRAL_ACTION


def build(script, *, n_envs=2, episode_source="savestate",
          start_provider=None, goal_provider=None, goal_potential=None,
          max_episode_ticks=6, root=None, **overrides):
    config = Config(n_envs=n_envs, obs_size=32, reward_step_cost=0.0,
                    reward_novelty_weight=0.0, **overrides)
    pools = {}

    def factory(*, root, size, telemetry_callback, config):
        pool = FakePool(size, telemetry_callback, script)
        pools["pool"] = pool
        return pool

    env = VecEnv(config, ScriptAdapter(config), root=Path(root),
                 n_envs=n_envs, episode_source=episode_source,
                 start_provider=start_provider,
                 goal_provider=goal_provider, goal_potential=goal_potential,
                 max_episode_ticks=max_episode_ticks, pool_factory=factory)
    return env, pools


def euclidean() -> GoalPotential:
    """The no-metric goal potential -- the portal potential, exactly."""

    return GoalPotential(None, fallback_scale=100.0)


def a_goal(x, *, scene=SCENE, size=32, fill=0, source="hindsight",
           label="") -> Goal:
    """`fill` makes a goal's picture identifiable once it is inside an
    observation, which is how the swap tests below tell two apart."""

    return Goal(pixels=np.full((size, size, 3), fill, dtype=np.uint8),
                position=(x, 0.0, 0.0), scene=scene, source=source,
                label=label)


def in_world(step, index):
    """Title for two decisions, then standing in the world."""

    if step < 2:
        return FakeTelem(level=1, frame=step)
    return FakeTelem(level=16, x=float(step * 10), frame=step)


def test_downscale() -> None:
    frame = np.random.default_rng(0).integers(
        0, 255, (240, 320, 3), dtype=np.uint8)
    small = downscale(frame, 96)
    assert small.shape == (96, 96, 3) and small.dtype == np.uint8
    PolicyObservation(small)


def test_anchor_then_play() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, root=tmp)
        env.start()
        batch = env.step(None)
        assert batch.phase == (PHASE_ANCHOR, PHASE_ANCHOR)
        assert not batch.valid.any()
        try:
            batch.telemetry.open("nobody")
        except Ring2Error:
            pass
        else:
            raise AssertionError("telemetry opened without a declared consumer")

        # The script acts on the PREVIOUS decision's telemetry, so it
        # finishes one decision after the world first appears.
        for _ in range(6):
            batch = env.step(None)
            if env.phases() == (PHASE_LOAD, PHASE_LOAD):
                break
        assert env.phases() == (PHASE_LOAD, PHASE_LOAD), env.phases()
        assert pools["pool"].saved, "the boot anchor was never captured"

        # One step does the LOADB, applies neutral, and the frame that
        # comes back IS the first observation of episode 0.
        batch = env.step(None)
        assert len(pools["pool"].loads) == 2
        assert batch.is_first.all() and batch.valid.all()
        assert env.phases() == (PHASE_PLAY, PHASE_PLAY)
        assert batch.obs[0].pixels.shape == (32, 32, 3)
        assert all("episode_begin" in info for info in batch.info)
        env.close()
        assert pools["pool"].closed


def test_episode_timeout_and_restart_cycle() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, max_episode_ticks=3, root=tmp)
        env.start()
        ends = 0
        for _ in range(24):
            batch = env.step(None)
            ends += sum(1 for info in batch.info if "episode_end" in info)
        assert ends >= 2, ends
        assert env.savestate_loads >= 2


def test_terminal_death_ends_the_episode() -> None:
    def script(step, index):
        if step < 2:
            return FakeTelem(level=1)
        if step == 8:
            return FakeTelem(level=16, x=50.0, death=True)
        return FakeTelem(level=16, x=float(step))

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(script, max_episode_ticks=100, root=tmp)
        env.start()
        seen = None
        for _ in range(12):
            batch = env.step(None)
            for info in batch.info:
                if "episode_end" in info:
                    seen = info["episode_end"]
        assert seen is not None and seen["reason"] == "death"
        assert seen["terminated"] is True


def test_restart_censors_the_episode_and_re_anchors() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, max_episode_ticks=100, root=tmp)
        env.start()
        for _ in range(6):
            env.step(None)
        assert env.phases()[0] == PHASE_PLAY
        pools["pool"].restart_next.add(0)
        batch = env.step(None)
        assert "episode_censored" in batch.info[0]
        assert env.phases()[0] == PHASE_ANCHOR
        assert env.restarts == 1
        assert env.instances[0].anchor is None
        # and it comes back on its own
        for _ in range(6):
            env.step(None)
        assert env.phases()[0] == PHASE_PLAY


def test_masked_steps_produce_nothing() -> None:
    def script(step, index):
        if step in (3, 4):
            return None
        return in_world(step, index)

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(script, root=tmp)
        env.start()
        for step in range(6):
            batch = env.step(None)
            if step in (3, 4):
                assert not batch.valid.any()
                assert all(o is None for o in batch.obs)


def test_single_source_runs_one_episode_then_stops() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, episode_source="single",
                           max_episode_ticks=4, root=tmp)
        env.start()
        for _ in range(20):
            env.step(None)
        assert env.phases() == (PHASE_DONE, PHASE_DONE), env.phases()
        assert not pools["pool"].loads, "a claim run loaded a savestate"


def test_failing_reset_script_marks_the_instance_dead() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(in_world, n_envs=1, root=tmp)
        env.scripts[0] = FakeReset(fail=True)
        env.start()
        for _ in range(10):
            env.step(None)
        assert env.phases() == (PHASE_DEAD,), env.phases()


def test_start_provider_supplies_payload_and_target() -> None:
    from rl.reward import Target

    seen = []

    def provider(index):
        seen.append(index)
        return EpisodeStart(payload=b"ring-state", task_id="t1",
                            ring_id="r1",
                            target=Target((900.0, 0.0, 0.0), SCENE, "probe"))

    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(in_world, max_episode_ticks=3,
                           start_provider=provider, root=tmp)
        env.start()
        begun = None
        for _ in range(14):
            batch = env.step(None)
            for info in batch.info:
                if "episode_begin" in info and info["episode_begin"]["ring_id"] \
                        == "r1":
                    begun = info["episode_begin"]
        assert seen, "the start provider was never consulted"
        assert begun is not None and begun["task_id"] == "t1"
        assert (0, b"ring-state") in pools["pool"].loads


def test_reaching_the_target_is_carried_into_the_episode_summary() -> None:
    """A reach task must be able to SUCCEED, not just accrue shaping.

    Arrival no longer ends the episode (a nominated target is a place to
    act FROM), so the success bit has to survive to the timeout that
    does end it -- otherwise the Director's posterior would silently
    read every reached target as a failure.
    """

    from rl.reward import Target

    target = Target((90.0, 0.0, 0.0), SCENE, "ring:probe@1")

    def script(step, index):
        if step < 2:
            return FakeTelem(level=1)
        if step >= 6:
            return FakeTelem(level=16, x=90.0)      # standing on it
        return FakeTelem(level=16, x=0.0)

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(
            script, n_envs=1, max_episode_ticks=8, root=tmp,
            start_provider=lambda index: EpisodeStart(
                payload=b"s", target=target, task_id="reach-01",
                ring_id="r1"))
        env.start()
        ended = None
        for _ in range(14):
            batch = env.step(None)
            for info in batch.info:
                if "episode_end" in info and ended is None:
                    ended = info["episode_end"]
        assert ended is not None, "the episode never ended"
        assert ended["reason"] == "timeout", ended
        assert ended["success"] is True and ended["reached_target"] is True
        assert ended["task_id"] == "reach-01"
        assert ended["closest_distance"] is not None
        assert ended["closest_distance"] < 1.0


# ---------------------------------------------------------------------
# GOALS across the seam. See the module header: one decision, one goal.
# ---------------------------------------------------------------------
def test_a_goal_arrives_as_a_picture_and_leaves_as_a_success_bit() -> None:
    """The two halves of a goal, end to end through one episode.

    The picture is resized HERE if it came from a differently sized
    corpus -- allowing it to raise inside PolicyObservation instead would
    take the whole fleet down one decision into an episode, for something
    a resize answers. The state half becomes `reached_goal`, which is the
    only thing the Director's posterior can read.
    """

    def script(step, index):
        if step < 2:
            return FakeTelem(level=1)
        if step >= 6:
            return FakeTelem(level=16, x=90.0)
        return FakeTelem(level=16, x=0.0)

    goal = a_goal(90.0, size=64, fill=7, label="the ledge")
    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(
            script, n_envs=1, max_episode_ticks=8, root=tmp,
            goal_potential=euclidean(), goal_reached_radius=15.0,
            start_provider=lambda index: EpisodeStart(
                payload=b"s", task_id="goal-01", ring_id="r1",
                goal=goal, goal_ref=3))
        env.start()
        begun = ended = shown = None
        for _ in range(14):
            batch = env.step(None)
            if "episode_begin" in batch.info[0] and begun is None:
                begun = batch.info[0]["episode_begin"]
            if "episode_end" in batch.info[0] and ended is None:
                ended = batch.info[0]["episode_end"]
            if batch.obs[0] is not None and batch.obs[0].has_goal:
                shown = batch.obs[0].goal
                assert batch.goal_ref[0] == 3, batch.goal_ref

        assert begun is not None and begun["goal"] == "hindsight"
        assert begun["goal_ref"] == 3 and begun["goal_label"] == "the ledge"
        assert begun["goal_scene_mismatch"] is False
        assert shown is not None and shown.shape == (32, 32, 3), (
            "a 64px goal was handed to the policy unresized; a bank minted "
            "at another observation size would kill the fleet on episode 1")
        assert int(shown[0, 0, 0]) == 7, "the goal image was not the goal's"
        assert ended is not None, "the episode never ended"
        assert ended["reached_goal"] is True and ended["success"] is True, (
            "the goal was reached and the episode reported a failure: the "
            "Director forms its posteriors on exactly this bit")
        assert ended["goal_source"] == "hindsight" and ended["goal_ref"] == 3
        assert ended["closest_goal_distance"] < 1.0
        assert env.goals_reached == 1


def test_obs_reward_and_goal_ref_always_describe_one_goal() -> None:
    """Arriving hands the episode the next picture -- but only AFTER this
    decision's observation has been built.

    Swapping first would store "here is goal B" beside "you were paid for
    arriving at A". That is the learner being told a straight lie about
    what it was rewarded for, in the one place hindsight cannot repair it.
    """

    first, second = a_goal(90.0, fill=11), a_goal(100_000.0, fill=22)
    handed: list = []

    def provider(scene):
        handed.append(tuple(int(v) for v in scene))
        return (first, 1) if len(handed) == 1 else (second, 2)

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(in_world, n_envs=1, max_episode_ticks=50, root=tmp,
                            goal_provider=provider, goal_potential=euclidean(),
                            goal_reached_radius=15.0)
        env.start()
        swap = after = None
        for _ in range(12):
            batch = env.step(None)
            observation = batch.obs[0]
            conditioned = observation is not None and observation.has_goal
            seen = ((int(batch.goal_ref[0]), int(observation.goal[0, 0, 0]))
                    if conditioned else None)
            if swap is not None and after is None and conditioned:
                after = seen
            if "goal_set" in batch.info[0] and swap is None:
                swap = (seen, batch.info[0]["goal_set"])

        assert handed, "the goal provider was never consulted"
        assert swap is not None, "arriving at a goal never produced the next"
        assert swap[1]["reason"] == "reached"
        assert swap[0] == (1, 11), (
            f"the decision PAID for arriving at goal 1 was stored showing "
            f"{swap[0]} instead of (ref 1, picture 11)")
        assert after == (2, 22), (
            f"the next goal never reached the policy: {after}")
        assert env.goals_set == 2
        # AND THE SUCCESS BIT SURVIVES THE SWAP. Measured 2026-08-12:
        # env.goals_reached read 6 while all 14 episode summaries said
        # `reached_goal: false`, because `set_goal` resets the engine's
        # bit and the summary only ever described the LAST goal -- which
        # by construction is the one that was not reached. The Director
        # allocates on this bit, so every arrival was invisible to it.
        ended = None
        for _ in range(60):
            batch = env.step(None)
            if "episode_end" in batch.info[0]:
                ended = batch.info[0]["episode_end"]
                break
        assert ended is not None, "the episode never ended"
        assert ended["goals_reached"] >= 1 and ended["reached_goal"] is True, (
            "an episode that reached a goal and moved on reported no "
            "success: the Director's posteriors never see the arrival")
        assert ended["success"] is True


def test_a_goal_you_are_standing_on_is_not_a_goal() -> None:
    """MEASURED 2026-08-12, in the first live smoke of the goal loop.

    The Director offered a goal minted from the agent's own recent
    position, the agent was already inside the arrival radius, the bonus
    fired on the decision the goal was set, the provider was asked again,
    and the episode farmed +10 per decision: 1409 arrivals in 1508
    decisions and a mean episode return of 1691. Refusing a satisfied
    goal, and refusing to re-offer one this episode has already been paid
    for, took the same run's mean return to 4.29.

    A goal must be something still to DO. Both refusals are counted, so a
    goal source that only ever proposes the present is visible rather than
    silently producing a busy-looking queue with no objectives in it.
    """

    here = a_goal(20.0, fill=3)
    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(
            in_world, n_envs=1, max_episode_ticks=50, root=tmp,
            goal_potential=euclidean(), goal_reached_radius=150.0,
            goal_retry_ticks=0,
            start_provider=lambda index: EpisodeStart(
                payload=b"s", goal=here, goal_ref=1))
        env.start()
        for _ in range(10):
            batch = env.step(None)
            if batch.obs[0] is not None:
                assert not batch.obs[0].has_goal, (
                    "the policy was shown a picture of where it is already "
                    "standing, and the reward paid it for arriving")
                assert int(batch.goal_ref[0]) == -1
        assert env.goals_refused_satisfied >= 1
        assert env.goals_set == 0 and env.goals_reached == 0


def test_a_goal_in_another_room_is_kept_and_reported_unshapeable() -> None:
    """A goal is not cancelled by being somewhere else.

    It is a picture the policy is asked to bring about, and a learned
    reachability metric measures across scenes on purpose -- so dropping
    it would delete the only objectives worth having. What must not
    survive is the SILENCE: with no metric the potential is flat, and a
    run that spends an hour on an unshapeable goal has to be visible
    doing it.
    """

    elsewhere = a_goal(0.0, scene=(6, 1), source="reasoner")
    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(
            in_world, n_envs=1, max_episode_ticks=50, root=tmp,
            goal_potential=euclidean(),
            start_provider=lambda index: EpisodeStart(
                payload=b"s", goal=elsewhere, goal_ref=5))
        env.start()
        noted = None
        for _ in range(8):
            batch = env.step(None)
            if "goal_scene_mismatch" in batch.info[0] and noted is None:
                noted = batch.info[0]["goal_scene_mismatch"]
            if batch.obs[0] is not None and batch.is_first[0]:
                assert batch.obs[0].has_goal, (
                    "a goal in another room was dropped on the way to the "
                    "policy: nothing shown, nothing paid, nothing logged")
        assert noted is not None and noted["shapeable"] is False
        assert env.goal_scene_mismatches == 1
        assert env.instances[0].goal is elsewhere


def test_an_arrival_that_ends_the_episode_is_still_counted() -> None:
    """Arrival can land on the same decision as the death that ends it.

    Counting it beside the goal SWAP would lose exactly those: a
    terminal decision returns before the swap is reached, so a run's
    goals_reached would silently under-count the episodes that ended on
    the thing they were sent to do.
    """

    def script(step, index):
        if step < 2:
            return FakeTelem(level=1)
        if step == 7:
            return FakeTelem(level=16, x=90.0, death=True)
        return FakeTelem(level=16, x=1000.0)

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(
            script, n_envs=1, max_episode_ticks=50, root=tmp,
            goal_potential=euclidean(),
            goal_provider=lambda scene: (a_goal(90.0), 2),
            start_provider=lambda index: EpisodeStart(
                payload=b"s", goal=a_goal(90.0), goal_ref=2))
        env.start()
        ended = None
        for _ in range(12):
            batch = env.step(None)
            if "episode_end" in batch.info[0] and ended is None:
                ended = batch.info[0]["episode_end"]
        assert ended is not None and ended["reason"] == "death"
        assert ended["reached_goal"] is True and ended["success"] is True, (
            "an episode that reached its goal and then died was scored as a "
            "plain failure")
        assert env.goals_reached == 1, (
            f"the run counted {env.goals_reached} arrivals, not 1: a goal "
            f"reached on the decision that ended the episode is invisible")


def test_the_claim_path_carries_a_goal_out_of_the_boot_anchor() -> None:
    """Ring 1: one episode, no savestate ever loaded, straight out of
    power-on. Its episode begins on a DIFFERENT line of the phase machine
    from practice's, and a goal has to reach the policy on that line too
    or a claim is made by an unconditioned agent.
    """

    with tempfile.TemporaryDirectory() as tmp:
        env, pools = build(
            in_world, n_envs=1, episode_source="single", max_episode_ticks=50,
            root=tmp, goal_potential=euclidean(),
            goal_provider=lambda scene: (a_goal(1e6, source="claim"), 0))
        env.start()
        conditioned = 0
        for _ in range(8):
            batch = env.step(None)
            if batch.obs[0] is not None and batch.obs[0].has_goal:
                conditioned += 1
                assert batch.goal_ref[0] == 0, batch.goal_ref
        assert conditioned >= 3, (
            f"only {conditioned} claim decisions carried the goal picture; a "
            f"claim made unconditioned is not a claim about this policy")
        assert not pools["pool"].loads, "a claim run loaded a savestate"


def test_without_goals_this_is_exactly_the_pre_goal_env() -> None:
    """What makes a with/without comparison attributable.

    No potential and no provider: every observation carries None where
    the goal image would be, and every goal_ref is -1. If either leaks a
    value here, the goal arm differs from its control in two ways and
    neither number means anything.
    """

    with tempfile.TemporaryDirectory() as tmp:
        env, _pools = build(in_world, n_envs=1, max_episode_ticks=50, root=tmp)
        env.start()
        looked = 0
        for _ in range(10):
            batch = env.step(None)
            for observation in batch.obs:
                if observation is not None:
                    looked += 1
                    assert observation.goal is None, (
                        "a goal image reached the policy in an arm that has "
                        "no goals in it")
            assert (batch.goal_ref == -1).all(), (
                f"goal_ref {batch.goal_ref} in a run with no goal bank; the "
                f"learner would relabel against an index that means nothing")
        assert looked >= 3, "the env never produced an observation to check"
        assert env.goals_set == 0 and env.goals_reached == 0


# ---------------------------------------------------------------------
# THE MENU BUTTON. Measured 2026-08-12 from a savestate inside a course:
# one shared random action stream, replayed four times with one button
# masked out of each, 600 decisions. Everything available -> LEFT THE
# COURSE at decision 398. A masked -> 52. Z masked -> 318. START masked
# -> never left, never paused. All three exits landed at the same
# interior coordinate: the pause menu's exit, not a death and not a
# fall. So the cheapest scene change in the game was one button,
# available anywhere, undoing every course entry the agent will make.
#
# What these freeze: the mask is applied at THIS seam and only to the
# POLICY; the reset script keeps the button (its whole job is menus);
# the batch reports the action that was APPLIED, so the world model
# never trains on a press whose effect was silently removed; and an
# adapter that declares nothing is unaffected.
# ---------------------------------------------------------------------
class MaskedAdapter(ScriptAdapter):
    policy_action_mask = {"Start": 0}


def _build_masked(script, *, masked=True, **kwargs):
    env, pools = build(script, mask_policy_actions=masked, **kwargs)
    env.adapter = MaskedAdapter(env.config)
    env._action_mask = dict(MaskedAdapter.policy_action_mask) if masked else {}
    return env, pools


def test_the_policy_cannot_press_a_masked_head():
    from rl.actions import N64_ACTION_SPEC, indices_to_factored

    pressing = indices_to_factored(
        np.array([3, 1, 0, 0, 1, 0], dtype=np.int64))   # stick, A, START
    assert pressing.start is True
    with tempfile.TemporaryDirectory() as tmp:
        env, pools = _build_masked(in_world, root=tmp, max_episode_ticks=99)
        env.start()
        # ANCHOR x3 -> LOAD -> the STARTING neutral -> the first decision
        # the policy actually drives. `phase` reads the phase AFTER the
        # step, so the sixth batch is the first one to check.
        for _ in range(6):
            batch = env.step([pressing] * env.n)
        applied = [batch.action[i] for i in range(env.n)]
        playing = [a for a, p in zip(applied, batch.phase) if p == PHASE_PLAY]
        assert playing, "no instance reached PLAY; the test proved nothing"
        assert all(not a.start for a in playing), (
            "the policy pressed a masked head; a random policy started "
            "inside a course leaves it through that button in 52-398 "
            "decisions, from any position")
        assert all(a.stick_index == pressing.stick_index and a.a
                   for a in playing), (
            "masking one head changed another; only the declared head may "
            "move")
        assert env.actions_masked > 0, (
            "the mask fired but was not counted; a silent mask is a silent "
            "change to the action space")
        assert N64_ACTION_SPEC.cardinalities[4] == 2, (
            "the head was removed from the space instead of pinned; that "
            "changes the learner's action geometry, which is exactly what "
            "this seam exists to avoid")
        env.close()


def test_the_reset_script_keeps_the_masked_head():
    """The script's whole job is menus. Masking it would break the boot."""

    with tempfile.TemporaryDirectory() as tmp:
        env, pools = _build_masked(in_world, root=tmp)
        env.start()
        assert env.phases()[0] == PHASE_ANCHOR
        env.step(None)
        env.close()
    # The mask is applied in the PLAY branch only, which is a property of
    # the code, so assert it there rather than on a lucky script action.
    source = (REPO / "scripts" / "core" / "rl" / "vecenv.py").read_text(
        encoding="utf-8")
    play = source.index("if inst.phase == PHASE_PLAY and actions is not None:")
    assert source.index("_mask_policy_action") > play, (
        "the mask is applied before the PLAY branch; the reset script "
        "would lose the button it needs to escape the menus")


def test_masking_off_is_a_real_control_arm():
    from rl.actions import indices_to_factored

    pressing = indices_to_factored(
        np.array([3, 1, 0, 0, 1, 0], dtype=np.int64))
    with tempfile.TemporaryDirectory() as tmp:
        env, _ = _build_masked(in_world, root=tmp, masked=False,
                               max_episode_ticks=99)
        env.start()
        # ANCHOR x3 -> LOAD -> the STARTING neutral -> the first decision
        # the policy actually drives. `phase` reads the phase AFTER the
        # step, so the sixth batch is the first one to check.
        for _ in range(6):
            batch = env.step([pressing] * env.n)
        playing = [batch.action[i] for i in range(env.n)
                   if batch.phase[i] == PHASE_PLAY]
        assert playing and all(a.start for a in playing), (
            "mask_policy_actions=false still masked; the flag that is "
            "supposed to reproduce the pre-measurement behaviour does not")
        assert env.actions_masked == 0
        env.close()


def test_an_adapter_that_declares_nothing_is_unaffected():
    from rl.actions import indices_to_factored

    pressing = indices_to_factored(
        np.array([3, 1, 0, 0, 1, 0], dtype=np.int64))
    with tempfile.TemporaryDirectory() as tmp:
        env, _ = build(in_world, root=tmp, max_episode_ticks=99)
        assert env._action_mask == {}, (
            "a mask appeared for an adapter that declared none; the "
            "mechanism is generic and the declaration is the game's")
        env.start()
        # ANCHOR x3 -> LOAD -> the STARTING neutral -> the first decision
        # the policy actually drives. `phase` reads the phase AFTER the
        # step, so the sixth batch is the first one to check.
        for _ in range(6):
            batch = env.step([pressing] * env.n)
        playing = [batch.action[i] for i in range(env.n)
                   if batch.phase[i] == PHASE_PLAY]
        assert playing and all(a.start for a in playing)
        env.close()


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_vecenv")
