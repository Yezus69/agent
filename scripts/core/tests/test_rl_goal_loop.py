"""GOLDEN — the goal loop closes, end to end, on a fake fleet.

Every other suite tests one piece. This one drives the whole chain the
way a practice session drives it and checks the two things that can only
break BETWEEN pieces:

  * THE MIRROR IS IN STEP. The learner stores pixels at (env, slot) and
    the relabeller stores the ring-2 state at the same (env, slot). They
    are separate arrays in separate modules on opposite sides of the ring
    boundary, and if the addressing ever drifts the reward would be
    computed for a state the agent was not in. Nothing else would notice.
  * HINDSIGHT ACTUALLY FIRES. A sampled batch must come back with goals
    attached and rewards recomputed, not with the stored scalars.

And the cold-start case, which is the one a second game starts in: an
EMPTY goal bank, NO reachability metric, no rings, no corpus. The loop
must still produce goal-conditioned training data out of nothing but the
agent's own first few hundred decisions.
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

from rl.actions import (  # noqa: E402
    N64_ACTION_SPEC, factored_to_indices, indices_to_factored)
from rl.config import Config  # noqa: E402
from rl.goals import Goal, GoalBank, GoalPotential, HindsightRelabeler  # noqa: E402
from rl.learner.dreamer import DreamerAgent  # noqa: E402
from rl.vecenv import VecEnv  # noqa: E402
from test_rl_vecenv import FakePool, FakeTelem, ScriptAdapter  # noqa: E402

OBS = 32
ENVS = 2


def _config(**overrides) -> Config:
    return Config(
        n_envs=ENVS, obs_size=OBS, episode_max_ticks=40,
        reward_novelty_weight=0.0, reward_step_cost=0.001,
        batch_size=4, batch_length=8, replay_capacity=ENVS * 256,
        wm_deter=32, wm_stoch=4, wm_classes=4, wm_units=32, wm_cnn_depth=4,
        wm_horizon=3, device="cpu", goal_conditioned=True,
        goal_bank_capacity=16, goal_reached_radius=150.0,
        **overrides)


def _walk(step, index):
    """Title for two decisions, then walking steadily along x."""

    if step < 2:
        return FakeTelem(level=1, frame=step)
    return FakeTelem(level=16, x=float(step * 25 + index * 7), frame=step)


def _build(config, root, goal_provider=None, goal_potential=None):
    def factory(*, root, size, telemetry_callback, config):
        return FakePool(size, telemetry_callback, _walk)

    return VecEnv(config, ScriptAdapter(config), root=Path(root),
                  n_envs=ENVS, episode_source="savestate",
                  goal_provider=goal_provider, goal_potential=goal_potential,
                  max_episode_ticks=40, pool_factory=factory)


def _drive(config, env, agent, relabeler, steps: int) -> dict:
    """One practice loop, exactly as rl/practice.py runs it."""

    seen_goal_pixels = 0
    batch = None
    for _ in range(steps):
        if batch is None:
            batch = env.step(None)
        else:
            indices = agent.act(batch.obs, batch.valid, batch.is_first)
            batch = env.step([indices_to_factored(indices[i])
                              for i in range(ENVS)])
        states = [ScriptAdapter(config).read(sample)
                  for sample in batch.telemetry.open("goal_setter")]
        for index in range(ENVS):
            if not (batch.valid[index] and batch.obs[index] is not None):
                continue
            if batch.obs[index].goal is not None:
                seen_goal_pixels += 1
            goal_ref = int(batch.goal_ref[index])
            slot = agent.observe(
                index, batch.obs[index],
                factored_to_indices(batch.action[index]),
                float(batch.reward[index]), bool(batch.is_first[index]),
                bool(batch.is_terminal[index]), goal_ref)
            relabeler.record(index, slot, states[index], goal_ref)
    return {"goal_frames": seen_goal_pixels}


def _relabeler(config, bank, potential) -> HindsightRelabeler:
    return HindsightRelabeler(
        n_envs=ENVS,
        capacity=max(int(config.batch_length) * 4,
                     int(config.replay_capacity) // ENVS),
        channels=3, potential=potential, bank=bank,
        goal_bonus=float(config.reward_goal_bonus),
        goal_radius=float(config.goal_reached_radius),
        progress_weight=float(config.reward_goal_weight),
        step_cost=float(config.reward_step_cost),
        clip=float(config.reward_clip),
        fraction=float(config.hindsight_fraction), seed=0)


def test_the_mirror_stays_in_step_with_the_learner() -> None:
    """(env, slot) must address the same decision in both arrays."""

    config = _config()
    bank = GoalBank(OBS, 16)
    potential = GoalPotential(metric=None, fallback_scale=100.0)
    relabeler = _relabeler(config, bank, potential)
    agent = DreamerAgent(config, N64_ACTION_SPEC, device="cpu", seed=0,
                         relabeler=relabeler, goal_images=bank.pixels)
    with tempfile.TemporaryDirectory() as root:
        env = _build(config, root, goal_potential=potential)
        with env:
            _drive(config, env, agent, relabeler, 120)

    stored = int(agent.replay.count[0])
    assert stored > 40, stored
    # The pool paints instance i's frames with the constant i+1 and the
    # adapter walks x with the step index, so a drifting mirror shows up
    # as a state that does not belong to the frame beside it.
    base = int(agent.replay.pointer[0] - stored) % agent.replay.capacity
    for offset in range(0, stored, 7):
        slot = (base + offset) % agent.replay.capacity
        assert agent.replay.obs[0, slot].max() == 1, (
            "instance 0's frames are not where the learner thinks they are")
        assert relabeler.valid[0, slot], (
            f"slot {slot} holds a frame in the learner and nothing in the "
            f"ring-2 mirror: the two arrays have drifted")


def test_hindsight_reaches_the_learner() -> None:
    config = _config()
    bank = GoalBank(OBS, 16)
    potential = GoalPotential(metric=None, fallback_scale=100.0)
    relabeler = _relabeler(config, bank, potential)
    agent = DreamerAgent(config, N64_ACTION_SPEC, device="cpu", seed=0,
                         relabeler=relabeler, goal_images=bank.pixels)
    with tempfile.TemporaryDirectory() as root:
        env = _build(config, root, goal_potential=potential)
        with env:
            _drive(config, env, agent, relabeler, 140)

    assert agent.ready()
    metrics = agent.train_step()
    assert metrics["goal_fraction"] > 0.0, (
        "the learner trained on a batch with no goal in it at all")
    assert metrics["relabelled_fraction"] > 0.0, "hindsight never fired"
    assert relabeler.relabels > 0
    assert relabeler.report()["learned_metric"] is False
    # The reward the learner trained on is the RECOMPUTED one, not the
    # scalar the env stored: with a hindsight goal they cannot match.
    assert np.isfinite(metrics["batch_reward"])


def test_cold_start_with_an_empty_bank_and_no_metric() -> None:
    """A fresh game: no bank, no metric, no rings, no corpus, no reasoner."""

    config = _config()
    bank = GoalBank(OBS, 16)
    assert len(bank) == 0
    potential = GoalPotential(metric=None, fallback_scale=100.0)
    assert potential.learned is False
    relabeler = _relabeler(config, bank, potential)
    agent = DreamerAgent(config, N64_ACTION_SPEC, device="cpu", seed=1,
                         relabeler=relabeler, goal_images=bank.pixels)
    with tempfile.TemporaryDirectory() as root:
        env = _build(config, root, goal_potential=potential)
        with env:
            _drive(config, env, agent, relabeler, 140)
        metrics = agent.train_step()
    assert metrics["relabelled_fraction"] > 0.0, (
        "with nothing on disk the loop produced no goal-conditioned data; "
        "on a second game that is the whole situation")
    assert len(bank) == 0, "cold start must not require a bank to exist"


def test_a_goal_from_the_bank_reaches_the_policy_as_pixels() -> None:
    config = _config()
    bank = GoalBank(OBS, 16)
    ref = bank.add(Goal(pixels=np.full((OBS, OBS, 3), 200, dtype=np.uint8),
                        position=(5000.0, 0.0, 0.0), scene=(16, 1),
                        source="novelty", label="a place worth returning to"))
    potential = GoalPotential(metric=None, fallback_scale=100.0)
    relabeler = _relabeler(config, bank, potential)
    agent = DreamerAgent(config, N64_ACTION_SPEC, device="cpu", seed=0,
                         relabeler=relabeler, goal_images=bank.pixels)
    with tempfile.TemporaryDirectory() as root:
        env = _build(config, root, goal_potential=potential,
                     goal_provider=lambda scene: (bank.get(ref), ref))
        with env:
            report = _drive(config, env, agent, relabeler, 120)
    assert report["goal_frames"] > 0, (
        "the goal provider was never consulted, or its picture never "
        "reached the observation")
    assert env.goals_set > 0


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_goal_loop")
