"""Agent learning signals depend on pixels rather than coordinates.

Each signal is computed with identical frames and different telemetry
positions. The results must match. A complementary check changes the
frames to verify that the visual channels remain active.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np                                    # noqa: E402

from mind.config import MindConfig                    # noqa: E402
from mind.placegraph import PlaceGraph                # noqa: E402
from rl.adapter import GameState                      # noqa: E402
from rl.goals import (Goal, GoalBank, GoalPotential,  # noqa: E402
                      HindsightRelabeler)
from rl.reward import (NoveltyCounts, RewardEngine,   # noqa: E402
                       RewardSpec, SceneCounts)
from rl.rings import GoalMinter, RingMinter           # noqa: E402
from rl.view import PlaceIndex, VIEW_DIM, view_vec    # noqa: E402


def _frames(count: int, seed: int) -> list:
    """Return frames whose pooled views drift smoothly."""

    rng = np.random.default_rng(seed)
    blocks = rng.integers(30, 220, size=(8, 8, 3)).astype(np.uint8)
    base = np.kron(blocks, np.ones((8, 8, 1), dtype=np.uint8))
    frames = []
    for t in range(count):
        frame = base.copy()
        col = 4 + (t * 2) % 56
        frame[20:34, col:col + 8] = 255      # moving bright sprite
        frames.append(frame)
    return frames


def _state(pos, scene, frame) -> GameState:
    return GameState(valid=True, position=tuple(float(v) for v in pos),
                     counters=(0,), scene=tuple(scene), alive=True,
                     frozen=False, in_world=True, view=view_vec(frame))


def _run_signals(frames, positions, goal_frame) -> dict:
    """One pass of the act-path signal chain; returns every number the
    learner or the policy would consume."""

    cfg = MindConfig(n_envs=1)
    spec = RewardSpec.from_config(cfg)
    index = PlaceIndex(cfg.place_tau)
    graph = PlaceGraph(index, teleport_delta=cfg.view_teleport_delta,
                       speed_scale=cfg.view_speed_scale)
    novelty = NoveltyCounts()
    scenes = SceneCounts()
    potential = GoalPotential(metric=None)
    engine = RewardEngine(spec, novelty=novelty, scenes=scenes,
                          goal_potential=potential)
    bank = GoalBank(64, 32)
    goal_minter = GoalMinter(bank,
                             min_separation_tau=cfg.goal_separation_tau)
    ring_minter = RingMinter(every_ticks=1)
    scene = (16, 1)
    goal = Goal(pixels=np.asarray(goal_frame, dtype=np.uint8), scene=scene,
                source="novelty")
    graph.begin_episode(0)
    state0 = _state(positions[0], scene, frames[0])
    engine.begin(state0, goal=goal)
    rewards, components, features, keys = [], [], [], []
    mint_decisions = []
    prev = state0
    for t in range(1, len(frames)):
        state = _state(positions[t], scene, frames[t])
        key = graph.key(state)
        step = engine.step(state, place_key=key)
        graph.observe(0, prev, state, died=False, counter_gain=0,
                      novelty=None, tick=t, key=key)
        feats = graph.features(0, state, key=key)
        mint_decisions.append((
            goal_minter.consider(state, place_key=key),
            ring_minter.consider(0, state, t, place_key=key)))
        rewards.append(round(step.reward, 9))
        components.append({k: round(v, 9)
                           for k, v in sorted(step.components.items())})
        features.append(np.round(feats, 7).tolist())
        keys.append(key)
        prev = state
    return {"rewards": rewards, "components": components,
            "features": features, "keys": keys, "mints": mint_decisions,
            "closest": round(engine.closest_goal_distance, 7)}


def test_training_signal_ignores_lying_coordinates() -> None:
    frames = _frames(40, seed=1)
    goal_frame = frames[-1]
    honest = [(100.0 * t, 0.0, 50.0 * t) for t in range(40)]
    lying = [(-9000.0 + 17.0 * t * t, 4242.0, -3.0 * t) for t in range(40)]
    a = _run_signals(frames, honest, goal_frame)
    b = _run_signals(frames, lying, goal_frame)
    assert a == b, (
        "a signal differed under lying coordinates: coordinates entered "
        "the training loop")
    print("PASS every learner/policy signal is identical under lying "
          "coordinates")


def test_the_screen_still_matters() -> None:
    """Different frames must change visual signals."""

    frames = _frames(40, seed=1)
    other = _frames(40, seed=99)
    positions = [(100.0 * t, 0.0, 0.0) for t in range(40)]
    a = _run_signals(frames, positions, frames[-1])
    b = _run_signals(other, positions, other[-1])
    assert a["keys"] != b["keys"], (
        "changing the screen left place identity unchanged: the place "
        "channel is dead")
    assert a["features"] != b["features"], (
        "changing the screen left the policy's memory block unchanged: "
        "the features channel is dead")
    print("PASS the screen is the live channel")


def test_hindsight_rewards_are_coordinate_free() -> None:
    """Relabelled rewards must depend on views alone."""

    frames = _frames(64, seed=2)
    potential = GoalPotential(metric=None)
    bank = GoalBank(64, 8)

    def _mirror(positions):
        relabeler = HindsightRelabeler(
            1, 64, channels=VIEW_DIM, potential=potential, bank=bank,
            fraction=1.0, seed=11)
        for t in range(64):
            relabeler.record(0, t, _state(positions[t], (16, 1), frames[t]),
                             goal_ref=-1, base_reward=-0.002,
                             terminated=False)
        out = relabeler.relabel(
            np.array([0]), np.arange(64, dtype=np.int64)[None, :],
            np.zeros((1, 64), dtype=bool))
        return (out["goal_row"].tolist(),
                np.round(out["reward"], 9).tolist(),
                out["terminal"].tolist())

    honest = _mirror([(10.0 * t, 0.0, 0.0) for t in range(64)])
    lying = _mirror([(1e6 - 999.0 * t, -5.0, 3.14 * t) for t in range(64)])
    assert honest == lying, "hindsight consumed a coordinate"
    print("PASS hindsight relabelling is coordinate-free")


def test_pre_satisfied_refusal_uses_the_screen() -> None:
    """A visually pre-satisfied goal is refused regardless of coordinates."""

    from mind.director import Director

    cfg = MindConfig(n_envs=1)
    frames = _frames(4, seed=3)
    bank = GoalBank(64, 8)
    goal = Goal(pixels=np.asarray(frames[0], dtype=np.uint8),
                scene=(16, 1), source="novelty")
    bank.add(goal)
    director = Director(
        cfg=cfg, bank=bank, ring=None, goal_minter=None, ring_minter=None,
        graph=None, scenes=SceneCounts(), rng=np.random.default_rng(0))
    here = _state((123456.0, -1.0, 8.8), (16, 1), frames[0])
    assert director._pre_satisfied(here, goal), (
        "standing IN the goal's view must refuse it, whatever the "
        "coordinates claim")
    away = _state((123456.0, -1.0, 8.8), (16, 1), _frames(4, seed=77)[0])
    assert not director._pre_satisfied(away, goal), (
        "a different view at the same coordinates must be assignable")
    print("PASS pre-satisfied goals are judged on the screen")


def test_default_reward_economy_is_bounded() -> None:
    """Default repeatable rewards stay below semantic outcomes."""

    from mind.config import economy_report

    report = economy_report(MindConfig())
    assert report["ok"] is True, report
    assert report["loop_yield_per_episode"] < report["goal_bonus"]
    assert report["milestone_total_12"] < report["counter_bonus"]
    print("PASS the default reward economy is bounded")


if __name__ == "__main__":
    test_training_signal_ignores_lying_coordinates()
    test_the_screen_still_matters()
    test_hindsight_rewards_are_coordinate_free()
    test_pre_satisfied_refusal_uses_the_screen()
    test_default_reward_economy_is_bounded()
    print("ALL PASS coordinate independence")
