"""GOLDEN — L-79: the agent's signals are COORDINATE-BLIND.

THE TEST, from the law's own words: drop this stack into a 3-D game
that gives you the screen and a controller and NOTHING ELSE — does the
mechanism still function? Here that is made mechanical: every quantity
the learner optimizes or the policy observes is computed twice, under
telemetry positions that LIE differently each time while the frames
tell one truth. If any number differs, a coordinate leaked into the
training signal and the architecture is a one-game architecture
wearing a general one's clothes.

The converse gate keeps the test honest: changing the VIEWS (the
screen) must change the signals — a test a dead channel would also
pass is not a test.

Covered end to end: RewardEngine (goal shaping, arrival, novelty),
PlaceGraph (keys, features — the policy's memory block), the goal /
ring minters, the Director's L-58 refusal, and the hindsight
relabeler's rewards.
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
    """A walk of frames whose pooled views drift smoothly.

    The background carries structure AT POOLED SCALE (a per-seed block
    pattern upsampled to the frame), the way a real place's backdrop
    does — pixel-level noise alone pools to one flat mean and would
    make every scene one view.
    """

    rng = np.random.default_rng(seed)
    blocks = rng.integers(30, 220, size=(8, 8, 3)).astype(np.uint8)
    base = np.kron(blocks, np.ones((8, 8, 1), dtype=np.uint8))
    frames = []
    for t in range(count):
        frame = base.copy()
        col = 4 + (t * 2) % 56
        frame[20:34, col:col + 8] = 255      # a bright sprite that moves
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
    engine.begin(state0, target=None, goal=goal)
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
        "a signal differed under lying coordinates: a coordinate is "
        "still inside the training loop (L-79)")
    print("PASS every learner/policy signal is identical under lying "
          "coordinates")


def test_the_screen_still_matters() -> None:
    """The converse gate: different FRAMES must change the signals."""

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
    """The relabeler mirrors VIEWS; positions cannot enter it at all —
    asserted through the public API by recording states whose positions
    lie and checking the relabelled rewards depend on views alone."""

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
    assert honest == lying, "hindsight consumed a coordinate (L-79)"
    print("PASS hindsight relabelling is coordinate-free")


def test_l58_refusal_runs_on_the_screen() -> None:
    """The pre-satisfied refusal (a goal under the agent's feet is an
    arrival farm) must fire on VIEW evidence — same frame, any
    coordinates — and release on a different frame."""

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
    print("PASS L-58's refusal is judged on the screen")


def test_the_economy_audit_still_binds() -> None:
    """config.py's header promises a golden asserts economy_report; this
    is it (the runtime assert in Trainer.run is a second line, not the
    first). The default economy must bound every farmable currency
    below one semantic outcome, exactly as L-49 demands."""

    from mind.config import economy_report

    report = economy_report(MindConfig())
    assert report["ok"] is True, report
    assert report["loop_yield_per_episode"] < report["goal_bonus"]
    assert report["milestone_total_12"] < report["counter_bonus"]
    print("PASS the economy audit binds on the default config")


if __name__ == "__main__":
    test_training_signal_ignores_lying_coordinates()
    test_the_screen_still_matters()
    test_hindsight_rewards_are_coordinate_free()
    test_l58_refusal_runs_on_the_screen()
    test_the_economy_audit_still_binds()
    print("ALL PASS l79 portability")
