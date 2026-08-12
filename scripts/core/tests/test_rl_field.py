"""GOLDEN — rl.field: the distilled referent potential.

The properties that make this safe to shape a reward with:

  1. It cannot be farmed. Potential-based shaping telescopes, so any
     loop that returns the agent to the view it started from earns
     nearly nothing -- including the cheap one, swinging the camera.
  2. A referent with no spread is REJECTED, not used. The reasoner's
     most accurate answer here was also its most useless one (a door,
     0.042 mean, every frame 0 or 1 out of 10); the selection rule has
     to notice that without knowing what a door is.
  3. The distillation reports HELD-OUT skill against the
     predict-the-mean null, so "the regressor learned nothing" is a
     number rather than a surprise in a fleet run.
  4. Zero weight is EXACTLY the control arm: same code path, no term.
  5. Generality: no game may be named in the module.
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.field import (  # noqa: E402
    ProminencePotential, build_model, label_stats, parse_prominence,
    train_potential)
from rl.reward import RewardEngine, RewardSpec, potential_shaping  # noqa: E402

SCENE = (16, 1)
SIZE = 48


def state(x, scene=SCENE) -> GameState:
    return GameState(valid=True, position=(x, 0.0, 0.0), counters=(0,),
                     scene=scene, alive=True, frozen=False, in_world=True)


def spec(**kwargs) -> RewardSpec:
    return RewardSpec.from_config(Config(
        reward_step_cost=0.0, reward_novelty_weight=0.0, **kwargs))


def synthetic(n: int = 320, seed: int = 0):
    """Frames whose brightness IS the label -- a learnable stand-in."""

    rng = np.random.default_rng(seed)
    targets = rng.random(n).astype(np.float32)
    images = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    for i, value in enumerate(targets):
        images[i, :, :, 0] = int(value * 240)
        images[i] += rng.integers(0, 12, size=(SIZE, SIZE, 3), dtype=np.uint8)
    return images, targets


# ---------------------------------------------------------------------

def test_no_game_leaks_into_the_field() -> None:
    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|painting|bob[- ]?omb|nintendo|n64|"
        r"goomba|koopa)\b", re.IGNORECASE)
    for name in ("field.py",):
        source = (REPO / "scripts" / "core" / "rl" / name).read_text(
            encoding="utf-8")
        assert not banned.findall(source), banned.findall(source)


def test_parse_prominence() -> None:
    assert parse_prominence("7") == 0.7
    assert parse_prominence("10") == 1.0
    assert parse_prominence(" 0 ") == 0.0
    assert parse_prominence("about 3 out of 10") == 0.3
    assert parse_prominence("no idea") == 0.0


def test_a_flat_referent_is_rejected() -> None:
    """The measured failure: right words, no gradient in them."""

    door = label_stats(np.array([0.0] * 60 + [0.1] * 36))   # the real thing
    assert not door.usable, door.meta()
    assert door.std < 0.06

    landmark = label_stats(np.concatenate([
        np.zeros(40), np.full(30, 0.4), np.full(26, 0.6)]))
    assert landmark.usable, landmark.meta()

    assert not label_stats(np.zeros(200)).usable
    assert not label_stats(np.full(200, 0.5)).usable    # constant, not flat-zero
    assert not label_stats(np.array([0.0, 1.0])).usable  # too few frames


def test_distillation_reports_held_out_skill() -> None:
    images, targets = synthetic()
    potential, report = train_potential(images, targets, SIZE, steps=400,
                                        seed=1, statement="a bright thing")
    assert report["skill"] > 0.5, report
    assert report["test_pearson"] > 0.7, report
    assert report["n_train"] + report["n_test"] == len(images)

    scores = potential(images[:8])
    assert scores.shape == (8,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert float(np.corrcoef(scores, targets[:8])[0, 1]) > 0.7

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "potential.pt"
        potential.save(path)
        again = ProminencePotential.load(path)
    assert again is not None and again.statement == "a bright thing"
    assert np.allclose(again(images[:8]), scores, atol=1e-5)
    assert ProminencePotential.load(Path(tmp) / "missing.pt") is None


def test_distillation_on_noise_reports_no_skill() -> None:
    """The honest failure mode has to be visible, not silent."""

    rng = np.random.default_rng(3)
    images = rng.integers(0, 255, size=(200, SIZE, SIZE, 3), dtype=np.uint8)
    targets = rng.random(200).astype(np.float32)
    _potential, report = train_potential(images, targets, SIZE, steps=200,
                                         seed=3)
    assert report["skill"] < 0.3, report
    assert report["test_pearson"] < 0.5, report


def test_the_field_term_cannot_be_farmed_by_a_loop() -> None:
    """Swing the camera to and fro forever; collect ~nothing."""

    engine = RewardEngine(spec(reward_field_weight=10.0))
    engine.begin(state(0.0), None)
    total = 0.0
    values = [0.1, 0.6, 0.1, 0.6, 0.1] * 8
    engine.step(state(0.0), values[0])
    for value in values[1:]:
        total += engine.step(state(0.0), value).reward
    # gamma < 1 makes an oscillation slightly LOSSY, never profitable
    assert -1.0 < total <= 0.0, total

    # ... while a one-way approach pays about the change in potential
    engine = RewardEngine(spec(reward_field_weight=10.0))
    engine.begin(state(0.0), None)
    engine.step(state(0.0), 0.0)
    gained = sum(engine.step(state(0.0), v).reward
                 for v in np.linspace(0.05, 1.0, 20))
    assert 8.0 < gained < 10.0, gained


def test_zero_weight_is_exactly_the_control_arm() -> None:
    with_field = spec(reward_field_weight=0.0)
    engine = RewardEngine(with_field)
    engine.begin(state(0.0), None)
    engine.step(state(0.0), 0.2)
    outcome = engine.step(state(0.0), 0.9)
    assert "field" not in outcome.components
    assert outcome.reward == 0.0


def test_the_field_is_suppressed_across_a_scene_change() -> None:
    """Two different rooms are not two views of one thing."""

    from rl.reward import SceneCounts

    engine = RewardEngine(spec(reward_field_weight=10.0),
                          scenes=SceneCounts())
    engine.begin(state(0.0), None)
    engine.step(state(0.0), 0.9)
    outcome = engine.step(state(0.0, scene=(6, 1)), 0.0)
    assert "field" not in outcome.components
    assert outcome.reason == "scene_advance"


def test_potential_shaping_identity() -> None:
    assert potential_shaping(1.0, 0.2, 0.5) == 0.3
    assert abs(potential_shaping(0.997, 0.5, 0.5) - (-0.0015)) < 1e-9


def test_the_model_is_small_enough_to_run_every_decision() -> None:
    model = build_model(96)
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters < 400_000, parameters
    import torch

    out = model(torch.zeros(4, 3, 96, 96))
    assert out.shape == (4, 1)


if __name__ == "__main__":
    for name, function in sorted(dict(globals()).items()):
        if name.startswith("test_") and callable(function):
            function()
    print("PASS test_rl_field")
