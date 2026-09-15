import numpy as np
import pytest
import torch

from couch.adapter.base import ActionSpec
from couch.configs import load
from couch.perception.servo import Effects, Servo

SPEC = ActionSpec([("stick_l", "grid", 25), ("btn", "tap_hold", 1)], {"btn": ["A"]})
CFG = {
    **load("sm64")["perception"]["servo"],
    "settle_ticks": 4,
    "measured_samples": 5,
    "unmeasured_hold_ticks": 2,
    "debias_effects": True,
    "require_positive_area": True,
    "balanced_bootstrap": True,
    "balanced_axes_only": True,
    "interrupt_phi_drop": 0.01,
    "interrupt_area_ratio": 0.95,
    "edge_margin": 0.1,
}


def observe(effects, target, action, **kwargs):
    effects.update(
        torch.as_tensor(target, dtype=torch.float32),
        torch.tensor(kwargs.pop("active", True)),
        torch.as_tensor(action),
        torch.tensor(kwargs.pop("ambiguous", False)),
        **{key: torch.tensor(value) for key, value in kwargs.items()},
    )


def choose(servo, effects, t, target):
    return servo.act(
        t,
        1,
        "navigate",
        target,
        True,
        False,
        effects.estimate().numpy(),
        effects.count.numpy(),
        effects.trusted.numpy(),
        effects.camera().numpy(),
    )


def test_settled_samples_use_current_exposure_after_reversed_transient():
    effects = Effects(CFG, SPEC)
    target = np.array([0.5, 0.5, 0.1, 0, 0, 0, 0, 0])
    a, b = effects.actions[6], effects.actions[16]
    observe(effects, target, np.array([12, 0]))
    for dx in (0.02, 0.02, 0.02, -0.01, -0.01, -0.01, -0.01, -0.01):
        target[0] += dx
        observe(effects, target, a)
    assert effects.count[6] == 5
    assert effects.estimate()[6, 1].item() == pytest.approx(-0.01, abs=1e-6)
    count = effects.count.clone()
    for _ in range(3):
        target[0] -= 0.02
        observe(effects, target, b)
    assert torch.equal(effects.count, count)
    target[0] += 0.01
    observe(effects, target, b)
    assert effects.count[16] == 1
    assert effects.estimate()[16, 1].item() == pytest.approx(0.01, abs=1e-6)


@pytest.mark.parametrize("break_kind", ["ambiguous", "mixed", "neutral", "lost", "inactive", "zero", "reacquired"])
def test_invalid_or_changed_exposure_restarts_settling(break_kind):
    effects = Effects(CFG, SPEC)
    target = np.array([0.5, 0.5, 0.1, 0, 0, 0, 0, 0])
    action = effects.actions[6]
    for _ in range(4):
        observe(effects, target, action)
    assert effects.streak[6] == 3 and effects.count.sum() == 0
    broken, executed, kwargs = target.copy(), action.clone(), {}
    if break_kind == "mixed":
        executed[1] = 1
    elif break_kind == "neutral":
        executed[0] = 12
    elif break_kind == "lost":
        broken[3] = 1
    elif break_kind == "zero":
        broken[2] = 0
    else:
        kwargs[{"inactive": "active"}.get(break_kind, break_kind)] = break_kind != "inactive"
    observe(effects, broken, executed, **kwargs)
    assert effects.streak.sum() == 0 and effects.count.sum() == 0
    baseline_needed = break_kind in ("lost", "inactive", "zero")
    for _ in range(3 + baseline_needed):
        observe(effects, target, action)
    assert effects.count.sum() == 0
    observe(effects, target, action)
    assert effects.count[6] == 1


@pytest.mark.parametrize("reset_kind", ["reset", "rebase", 1, 2])
def test_target_boundaries_clear_streak_and_preserve_persistent_prior(reset_kind):
    effects = Effects(CFG, SPEC)
    target = np.array([0.5, 0.5, 0.1, 0, 0, 0, 0, 0])
    action = effects.actions[6]
    for _ in range(7):
        target[0] += 0.01
        observe(effects, target, action)
    total, prior = effects.total.clone(), effects.persist.clone()
    if isinstance(reset_kind, str):
        getattr(effects, reset_kind)()
        observe(effects, target, action)
    else:
        observe(effects, target, action, reset=reset_kind)
    assert effects.streak.sum() == 0
    assert torch.equal(effects.total, total) and torch.equal(effects.persist, prior)
    assert bool(effects.count.sum()) == (reset_kind in ("rebase", 2))
    count = effects.count.clone()
    for _ in range(3):
        observe(effects, target, action)
    assert torch.equal(effects.count, count)
    observe(effects, target, action)
    assert effects.count[6] == count[6] + 1


def test_probe_hold_delivers_five_settled_samples_before_next_choice():
    effects, servo = Effects(CFG, SPEC), Servo(CFG, SPEC, 10, np.random.default_rng(0))
    target = np.array([0.5, 0.5, 0.1, 0, 0, 0, 0, 0])
    observe(effects, target, np.array([12, 0]))
    action = choose(servo, effects, 0, target)
    first = servo.choice
    assert servo.hold_until == 8
    for t in range(1, 9):
        target[2] += 0.001
        observe(effects, target, action)
        next_action = choose(servo, effects, t, target)
        if t < 8:
            assert np.array_equal(next_action, action)
            assert effects.count[first] == max(0, t - 3)
    assert effects.count[first] == 5
    assert not np.array_equal(next_action, action)
    assert effects.count[servo.choice] == 0


def test_settling_suppresses_transient_phi_interrupt_but_preserves_edge_guard():
    effects, servo = Effects(CFG, SPEC), Servo(CFG, SPEC, 10, np.random.default_rng(0))
    target = np.array([0.5, 0.5, 0.1, 0, 0, 0, 0, 0])
    action = choose(servo, effects, 0, target)
    target[2] = 0.01
    for t in range(1, 4):
        assert np.array_equal(choose(servo, effects, t, target), action)
        assert servo.interruptions == 0
    assert not np.array_equal(choose(servo, effects, 4, target), action)
    assert servo.interruptions == 1
    target[0] = 0.02
    choose(servo, effects, 5, target)
    assert servo.interruptions == 2
