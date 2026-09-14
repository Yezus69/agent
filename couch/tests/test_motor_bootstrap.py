import numpy as np
import torch

from couch.adapter.base import ActionSpec
from couch.configs import load
from couch.perception.servo import Effects, Servo, compose, phi

CFG = load("sm64")["perception"]["servo"]
SPEC = ActionSpec([("stick_l", "grid", 25), ("btn", "tap_hold", 2)], {"btn": ["A", "CAM"]})


def test_isolated_servo_action_clears_unmodeled_actor_factors():
    actor, steer, neutral = np.array([14, 2, 1]), np.array([22, 0, 0]), np.array([12, 0, 0])
    action, mask = compose(actor, steer, neutral, isolated=True)
    assert np.array_equal(action, steer) and mask.all()
    assert np.array_equal(actor, [14, 2, 1])
    action[1] = 1
    assert np.array_equal(action, [22, 1, 0]) and mask.all()
    action, mask = compose(actor, steer, neutral)
    assert np.array_equal(action, [22, 2, 1]) and np.array_equal(mask, [True, False, False])


def test_isolated_camera_action_also_clears_actor_stick():
    action, mask = compose(np.array([22, 1, 0]), np.array([12, 0, 1]), np.array([12, 0, 0]), True)
    assert np.array_equal(action, [12, 0, 1]) and mask.all()


def test_area_weighted_servo_potential_has_no_centering_credit_without_extent():
    assert phi(0.0, 0.5, 0.5, True) == 0
    area = np.array([0.0, 0.01, 0.04, 0.16])
    assert np.all(np.diff(phi(area, 0.5, 0.5, True)) > 0)
    assert phi(0.04, 0.5, 0.5, True) > phi(0.04, 0.1, 0.5, True)
    assert phi(0.04, 0.5, 0.5) == 0.6


def test_effects_reject_ambiguous_mixed_reboxed_and_degenerate_labels():
    effects = Effects({**CFG, "require_positive_area": True}, SPEC)
    target = torch.tensor([0.5, 0.5, 0.1, 0, 0, 0, 0, 0], dtype=torch.float32)
    action = effects.actions[0].clone()
    for i in range(8):
        args = {}
        ambiguous = i == 1
        exposure = action.clone()
        if i == 2:
            exposure[1] = 1
        if i == 3:
            args["reacquired"] = torch.tensor(True)
        if i == 4:
            args["reset"] = torch.tensor(2)
        target[2] = 0.0 if i == 5 else 0.1
        effects.update(target, torch.tensor(True), exposure, torch.tensor(ambiguous), **args)
    assert effects.count[0] == 1 and effects.count.sum() == 1


def test_servo_experiment_never_steers_from_zero_extent():
    servo = Servo({**CFG, "require_positive_area": True}, SPEC, 10, np.random.default_rng(0))
    effects = Effects(CFG, SPEC)
    action = servo.act(
        0,
        1,
        "navigate",
        np.array([0.5, 0.5, 0.0, 0, 0, 0, 0, 0]),
        True,
        False,
        effects.estimate().numpy(),
        effects.count.numpy(),
        effects.trusted.numpy(),
        effects.camera().numpy(),
    )
    assert action is None


def test_servo_bootstrap_probes_opposing_half_cardinals_before_other_cells():
    sequences = []
    for seed in (0, 1, 0):
        cfg = {**CFG, "balanced_bootstrap": True, "unmeasured_hold_ticks": 2, "measured_samples": 5}
        servo, effects = Servo(cfg, SPEC, 10, np.random.default_rng(seed)), Effects(cfg, SPEC)
        sequence = []
        for t in range(8):
            action = servo.act(
                t,
                1,
                "navigate",
                np.array([0.5, 0.5, 0.1, 0, 0, 0, 0, 0]),
                True,
                False,
                effects.estimate().numpy(),
                effects.count.numpy(),
                effects.trusted.numpy(),
                effects.camera().numpy(),
            )
            sequence.append(int(action[0]))
        assert set(sequence[::2]) == {7, 11, 13, 17}
        assert sequence[::2] == sequence[1::2]
        sequences.append(sequence)
    assert sequences[0] == sequences[2] and sequences[0] != sequences[1]


def test_axes_only_servo_stays_on_adjacent_cells_after_bootstrap():
    for limited in (False, True):
        cfg = {
            **CFG,
            "balanced_bootstrap": True,
            "balanced_axes_only": limited,
            "unmeasured_hold_ticks": 2,
            "measured_samples": 5,
            "eps_end": 1.0,
        }
        servo, effects = Servo(cfg, SPEC, 10, np.random.default_rng(0)), Effects(cfg, SPEC)
        mean = effects.estimate().numpy()
        mean[23, 0] = 0.2
        actions = []
        for t in range(100):
            action = servo.act(
                t,
                1,
                "navigate",
                np.array([0.5, 0.5, 0.1, 0, 0, 0, 0, 0]),
                True,
                False,
                mean,
                effects.count.numpy(),
                effects.trusted.numpy(),
                effects.camera().numpy(),
            )
            actions.append(int(action[0]))
            effects.count[servo.choice] += 1
            assert not action[1:].any()
        assert set(actions) <= {7, 11, 13, 17} if limited else 24 in actions


def test_axes_only_camera_recovery_masks_full_grid_movement():
    cfg = {**CFG, "balanced_axes_only": True}
    servo, effects = Servo(cfg, SPEC, 10, np.random.default_rng(0)), Effects(cfg, SPEC)
    mean, camera = effects.estimate().numpy(), np.zeros(len(effects.actions), bool)
    camera[23], camera[-1] = True, True
    mean[23, 1] = 1
    action = servo.act(
        0,
        1,
        "navigate",
        np.array([0.9, 0.5, 0, 1, 0, 0, 1, 0]),
        True,
        False,
        mean,
        effects.count.numpy(),
        effects.trusted.numpy(),
        camera,
    )
    assert np.array_equal(action, [12, 0, 1])


def test_effects_bias_correction_preserves_measured_scale_from_first_transition():
    effects = Effects({**CFG, "debias_effects": True}, SPEC)
    target = torch.tensor([0.2, 0.5, 0.1, 0, 0, 0, 0, 0], dtype=torch.float32)
    for t in range(6):
        target[0] = 0.2 + 0.01 * t
        effects.update(target, torch.tensor(True), effects.actions[0], torch.tensor(False))
        if t:
            assert torch.isclose(effects.estimate()[0, 1], torch.tensor(0.01), atol=1e-6)
    assert effects.mean[0, 1] < 0.0005
    effects.reset()
    assert torch.isclose(effects.estimate()[0, 1], torch.tensor(0.01), atol=1e-6)
    assert effects.total[0] == 5 and effects.count[0] == 0


def test_zero_area_hysteresis_uses_full_neutral_override_until_camera_recovery():
    cfg = {**CFG, "require_positive_area": True, "neutral_on_invalid": True}
    servo, effects = Servo(cfg, SPEC, 10, np.random.default_rng(0)), Effects(cfg, SPEC)
    target = np.array([0.9, 0.5, 0.0, 0, 0, 0, 0, 1])
    camera = np.zeros(len(effects.actions), dtype=bool)
    camera[-1] = True
    args = (effects.estimate().numpy(), effects.count.numpy(), effects.trusted.numpy(), camera)
    steer = servo.act(0, 1, "navigate", target, True, False, *args)
    action, mask = compose(np.array([22, 2, 2]), steer, servo.neutral, True)
    assert np.array_equal(action, [12, 0, 0]) and mask.all()
    target[3] = 1
    steer = servo.act(20, 1, "navigate", target, True, False, *args)
    assert np.array_equal(steer, effects.actions[-1])


def test_servo_uses_short_prediction_and_hold_until_measured():
    cfg = {**CFG, "unmeasured_hold_ticks": 2, "measured_samples": 5}
    servo, effects = Servo(cfg, SPEC, 10, np.random.default_rng(0)), Effects(cfg, SPEC)
    effects.persist[2, 1] = 0.02
    target = np.array([0.2, 0.5, 0.1, 0, 0, 0, 0, 0])
    for t, measured, duration in ((0, 0, 2), (2, 5, 5)):
        effects.count[2] = measured
        action = servo.act(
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
        assert np.array_equal(action, effects.actions[2]) and servo.hold_until == t + duration


def test_servo_interrupts_falling_potential_and_outward_edge_motion():
    for overrides, start, end in (
        ({"interrupt_phi_drop": 0.01}, [0.3, 0.5, 0.1], [0.1, 0.5, 0.1]),
        ({"edge_margin": 0.1}, [0.15, 0.5, 0.1], [0.08, 0.5, 0.1]),
    ):
        cfg = {**CFG, **overrides}
        servo, effects = Servo(cfg, SPEC, 10, np.random.default_rng(0)), Effects(cfg, SPEC)
        effects.persist[2, 1] = 0.02
        actions = []
        for t, tf in enumerate((start, end)):
            actions.append(
                servo.act(
                    t,
                    1,
                    "navigate",
                    np.array([*tf, 0, 0, 0, 0, 0]),
                    True,
                    False,
                    effects.estimate().numpy(),
                    effects.count.numpy(),
                    effects.trusted.numpy(),
                    effects.camera().numpy(),
                )
            )
        assert np.array_equal(actions[0], effects.actions[2])
        assert not np.array_equal(actions[1], actions[0])
        assert servo.interruptions == 1 and servo.hold_until == 6
