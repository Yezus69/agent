import numpy as np
import pytest

from couch.adapter.base import ActionSpec
from couch.configs import load
from couch.perception.servo import Servo

CFG = load("sm64")["perception"]["servo"]
SPEC = ActionSpec([("stick_l", "grid", 25), ("btn", "tap_hold", 2)], {"btn": ["A", "CAM"]})


def trial(first, second, guard):
    cfg = {**CFG, "balanced_axes_only": True, "interrupt_phi_drop": 0.01, "edge_margin": 0.1, "eps_end": 1.0}
    if guard:
        cfg["interrupt_area_ratio"] = 0.95
    servo = Servo(cfg, SPEC, 10, np.random.default_rng(0))
    n = len(servo.actions)
    mean = np.zeros((n, 3))
    mean[16, 0] = 0.01
    args = (np.full(n, 10.0), np.ones(n, bool), np.zeros(n, bool))
    actions = []
    for t, tf in enumerate([first, second]):
        actions.append(servo.act(t, 1, "navigate", np.r_[tf, 0, 0, 0, 0, 0], True, False, mean, *args))
    return servo, actions


def test_camera_pitch_phi_drop_with_growing_area_does_not_interrupt():
    first, second = [0.6213, 0.3396, 0.0241], [0.6312, 0.2101, 0.02522]
    servo, actions = trial(first, second, True)
    assert servo.interruptions == 0 and servo.hold_until == 5
    assert np.array_equal(actions[0], actions[1]) and actions[1][0] == 17
    unguarded, _ = trial(first, second, False)
    assert unguarded.interruptions == 1


@pytest.mark.parametrize(
    "first,second",
    [
        ([0.5, 0.5, 0.1], [0.5, 0.5, 0.05]),
        ([0.89, 0.5, 0.1], [0.92, 0.5, 0.11]),
    ],
)
def test_genuine_shrink_and_outward_edge_still_interrupt(first, second):
    servo, actions = trial(first, second, True)
    assert servo.interruptions == 1
    assert not np.array_equal(actions[0], actions[1])
