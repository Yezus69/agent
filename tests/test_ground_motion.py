"""Camera-independent body motion measured only from visual correspondences."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.ground import BodyTrack, Motion, ServoModel  # noqa: E402


def test_fixed_camera_measures_body_walking_across_screen():
    motion = Motion(np.eye(3), ratio=1.0, still=True)
    velocity = motion.relative_velocity([0.4, 0.7], [0.43, 0.68])
    np.testing.assert_allclose(velocity, [0.03, -0.02], atol=1e-12)


def test_follow_camera_measures_motion_of_screen_fixed_body():
    motion = Motion(np.array([[1, 0, -0.03], [0, 1, 0.02], [0, 0, 1]]), ratio=0.9)
    velocity = motion.relative_velocity([0.5, 0.7], [0.5, 0.7])
    np.testing.assert_allclose(velocity, [0.03, -0.02], atol=1e-12)


def test_free_camera_removes_projective_motion_from_moving_body():
    H = np.array([[0.95, -0.12, 0.05], [0.08, 1.04, -0.02], [0.03, -0.02, 1.0]])
    motion = Motion(H, ratio=0.85)
    previous = np.array([0.4, 0.6])
    locomotion = np.array([0.02, -0.03])
    current = motion.carry(previous) + locomotion
    np.testing.assert_allclose(motion.relative_velocity(previous, current), locomotion, atol=1e-12)
    np.testing.assert_allclose(motion.relative_velocity(previous, motion.carry(previous)), [0, 0], atol=1e-12)


@pytest.mark.parametrize("motion", [
    Motion(None, failed=True),
    Motion(np.eye(3), ratio=1.0, cut=True),
    Motion(np.eye(3), ratio=1.0, failed=True),
    Motion(np.eye(3), ratio=0.2),
    Motion(np.eye(3), ratio=float("nan")),
    Motion(np.full((3, 3), np.nan), ratio=1.0),
    Motion(np.zeros((3, 3)), ratio=1.0),
    Motion(np.eye(2), ratio=1.0),
])
def test_unreliable_camera_observation_cannot_teach_motion(motion):
    assert motion.relative_velocity([0.4, 0.6], [0.5, 0.6]) is None


@pytest.mark.parametrize("previous,current", [
    (None, [0.5, 0.6]),
    ([0.4, 0.6], None),
    ([0.4, np.inf], [0.5, 0.6]),
    ([0.4, 0.6], [np.nan, 0.6]),
    ([0.4], [0.5, 0.6]),
])
def test_missing_or_invalid_body_measurement_cannot_teach_motion(previous, current):
    assert Motion(np.eye(3), ratio=1.0).relative_velocity(previous, current) is None


@pytest.mark.parametrize("camera", ["fixed", "following", "independent"])
def test_servo_learns_same_controller_under_different_cameras(camera):
    """Recover one control law from three camera regimes, including a walking screen-visible avatar.

    The old background-only calculation learns no controller at all for a fixed camera and a camera-dependent
    controller for an independent one. These streams differ visually but must produce identical learned action
    directions and ground speed.
    """
    rng = np.random.default_rng(17)
    dimensions = np.array([320, 180])
    true_map = np.array([[9.0, 1.0], [-2.0, -5.0]])
    servo = ServoModel()
    for _ in range(240):
        u = ServoModel.DIRS[int(rng.integers(8))]
        previous = rng.uniform([0.2, 0.3], [0.8, 0.8])
        displacement = u @ true_map / dimensions
        H = np.eye(3)
        if camera == "following":
            H[:2, 2] = -displacement
        elif camera == "independent":
            theta = rng.uniform(-0.03, 0.03)
            H[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
            H[:2, 2] = rng.uniform(-0.025, 0.025, 2)
        motion = Motion(H, ratio=1.0, still=camera == "fixed")
        current = motion.carry(previous) + displacement
        measured = motion.relative_velocity(previous, current)
        assert measured is not None
        servo.update(u, measured * dimensions)
    assert servo.ready
    np.testing.assert_allclose(servo.M, true_map, atol=0.002)
    for direction, u in enumerate(ServoModel.DIRS):
        assert servo.choose(u @ true_map) == direction


@pytest.mark.parametrize("slow_scale", [0.0, 0.03])
def test_calibrated_servo_keeps_reference_steering_when_recent_motion_collapses(slow_scale):
    servo = ServoModel()
    true_map = np.array([[9.0, 1.0], [-2.0, -5.0]])
    for step in range(160):
        u = ServoModel.DIRS[step % 8]
        servo.update(u, u @ true_map)
    assert servo.ready
    reference = servo.M_ref.copy()
    for step in range(1600):
        u = ServoModel.DIRS[step % 8]
        servo.update(u, slow_scale * (u @ true_map))
    assert servo.gain < 0.5
    assert servo.ready
    np.testing.assert_allclose(servo.M_ref, reference)
    np.testing.assert_allclose(servo.M_use, reference)
    for direction, u in enumerate(ServoModel.DIRS):
        assert servo.choose(u @ true_map) == direction
    # A resumed agent must not discard the same surviving calibration.
    restored = ServoModel()
    restored.load(servo.state())
    assert restored.ready
    np.testing.assert_allclose(restored.M_use, reference)


def test_servo_steers_from_its_prior_and_calibrates_only_on_actual_motion():
    servo = ServoModel()
    assert servo.ready and not servo.calibrated
    assert servo.choose(np.array([0.0, -10.0])) == 2           # up the screen: the stick away from the camera
    for step in range(120):
        servo.update(ServoModel.DIRS[step % 8], np.zeros(2))
    assert servo.M_ref is None and not servo.calibrated        # no motion, no reference map
    servo = ServoModel(min_samples=30)
    for step in range(29):
        u = ServoModel.DIRS[step % 8]
        servo.update(u, 8 * u)
    assert servo.gain > 1.0 and servo.M_ref is None
    servo.update(ServoModel.DIRS[5], 8 * ServoModel.DIRS[5])
    assert servo.calibrated


def body_scene(x=110, y=95, *, scroll=0, distractor=False, visible=True):
    """A textured avatar and optional differently shaped actor sharing its dominant colour."""
    rng = np.random.default_rng(9)
    rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    rgb[:, :, 1] = rng.integers(60, 110, (180, 320), dtype=np.uint8)
    rgb = np.roll(rgb, scroll, axis=1)
    if visible:
        yy, xx = np.mgrid[:26, :18]
        body = np.zeros((26, 18, 3), dtype=np.uint8)
        body[:, :, 0] = 190 + 45 * ((xx // 3 + yy // 4) % 2)
        body[7:11, :, :] = [20, 30, 230]
        body[2:6, 5:12] = [245, 225, 180]
        rgb[y:y + 26, x:x + 18] = body
    if distractor:
        rgb[y - 4:y + 31, x + 43:x + 68] = [220, 0, 0]
    box = np.array([x, y, x + 18, y + 26]) / [320, 180, 320, 180]
    # The grounding point need not be the box bottom (a crouching actor, vehicle or occluded feet).
    feet = np.array([x + 8, y + 23]) / [320, 180]
    return rgb, box, feet


def seed_body_tracker(rgb, box, feet):
    tracker = BodyTrack()
    for _ in range(3):
        tracker.look(box, feet, rgb, rgb)
    assert tracker.model_ready
    tracker.prev = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return tracker


def test_repeated_body_confirmation_does_not_inflate_identity_or_feet():
    rgb, box, feet = body_scene()
    tracker = seed_body_tracker(rgb, box, feet)
    for _ in range(20):
        # The mind confirms the box the tracker drew on this very frame.
        tracker.look(tracker.box.copy(), tracker.feet.copy(), rgb, rgb)
    np.testing.assert_allclose((tracker.box[2:] - tracker.box[:2]) * [320, 180], [18, 26], atol=0.1)
    np.testing.assert_allclose(tracker.feet * [320, 180], feet * [320, 180], atol=1.1)
    np.testing.assert_allclose(tracker.feet_offset, [-1 / 18, 10 / 26], atol=1e-8)


@pytest.mark.parametrize("camera", ["fixed", "following"])
def test_body_tracker_follows_same_actor_through_camera_motion(camera):
    rgb, box, feet = body_scene(distractor=True)
    tracker = seed_body_tracker(rgb, box, feet)
    for step in range(1, 13):
        x = 110 + 2 * step if camera == "fixed" else 110
        rgb, box, feet = body_scene(x=x, scroll=-2 * step if camera == "following" else 0, distractor=True)
        H = np.eye(3)
        if camera == "following":
            H[0, 2] = -2 / 320
        tracker.step(rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), Motion(H, ratio=1.0, still=camera == "fixed"))
        assert tracker.known and tracker.fresh
        np.testing.assert_allclose(tracker.feet * [320, 180], feet * [320, 180], atol=2.0)
        np.testing.assert_allclose((tracker.box[2:] - tracker.box[:2]) * [320, 180], [18, 26], atol=0.1)


def test_body_becomes_unknown_when_its_appearance_disappears():
    rgb, box, feet = body_scene()
    tracker = seed_body_tracker(rgb, box, feet)
    hidden, _, _ = body_scene(visible=False)
    # A background fit supplies no identity evidence when the actor disappears.
    for _ in range(tracker.lost_after + 2):
        tracker.step(hidden, cv2.cvtColor(hidden, cv2.COLOR_RGB2GRAY), Motion(np.eye(3), ratio=1.0, still=True))
    assert not tracker.known
    assert np.linalg.norm((tracker.feet - feet) * [320, 180]) < 15


def test_colour_recovers_body_after_flow_prior_drift_and_template_loss():
    rgb, box, feet = body_scene()
    tracker = seed_body_tracker(rgb, box, feet)
    # A following camera can drag the local flow prior onto ground while the animated body invalidates its
    # template. Independent appearance is then the available correction, not evidence to veto as too far away.
    drift = np.array([40 / 320, 0.0])
    tracker.box += np.r_[drift, drift]
    tracker.feet += drift
    tracker.template = None
    tracker.since_measured = 4
    tracker.step(rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), Motion(np.eye(3), ratio=1.0, still=True))
    assert tracker.known and tracker.fresh
    np.testing.assert_allclose(tracker.feet * [320, 180], feet * [320, 180], atol=2.0)
