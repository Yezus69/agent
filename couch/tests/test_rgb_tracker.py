import cv2
import numpy as np
import pytest

from couch.perception.rgb_tracker import RGBTracker


def scene(x=100, y=80, copies=1):
    rgb = np.full((240, 320, 3), 30, np.uint8)
    rng = np.random.default_rng(3)
    patch = rng.integers(0, 200, (24, 40, 3), dtype=np.uint8)
    patch[:, :, 0] = 210
    rgb[y : y + 24, x : x + 40] = patch
    if copies == 2:
        rgb[160:184, 220:260] = patch
    return rgb, np.array([y / 240, x / 320, (y + 24) / 240, (x + 40) / 320]) * 1000


def test_translates_scales_and_keeps_extent():
    rgb, box = scene()
    tracker = RGBTracker()
    tracker.set(rgb, box, 0)
    center = np.array([120, 92], np.float32)
    expected_area = 40 * 24 / (320 * 240)
    for t in range(1, 8):
        scale = 1.02**t
        matrix = cv2.getRotationMatrix2D(tuple(center.astype(float)), 0, scale)
        matrix[:, 2] += [3 * t, 2 * t]
        frame = cv2.warpAffine(rgb, matrix, (320, 240), borderValue=(30, 30, 30))
        tf = tracker.update(frame, t)
        assert not tf[3]
        np.testing.assert_allclose(tf[:2] * [320, 240], center + [3 * t, 2 * t], atol=1.5)
        assert tf[2] == pytest.approx(expected_area * scale**2, rel=0.12)
    y1, x1, y2, x2 = tracker.box / [1000 / 240, 1000 / 320, 1000 / 240, 1000 / 320]
    assert (x2 - x1) / (y2 - y1) == pytest.approx(40 / 24, rel=0.05)


def test_loses_blank_and_reacquires_same_appearance_after_jump():
    rgb, box = scene()
    tracker = RGBTracker()
    tracker.set(rgb, box, 10)
    source = tracker.template.copy()
    assert not tracker.template.flags.writeable
    tracker.update(np.full_like(rgb, 30), 11)
    assert tracker.tf[3] and tracker.tf[2] == 0 and tracker.box is None
    assert tracker.confidence == 0 and not tracker.reacquired
    moved, expected = scene(220, 150)
    tracker.update(moved, 12)
    assert tracker.reacquired and not tracker.tf[3]
    np.testing.assert_allclose(tracker.box, expected, atol=10)
    np.testing.assert_array_equal(tracker.template, source)


def test_rejects_ambiguous_repeated_appearance():
    rgb, box = scene()
    tracker = RGBTracker()
    tracker.set(rgb, box, 0)
    tracker.update(np.full_like(rgb, 30), 1)
    duplicated, _ = scene(copies=2)
    tracker.update(duplicated, 2)
    assert tracker.tf[3] and tracker.box is None and not tracker.reacquired


def test_rejects_missing_source_and_absence_does_not_adapt_template():
    rgb, box = scene()
    tracker = RGBTracker()
    tracker.set(rgb, box, 0)
    source = tracker.reference.copy()
    for t in range(1, 22):
        tracker.update(np.full_like(rgb, t), t)
    assert tracker.changed and tracker.active and tracker.tf[3]
    np.testing.assert_array_equal(tracker.reference, source)
    assert not tracker.area_hist[-21:].any()


def test_edge_direction_survives_loss():
    rgb, box = scene(0, 80)
    tracker = RGBTracker()
    tracker.set(rgb, box, 0)
    np.testing.assert_array_equal(tracker.tf[4:], [0, 0, 1, 0])
    tracker.update(np.full_like(rgb, 30), 30)
    assert tracker.tf[3] and not tracker.changed
    np.testing.assert_array_equal(tracker.tf[4:], [0, 0, 1, 0])


def test_history_tick_idempotence_reset_and_input_ownership():
    rgb, box = scene()
    original = rgb.copy()
    tracker = RGBTracker()
    tracker.set(rgb, box, 20)
    assert tracker.tf.dtype == np.float32 and tracker.area_hist.dtype == np.float32
    assert tracker.area_hist.shape == (50,)
    assert np.count_nonzero(tracker.area_hist) == 1
    tracker.update(rgb, 21)
    before = tracker.area_hist.copy()
    tracker.update(np.zeros_like(rgb), 21)
    np.testing.assert_array_equal(tracker.area_hist, before)
    np.testing.assert_array_equal(rgb, original)
    with pytest.raises(ValueError, match="advance"):
        tracker.update(rgb, 19)
    tracker.set(rgb, box, 30)
    assert np.count_nonzero(tracker.area_hist) == 1
    tracker.clear()
    assert not tracker.active and tracker.box is None
    assert not tracker.tf.any() and not tracker.area_hist.any()


def test_invalid_box_does_not_activate():
    rgb, _ = scene()
    tracker = RGBTracker()
    for box in ([0, 0, 0, 0], [0, 0, float("nan"), 40], [0, 0, 20]):
        tracker.set(rgb, box, 0)
        assert not tracker.active


def test_source_box_is_known_even_without_trackable_texture():
    rgb, box = scene()
    rgb[:] = 30
    tracker = RGBTracker()
    tracker.set(rgb, box, 0)
    assert not tracker.tf[3]
    assert tracker.area_hist[-1] == pytest.approx(40 * 24 / (320 * 240))
    tracker.update(rgb, 1)
    assert tracker.tf[3] and tracker.box is None
