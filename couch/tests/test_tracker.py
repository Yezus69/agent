import numpy as np
import pytest

from couch.configs import load
from couch.perception.tracker import Tracker

CFG = load("sm64")["perception"]["tracker"]
R, C, P = 15, 20, 300
V = np.eye(1, 128, dtype=np.float32)[0]


def frame(*regions):
    F = np.zeros((R, C, 128), np.float32)
    F[..., 1] = 1
    for rows, cols in regions:
        F[rows, cols] = V
    return F.reshape(P, 128)


def tracker(r=7, c=4):
    tr = Tracker(CFG, R, C)
    tr.set(0, V, ((c + 0.5) / C, (r + 0.5) / R), -1, None)
    return tr


def test_tracker_matching_scale_keeps_network_features_whitened():
    scale = np.ones(128, np.float32)
    scale[1] = 0.01
    template = np.zeros(128, np.float32)
    template[:2] = [1, 4]
    features = np.tile(-template, (P, 1))
    region = np.arange(P).reshape(R, C)[6:9, 3:6].ravel()
    features[region, :2] = [1, -4]
    original = features.copy()
    weighted, reference = Tracker(CFG | {"matching_scale": scale.tolist()}, R, C), Tracker(CFG, R, C)
    weighted.set(0, template, (4.5 / C, 7.5 / R), -1, None)
    reference.set(0, template * scale, (4.5 / C, 7.5 / R), -1, None)
    raw, values, mask = weighted.update(features, 0)
    _, expected, expected_mask = reference.update(features * scale, 0)
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_array_equal(raw[0], template.astype(np.float16))
    np.testing.assert_array_equal(features, original)
    assert weighted.area[0] == np.float32(9 / P) and weighted.conf[0] > 0.99
    reference.set(0, template, (4.5 / C, 7.5 / R), 0, None)
    reference.set_scale(scale)
    np.testing.assert_array_equal(reference.unit[0], weighted.unit[0])


def test_tracker_default_matching_scale_is_identity():
    tr = Tracker(CFG, R, C)
    rng = np.random.default_rng(8)
    features, template = rng.standard_normal((P, 128)).astype(np.float32), rng.standard_normal(128).astype(np.float32)
    expected = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-6)
    np.testing.assert_array_equal(tr._norm(features), expected)
    tr.set(0, template, (0.5, 0.5), -1, None)
    np.testing.assert_array_equal(tr.unit[0], template / max(float(np.linalg.norm(template)), 1e-6))
    for invalid in (np.ones(127), np.zeros(128), np.full(128, np.nan), np.full(128, -1)):
        with pytest.raises(ValueError, match="128 positive finite"):
            tr.set_scale(invalid)


def test_tracker_local_confidence():
    tr = tracker()
    tr.update(frame((7, 4)), 0)
    for t in range(1, 21):
        tr.update(frame((7, 15), (2, 15)), t)
        assert tr.conf[0] == 0 and tr.area[0] == 0 and not tr.changed[0]
        assert tr.lost[0] == (t == 20)
    assert abs(tr.cx[0] - 4.5 / C) < 1e-6
    for t in range(21, 41):
        tr.update(frame(), t)
    assert tr.changed[0] and not tr.last_dir[0].any()


def test_tracker_reacquisition_unique_only():
    tr = tracker(7, 18)
    for t in range(1, 21):
        tr.update(frame(), t)
    assert tr.lost[0] and not tr.changed[0] and list(tr.last_dir[0]) == [0, 0, 0, 1]
    lost_cx = tr.cx[0]
    for t in range(21, 24):
        tr.update(frame((7, 4), (2, 4)), t)
        assert tr.lost[0] and not tr.reacquired[0] and tr.cx[0] == lost_cx
    tr.update(frame((slice(6, 9), slice(3, 6))), 24)
    assert not tr.lost[0] and tr.reacquired[0] and tr.conf[0] == 1 and not tr.last_dir[0].any()
    assert abs(tr.cx[0] - 3.5 / C) < 1e-6 and tr.area[0] == np.float32(9 / P)
    tr.update(frame((7, 4)), 25)
    assert not tr.reacquired[0] and tr.counts[-1] == 1
    tr.clear_all()
    assert not any(x.any() for x in tr.update(frame(), 26)) and not tr.area_hist.any()


def test_tracker_area_is_component():
    tr = tracker()
    tr.update(frame((slice(6, 9), slice(3, 6)), (slice(2, 5), slice(12, 15)), (9, 6)), 0)
    assert tr.area[0] == np.float32(9 / P) and tr.conf[0] == 1
    assert abs(tr.cx[0] - 4.5 / C) < 0.02
    assert not tr.update(frame(), 1)[1][1:].any()


def test_tracker_set_replays_from_sent_frame():
    frames = [frame((7, 4 + t), (2, 2)) for t in range(12)]
    live, late = tracker(), Tracker(CFG, R, C)
    for t, F in enumerate(frames):
        live.update(F, t)
        late.update(F, t)
    late.set(0, V, (4.5 / C, 7.5 / R), -1, frames.__getitem__)
    for name in ("cx", "cy", "conf", "area", "low", "lost", "changed", "last_dir", "area_hist"):
        assert np.array_equal(getattr(live, name), getattr(late, name)), name
    assert abs(late.cx[0] - 15.5 / C) < 1e-6
    seen = []
    late.t = 1000
    late.set(0, V, (4.5 / C, 7.5 / R), 0, lambda t: seen.append(t) or frames[0])
    assert seen == list(range(901, 1001)) and late.lost[0]
