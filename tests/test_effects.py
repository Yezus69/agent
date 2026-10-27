import copy

import numpy as np
import pytest

from couch.agent import continuous, effects
from tests.test_continuous_review import FACTORS, interval


def test_action_descriptor_matches_registered_source_and_rejects_reversal():
    rng = np.random.default_rng(8234)
    for n in (2, 9):
        pads = rng.integers(0, FACTORS, (n, len(FACTORS)))
        hot = effects.onehot(pads, FACTORS)
        original = np.concatenate([hot.mean(0), (hot * np.linspace(-1, 1, n)[:, None]).mean(0)])
        np.testing.assert_allclose(effects.actions(pads, np.full(n, .1), FACTORS), original, atol=1e-14)
        assert not np.allclose(effects.actions(pads[::-1], np.full(n, .1), FACTORS), original)
        split = np.repeat(pads, 3, axis=0)
        np.testing.assert_allclose(effects.actions(split, np.full(n * 3, .1 / 3), FACTORS), original, atol=1e-14)


def test_stream_uses_only_pre_action_context_and_post_staged_consequences(monkeypatch):
    monkeypatch.setattr(effects, "grayscale", lambda x: x[..., 0])
    monkeypatch.setattr(effects, "rate", lambda a, b, dt: np.full(70, b[0, 0], np.float32))
    rows = []
    stream = effects.Stream(FACTORS, 1, rows.append, continuous.segments)
    previous = np.zeros((1, 2, len(FACTORS)), np.int64)
    staged = np.zeros((1, len(FACTORS)), np.int64)
    for t in range(14):
        pads = [[(t - 1) % 25] + [0] * 8]
        stream.observe(t, np.full((1, 72, 96, 3), t, np.uint8), previous, staged, [t == 0], [interval(t - 1, pads, [100000000])])
    row = next(r for r in rows if r["t"] == 2 and r["horizon"] == .3)
    np.testing.assert_array_equal(row["flows"][:, 0], [1, 2])
    np.testing.assert_allclose(row["target"], 4.5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(row["pads"])[:, 0], [3, 4])
    assert row["end_tick"] == 5
    assert not np.allclose(row["target"], 4.)
    old = copy.deepcopy(rows)
    stream.observe(14, np.zeros((1, 72, 96, 3), np.uint8), previous, staged, [False], [None])
    assert len(rows) == len(old) and not stream.pending[0] and not stream.flows[0]
    assert stream.censored > 0


def test_long_correspondence_gaps_fail_instead_of_becoming_targets():
    image = np.zeros((72, 96), np.uint8)
    for dt in (0, .3, 1., float("nan")):
        with pytest.raises(ValueError):
            effects.rate(image, image, dt)


def row(i):
    pad = np.zeros((2, len(FACTORS)), np.int64)
    pad[:, 0] = i % 25
    return {"body": i % 2, "t": i, "end_tick": i + 3, "flows": np.zeros((2, 70)),
            "known": np.zeros((3, len(FACTORS)), np.int64), "pads": pad, "seconds": np.full(2, .1),
            "elapsed": .3, "horizon": .3, "target": np.full(70, (i % 25) / 25)}


@pytest.mark.parametrize("shuffle", [False, True])
def test_continuation_retains_partial_batch_disk_prefix_weights_and_rng(tmp_path, shuffle):
    online = effects.Online(FACTORS, 2, tmp_path, continuous.segments, continuous.DiskReplay, shuffle=shuffle)
    for i in range(45):
        online.add(row(i))
    saved = online.state()
    a = effects.Online(FACTORS, 2, tmp_path, continuous.segments, continuous.DiskReplay, saved, shuffle)
    b = effects.Online(FACTORS, 2, tmp_path, continuous.segments, continuous.DiskReplay, saved, shuffle)
    for i in range(45, 64):
        a.add(row(i))
        b.add(row(i))
    np.testing.assert_array_equal(a.model.weight, b.model.weight)
    np.testing.assert_array_equal(a.model.gram, b.model.gram)
    np.testing.assert_array_equal(online.model.weight, saved["model"]["weight"])
    assert a.model.seen == 64 and len(a.data) == 64 and saved["model"]["seen"] == 32
    assert a.trace == b.trace
    assert a.data.parts[-1]["path"] != b.data.parts[-1]["path"]
    for i in range(45):
        np.testing.assert_array_equal(a.data[i]["target"], online.data[i]["target"])


def test_mutating_future_target_cannot_change_features_and_changes_learned_choice():
    online = effects.Online(FACTORS, 1, None, continuous.segments, continuous.DiskReplay)
    for i in range(64):
        online.add(row(i))
    online.stream.current[0] = (100, np.zeros((2, 70)), np.zeros((3, len(FACTORS)), np.int64))
    candidates = np.zeros((2, 9, len(FACTORS)), np.int64)
    candidates[1, :, 0] = 20
    online.goals[0] = online.data[20]["target"].copy()
    assert online.choose(0, 100, candidates) == 1
    assert online.choose(0, 101, candidates) is None
    online.goals[0] = online.data[0]["target"].copy()
    assert online.choose(0, 100, candidates) == 0
