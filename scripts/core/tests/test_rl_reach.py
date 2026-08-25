"""The reach metric learns decision distance between visual states."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

from rl.reach import ReachMetric                      # noqa: E402
from rl.view import PlaceIndex, VIEW_DIM              # noqa: E402


def _view_of(p: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth 'place' embedding for scalar position p + pose noise."""

    grid = np.arange(VIEW_DIM, dtype=np.float32)
    bump = np.exp(-0.5 * ((grid - (20.0 + p)) / 6.0) ** 2)
    return (bump + 0.05 * rng.standard_normal(VIEW_DIM)).astype(np.float32)


def _windows(rng: np.random.Generator, batch: int, length: int,
             scene: int = 0):
    views = np.zeros((batch, length, VIEW_DIM), dtype=np.float32)
    scenes = np.full((batch, length), scene, dtype=np.int64)
    for b in range(batch):
        p = float(rng.uniform(0, 40))
        direction = 1.0 if rng.random() < 0.5 else -1.0
        for t in range(length):
            views[b, t] = _view_of(p, rng)
            p = float(np.clip(p + direction * 1.0, 0, 80))
    return views, scenes


def test_metric_learns_temporal_order() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    metric = ReachMetric(torch.device("cpu"), horizon=32,
                         ready_updates=50, seed=0)
    assert not metric.ready, "an untrained metric must not be consumed"
    length = 32
    is_first = np.zeros((16, length), dtype=bool)
    valid = np.ones((16, length), dtype=bool)
    for _ in range(400):
        views, scenes = _windows(rng, 16, length)
        metric.train_batch(views, scenes, is_first, valid, rng,
                           pairs_per_row=8)
    assert metric.ready
    probe = np.random.default_rng(9)
    a = _view_of(10.0, probe)[None, :]
    goal_mid = _view_of(20.0, probe)
    sid = 0
    near = float(metric.distance(a, [sid], [_view_of(13.0, probe)], [sid])[0])
    mid = float(metric.distance(a, [sid], [goal_mid], [sid])[0])
    far = float(metric.distance(a, [sid], [_view_of(34.0, probe)], [sid])[0])
    print(f"  d(gap 3)={near:.1f} d(gap 10)={mid:.1f} d(gap 24)={far:.1f}")
    assert near < mid < far, "distances must order by temporal gap"
    assert near < 8.0 and 4.0 < mid < 20.0 and far > 14.0, (
        "distances must roughly match the true gaps in decisions")
    # Two noisy views of one place remain closer than real travel.
    same = float(metric.distance(_view_of(10.0, probe)[None, :], [sid],
                                 [_view_of(10.0, probe)], [sid])[0])
    assert same < near, "a pose change must price below real travel"
    print("PASS the metric learns time, orders travel, absorbs pose")

    # Scene labels no longer gate the estimate: the metric answers from
    # the views alone, so shaping can slope through doorways.
    other = 1
    across = metric.distance(a, [sid], [_view_of(11.0, probe)], [other])
    assert np.isfinite(across[0]), "cross-scene distance must be finite"
    print("PASS cross-scene pairs are measured, not masked")

    # roundtrip: same distances after save/load; horizon mismatch refuses
    blob = metric.state_blob()
    clone = ReachMetric(torch.device("cpu"), horizon=32, seed=1)
    clone.load_blob(blob)
    assert clone.ready and clone.updates == metric.updates
    again = float(clone.distance(a, [sid], [goal_mid], [sid])[0])
    assert abs(again - mid) < 1e-5, "the blob must restore exactly"
    wrong = ReachMetric(torch.device("cpu"), horizon=64, seed=1)
    try:
        wrong.load_blob(blob)
        raise AssertionError("a horizon mismatch must refuse to load")
    except ValueError:
        pass
    print("PASS blob roundtrip; horizon mismatch refuses loudly")


def test_pair_sampler_respects_seams_and_validity_and_spans_scenes() -> None:
    """Pairs never cross episode seams or invalid rows; a scene crossing
    inside one leg IS a valid pair — that is how distance learns to slope
    through doorways."""

    rng = np.random.default_rng(0)
    metric = ReachMetric(torch.device("cpu"), horizon=32, seed=0)
    batch, length = 6, 24
    scene_ids = np.zeros((batch, length), dtype=np.int64)
    scene_ids[:, 16:] = 1                       # a scene flip at 16
    is_first = np.zeros((batch, length), dtype=bool)
    is_first[:, 8] = True                       # a leg seam at 8
    valid = np.ones((batch, length), dtype=bool)
    valid[:, 12] = False                        # one crash-gap row
    seam = np.cumsum(is_first.astype(np.int64), axis=1)
    idx_a, idx_b, gaps = metric.sample_pairs(scene_ids, is_first, valid,
                                             rng, pairs_per_row=64)
    assert len(gaps) > 50, "a healthy window must yield plenty of pairs"
    crossing = 0
    for (ba, ta), (bb, tb), k in zip(idx_a, idx_b, gaps):
        assert ba == bb and tb - ta == k and k >= 0
        assert valid[ba, ta] and valid[bb, tb], "an invalid row leaked"
        assert seam[ba, ta] == seam[bb, tb], (
            "a cross-seam pair leaked: a teleport's two ends would be "
            "tied together at small k")
        if scene_ids[ba, ta] != scene_ids[bb, tb]:
            crossing += 1
    assert crossing > 0, (
        "the in-leg scene crossing must contribute training pairs")
    # every seam segment is actually represented
    segments = {seam[ba, ta] for (ba, ta) in map(tuple, idx_a)}
    assert len(segments) >= 2, segments
    print("PASS the pair sampler excludes seams and invalid rows, "
          "spans in-leg scene crossings")


def _rippled(p: float, rng: np.random.Generator,
             amp: float = 0.25) -> np.ndarray:
    """A view whose PLACE lives in dims < 96 and whose surface churn
    redraws dims >= 120 every frame with L2 around 3 — far beyond any
    raw place tolerance, exactly like water under a fixed camera."""

    grid = np.arange(VIEW_DIM, dtype=np.float32)
    view = np.exp(-0.5 * ((grid - (20.0 + p)) / 6.0) ** 2)
    view[96:] = 0.0
    view[120:] = amp * rng.standard_normal(VIEW_DIM - 120)
    return view.astype(np.float32)


def _ripple_windows(rng: np.random.Generator, batch: int, length: int):
    """Half the windows LINGER in one place under churn, half travel."""

    views = np.zeros((batch, length, VIEW_DIM), dtype=np.float32)
    scenes = np.zeros((batch, length), dtype=np.int64)
    for b in range(batch):
        p = float(rng.uniform(0, 40))
        step = 0.0 if b % 2 == 0 else (1.0 if rng.random() < 0.5 else -1.0)
        for t in range(length):
            views[b, t] = _rippled(p, rng)
            p = float(np.clip(p + step, 0, 60))
    return views, scenes


def test_embedding_collapses_churn_and_keys_places() -> None:
    """The learned embedding tells lingering churn from real travel, its
    numpy export matches the torch net, and a place index keyed on it
    stops minting water while still mapping a corridor."""

    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    metric = ReachMetric(torch.device("cpu"), horizon=32,
                         ready_updates=50, seed=1, embed_tau=1.4)
    index = PlaceIndex(tau=1.0)
    assert not metric.push_embedding(index), \
        "an untrained embedding must never key the index"
    length = 32
    is_first = np.zeros((16, length), dtype=bool)
    valid = np.ones((16, length), dtype=bool)
    for _ in range(400):
        views, scenes = _ripple_windows(rng, 16, length)
        metric.train_batch(views, scenes, is_first, valid, rng,
                           pairs_per_row=8)

    # The numpy export IS the torch net (the act path never sees torch).
    version, arrays = metric._embed_export
    forward = ReachMetric._embed_forward(arrays)
    probe = np.stack([_rippled(float(p), rng) for p in (5, 15, 30)])
    with torch.no_grad():
        want = metric.embed_net(torch.from_numpy(probe)).numpy()
    assert np.allclose(forward(probe), want, atol=1e-5), \
        "the numpy forward must reproduce the torch embedding exactly"

    # Churn embeds near, travel embeds far, in symlog-decision units.
    def edist(a, b):
        emb = forward(np.stack([a, b]))
        return float(np.linalg.norm(emb[0] - emb[1]))

    churn = np.median([edist(_rippled(10.0, rng), _rippled(10.0, rng))
                       for _ in range(16)])
    travel = np.median([edist(_rippled(10.0, rng), _rippled(24.0, rng))
                        for _ in range(16)])
    print(f"  embed: churn={churn:.2f} travel(14)={travel:.2f} tau=1.4")
    assert churn < 1.4 < travel, (
        "the embedding must place churn inside the place tolerance and "
        "real travel outside it")

    # Keyed on the embedding, the index stops minting water...
    assert metric.push_embedding(index)
    assert not metric.push_embedding(index), \
        "a second push at the same version must be a no-op"
    for _ in range(50):
        index.assign(_rippled(10.0, rng), (16, 1))
    water_places = len(index)
    assert water_places <= 3, (
        f"lingering under churn minted {water_places} places; raw "
        f"pooling would have minted ~50")
    # ...while a real corridor still maps as distinct places.
    for p in range(0, 41, 2):
        index.assign(_rippled(float(p), rng), (16, 1))
    corridor_places = len(index) - water_places
    assert corridor_places >= 4, (
        f"the corridor collapsed to {corridor_places} places: the "
        f"embedding erased real travel")

    # The whole embedding state survives the blob roundtrip, and a fresh
    # index after load is keyed on the EXACT snapshot the saved run
    # pushed — resume must not silently advance the keying, even when
    # training continued past the push.
    for _ in range(5):
        views, scenes = _ripple_windows(rng, 16, length)
        metric.train_batch(views, scenes, is_first, valid, rng,
                          pairs_per_row=8)
    assert metric.embed_updates > index.embed_version
    clone = ReachMetric(torch.device("cpu"), horizon=32, seed=2,
                        embed_tau=1.4)
    clone.load_blob(metric.state_blob())
    assert clone.embed_updates == metric.embed_updates
    fresh = PlaceIndex(tau=1.0)
    assert clone.push_embedding(fresh)
    assert fresh.embed_version == index.embed_version, (
        "a post-load push must restore the pushed version, not the "
        "training head")
    a, b = _rippled(10.0, rng), _rippled(24.0, rng)

    def _export_dist(m):
        emb = ReachMetric._embed_forward(m._embed_export[1])(
            np.stack([a, b]))
        return float(np.linalg.norm(emb[0] - emb[1]))

    assert abs(_export_dist(clone) - _export_dist(metric)) < 1e-5, \
        "the loaded embed net must reproduce the source's distances"
    print(f"PASS the embedding collapses churn ({water_places} water "
          f"place(s) over 50 frames), maps travel ({corridor_places} "
          f"corridor places), exports exactly, roundtrips")


def test_distance_is_finite_across_scenes() -> None:
    """A trained metric answers for cross-scene pairs: shaping toward a
    goal beyond a doorway needs a finite slope on the outside."""

    metric = ReachMetric(torch.device("cpu"), horizon=32, seed=0)
    a = np.zeros((1, VIEW_DIM), dtype=np.float32)
    b = np.ones((1, VIEW_DIM), dtype=np.float32)
    out = metric.distance(a, [0], b, [1])
    assert np.isfinite(out).all(), "cross-scene distance must be finite"
    print("PASS cross-scene distance is finite")


if __name__ == "__main__":
    test_metric_learns_temporal_order()
    test_pair_sampler_respects_seams_and_validity_and_spans_scenes()
    test_embedding_collapses_churn_and_keys_places()
    test_distance_is_finite_across_scenes()
    print("ALL PASS rl reach")
