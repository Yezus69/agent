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
from rl.view import VIEW_DIM                          # noqa: E402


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
    test_distance_is_finite_across_scenes()
    print("ALL PASS rl reach")
