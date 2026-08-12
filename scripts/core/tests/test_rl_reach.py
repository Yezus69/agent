"""GOLDEN — rl.reach: a metric that counts DECISIONS, not world units.

The load-bearing test here is `test_the_moat`. It builds a world where
two points are three units apart in a straight line and forty-four
decisions apart by any path a body could take, and requires the learned
metric to say so. That is the ONE property the mechanism exists for: the
castle moat sits about 964 units directly below the castle door, and
every distance-to-a-place potential this program built before now told
an agent in the water that it had nearly arrived.

If this test ever passes trivially -- because the metric collapsed to
Euclidean distance -- the ratio assertion fails, because Euclidean
distance gets the answer backwards by a factor of six.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.reach import (  # noqa: E402
    ReachMetric, ReachSpec, SceneTable, TransitionStore, euclidean_baseline,
    interval_quasimetric)


def test_quasimetric_axioms() -> None:
    """d(x,x) = 0, d >= 0, the triangle inequality, and real asymmetry.

    All four hold for EVERY parameter setting, not just at an optimum --
    that is what "by construction" means and why the moat cannot be
    trained away by a bad batch.
    """

    generator = torch.Generator().manual_seed(7)
    x = torch.randn(256, 8, 6, generator=generator)
    y = torch.randn(256, 8, 6, generator=generator)
    z = torch.randn(256, 8, 6, generator=generator)
    d = lambda a, b: interval_quasimetric(a, b, 0.5)  # noqa: E731

    assert float(d(x, x).abs().max()) == 0.0
    assert bool((d(x, y) >= 0).all())
    violation = float((d(x, z) - d(x, y) - d(y, z)).max())
    assert violation <= 1e-4, f"triangle inequality violated by {violation}"
    assert float((d(x, y) - d(y, x)).abs().mean()) > 0.01, "not asymmetric"


def test_scene_table_and_cold_start() -> None:
    table = SceneTable(capacity=4)
    assert table.lookup((16, 1)) == SceneTable.UNKNOWN
    first = table.add((16, 1))
    assert first != SceneTable.UNKNOWN and table.lookup((16, 1)) == first
    assert table.add((16, 1)) == first
    # A scene beyond capacity degrades to UNKNOWN rather than raising: a
    # fresh game must never crash the reward side by discovering a room.
    for extra in range(10):
        table.add((99, extra))
    assert table.lookup((99, 9)) == SceneTable.UNKNOWN

    metric = ReachMetric(ReachSpec(channels=3))
    assert metric.ready is False, (
        "a metric that has been trained on nothing must report not-ready, "
        "so callers fall back to Euclidean instead of trusting noise")


def test_transition_store_edges() -> None:
    store = TransitionStore(channels=2)
    base_a = store.add_segment(np.zeros((5, 2), dtype=np.float32),
                               np.zeros(5, dtype=np.int64))
    base_b = store.add_segment(np.ones((4, 2), dtype=np.float32),
                               np.ones(4, dtype=np.int64))
    assert base_a == 0 and base_b == 5 and len(store) == 9
    source, target = store.edges()
    # Four edges inside the first run, three inside the second, and none
    # between them: two runs are not one decision apart.
    assert source.size == 7
    assert not any(int(s) == 4 and int(t) == 5
                   for s, t in zip(source, target))
    store.add_edge(4, 5)
    source, target = store.edges()
    assert source.size == 8 and store.extra_edges == 1


def test_ring_mode_for_a_live_run() -> None:
    """The online store is a ring: pushing forever must stay O(1).

    And a row whose predecessor has been overwritten must stop being an
    edge, or the metric would be told that two states a whole lap of the
    buffer apart are one decision apart.
    """

    store = TransitionStore(channels=2, capacity=8)
    for step in range(6):
        store.push((float(step), 0.0), 0, follows=step > 0)
    assert len(store) == 6
    source, target = store.edges()
    assert source.size == 5

    # A savestate load teleports the instance: the next state follows
    # nothing, and the run of edges must break there.
    store.push((99.0, 0.0), 0, follows=False)
    source, target = store.edges()
    assert source.size == 5

    for step in range(20):           # wrap several times
        store.push((float(step), 1.0), 0, follows=True)
    assert len(store) == 8 and store.position.shape[0] == 8
    source, target = store.edges()
    assert source.size <= 7
    assert int(store.pointer) not in source.tolist(), (
        "an edge points at a row the ring has already overwritten")


def _u_shaped_world(rng, steps: int):
    """Region A above a wall, region B below it, joined only at x >= 20."""

    def legal(x, y):
        if not (-20.0 <= x <= 22.0):
            return False
        if x >= 20.0:
            return -5.0 <= y <= 5.0
        return 1.0 <= y <= 5.0 or -5.0 <= y <= -1.0

    while True:
        x, y = rng.uniform(-20, 22), rng.uniform(-5, 5)
        if legal(x, y):
            break
    out = [(x, y)]
    heading = rng.uniform(0, 2 * np.pi)
    for _ in range(steps - 1):
        heading += rng.normal(0, 0.6)
        nx, ny = x + np.cos(heading), y + np.sin(heading)
        if legal(nx, ny):
            x, y = nx, ny
        else:
            heading += np.pi + rng.normal(0, 0.5)
        out.append((x, y))
    return np.array(out, dtype=np.float32)


def test_the_moat() -> None:
    """Euclidean-near and topologically far: the metric must know.

    (0, 1.5) and (0, -1.5) are 3.0 units apart with a wall between them;
    the only way across is out to x = 20 and back, about 44 decisions.
    (0, 1.5) to (19, 4.5) is 19.2 units apart and about 19 decisions of
    open walking. Euclidean distance ranks these the wrong way round by
    6.4x. The learned metric has to rank them the right way round.
    """

    rng = np.random.default_rng(3)
    store = TransitionStore(channels=2)
    for _ in range(60):
        store.add_segment(_u_shaped_world(rng, 400),
                          np.zeros(400, dtype=np.int64))
    metric = ReachMetric(ReachSpec(
        channels=2, horizon=80.0, latent_k=8, latent_d=8, units=128, layers=2,
        fourier_features=16, fourier_scales=(0.5, 1.0, 2.0, 4.0), seed=1,
        ready_after_steps=1000))
    metric.scenes.add((0,))
    metric.fit_inputs(store)
    for _ in range(1500):
        metric.train_step(store, 256, rng)
    assert metric.ready is True

    def d(a, b):
        return float(metric.distance([a], [0], [b], [0])[0])

    across = d((0.0, 1.5), (0.0, -1.5))
    along = d((0.0, 1.5), (19.0, 4.5))
    euclid_across = float(euclidean_baseline([(0.0, 1.5)], [(0.0, -1.5)])[0])
    euclid_along = float(euclidean_baseline([(0.0, 1.5)], [(19.0, 4.5)])[0])

    assert euclid_across < euclid_along, "the setup itself is wrong"
    assert across > along * 1.3, (
        f"the metric is Euclidean in disguise: across the wall reads "
        f"{across:.1f} and along the open region reads {along:.1f}, while "
        f"the true costs are ~44 and ~19 "
        f"(euclid says {euclid_across:.1f} vs {euclid_along:.1f})")
    # Local calibration: a one-decision step must not read as a journey.
    walk = _u_shaped_world(rng, 200)
    ids = np.zeros(199, dtype=np.int64)
    local = metric.distance(walk[:-1], ids, walk[1:], ids)
    assert 0.1 <= float(local.mean()) <= 3.0, float(local.mean())


def test_the_dual_multiplier_cannot_run_away() -> None:
    """A metric that gets WORSE the longer it trains is a runaway dual.

    Measured 2026-08-12 on 3.2M decisions with the tolerance at 0.01: the
    constraint was never satisfiable, so dual ascent raised the price of
    violating it every step and never lowered it. Between 6k and 48k
    steps the multiplier climbed 58 -> 299 while the mean random-pair
    distance FELL 544 -> 329 and the mean one-decision distance fell 1.06
    -> 0.59. The penalty had eaten the objective. A live run trains this
    metric for hours, so the ceiling is not optional.
    """

    rng = np.random.default_rng(5)
    store = TransitionStore(channels=2)
    for _ in range(8):
        store.add_segment(rng.normal(size=(200, 2)).astype(np.float32) * 50.0,
                          np.zeros(200, dtype=np.int64))
    # An IMPOSSIBLE tolerance on purpose: random noise has no one-decision
    # structure, so the constraint can never be met and the dual will push.
    metric = ReachMetric(ReachSpec(
        channels=2, units=32, layers=2, latent_k=4, latent_d=4,
        fourier_features=4, constraint_tolerance=0.0, lagrange_lr=0.5,
        lagrange_max=10.0))
    metric.scenes.add((0,))
    metric.fit_inputs(store)
    seen = []
    for _ in range(400):
        seen.append(metric.train_step(store, 64, rng)["reach_lambda"])
    assert max(seen) <= 10.0 + 1e-3, (
        f"the multiplier reached {max(seen):.1f} against a ceiling of 10: "
        f"an unachievable tolerance can squeeze the metric to nothing over "
        f"a long run")
    assert seen[-1] >= seen[0], "the dual is not responding to violation"


def test_save_and_load_round_trip(tmp=None) -> None:
    import tempfile

    rng = np.random.default_rng(11)
    store = TransitionStore(channels=3)
    store.add_segment(rng.normal(size=(64, 3)).astype(np.float32),
                      np.zeros(64, dtype=np.int64))
    metric = ReachMetric(ReachSpec(channels=3, units=64, layers=2,
                                   fourier_features=8, ready_after_steps=5))
    metric.scenes.add((16, 1))
    metric.fit_inputs(store)
    assert metric.ready is False, "ready before the step floor is reached"
    for _ in range(5):
        metric.train_step(store, 32, rng)
    probe = rng.normal(size=(8, 3))
    before = metric.distance(probe, np.zeros(8, dtype=np.int64),
                             probe[:1], np.zeros(1, dtype=np.int64))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "reach.pt"
        metric.save(path)
        restored = ReachMetric.load(path)
    after = restored.distance(probe, np.zeros(8, dtype=np.int64),
                              probe[:1], np.zeros(1, dtype=np.int64))
    assert np.allclose(before, after, atol=1e-5)
    assert restored.ready is True
    assert restored.scenes.lookup((16, 1)) == metric.scenes.lookup((16, 1))


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_reach")
