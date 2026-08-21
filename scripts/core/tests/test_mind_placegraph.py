"""GOLDEN — mind.placegraph: the persistent place memory the policy
consults at act time (owner directive 2026-08-18, NORTHSTAR open item #1).

The load-bearing properties: voxel-tolerant node/edge accounting (L-52),
the egocentric rotation CONVENTION (heading +x, frontier +z => sin = +1;
a sign flip here silently mirrors every direction hint the policy ever
sees), frontier ordering with L-6 scarcity, the stuck score, and an
EXACT save/load roundtrip (the map is continual-learning state; a lossy
restore is amnesia). CPU-only, no emulator, no torch.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from mind.obs import MEMORY_DIM  # noqa: E402
from mind.placegraph import PlaceGraph  # noqa: E402
from rl.adapter import GameState  # noqa: E402
from rl.reward import SceneCounts  # noqa: E402

CELL = 200.0
SCENE = (16, 1)


def state(x, y=0.0, z=0.0, *, scene=SCENE, valid=True, in_world=True,
          alive=True, stars=0) -> GameState:
    return GameState(valid=valid, position=(float(x), float(y), float(z)),
                     counters=(stars,), scene=scene, alive=alive,
                     frozen=False, in_world=in_world)


def test_node_and_edge_accounting() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    a = state(100, 0, 100)     # voxel (0, 0, 0)
    b = state(300, 0, 100)     # voxel (1, 0, 0)
    ka = graph.observe(0, None, a, False, 0, 0.2, tick=0)
    assert ka == (16, 1, 0, 0, 0)
    kb = graph.observe(0, a, b, False, 0, None, tick=1)
    assert kb == (16, 1, 1, 0, 0)
    assert graph.observe(0, b, a, False, 0, 0.2, tick=2) == ka
    # death observed on arrival at b: node deaths AND edge deaths
    assert graph.observe(0, a, b, True, 0, None, tick=3) == kb
    # star collected back at a
    assert graph.observe(0, b, a, False, 1, None, tick=4) == ka

    node_a = graph.node(ka)
    node_b = graph.node(kb)
    assert node_a["visits"] == 3 and node_b["visits"] == 2
    assert node_a["first_tick"] == 0 and node_a["last_tick"] == 4
    assert node_b["first_tick"] == 1 and node_b["last_tick"] == 3
    assert node_b["deaths"] == 1 and node_a["deaths"] == 0
    assert node_a["star_events"] == 1 and node_b["star_events"] == 0
    assert graph.edge(ka, kb) == {"tries": 2, "deaths": 1}
    assert graph.edge(kb, ka) == {"tries": 2, "deaths": 0}
    # disagreement EMA, rate 0.05 from 0: 0.05*0.2, then +0.05*(0.2-that)
    first = 0.05 * 0.2
    second = first + 0.05 * (0.2 - first)
    assert abs(node_a["novelty"] - second) < 1e-12
    assert graph.node_count() == 2 and graph.scene_count() == 1
    stats = graph.stats()
    assert stats["nodes"] == 2 and stats["edges"] == 2
    assert stats["observations"] == 5 and stats["deaths"] == 1
    print("PASS node and edge accounting")


def test_invalid_breaks_stream() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    a = state(100, 0, 100)
    b = state(300, 0, 100)
    ka = graph.observe(0, None, a, False, 0, None, tick=0)
    bad = GameState.invalid()
    assert graph.observe(0, a, bad, False, 0, None, tick=1) is None
    kb = graph.observe(0, None, b, False, 0, None, tick=2)
    assert graph.edge(ka, kb) is None      # the stream was broken
    # out-of-world also breaks it
    menu = state(100, 0, 100, in_world=False)
    assert graph.observe(0, b, menu, False, 0, None, tick=3) is None
    print("PASS invalid states break the stream")


def test_heading_and_egocentric_rotation() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    prev = state(100, 0, 100)
    graph.observe(0, None, prev, False, 0, None, tick=0)
    for i in range(1, 11):                       # walk due +x (east)
        cur = state(100 + 5 * i, 0, 100)
        graph.observe(0, prev, cur, False, 0, None, tick=i)
        prev = cur
    # a lone frontier node due +z (north) in the same scene, other env
    graph.observe(1, None, state(150, 0, 700), False, 0, None, tick=99)

    feats = graph.features(0, prev)              # agent at (150, 0, 100)
    # THE CONVENTION: heading +x, frontier +z => cos = 0, sin = +1
    assert abs(feats[5]) < 1e-6
    assert abs(feats[6] - 1.0) < 1e-6
    expected_dist = math.log1p(600.0 / CELL) / 5.0
    assert abs(feats[7] - expected_dist) < 1e-6

    # L-71: slots 8/9 are FRAME-INVARIANT now -- commitment (|heading
    # EMA|) and speed -- not the world-frame compass they used to be
    # (a direction in a frame the screen-relative controls do not
    # share, in a vector whose own docstring promised no raw position).
    assert abs(feats[8] - 1.0) < 1e-6            # ten strides, one line
    speed_ema = 5.0 * (1.0 - 0.8 ** 10)
    assert abs(feats[9] - speed_ema / 50.0) < 1e-6

    # sub-threshold drift (speed <= 1) must not update the heading
    crawl = state(150.5, 0, 100)
    graph.observe(0, prev, crawl, False, 0, None, tick=11)
    feats = graph.features(0, crawl)
    assert abs(feats[8] - 1.0) < 1e-6

    # one northward stride: EMA h = 0.7*(1,0) + 0.3*(0,1); the agent has
    # stopped holding a line, so COMMITMENT falls below 1
    north = state(150.5, 0, 105)
    graph.observe(0, crawl, north, False, 0, None, tick=12)
    feats = graph.features(0, north)
    assert abs(feats[8] - math.hypot(0.7, 0.3)) < 1e-6
    assert feats[8] < 1.0
    print("PASS heading EMA, egocentric rotation, commitment + speed")


def test_frontier_ordering() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    center = state(500, 500, 500)                # voxel (2, 2, 2)
    for i in range(30):
        graph.observe(0, None, center, False, 0, None, tick=i)
    neighbors = [(300, 500, 500), (700, 500, 500), (500, 300, 500),
                 (500, 700, 500), (500, 500, 300), (500, 500, 700)]
    for j, pos in enumerate(neighbors):
        graph.observe(0, None, state(*pos), False, 0, None, tick=50 + j)
    lone_key = graph.observe(0, None, state(5000, 500, 500), False, 0, None,
                             tick=90)
    scenes = SceneCounts()
    scenes.enter(SCENE)
    ranked = graph.frontier(50, scenes)
    assert len(ranked) == 8
    # the unvisited-neighbor-rich isolated node wins; the surrounded,
    # heavily-visited center comes dead last
    assert ranked[0]["key"] == lone_key == (16, 1, 25, 2, 2)
    assert ranked[-1]["key"] == (16, 1, 2, 2, 2)
    assert ranked[0]["score"] > ranked[1]["score"]
    assert ranked[0]["position"] == (5000.0, 500.0, 500.0)
    assert ranked[0]["scene"] == SCENE

    # L-6 scarcity: identical geometry, rarer scene wins
    graph2 = PlaceGraph(CELL)
    graph2.begin_episode(0)
    graph2.begin_episode(1)
    graph2.observe(0, None, state(100, 0, 100, scene=(16, 1)), False, 0,
                   None, tick=0)
    graph2.observe(1, None, state(100, 0, 100, scene=(5, 1)), False, 0,
                   None, tick=0)
    counts = SceneCounts()
    for _ in range(25):
        counts.enter((16, 1))
    counts.enter((5, 1))
    ranked = graph2.frontier(2, counts)
    assert ranked[0]["scene"] == (5, 1)
    print("PASS frontier ordering and scarcity")


def test_stuck_score() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    a = state(100, 0, 100)
    b = state(300, 0, 100)
    for i in range(10):                          # below the 20-obs floor
        graph.observe(0, None, a if i % 2 else b, False, 0, None, tick=i)
    assert graph.features(0, a)[13] == 0.0
    for i in range(60):                          # tight two-voxel loop
        graph.observe(0, None, a if i % 2 else b, False, 0, None,
                      tick=10 + i)
    stuck = graph.features(0, a)[13]
    assert stuck > 0.9                           # 1 - 2/70
    assert abs(stuck - (1.0 - 2.0 / 70.0)) < 1e-6

    walk = PlaceGraph(CELL)
    walk.begin_episode(0)
    for i in range(60):                          # 60 distinct voxels
        walk.observe(0, None, state(100 + 200 * i, 0, 100), False, 0, None,
                     tick=i)
    assert walk.features(0, state(100 + 200 * 59, 0, 100))[13] == 0.0
    print("PASS stuck score: high on a loop, zero on a straight walk")


def test_begin_episode_resets_env_local_state() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    a = state(100, 0, 100)
    prev = a
    graph.observe(0, None, a, False, 0, None, tick=0)
    for i in range(1, 25):                       # revisits + heading east
        cur = state(100 + 2 * i, 0, 100)         # stays inside voxel 0
        graph.observe(0, prev, cur, False, 0, None, tick=i)
        prev = cur
    feats = graph.features(0, prev)
    assert feats[2] > 0.5                        # episode revisit ratio
    assert feats[8] > 0.99                       # heading known
    graph.begin_episode(0)
    feats = graph.features(0, prev)
    assert feats[2] == 0.0 and feats[13] == 0.0  # windows cleared
    assert feats[8] == 0.0 and feats[9] == 0.0   # heading cleared
    assert feats[0] > 0.0                        # the MAP survives
    graph.observe(0, None, a, False, 0, None, tick=100)
    assert graph.features(0, a)[2] == 0.0        # first touch, no revisit
    print("PASS begin_episode clears legs, keeps the map")


def test_save_load_roundtrip() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    prev = state(100, 0, 100)
    graph.observe(0, None, prev, False, 0, 0.3, tick=0)
    rng = np.random.default_rng(7)
    for i in range(1, 120):
        cur = state(100 + 60 * i + rng.integers(0, 20), 0,
                    100 + (30 * i) % 900)
        died = i % 37 == 0
        graph.observe(0, prev, cur, died, int(i % 53 == 0),
                      float(rng.random()), tick=i)
        prev = cur
    # a cross-scene hop marks the launch node with a scene event
    portal = state(50, 0, 50, scene=(5, 1))
    graph.observe(0, prev, portal, False, 0, None, tick=200)
    key0 = graph.key(state(100, 0, 100))
    graph.annotate(key0, "door")
    graph.annotate(key0, "door")                 # dedupe
    for i in range(10):
        graph.annotate(key0, f"label{i}")        # cap at 8 total
    assert graph.annotations(key0) == ["door"] + [f"label{i}"
                                                  for i in range(7)]

    with tempfile.TemporaryDirectory() as tmp:
        graph.save(tmp)
        other = PlaceGraph(1.0)                  # wrong cell: load adopts
        other.load(tmp)
    assert other.cell == CELL
    assert other.stats() == graph.stats()
    assert other.node_count() == graph.node_count()
    assert other.scene_count() == graph.scene_count()
    counts = SceneCounts()
    counts.enter((16, 1))
    counts.enter((5, 1))
    before = graph.frontier(10_000, counts)
    after = other.frontier(10_000, counts)
    assert before == after                       # keys, positions, scores
    for entry in before:
        assert graph.node(entry["key"]) == other.node(entry["key"])
    assert other.annotations(key0) == graph.annotations(key0)
    assert other.edge(graph.key(prev), graph.key(portal)) == \
        graph.edge(graph.key(prev), graph.key(portal))
    # features for a FRESH env id match exactly (no leg state involved)
    probe = state(700, 0, 400)
    assert np.array_equal(graph.features(9, probe), other.features(9, probe))

    # empty-graph roundtrip must also be exact
    empty = PlaceGraph(CELL)
    with tempfile.TemporaryDirectory() as tmp:
        empty.save(tmp)
        reload = PlaceGraph(CELL)
        reload.load(tmp)
    assert reload.stats() == empty.stats() and reload.node_count() == 0
    print("PASS save/load exact roundtrip")


def test_features_contract() -> None:
    graph = PlaceGraph(CELL)
    graph.begin_episode(0)
    rng = np.random.default_rng(3)
    prev = state(100, 0, 100)
    graph.observe(0, None, prev, False, 0, float(rng.random()), tick=0)
    for i in range(1, 200):
        cur = state(float(rng.uniform(0, 3000)), float(rng.uniform(0, 600)),
                    float(rng.uniform(0, 3000)),
                    scene=(16, 1) if i % 5 else (5, 1))
        graph.observe(0, prev, cur, i % 31 == 0, int(i % 47 == 0),
                      float(rng.random() * 2.0), tick=i)
        feats = graph.features(0, cur)
        assert feats.shape == (MEMORY_DIM,) and feats.dtype == np.float32
        assert np.all(np.isfinite(feats))
        assert np.all(feats >= -1.0) and np.all(feats <= 1.0)
        prev = cur
    # invalid and out-of-world states yield all-zero features
    assert not graph.features(0, GameState.invalid()).any()
    assert not graph.features(0, state(1, 0, 1, in_world=False)).any()
    # a never-seen env id is safe: zeros for leg features, map intact
    fresh = graph.features(5, prev)
    assert fresh[2] == 0.0 and fresh[8] == 0.0 and fresh[13] == 0.0
    print("PASS features shape/dtype/range contract")


if __name__ == "__main__":
    test_node_and_edge_accounting()
    test_invalid_breaks_stream()
    test_heading_and_egocentric_rotation()
    test_frontier_ordering()
    test_stuck_score()
    test_begin_episode_resets_env_local_state()
    test_save_load_roundtrip()
    test_features_contract()
    print("ALL PASS mind placegraph")
