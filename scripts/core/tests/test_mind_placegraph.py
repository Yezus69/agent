"""Place memory clusters visual states and records traversable transitions."""

from __future__ import annotations

import json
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
from mind.placegraph import SCHEMA, PlaceGraph  # noqa: E402
from rl.adapter import GameState  # noqa: E402
from rl.reward import SceneCounts  # noqa: E402
from rl.view import VIEW_DIM, PlaceIndex  # noqa: E402

TAU = 0.5                     # place tolerance (a granularity, like a cell)
SEP = 2.0                     # L2 gap between distinct place base views
AMP = SEP / math.sqrt(2.0)    # orthogonal pair at amp A sits A*sqrt(2) apart

SCENE = (16, 1)
SCENE2 = (5, 1)

_T = np.arange(VIEW_DIM, dtype=np.float64)


def unit_cos(k: int) -> np.ndarray:
    pattern = np.cos(2.0 * math.pi * k * _T / VIEW_DIM)
    return pattern / np.linalg.norm(pattern)


def unit_sin(k: int) -> np.ndarray:
    pattern = np.sin(2.0 * math.pi * k * _T / VIEW_DIM)
    return pattern / np.linalg.norm(pattern)


def place_view(k: int, jitter: float = 0.0, jk: int = 70,
               amp: float = AMP) -> np.ndarray:
    """Smooth 192-dim view of 'place' k. Distinct k (1..95) sit exactly
    amp*sqrt(2) apart; `jitter` moves exactly that far along a sin
    harmonic orthogonal to every base — a nearby pose of the same place."""

    view = 0.5 + amp * unit_cos(k)
    if jitter:
        view = view + float(jitter) * unit_sin(jk)
    return view.astype(np.float32)


def st(view, *, scene=SCENE, valid=True, in_world=True, alive=True,
       stars=0) -> GameState:
    return GameState(valid=valid, position=(0.0, 0.0, 0.0),
                     counters=(stars,), scene=scene, alive=alive,
                     frozen=False, in_world=in_world, view=view)


def make() -> PlaceGraph:
    return PlaceGraph(PlaceIndex(TAU), teleport_delta=2.5, speed_scale=0.4)


def test_keys_tolerance_and_minting() -> None:
    graph = make()
    # viewless / invalid states have no identity
    assert graph.key(st(None)) is None
    assert graph.key(GameState.invalid()) is None
    assert graph.peek_key(st(None)) is None
    a = st(place_view(1))
    # peek before anything exists: no key, and nothing minted
    assert graph.peek_key(a) is None and len(graph.index) == 0
    ka = graph.key(a)
    assert ka == SCENE + (0,) and len(graph.index) == 1
    # A jittered revisit resolves to the same place without minting.
    near = st(place_view(1, jitter=0.05))
    assert graph.key(near) == ka and len(graph.index) == 1
    assert graph.peek_key(near) == ka
    # a view SEP away is a different place (ids global and monotone)
    kb = graph.key(st(place_view(2)))
    assert kb == SCENE + (1,) and len(graph.index) == 2
    # peek never resolves beyond tau and never mints
    assert graph.peek_key(st(place_view(3))) is None
    assert len(graph.index) == 2
    # observe(key=...) honors the precomputed key: the index is not
    # re-asked (one decision assigns once)
    graph.begin_episode(0)
    visits_before = list(graph.index.visits)
    assert graph.observe(0, None, a, False, 0, None, tick=0, key=ka) == ka
    assert graph.index.visits == visits_before   # no second assign
    assert graph.node(ka)["visits"] == 1
    # without a precomputed key, observe assigns (index tally moves)
    graph.observe(0, a, near, False, 0, None, tick=1)
    assert graph.index.visits[0] == visits_before[0] + 1
    print("PASS keys: visual identity, tolerance, peek vs mint")


def test_node_and_edge_accounting() -> None:
    graph = make()
    graph.begin_episode(0)
    a = st(place_view(1))
    b = st(place_view(2))
    ka = graph.observe(0, None, a, False, 0, 0.2, tick=0)
    assert ka == SCENE + (0,)
    kb = graph.observe(0, a, b, False, 0, None, tick=1)
    assert kb == SCENE + (1,)
    # a tolerant revisit lands on the SAME node and closes the edge back
    back = st(place_view(1, jitter=0.05))
    assert graph.observe(0, b, back, False, 0, 0.2, tick=2) == ka
    # death observed on arrival at b: node deaths AND edge deaths
    assert graph.observe(0, back, b, True, 0, None, tick=3) == kb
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
    assert stats["scenes"] == 1 and stats["places"] == 2
    assert stats["observations"] == 5 and stats["deaths"] == 1
    assert stats["star_events"] == 1

    feats_a = graph.features(0, a)
    assert abs(feats_a[0] - math.log1p(3) / 10.0) < 1e-6   # visits log
    assert feats_a[1] == 0.0                               # not first visit
    assert abs(feats_a[2] - 3.0 / 5.0) < 1e-6              # 0,0,1,1,1
    assert feats_a[3] == 0.0                               # no deaths at a
    assert abs(feats_a[12] - second) < 1e-6                # novelty EMA
    assert feats_a[15] == 1.0                              # star node flag
    assert abs(feats_a[10] - math.log1p(5) / 10.0) < 1e-6  # scene visits
    assert abs(feats_a[11] - math.log1p(2) / 10.0) < 1e-6  # scene nodes
    assert feats_a[14] == 0.0                              # scene well-known
    feats_b = graph.features(0, b)
    assert abs(feats_b[3] - 0.5) < 1e-6                    # 1 death/2 visits
    assert feats_b[15] == 0.0
    # first-visit flag: a brand-new place raises it, one revisit drops it
    c = st(place_view(3))
    graph.observe(0, a, c, False, 0, None, tick=5)
    assert graph.features(0, c)[1] == 1.0
    graph.observe(0, c, c, False, 0, None, tick=6)
    assert graph.features(0, c)[1] == 0.0
    print("PASS node and edge accounting on visual keys")


def test_teleport_gate() -> None:
    graph = make()
    graph.begin_episode(0)
    a = st(place_view(1))
    far = st(place_view(5, amp=2.5))       # ~2.87 view units away: a JUMP
    ka = graph.observe(0, None, a, False, 0, None, tick=0)
    kf = graph.observe(0, a, far, False, 0, None, tick=1)
    assert kf is not None and kf != ka     # the landing still gets a node
    assert graph.edge(ka, kf) is None      # teleports mint no edge
    assert graph.stats()["edges"] == 0
    feats = graph.features(0, far)
    assert feats[8] == 0.0 and feats[9] == 0.0   # a jump never steers flow
    # the stream resumes FROM the landing node: the next smooth step
    # (0.6 view units, above tau, below teleport_delta) records its edge
    g = st(place_view(5, jitter=0.6, jk=9, amp=2.5))
    kg = graph.observe(0, far, g, False, 0, None, tick=2)
    assert kg not in (ka, kf)
    assert graph.edge(kf, kg) == {"tries": 1, "deaths": 0}
    assert graph.edge(ka, kf) is None
    print("PASS teleport gate: a view jump records no edge")


def test_a_scene_fade_is_a_transit_not_a_teleport() -> None:
    """Cross-scene transitions remain edges despite a large visual change."""

    graph = make()
    graph.begin_episode(0)
    a = st(place_view(1))
    # far view in ANOTHER scene, ~2.87 view units away (fade-sized)
    b = st(place_view(5, amp=2.5), scene=SCENE2)
    ka = graph.observe(0, None, a, False, 0, None, tick=0)
    kb = graph.observe(0, a, b, False, 0, None, tick=1)
    assert kb is not None and kb[:-1] == SCENE2
    assert graph.edge(ka, kb) == {"tries": 1, "deaths": 0}, (
        "a cross-scene fade must still record the transit edge")
    assert graph.node(ka)["scene_events"] == 1, (
        "the launch node must be marked as a portal")
    feats = graph.features(0, b)
    assert feats[8] == 0.0 and feats[9] == 0.0   # flow stays same-scene
    print("PASS a scene fade is a transit, not a teleport")


def test_invalid_breaks_stream() -> None:
    graph = make()
    graph.begin_episode(0)
    a = st(place_view(1))
    b = st(place_view(2))
    ka = graph.observe(0, None, a, False, 0, None, tick=0)
    assert graph.observe(0, a, GameState.invalid(), False, 0, None,
                         tick=1) is None
    kb = graph.observe(0, None, b, False, 0, None, tick=2)
    assert graph.edge(ka, kb) is None            # the stream was broken
    # out-of-world breaks it too, even with a perfectly good view
    menu = st(place_view(2), in_world=False)
    assert graph.observe(0, b, menu, False, 0, None, tick=3) is None
    assert graph.observe(0, None, a, False, 0, None, tick=4) == ka
    assert graph.edge(kb, ka) is None
    # a viewless-but-valid state is unmeasurable: same break
    assert graph.observe(0, a, st(None), False, 0, None, tick=5) is None
    assert graph.observe(0, None, b, False, 0, None, tick=6) == kb
    assert graph.edge(ka, kb) is None
    print("PASS invalid/out-of-world/viewless states break the stream")


def test_scene_partition_and_portals() -> None:
    graph = make()
    graph.begin_episode(0)
    view = place_view(1)
    here = st(view)
    there = st(view, scene=SCENE2)               # the SAME view, other scene
    k1 = graph.observe(0, None, here, False, 0, None, tick=0)
    k2 = graph.observe(0, here, there, False, 0, None, tick=1)
    assert k1 == SCENE + (0,)
    assert k2 == SCENE2 + (1,)                   # scenes partition the index
    assert graph.node_count() == 2 and graph.scene_count() == 2
    assert len(graph.index) == 2
    # the cross-scene edge exists and marks the LAUNCH node as a portal
    assert graph.edge(k1, k2) == {"tries": 1, "deaths": 0}
    assert graph.node(k1)["scene_events"] == 1
    assert graph.node(k2)["scene_events"] == 0
    feats1 = graph.features(0, here)
    feats2 = graph.features(0, there)
    assert feats1[15] == 1.0 and feats2[15] == 0.0   # portal node flag
    assert feats1[6] == 1.0                          # standing ON the portal
    assert abs(feats2[6] - 7.0 / 8.0) < 1e-6         # one hop out
    # each scene has exactly one visit: both read as first-scene
    assert feats1[14] == 1.0 and feats2[14] == 1.0
    print("PASS scene partition + portal marking")


def test_frontierness_and_hazard_proximity() -> None:
    # frontier-ness ([4]): 1 - out_degree/6, read LIVE off the graph
    graph = make()
    x = st(place_view(1))
    graph.begin_episode(0)
    graph.observe(0, None, x, False, 0, None, tick=0)
    assert graph.features(0, x)[4] == 1.0
    for j, harmonic in enumerate((2, 3, 4)):
        graph.begin_episode(0)                   # break the stream: only
        graph.observe(0, None, x, False, 0, None, tick=10 + 2 * j)
        graph.observe(0, x, st(place_view(harmonic)), False, 0, None,
                      tick=11 + 2 * j)           # ...outbound edges from x
        expected = 1.0 - (j + 1) / 6.0
        assert abs(graph.features(0, x)[4] - expected) < 1e-6

    # Hazard proximity on A -> B -> C refreshes with the frontier cache.
    graph = make()
    graph.begin_episode(0)
    a = st(place_view(1))
    b = st(place_view(2))
    c = st(place_view(3))
    graph.observe(0, None, a, False, 0, None, tick=0)
    graph.observe(0, a, b, False, 0, None, tick=1)
    assert graph.features(0, b)[5] == 0.0        # builds cache: no hazard yet
    kc = graph.observe(0, b, c, True, 0, None, tick=2)
    assert graph.node(kc)["deaths"] == 1
    assert graph.features(0, b)[5] == 0.0        # STALE: 1 obs since refresh
    graph.begin_episode(0)
    for i in range(50):                          # age the cache past 50 obs
        graph.observe(0, None, a, False, 0, None, tick=10 + i)
    fa = graph.features(0, a)
    fb = graph.features(0, b)
    fc = graph.features(0, c)
    assert fc[5] == 1.0                          # standing on the hazard
    assert abs(fb[5] - 7.0 / 8.0) < 1e-6         # one hop away
    assert abs(fa[5] - 6.0 / 8.0) < 1e-6         # two hops away
    assert fb[5] > fa[5] > 0.0                   # danger fades with hops
    assert fa[6] == 0.0                          # no portal anywhere
    assert fa[7] == 1.0                          # tiny graph: all frontier
    print("PASS frontier-ness + hazard hop proximity (lazy refresh)")


def test_flow_commitment_and_speed() -> None:
    graph = make()                               # speed_scale 0.4
    graph.begin_episode(0)
    base = 0.5 + AMP * unit_cos(1)               # float64 master pattern
    drift = unit_sin(3)                          # smooth orthogonal drift
    prev = st(base.astype(np.float32))
    graph.observe(0, None, prev, False, 0, None, tick=0)
    for i in range(1, 13):                       # 12 straight 0.05 strides
        cur = st((base + 0.05 * i * drift).astype(np.float32))
        graph.observe(0, prev, cur, False, 0, None, tick=i)
        prev = cur
    feats = graph.features(0, prev)
    assert feats[8] > 0.999                      # holding one line
    speed = 0.05 * (1.0 - 0.8 ** 12)             # SPEED_RATE=0.2 EMA
    assert abs(feats[9] - speed / 0.4) < 1e-4
    # a death frame is not locomotion: neither EMA moves, but the edge
    # stream itself is broken only by JUMPS, not deaths
    dead = st((base + 0.05 * 13 * drift).astype(np.float32))
    graph.observe(0, prev, dead, True, 0, None, tick=13)
    after = graph.features(0, dead)
    assert after[9] == feats[9] and after[8] == feats[8]

    # a still stream: zero speed, zero commitment
    graph.begin_episode(1)
    still = st(place_view(9))
    graph.observe(1, None, still, False, 0, None, tick=0)
    for i in range(1, 11):
        graph.observe(1, still, still, False, 0, None, tick=i)
    feats = graph.features(1, still)
    assert feats[8] == 0.0 and feats[9] == 0.0
    print("PASS view-flow commitment and speed")


def test_stuck_score() -> None:
    graph = make()
    graph.begin_episode(0)
    a = st(place_view(1))
    b = st(place_view(2))
    for i in range(10):                          # below the 20-obs floor
        graph.observe(0, None, a if i % 2 else b, False, 0, None, tick=i)
    assert graph.features(0, a)[13] == 0.0
    for i in range(60):                          # tight two-place loop
        graph.observe(0, None, a if i % 2 else b, False, 0, None,
                      tick=10 + i)
    stuck = graph.features(0, a)[13]
    assert stuck > 0.9                           # 1 - 2/70
    assert abs(stuck - (1.0 - 2.0 / 70.0)) < 1e-6

    walk = make()
    walk.begin_episode(0)
    for i in range(60):                          # 60 distinct places
        walk.observe(0, None, st(place_view(i + 1)), False, 0, None, tick=i)
    assert walk.features(0, st(place_view(60)))[13] == 0.0
    print("PASS stuck score: high on a loop, zero on a straight walk")


def test_begin_episode_resets_env_local_state() -> None:
    graph = make()
    graph.begin_episode(0)
    base = 0.5 + AMP * unit_cos(1)
    drift = unit_sin(3)
    a = st(base.astype(np.float32))
    prev = a
    graph.observe(0, None, a, False, 0, None, tick=0)
    for i in range(1, 25):                       # slow drift INSIDE place 0
        cur = st((base + 0.02 * i * drift).astype(np.float32))
        graph.observe(0, prev, cur, False, 0, None, tick=i)
        prev = cur
    assert graph.node_count() == 1               # 0.48 < tau: same place
    feats = graph.features(0, prev)
    assert feats[2] > 0.9                        # 24 of 25 were revisits
    assert feats[8] > 0.999 and feats[9] > 0.0   # flow known
    graph.begin_episode(0)
    feats = graph.features(0, prev)
    assert feats[2] == 0.0 and feats[13] == 0.0  # windows cleared
    assert feats[8] == 0.0 and feats[9] == 0.0   # flow cleared
    assert feats[0] > 0.0                        # the MAP survives
    graph.observe(0, None, a, False, 0, None, tick=100)
    assert graph.features(0, a)[2] == 0.0        # first touch, no revisit
    print("PASS begin_episode clears legs, keeps the map")


def test_frontier_ordering() -> None:
    graph = make()
    center = st(place_view(1))
    for j, harmonic in enumerate((2, 3, 4, 5, 6, 7)):
        graph.begin_episode(0)                   # outbound edges only:
        graph.observe(0, None, center, False, 0, None, tick=2 * j)
        satellite = st(place_view(harmonic))
        graph.observe(0, center, satellite, False, 0, None,
                      tick=2 * j + 1)            # center saturates (degree 6)
        # A second observation confirms the place: single-observation
        # keys are churn and never rank as frontier.
        graph.observe(0, satellite, satellite, False, 0, None,
                      tick=2 * j + 1)
    graph.begin_episode(0)
    for i in range(24):                          # center: 30 visits total
        graph.observe(0, None, center, False, 0, None, tick=50 + i)
    lone_view = place_view(10)
    lone = st(lone_view, scene=SCENE2)
    graph.begin_episode(1)
    lone_key = graph.observe(1, None, lone, False, 0, None, tick=90)
    graph.observe(1, lone, lone, False, 0, None, tick=91)
    scenes = SceneCounts()
    for _ in range(25):
        scenes.enter(SCENE)
    scenes.enter(SCENE2)
    ranked = graph.frontier(50, scenes)
    assert len(ranked) == 8
    # rows carry the leader VIEW, never a position
    assert set(ranked[0]) == {"key", "scene", "view", "score"}
    assert ranked[0]["key"] == lone_key == SCENE2 + (7,)
    assert ranked[0]["scene"] == SCENE2
    assert np.array_equal(ranked[0]["view"], lone_view)   # index centroid
    assert ranked[-1]["key"] == SCENE + (0,)     # saturated, visited center
    assert ranked[0]["score"] > ranked[1]["score"]
    # frontier-ness*2 + 1/sqrt(visits) + novelty + 2/sqrt(scene entries)
    assert abs(ranked[0]["score"]
               - (2.0 + 1.0 / math.sqrt(2.0) + 2.0)) < 1e-9

    # With identical node stats, the rarer scene wins.
    graph2 = make()
    graph2.begin_episode(0)
    graph2.begin_episode(1)
    view = place_view(1)
    for tick in (0, 1):
        graph2.observe(0, None, st(view), False, 0, None, tick=tick)
        graph2.observe(1, None, st(view, scene=SCENE2), False, 0, None,
                       tick=tick)
    counts = SceneCounts()
    for _ in range(25):
        counts.enter(SCENE)
    counts.enter(SCENE2)
    ranked = graph2.frontier(2, counts)
    assert ranked[0]["scene"] == SCENE2
    print("PASS frontier ordering, leader views, scene scarcity")


def test_annotations() -> None:
    graph = make()
    key = graph.key(st(place_view(1)))
    graph.annotate(key, "door")
    graph.annotate(key, "door")                  # dedupe
    graph.annotate(key, "   ")                   # blank: dropped
    for i in range(10):
        graph.annotate(key, f"label{i}")         # cap at 8 total
    assert graph.annotations(key) == ["door"] + [f"label{i}"
                                                 for i in range(7)]
    assert graph.annotations(None) == []
    graph.annotate(None, "nowhere")              # no-op, no crash
    assert graph.stats()["annotations"] == 8
    print("PASS annotations bind, dedupe, cap")


def test_save_load_roundtrip() -> None:
    graph = make()
    graph.begin_episode(0)
    rng = np.random.default_rng(7)
    bases = [place_view(k) for k in range(1, 9)]
    first = st(bases[0])
    key0 = graph.observe(0, None, first, False, 0, 0.3, tick=0)
    prev = first
    for i in range(1, 121):                      # jittered walk, 2 scenes
        view = (bases[int(rng.integers(0, 8))]
                + 0.1 * float(rng.random()) * unit_sin(60 + i % 5)
                ).astype(np.float32)
        cur = st(view, scene=SCENE if i % 5 else SCENE2)
        graph.observe(0, prev, cur, i % 37 == 0, int(i % 53 == 0),
                      float(rng.random()), tick=i)
        prev = cur
    graph.annotate(key0, "door")
    graph.annotate(key0, "door")
    graph.annotate(graph.key(st(bases[1])), "lift")
    assert graph.stats()["deaths"] > 0 and graph.scene_count() == 2

    with tempfile.TemporaryDirectory() as tmp:
        graph.save(tmp)
        other = PlaceGraph(PlaceIndex(9.9), teleport_delta=99.0,
                           speed_scale=9.0)      # wrong config: load adopts
        other.load(tmp)
    assert other.index.tau == TAU
    assert other.teleport_delta == 2.5 and other.speed_scale == 0.4
    assert other.stats() == graph.stats()
    assert other.node_count() == graph.node_count()
    assert other.scene_count() == graph.scene_count()
    assert len(other.index) == len(graph.index)
    counts = SceneCounts()
    counts.enter(SCENE)
    counts.enter(SCENE2)
    before = graph.frontier(10_000, counts)
    after = other.frontier(10_000, counts)
    # The frontier serves confirmed (2+ observation) nodes only, and the
    # roundtrip must preserve exactly that set and order.
    assert len(before) == len(after) > 0
    for mine, theirs in zip(before, after):
        assert mine["key"] == theirs["key"]
        assert mine["scene"] == theirs["scene"]
        assert mine["score"] == theirs["score"]  # exact, not approximate
        assert np.array_equal(mine["view"], theirs["view"])
    keys = [row["key"] for row in before]
    for src in keys:
        assert graph.node(src) == other.node(src)
        for dst in keys:                         # the FULL edge set survives
            assert graph.edge(src, dst) == other.edge(src, dst)
    assert other.annotations(key0) == graph.annotations(key0) == ["door"]
    # The saved view still resolves to its original place id.
    probe = st(place_view(1, jitter=0.04, jk=80))
    assert other.peek_key(probe) == graph.peek_key(probe) == key0
    # features for a FRESH env id match exactly (no leg state involved)
    assert np.array_equal(graph.features(9, probe),
                          other.features(9, probe))

    # empty-graph roundtrip must also be exact
    empty = make()
    with tempfile.TemporaryDirectory() as tmp:
        empty.save(tmp)
        reload = make()
        reload.load(tmp)
    assert reload.stats() == empty.stats() and reload.node_count() == 0
    print("PASS save/load exact roundtrip (graph + place index)")


def test_schema_mismatch_raises() -> None:
    graph = make()
    graph.begin_episode(0)
    graph.observe(0, None, st(place_view(1)), False, 0, None, tick=0)
    with tempfile.TemporaryDirectory() as tmp:
        graph.save(tmp)
        meta_path = Path(tmp) / "placegraph.json"
        meta = json.loads(meta_path.read_text(encoding="ascii"))
        assert meta["schema"] == SCHEMA == 3
        meta["schema"] = 2                       # unsupported schema
        meta_path.write_text(json.dumps(meta), encoding="ascii")
        fresh = make()
        try:
            fresh.load(tmp)
        except ValueError as err:
            assert "schema" in str(err)
        else:
            raise AssertionError("schema-2 load must raise, not adopt")
    print("PASS schema mismatch raises")


def test_features_contract() -> None:
    graph = make()
    graph.begin_episode(0)
    rng = np.random.default_rng(3)
    bases = [place_view(k) for k in range(11, 23)]
    prev = st(bases[0])
    graph.observe(0, None, prev, False, 0, float(rng.random()), tick=0)
    for i in range(1, 200):
        view = (bases[int(rng.integers(0, 12))]
                + 0.08 * float(rng.random()) * unit_sin(50 + i % 7)
                ).astype(np.float32)
        cur = st(view, scene=SCENE if i % 5 else SCENE2)
        graph.observe(0, prev, cur, i % 31 == 0, int(i % 47 == 0),
                      float(rng.random() * 2.0), tick=i)
        feats = graph.features(0, cur)
        assert feats.shape == (MEMORY_DIM,) and feats.dtype == np.float32
        assert np.all(np.isfinite(feats))
        assert np.all(feats >= 0.0) and np.all(feats <= 1.0)
        prev = cur
    # invalid, out-of-world and viewless states yield all-zero features
    assert not graph.features(0, GameState.invalid()).any()
    assert not graph.features(0, st(bases[0], in_world=False)).any()
    assert not graph.features(0, st(None)).any()
    # an unseen view resolves to no place: zeros, and nothing minted
    nodes = graph.node_count()
    places = len(graph.index)
    assert not graph.features(0, st(place_view(60))).any()
    assert graph.node_count() == nodes and len(graph.index) == places
    # a never-seen env id is safe: zeros for leg features, map intact
    fresh = graph.features(5, prev)
    assert fresh[2] == 0.0 and fresh[8] == 0.0 and fresh[9] == 0.0
    assert fresh[13] == 0.0 and fresh[0] > 0.0
    print("PASS features shape/dtype/range contract")


def test_route_map_spans_the_whole_graph() -> None:
    """Route hops must reach far past the feature BFS cap: a plan across
    a 20-node chain is exactly what the proximity features cannot see."""

    graph = make()
    graph.begin_episode(0)
    length = 20
    for k in range(1, length + 1):
        graph.observe(0, None, st(place_view(k)), False, 0, None, tick=k)
    end = graph.node_of(place_view(length), SCENE)
    start = graph.node_of(place_view(1), SCENE)
    assert end is not None and start is not None
    hops = graph.route_map([end])
    assert hops[end] == 0
    assert hops[start] == length - 1, (
        "the route map must cover the full chain, not stop at the "
        "8-hop proximity cap")
    # Unknown targets are ignored; no known target means no map.
    assert graph.route_map([SCENE + (9999,)]) == {}
    assert graph.route_map([None]) == {}
    # node_of resolves tolerantly and never mints.
    minted = len(graph.index)
    assert graph.node_of(place_view(1, jitter=0.05), SCENE) == start
    assert graph.node_of(place_view(95), SCENE) is None
    assert len(graph.index) == minted
    print("PASS route map spans the whole graph")


def test_route_prices_lethal_edges_above_safe_detours() -> None:
    """The route map is a value function over experience: a shortcut
    that has killed prices above a safe detour, and one observed star
    turns its node into a beacon star_nodes() serves."""

    graph = make()
    graph.begin_episode(0)
    # Safe detour 1 -> 2 -> 3 -> 4, then a lethal shortcut 1 -> 9 -> 4.
    for k in (1, 2, 3, 4):
        graph.observe(0, None, st(place_view(k)), False, 0, None, tick=k)
    graph.begin_episode(0)               # fresh stream: no 4 -> 1 edge
    graph.observe(0, None, st(place_view(1)), False, 0, None, tick=10)
    graph.observe(0, None, st(place_view(9)), False, 0, None, tick=11)
    graph.observe(0, None, st(place_view(4)), True, 0, None, tick=12)

    def key(k: int):
        return graph.node_of(place_view(k), SCENE)

    route = graph.route_map([key(4)])
    assert route[key(4)] == 0.0
    # The shortcut is 2 edges but its killing edge costs 1 + 4*1/1 = 5,
    # so the 3-edge safe detour wins; node 9 itself reroutes the long
    # way (4 -> 3 -> 2 -> 1 -> 9 = 4) rather than pay the death edge.
    assert route[key(1)] == 3.0, route
    assert route[key(9)] == 4.0, route

    # One observed counter gain makes the node a permanent beacon.
    assert graph.star_nodes() == []
    graph.observe(0, None, st(place_view(4), stars=1), False, 1, None,
                  tick=13)
    assert graph.star_nodes() == [key(4)]
    print("PASS lethal edges price above safe detours; stars beacon")


if __name__ == "__main__":
    test_route_map_spans_the_whole_graph()
    test_route_prices_lethal_edges_above_safe_detours()
    test_keys_tolerance_and_minting()
    test_node_and_edge_accounting()
    test_teleport_gate()
    test_a_scene_fade_is_a_transit_not_a_teleport()
    test_invalid_breaks_stream()
    test_scene_partition_and_portals()
    test_frontierness_and_hazard_proximity()
    test_flow_commitment_and_speed()
    test_stuck_score()
    test_begin_episode_resets_env_local_state()
    test_frontier_ordering()
    test_annotations()
    test_save_load_roundtrip()
    test_schema_mismatch_raises()
    test_features_contract()
    print("ALL PASS mind placegraph")
