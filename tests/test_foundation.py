"""Atlas and event detection on synthetic streams and the mock gym (replay tests: test_replay.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.atlas import Atlas  # noqa: E402
from agent.events import EventDetector, small_gray  # noqa: E402
from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_HUD, Replay  # noqa: E402

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def pixel_embed(frames: np.ndarray) -> np.ndarray:
    """A stand-in for the frozen eyes: normalised 9x16 grey thumbnails."""
    g = small_gray(frames, (9, 16)).reshape(len(frames), -1)
    g = g - g.mean(axis=1, keepdims=True)
    return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


# ----------------------------------------------------------------------------- atlas
def unit_protos(rng, k: int, D: int) -> np.ndarray:
    p = rng.normal(size=(k, D)).astype(np.float32)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def test_atlas_mints_edges_plans_and_persists(tmp_path):
    D = 16
    at = Atlas(D, DEV, threshold=0.9, dwell=2, path=tmp_path / "atlas")
    tr = at.new_tracker()
    rng = np.random.default_rng(1)
    protos = unit_protos(rng, 5, D)
    # walk 0 -> 1 -> 2 -> 3, dwelling 4 steps at each place, then a cut to 4
    seq = [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    for p in seq:
        e = protos[p] + 0.01 * rng.normal(size=D).astype(np.float32)
        at.observe(tr, e, None, cut=False)
    assert at.n == 4 and tr.node == 3
    for _ in range(2):
        at.observe(tr, protos[4], None, cut=True)
    assert at.n == 5
    assert at.plan(0, 3) == [0, 1, 2, 3]
    assert at.plan(0, 4) == [0, 1, 2, 3, 4]
    assert at.plan(3, 0) == [3, 2, 1, 0]    # walk edges may be planned backwards (at a cost)
    assert at.edges[3][4].kind == "cut"     # the cut is recorded on the edge
    assert at.edges[0][1].kind == "walk" and at.edges[0][1].count == 1
    assert at.waypoints(at.plan(0, 4), 3) == [1, 2, 3]
    assert at.waypoints([2, 3], 3) == [3, 3, 3]
    sc = at.frontier_scores(0)
    assert sc.shape == (5,) and sc[4] > 0
    at.credit([0, 1, 2], 1.0)
    assert at.valence[2] > at.valence[0] > 0
    at.start_flag(0)
    at.save()
    at2 = Atlas(D, DEV, path=tmp_path / "atlas")
    assert at2.n == 5 and at2.plan(0, 4) == [0, 1, 2, 3, 4] and at2.valence[2] == pytest.approx(at.valence[2])
    assert at2.is_start(0) and not at2.is_start(1)
    # re-localisation after load lands on the same nodes
    j, s = at2.nearest(torch.from_numpy(protos[2][None]))
    assert int(j[0]) == 2 and s[0] > 0.99
    tr2 = at2.new_tracker()
    at2.observe(tr2, protos[2], None)
    assert tr2.node == 2


def test_atlas_belief_ignores_a_weak_flicker_but_grows_views():
    """A frame that half-resembles a non-adjacent node does not move the
    instance there (no visit, no false edge); a frame that clearly is the
    current place from a new angle becomes a view of it."""
    D = 8
    at = Atlas(D, DEV, threshold=0.9, dwell=2)
    tr = at.new_tracker()
    a, b, c = (np.eye(D, dtype=np.float32)[k] for k in range(3))
    for e in (a, a, a, b, b, b, c, c, c, a, a, a):     # 0 -> 1 -> 2 -> 0 (edges 0->1, 1->2, 2->0)
        at.observe(tr, e, None, cut=False)
    assert at.n == 3 and tr.node == 0
    edges_before = {(u, v) for u, d in at.edges.items() for v in d}
    visits_far = at.visits[2]
    flick = 0.6 * a + 0.8 * c                          # cos 0.6 to the current place, 0.8 to a far one
    node, _, _ = at.observe(tr, flick, None)
    assert node != 2 and at.visits[2] == visits_far    # the far node was not visited
    at.observe(tr, a, None)
    assert tr.node == 0
    assert {(u, v) for u, d in at.edges.items() for v in d} == edges_before
    assert at.edges[0][1].count == 1 and at.edges[2][0].count == 1
    # a new angle on the same place: sure of the node, poor cosine to the bag -> a view is added
    angle = 0.75 * a + 0.66 * np.eye(D, dtype=np.float32)[5]
    angle /= np.linalg.norm(angle)
    n_views = at.n_views[0]
    at.observe(tr, angle, None)
    assert tr.node == 0 and at.n_views[0] == n_views + 1
    assert at.nearest(torch.from_numpy(angle[None]))[1][0] > 0.99


def test_atlas_transition_prior_tells_aliased_places_apart():
    """S -> A -> X -> B where X looks exactly like A: coming from S the belief
    sits on A, then the transition prior carries it to X while the picture
    never changes, so arriving at B records X -> B and the plan goes via X.
    (A fresh instance with no history cannot tell A from X: that is the point.)"""
    D = 12
    at = Atlas(D, DEV, threshold=0.9, dwell=3)
    rng = np.random.default_rng(3)
    es, ea, eb = unit_protos(rng, 3, D)
    S, A, X, B = at.add_node(es), at.add_node(ea), at.add_node(ea), at.add_node(eb)
    at.add_edge(S, A, "walk", steps=4)
    at.add_edge(A, X, "walk", steps=4)
    at.add_edge(X, B, "walk", steps=4)
    tr = at.new_tracker()
    for _ in range(3):
        at.observe(tr, ea, None)                        # no history: A and X are indistinguishable
    assert tr.node in (A, X, -1)
    tr = at.new_tracker()
    for _ in range(3):
        at.observe(tr, es, None)
    assert tr.node == S
    seen = []
    for _ in range(10):                                 # walk S -> A, keep looking at 'A'
        at.observe(tr, ea, None)
        seen.append(tr.node)
    assert seen[0] == A                                 # arriving from S it must be A, not X
    assert tr.node == X and X not in seen[:2]           # ...and only the prior moved it on to X
    assert tr.belief()[X] > tr.belief().get(A, 0.0)
    assert at.edges[S][A].count == 2 and at.edges[A][X].count == 2
    xb_before = at.edges[X][B].count
    for _ in range(3):
        at.observe(tr, eb, None)
    assert tr.node == B
    assert at.edges[X][B].count == xb_before + 1
    assert B not in at.edges[A]                         # no false A -> B edge
    assert at.plan(A, B) == [A, X, B]
    assert at.n == 4                                    # no node was minted for the alias


def test_atlas_death_edge_and_danger():
    D = 10
    at = Atlas(D, DEV, threshold=0.9, dwell=2)
    tr = at.new_tracker()
    rng = np.random.default_rng(5)
    protos = unit_protos(rng, 4, D)
    for p in [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3:      # 0 -> 1 -> 2 -> 3
        at.observe(tr, protos[p], None)
    assert at.n == 4 and tr.node == 3
    at.start_flag(0)
    at.observe(tr, protos[0], None, cut=True)            # death: the screen cuts and we wake at the start
    at.observe(tr, protos[0], None)
    assert tr.node == 0
    assert at.mark_death(tr)
    assert at.edges[3][0].kind == "death"
    assert at.plan(3, 0) == [3, 2, 1, 0]                 # never through the death edge; walking back is fine
    assert at.plan(0, 3) == [0, 1, 2, 3]
    assert at.danger[3] > at.danger[2] > at.danger[1] > 0
    assert at.danger[3] == pytest.approx(0.97 ** 1)
    assert at.deaths[3] == 1
    assert at.summary()["death_edges"] == 1
    sc = at.frontier_scores()
    assert sc[3] < sc[0]                                 # danger lowers the frontier appeal


def test_atlas_leg_failures_close_an_edge():
    D = 8
    at = Atlas(D, DEV)
    rng = np.random.default_rng(7)
    protos = unit_protos(rng, 4, D)
    for p in protos:
        at.add_node(p)
    at.add_edge(0, 1, steps=3)
    at.add_edge(1, 3, steps=3)
    at.add_edge(0, 2, steps=10)
    at.add_edge(2, 3, steps=10)
    assert at.plan(0, 3) == [0, 1, 3]
    at.leg_result(0, 1, False)
    at.leg_result(0, 1, False)
    assert not at.edges[0][1].closed and at.edges[0][1].ema < 1.0
    at.leg_result(0, 1, False)
    assert at.edges[0][1].closed
    assert at.plan(0, 3) == [0, 2, 3]                    # routed around the closed edge
    at.leg_result(0, 2, False)
    at.leg_result(0, 2, False)
    at.leg_result(0, 2, False)
    assert at.plan(0, 3) is None
    at.leg_result(0, 1, True)                            # one success reopens
    assert not at.edges[0][1].closed and at.plan(0, 3) == [0, 1, 3]
    at.mark_drop(3, 0)
    assert at.edges[3][0].kind == "drop" and at.plan(3, 0) == [3, 0] and at.plan(3, 1) in ([3, 0, 1], [3, 1])
    assert at.components() == [0, 0, 0, 0]


def test_atlas_batched_observe_mints_for_several_instances_at_once():
    """observe_all: three instances at three unseen places mint in the same
    call (the emission pass predates the new nodes), then one walks to another's."""
    D = 8
    at = Atlas(D, DEV, threshold=0.9, dwell=2)
    trs = [at.new_tracker() for _ in range(3)]
    P = np.eye(D, dtype=np.float32)[:3]
    for _ in range(3):
        nodes, changed, minted = at.observe_all(trs, torch.from_numpy(P).to(DEV))
    assert at.n == 3 and sorted(nodes.tolist()) == [0, 1, 2] and not minted.any()
    own = {i: int(nodes[i]) for i in range(3)}
    Q = P.copy()
    Q[0] = P[1]                                          # instance 0 now sees instance 1's place
    for _ in range(2):
        nodes, _, _ = at.observe_all(trs, Q)
    assert int(nodes[0]) == own[1] and int(nodes[1]) == own[1] and at.n == 3
    assert own[1] in at.edges[own[0]]                    # and the walk is an edge


def test_atlas_save_load_round_trips_views_danger_kinds(tmp_path):
    D = 8
    at = Atlas(D, DEV, threshold=0.9, dwell=2, path=tmp_path / "atlas")
    rng = np.random.default_rng(9)
    protos = unit_protos(rng, 3, D)
    for p in protos:
        at.add_node(p)
    extra = unit_protos(rng, 2, D) * 0.6 + protos[0] * 0.8
    extra /= np.linalg.norm(extra, axis=1, keepdims=True)
    for e in extra:
        assert at.add_view(0, e)
    at.add_edge(0, 1, "walk", steps=5)
    at.add_edge(1, 2, "cut", steps=7)
    at.add_edge(2, 0, "death", steps=1)
    at.leg_result(0, 1, False)
    at.danger[1] = 0.5
    at.note_fruitless(2)
    at.start_flag(2)
    at.save()
    at2 = Atlas(D, DEV, path=tmp_path / "atlas")
    assert at2.n == 3 and at2.n_views[0] == 3 and at2.n_views[1] == 1
    assert np.allclose(at2.node_views(0), at.node_views(0), atol=2e-3)
    assert at2.edges[0][1].kind == "walk" and at2.edges[1][2].kind == "cut" and at2.edges[2][0].kind == "death"
    assert at2.edges[0][1].ema == pytest.approx(at.edges[0][1].ema) and at2.edges[0][1].fails == 1
    assert at2.danger[1] == pytest.approx(0.5) and at2.fruitless[2] == 1 and at2.is_start(2)
    assert at2.threshold == 0.9
    # the GPU mirror carries the views: the extra angle is recognised after load
    j, s = at2.nearest(torch.from_numpy(extra[0][None]))
    assert int(j[0]) == 0 and s[0] > 0.99
    g = at2.goal_views([0, 1, -1], extra[1])
    assert g.shape == (3, D) and np.allclose(g[0], at.node_views(0)[2], atol=2e-3)
    assert np.allclose(g[1], protos[1], atol=2e-3) and not g[2].any()


# ----------------------------------------------------------------------------- events
def test_events_cut_black_and_hud():
    N = 2
    det = EventDetector(N, warmup=20, ema=0.9)
    rng = np.random.default_rng(0)
    world = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)

    def frame(shift: int, counter: int) -> np.ndarray:
        f = np.roll(world, shift, axis=1).copy()
        f[2:10, 2:30] = 30                     # a HUD box that stays put
        f[4:8, 4:4 + 4 * counter] = 250        # a bar that grows with the counter
        return f

    flags_seen = []
    for s in range(60):
        fr = np.stack([frame(s * 3, 1), frame(s * 5, 1)])
        flags, _ = det.update(fr)
        flags_seen.append(flags.copy())
    assert not any(f.any() for f in flags_seen[1:])        # continuous scrolling: no events
    assert det.hud_mask[1:4, 1:12].mean() > 0.5              # the box became HUD
    assert det.hud_mask[20:40, 40:70].mean() < 0.2           # the scrolling world did not
    fr = np.stack([frame(180, 3), frame(300, 1)])            # instance 0's bar grows
    flags, det_ = det.update(fr)
    assert flags[0] & FLAG_HUD and det_[0]["hud"] is not None and not (flags[1] & FLAG_HUD)
    flags, _ = det.update(np.zeros((N, 90, 160, 3), np.uint8))   # black: a load
    assert all(flags & FLAG_BLACK) and all(flags & FLAG_CUT)
    flags, _ = det.update(np.stack([frame(0, 3), frame(0, 1)]))
    assert all(flags & FLAG_CUT)


# ----------------------------------------------------------------------------- mock stream end to end
def test_mock_stream_builds_a_map_the_planner_can_use():
    from agent.babble import Babble
    from agent.mock_env import MockFleet

    N = 4
    fleet = MockFleet(N, seed=0, hide_position=False)
    at = Atlas(9 * 16, DEV, threshold=0.93, dwell=3)
    trs = [at.new_tracker() for _ in range(N)]
    det = EventDetector(N, warmup=50)
    rp = Replay(N, 9 * 16, 2, ring_steps=1000, window_len=16, reservoir_windows=50, valued_windows=10)
    rng = np.random.default_rng(0)
    bab = Babble(N, rng, fleet.spec.actions)
    res = fleet.observe()
    cuts = 0
    for s in range(600):
        acts = bab.draw()
        res = fleet.step(acts)
        feats = pixel_embed(res.frames)
        flags, _ = det.update(res.frames)
        nodes = np.zeros(N, np.int64)
        for i in range(N):
            cut = bool(flags[i] & FLAG_CUT) or bool(res.measures[i]["dead"])
            if cut:
                rp.new_segment(i)
                cuts += 1
            nodes[i], _, _ = at.observe(trs[i], feats[i], res.frames[i], cut)
        rp.add(feats, np.zeros((N, 45, 80, 3), np.uint8), acts, nodes, flags, np.full(N, -1), np.zeros(N))
    assert 10 < at.n < 400, at.n
    assert sum(len(d) for d in at.edges.values()) > at.n
    reach = at.reachable_from(trs[0].node)
    assert len(reach) > 5
    far = max(reach, key=reach.get)
    path = at.plan(trs[0].node, far)
    assert path and path[0] == trs[0].node and path[-1] == far
    smp = rp.sample(64, 4, k_min=1, k_max=8, mix=(1.0, 0.0, 0.0))
    assert smp is not None and len(smp.rows) >= 32


def test_frontier_arrival_explores_before_choosing_another_goal(monkeypatch):
    from types import SimpleNamespace

    from agent.arbiter import Arbiter, ArbiterConfig, Intent, Leg
    from agent.gamespec import ActionHead, ActionSpace
    from agent.pilot import Pilot

    space = ActionSpace((ActionHead("stick", 3, kind="axis", vectors=((0, 0), (1, 0), (-1, 0))),))
    pilot = Pilot(space, feat_dim=8, eye_proj=8, goal_proj=4, gru=16, use_thumb=False, use_heading=False)
    atlas = SimpleNamespace(same_place=lambda a, b: a == b, leg_result=lambda *args: None)
    arbiter = Arbiter(atlas, pilot, space, 1, torch.device("cpu"), np.random.default_rng(0),
                      cfg=ArbiterConfig(explore_steps=(10, 11), rerank=False, use_heading=False))
    st = arbiter.inst[0]
    st.intent = Intent.FRONTIER
    st.leg = Leg(target=1, path=[0, 1], budget=100, start_step=0, last_change=0, final=1)
    monkeypatch.setattr(arbiter, "_choose", lambda *args: pytest.fail("arrival exploration was skipped"))
    feats = np.eye(8, dtype=np.float32)[:1]
    arbiter.act(feats, np.zeros((1, 45, 80, 6), np.uint8), np.array([1]),
                np.array([True]), np.array([False]), feats)
    assert arbiter.legs_arrived == 1 and st.leg is None
    assert st.babble_left == 9 and st.route is None
