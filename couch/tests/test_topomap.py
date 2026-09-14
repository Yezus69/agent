import os

import numpy as np
import pytest

from couch.configs import load
from couch.memory.topomap import HOPS_CUR, HOPS_GOAL, NEAR_CUR, NEAR_GOAL, Snapshot, TopoMap, save_snapshot

CFG = load("sm64")
MAP, HZ, T0 = CFG["map"], CFG["runtime"]["tick_hz"], 1500
SAMPLES = np.linspace(0.5, 1.0, 101)


def unit(k):
    v = np.zeros(256, np.float32)
    v[k] = 1
    return v


def mix(a, b, c):
    return c * unit(a) + np.sqrt(1 - c * c) * unit(b)


def fresh(**over):
    m = TopoMap(MAP | over, HZ)
    m.calibrate(SAMPLES, unit(0), T0)
    return m


def walk(m, v, n=MAP["candidate_ticks"], loc=None):
    v = unit(v) if isinstance(v, int) else v
    for _ in range(n):
        r = m.localize(v, loc, m.t + 1)
    return r


def test_topomap_calibrate_percentiles():
    m = TopoMap(MAP, HZ)
    assert m.tau_loc is None and m.tau_merge is None and m.next_id == 0
    assert m.localize(unit(0), None, 5) == (-1, -1, 0) and m.next_id == 0
    m.event(4)
    m.calibrate(SAMPLES, unit(3), T0)
    assert m.events == 0
    assert m.tau_loc == np.percentile(SAMPLES, 25) == 0.625 and m.tau_merge == np.percentile(SAMPLES, 90) == 0.95
    assert m.next_id == 1 and m.cur == 0 and m.view_count[0] == 1 and (m.views[0, 0] == unit(3)).all()
    assert m.visits[0] == 1 and m.ticks_here[0] == 1 and m.created_t[0] == m.last_t[0] == T0 and m.merged_into[0] == -1
    lo, hi = MAP["tau_clip"]
    m = TopoMap(MAP, HZ)
    m.calibrate(np.linspace(0.0, 0.4, 50), unit(0), T0)
    assert m.tau_loc == lo and m.tau_merge < lo
    m = TopoMap(MAP, HZ)
    m.calibrate(np.linspace(0.97, 1.0, 50), unit(0), T0)
    assert m.tau_loc == hi and m.tau_merge > hi


def test_topomap_directed_no_reverse():
    m = fresh()
    assert walk(m, 1) == (1, 0, 1) and walk(m, 2) == (2, 0, 1)
    assert m.hops(0, 2) == 2 and m.hops(2, 0) == -1 and m.hops(0, 0) == 0 and m.hops(1, 0) == -1
    assert walk(m, 1, 1) == (1, 0, 0)
    assert m.hops(2, 1) == 1 and m.hops(2, 0) == -1 and (1, 0) not in m.edges and m.edges[(2, 1)][4]
    assert list(m.dist_from(0)) == [0, 1, 2] and list(m.dist_to(0)) == [0, -1, -1] and list(m.dist_to(1)) == [1, 0, 1]
    s = Snapshot(m.snapshot())
    assert s.hops(0, 2) == 2 and s.hops(2, 0) == -1 and s.hops(2, 1) == 1 and s.hops(1, 0) == -1
    assert (s.dist_to(1) == m.dist_to(1)).all() and (s.dist_to(0) == m.dist_to(0)).all()


def test_topomap_localize_candidates_and_views():
    m = fresh()
    for _ in range(4):
        assert walk(m, 1, 1) == (0, 0, 0)
    assert walk(m, 1, 1) == (1, 0, 1) and m.births == 1 and m.visits[1] == 1 and m.ticks_here[1] == 1
    assert (m.views[1, 0] == unit(1)).all() and m.view_count[1] == 1 and m.edges[(0, 1)][:2] == [1, 5]
    assert walk(m, 2, 4) == (1, 0, 0) and m.candidates == 4 and m.next_id == 2
    assert walk(m, 1, 1) == (1, 0, 0) and m.candidates == 0 and m.ticks_here[1] == 2 and m.visits[1] == 1
    assert walk(m, 2, 4) == (1, 0, 0) and m.next_id == 2
    assert walk(m, 2, 1) == (2, 0, 1) and m.next_id == 3 and m.cur == 2
    assert walk(m, 1, 1) == (1, 0, 0) and m.visits[1] == 2
    v1 = mix(1, 3, 0.8)
    assert walk(m, v1, 1) == (1, 1, 0) and m.view_count[1] == 2 and (m.views[1, 1] == v1).all()
    assert walk(m, mix(1, 3, 0.96), 1) == (1, 0, 0) and m.view_count[1] == 2
    assert walk(m, v1, 1) == (1, 1, 0) and m.view_count[1] == 2
    assert walk(m, mix(1, 4, 0.7), 1) == (1, 2, 0) and m.view_count[1] == 3
    m = fresh(max_views=2)
    assert walk(m, mix(0, 3, 0.8), 1) == (0, 1, 0) and m.view_count[0] == 2
    assert walk(m, mix(0, 4, 0.8), 1) == (0, 0, 0) and m.view_count[0] == 2
    m = fresh()
    walk(m, 1)
    walk(m, 2)
    walk(m, 1, 1)
    assert walk(m, mix(2, 7, 0.6), 1) == (2, 1, 0) and m.candidates == 0
    assert walk(m, 1, 1) == (1, 0, 0)
    assert walk(m, mix(0, 8, 0.6), 1) == (1, 0, 0) and m.candidates == 1
    assert walk(m, mix(0, 8, 0.6), 1, loc=unit(0)) == (0, 1, 0) and m.candidates == 0 and m.cur == 0


def test_topomap_teleport_rule():
    tp = MAP["teleport"]
    m = fresh()
    walk(m, 1)
    m.event(1)
    assert m.flags[1] & 1 and m.events == 1
    walk(m, 1, 1)
    assert m.events == 1
    m.event(2)
    assert walk(m, 2) == (2, 0, 1) and not m.edges[(1, 2)][4] and m.flags[2] & 2 and m.hops(1, 2) == -1
    assert m.events == 0 and walk(m, 3) == (3, 0, 1) and m.edges[(2, 3)][4] and not m.flags[3] & 2
    for k in range(4, 10):
        walk(m, k)
    assert walk(m, 0, 1) == (0, 0, 0) and not m.edges[(9, 0)][4] and m.flags[0] & 2 and m.hops(9, 0) == -1
    walk(m, 9, 1)
    assert m.edges[(0, 9)][4] and m.hops(0, 9) == 1
    assert walk(m, 0, 1) == (0, 0, 0) and m.edges[(9, 0)][4] and m.hops(9, 0) == 1 and m.edges[(9, 0)][0] == 2
    walk(m, 9, 1)
    m.event(4)
    walk(m, 0, 1)
    assert not m.edges[(9, 0)][4] and m.hops(9, 0) == -1 and m.edges[(9, 0)][0] == 3
    m = fresh()
    for k in range(1, 8):
        walk(m, k)
    assert m.localize(unit(0), None, m.t + tp["jump_max_ticks"]) == (0, 0, 0)
    assert (
        m.edges[(7, 0)][4] and not m.flags[0] & 2 and m.hops(7, 0) == 1 and m.edges[(7, 0)][1] == tp["jump_max_ticks"]
    )
    m = fresh()
    for k in range(1, tp["jump_min_hops"]):
        walk(m, k)
    walk(m, 0, 1)
    assert m.edges[(tp["jump_min_hops"] - 1, 0)][4]
    m = fresh()
    for k in range(1, tp["jump_min_hops"] + 1):
        walk(m, k)
    walk(m, 0, 1)
    assert not m.edges[(tp["jump_min_hops"], 0)][4]


def test_topomap_birth_controller():
    lo, hi = MAP["birth_rate_target_per_600_translation_ticks"]
    m = fresh()
    tau = m.tau_loc
    rng = np.random.default_rng(0)
    v = rng.standard_normal((600, 256)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    births = sum(walk(m, x, 1)[2] for x in v)
    assert births > hi and births == m.births
    m.minute(births)
    assert m.tau_loc == tau - MAP["tau_step"]
    births = sum(walk(m, 0, 1)[2] for _ in range(600))
    assert births < lo
    m.minute(births)
    assert m.tau_loc == tau
    m.minute((lo + hi) // 2)
    assert m.tau_loc == tau
    for _ in range(200):
        m.minute(0)
    assert m.tau_loc == MAP["tau_clip"][1]
    for _ in range(200):
        m.minute(100)
    assert m.tau_loc == MAP["tau_clip"][0]


def test_topomap_neighborhood():
    p = CFG["student"]["planner"]
    assert (NEAR_CUR, NEAR_GOAL, HOPS_CUR, HOPS_GOAL) == (
        p["nodes_near_cur"],
        p["nodes_near_goal"],
        p["hops_cur"],
        p["hops_goal"],
    )
    assert NEAR_CUR + NEAR_GOAL == p["max_nodes"]
    m = fresh()
    for k in range(1, 6):
        walk(m, k)
    walk(m, 2, 1)
    walk(m, 6)
    m.event(2)
    walk(m, 7)
    m.flags[3] |= 1
    m.flags[4] |= 8
    t = m.t + 100
    nb = m.neighborhood(2, -1, t)
    assert nb["ids"].shape == (32,) and nb["feats"].shape == (32, 6) and nb["adj"].shape == (32, 32)
    assert nb["nmask"].shape == (32,) and nb["desc"].shape == (32, 256) and nb["desc"].dtype == np.float16
    assert nb["ids"].dtype == np.int32 and nb["adj"].dtype == np.uint8 and nb["nmask"].dtype == np.uint8
    ids = nb["ids"][nb["nmask"] == 1].tolist()
    assert ids == [2, 6, 3, 4, 5] and (nb["ids"][5:] == -1).all() and not nb["desc"][5:].any()
    assert (nb["desc"][:5] == m.views[ids, 0].astype(np.float16)).all()
    f = nb["feats"][:5]
    assert np.allclose(f[:, 0], np.log1p([2, 1, 1, 1, 1])) and np.allclose(f[:, 1], [0, 0.1, 0.1, 0.2, 0.3])
    assert (f[:, 2] == -1).all() and list(f[:, 3]) == [0, 0, 1, 0, 0] and list(f[:, 4]) == [0, 0, 0, 1, 0]
    assert np.allclose(f[:, 5], np.log1p((t - m.created_t[ids]) / HZ) / 10) and not nb["feats"][5:].any()
    adj = {(ids[x], ids[y]) for x, y in zip(*np.nonzero(nb["adj"]), strict=True)}
    assert adj == {(2, 3), (2, 6), (3, 4), (4, 5), (5, 2)}
    nb = m.neighborhood(2, 7, t)
    ids = nb["ids"][nb["nmask"] == 1].tolist()
    assert (
        ids == [2, 6, 3, 4, 5, 7] and nb["feats"][5, 1] == -1 and nb["feats"][5, 2] == 0 and not nb["adj"][:, 5].any()
    )
    nb = m.neighborhood(2, 4, t)
    ids = nb["ids"][nb["nmask"] == 1].tolist()
    assert ids == [2, 6, 3, 4, 5] and np.allclose(nb["feats"][:5, 2], [0.2, -1, 0.1, 0, 0.3])
    m = fresh()
    for k in range(1, 31):
        walk(m, k)
        walk(m, 0, 1)
    m.event(4)
    for k in (31, 32, 33):
        walk(m, k)
    nb = m.neighborhood(0, 33, m.t)
    ids = nb["ids"][nb["nmask"] == 1].tolist()
    assert len(ids) == 27 and ids[0] == 0 and ids[1:24] == list(range(30, 7, -1)) and ids[24:] == [33, 32, 31]
    f = nb["feats"][:27]
    assert (f[24:, 1] == -1).all() and np.allclose(f[24:, 2], [0, 0.1, 0.2]) and (f[:24, 2] == -1).all()
    assert nb["adj"][0, 1:24].all() and nb["adj"][1:24, 0].all() and nb["adj"][26, 25] and nb["adj"][25, 24]
    assert nb["adj"].sum() == 46 + 2
    nb = m.neighborhood(0, 8, m.t)
    ids = nb["ids"][nb["nmask"] == 1].tolist()
    assert len(ids) == 31 and ids[:24] == [0, *range(30, 7, -1)] and ids[24:] == list(range(7, 0, -1))
    assert np.allclose(nb["feats"][:31, 2], [0.1, *[0.2] * 22, 0, *[0.2] * 7]) and np.allclose(
        nb["feats"][24:31, 1], 0.1
    )
    assert not m.neighborhood(-1, -1, m.t)["nmask"].any()


@pytest.mark.parametrize("shared_distance", [False, True])
def test_topomap_frontier_return_candidates(shared_distance):
    c, r = MAP["frontier"], MAP["return_goals"]
    cool, young = c["cooldown_min"] * 60 * HZ, c["young_min"] * 60 * HZ
    m = fresh()

    def frontier(cur, t):
        return m.frontier(cur, t, m.dist_from(cur) if shared_distance else None)

    def returns(cur, t):
        return m.returns(cur, t, m.dist_from(cur) if shared_distance else None)

    for k in (1, 2, 3):
        walk(m, k)
    walk(m, 2, 1)
    walk(m, 4)
    m.event(2)
    walk(m, 5)
    t = m.t
    assert list(m.visits[:6]) == [1, 1, 2, 1, 1, 1] and m.out[2] == {3, 4} and m.hops(0, 5) == -1
    fr = frontier(0, t)
    assert [i for i, _ in fr] == [3, 4, 2]
    assert np.allclose([x for _, x in fr], [np.exp(-0.3) / 2, np.exp(-0.3) / 2, np.exp(-0.2) / 3])
    assert [i for i, _ in frontier(0, m.created_t[2] + young)] == [3, 4]
    assert [i for i, _ in frontier(0, m.created_t[2] + young - 1)] == [3, 4, 2]
    m.flags[3] |= 4
    assert [i for i, _ in frontier(0, t)] == [4, 2]
    m.flags[3] = 0
    m.mark_goal_use(4, "frontier", t)
    assert [i for i, _ in frontier(0, t + 1)] == [3, 2]
    assert [i for i, _ in frontier(0, t + cool - 1)] == [3]
    assert [i for i, _ in frontier(0, t + cool)] == [3, 4]
    assert [i for i, _ in frontier(2, t + cool)] == []
    walk(m, 2, 1)
    walk(m, 2, 1)
    assert m.visits[2] == 3 and [i for i, _ in frontier(0, t + 1)] == [3]
    m.root_events_here[3] = 1
    m.root_events_here[1] = 1
    assert returns(0, t) == [3] and returns(3, t) == []
    m.mark_goal_use(4, "refresh", t)
    assert returns(0, t + 1) == [4, 3]
    m.mark_goal_use(2, "refresh", t + 2)
    assert returns(0, t + 3) == [2, 4] and r["max"] == 2
    m.mark_goal_use(2, "return", t + 3)
    assert returns(0, t + 4) == [4, 3]
    rcool = r["cooldown_min"] * 60 * HZ
    assert returns(0, t + 3 + rcool) == [2, 4]
    recent = r["recent_h"] * 3600 * HZ
    assert returns(0, t + recent - 1) == [2, 4] and returns(0, t + recent + 2) == [3]


def test_topomap_cap_merge_and_drop():
    m = fresh(max_nodes=4)
    walk(m, 1)
    walk(m, mix(1, 9, 0.5))
    walk(m, 3)
    assert m.next_id == 4 and m.n_alive == 4 and len(m.views) == 4 and m.hops(0, 3) == 3
    assert walk(m, mix(3, 10, 0.5)) == (4, 0, 1)
    assert m.next_id == 5 and m.n_alive == 4 and len(m.views) == 8 and m.cur == 4
    assert list(m.merged_into[:5]) == [-1, -1, 1, -1, -1]
    assert (
        m.view_count[1] == 2 and (m.views[1, 1] == mix(1, 9, 0.5)).all() and m.visits[1] == 2 and m.ticks_here[1] == 2
    )
    assert (1, 3) in m.edges and (2, 3) not in m.edges and (1, 2) not in m.edges and 2 not in m.out and 2 not in m.inn
    assert m.edges[(1, 3)][:2] == [1, 5] and m.hops(0, 3) == 2 and m.hops(1, 4) == 2 and m.inn[3] == {1}
    s = Snapshot(m.snapshot())
    assert list(s.known([0, 1, 2, 3, 4])) == [True, True, False, True, True] and s.hops(0, 4) == 3
    old = m.cfg["drop_unvisited_after_h"] * 3600 * HZ
    for _ in range(5):
        m.localize(unit(5), None, m.t + old // 5)
    assert m.next_id == 6 and m.n_alive == 3 and m.cur == 5
    assert list(m.merged_into[:6]) == [-2, -1, 1, -1, 3, -1]
    assert m.visits[3] == 2 and m.view_count[3] == 2 and (m.views[3, 1] == mix(3, 10, 0.5)).all()
    assert (0, 1) not in m.edges and 0 not in m.out and (3, 5) in m.edges and (3, 4) not in m.edges
    assert m.hops(1, 5) == 2 and m.hops(0, 1) == -1
    assert set(m.edges) == {(1, 3), (3, 5)}


def test_topomap_snapshot_roundtrip(tmp_path):
    p = tmp_path / "map" / "snapshot.npz"
    p.parent.mkdir()
    TopoMap(MAP, HZ).save(p)
    s = Snapshot.load(p)
    assert s.next_id == 0 and np.isnan(s.tau_loc) and not s.known(0) and not s.desc(0, 0).any()
    m = fresh()
    for k in (1, 2, 3):
        walk(m, k)
    walk(m, 1, 1)
    walk(m, mix(1, 8, 0.7), 1)
    m.event(2)
    walk(m, 4)
    m.save(p)
    assert p.exists() and not os.path.exists(f"{p}.tmp")
    s = TopoMap.load(p)
    for k, v in m.snapshot().items():
        assert np.array_equal(getattr(s, k), v.astype(np.float16) if k == "views" else v), k
    assert s.views.dtype == np.float16 and s.views.shape == (5, 8, 256) and s.edge_ab.shape == (5, 2)
    assert s.next_id == 5 and s.tau_loc == m.tau_loc and s.tau_merge == m.tau_merge and s.t == m.t
    assert list(s.known([0, 4])) == [True, True] and not s.known([-1, 5, 99]).any() and s.known(3)
    assert s.desc([1, 2], 0).shape == (2, 256) and (s.desc([1, 2], 0) == m.views[[1, 2], 0].astype(np.float16)).all()
    assert (s.desc(1, 1) == m.views[1, 1].astype(np.float16)).all() and s.desc(1, 1).any()
    assert not s.desc(1, 2).any() and not s.desc(-1, 0).any() and not s.desc(7, 0).any() and not s.desc(1, -1).any()
    d = s.desc(np.array([[1, -1], [3, 2]]), np.array([[1, 0], [0, 0]]))
    assert d.shape == (2, 2, 256) and d[0, 0].any() and not d[0, 1].any() and d[1].any()
    assert s.hops(0, 3) == 3 and s.hops(3, 1) == 1 and s.hops(1, 4) == -1 and s.hops(0, 4) == -1
    assert s.dijkstra_next(0, 3) == 1 and s.dijkstra_next(1, 3) == 2 and s.dijkstra_next(3, 3) == -1
    assert s.dijkstra_next(0, 4) == -1 and s.dijkstra_next(9, 0) == -1
    for a in range(5):
        assert (s.dist_to(a) == m.dist_to(a)).all()
        for b in range(5):
            h = s.hops(a, b)
            assert h == m.hops(a, b)
            if h > 0:
                nx = s.dijkstra_next(a, b)
                assert (a, nx) in m.edges and m.edges[(a, nx)][4] and s.hops(nx, b) == h - 1
    m2 = fresh(max_nodes=3)
    walk(m2, 1)
    walk(m2, mix(1, 9, 0.5))
    walk(m2, 3)
    s2 = Snapshot(m2.snapshot())
    assert list(s2.known([0, 1, 2, 3])) == [True, True, False, True] and not s2.desc(2, 0).any()
    frozen = m.snapshot()
    accepted = frozen["views"].astype(np.float16)
    m.views.fill(0)
    save_snapshot(frozen, p)
    assert np.array_equal(Snapshot.load(p).views, accepted) and accepted.any()


def test_camera_only_ticks_append_views_never_birth():
    m = fresh()
    walk(m, 1)
    walk(m, 2)
    walk(m, 0, 1)
    edges = {k: v.copy() for k, v in m.edges.items()}
    births, n = m.births, m.next_id
    assert m.localize(unit(2), None, m.t + 1, False, True) == (0, 1, 0)
    assert m.view_count[0] == 2 and np.array_equal(m.views[0, 1], unit(2))
    for i in range(10, 30):
        assert m.localize(unit(i), None, m.t + 1, False, True)[0] == 0
    assert np.array_equal(m.views[0, 0], unit(0)) and m.view_count[0] == MAP["max_views"]
    assert m.births == births and m.next_id == n and m.edges == edges
    assert m.candidates == 0 and (0, 2) not in m.edges
    m.views[0, 1:] = 0
    m.view_count[0] = 1
    close = 0.7 * unit(0) + np.sqrt(1 - 0.7**2) * unit(1)
    assert m.localize(close, None, m.t + 1, False, True)[0] == 0
    clear = 0.6 * unit(0) + 0.8 * unit(1)
    assert m.localize(clear, None, m.t + 1, False, True)[0] == 1
    assert m.edges == edges and m.births == births and m.next_id == n
    before = m.snapshot()
    assert m.localize(unit(40), None, m.t + 1, False, False)[0] == 1
    assert np.array_equal(m.views[:n], before["views"]) and m.candidates == 0


def test_topomap_selected_matches_reference():
    cpu, selected = fresh(), fresh()
    steps = [(unit(1), True, False, (-1, 0))] * 5
    steps += [(unit(0), True, False, (0, 0)), (unit(1), False, True, (1, 0))]
    steps += [(unit(5), False, True, (1, 0)), (mix(0, 8, 0.6), True, False, (0, 0))]
    steps += [(unit(6), False, False, (-1, 0))]
    for desc, translation, camera, choice in steps:
        cos = (selected.views[: selected.next_id].reshape(-1, 256) @ desc).reshape(selected.next_id, MAP["max_views"])
        expected = cpu.localize(desc, None, cpu.t + 1, translation, camera)
        actual = selected.localize(desc, None, selected.t + 1, translation, camera, cos, choice)
        assert actual == expected
        for key, value in cpu.snapshot().items():
            assert np.array_equal(value, selected.snapshot()[key]), key
