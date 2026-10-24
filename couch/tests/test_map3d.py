import threading
import time

import numpy as np
import pytest

import couch.agent.map3d as map3d
from couch.agent.map3d import Keyframe, Map, Pick, apply, inv, nid, unit

RUN, ARM, V, STEP = "r0", "real", 0.5, 0.25


def look(eye, target):
    eye = np.asarray(eye, float)
    f = unit(np.asarray(target, float) - eye)
    x = unit(np.cross(f, [0, 0, 1]))
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(f, x), f], 1)
    T[:3, 3] = eye
    return T


def sim(yaw, s, t):
    c, n = np.cos(yaw), np.sin(yaw)
    G = np.eye(4)
    G[:3, :3] = s * np.array([[c, -n, 0], [n, c, 0], [0, 0, 1]])
    G[:3, 3] = t
    return G


def plate(x0, x1, y0, y1, z, step=STEP):
    u, v = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step))
    return np.stack([u, v, np.full_like(u, z)], -1)


def wall(x, y0, y1, z0, z1):
    u, v = np.meshgrid(np.arange(y0, y1 + 1e-9, STEP), np.arange(z0, z1 + 1e-9, STEP))
    return np.stack([np.full_like(u, x), u, v], -1)


def frame(patches, T):
    h = max(p.shape[0] for p in patches)
    cols, which = [], []
    for i, p in enumerate(patches):
        q = np.full((h, p.shape[1] + 1, 3), np.nan)
        q[:p.shape[0], :p.shape[1]] = p
        w = np.full(q.shape[:2], -1)
        w[:p.shape[0], :p.shape[1]] = i
        cols.append(q), which.append(w)
    W = np.concatenate(cols, 1)
    return apply(inv(T), W.reshape(-1, 3)).reshape(W.shape), np.concatenate(which, 1)


def kf(body, tick, submap, T, patches, instance="i0", world=np.eye(4), static=None, rgb=None, desc=None, version=0):
    P, which = frame(patches, T)
    mask = np.ones(which.shape, bool) if static is None else np.isin(which, static)
    return Keyframe(kid=nid(RUN, ARM, instance, body, tick), instance=nid(RUN, ARM, instance), body=nid(RUN, ARM, instance, body), tick=tick,
                    submap=submap, T=inv(world) @ T, points=P, conf=np.ones(which.shape), mask_static=mask, unc=0.01, version=version,
                    rgb=rgb, desc=desc)


def feed(m, x):
    return m.add_keyframe(x) if isinstance(x, Keyframe) else m.add(x)


def sub(body, tick, instance="i0"):
    return nid(RUN, ARM, instance, body, tick, "sm")


def px(snap, xyz):
    R, v, c = np.asarray(snap["R"]), snap["voxel"], snap["cell_px"]
    x0, y1 = snap["origin"]
    q = R @ np.asarray(xyz, float)
    return (int((q[0] / v - x0) * c), int((y1 + 1 - q[1] / v) * c))


def bridge():
    m = Map(ARM, voxel=V, stride=1)
    A = sub("b0", 0)
    ground, deck = plate(0, 20, 0, 20, 0.1), plate(7, 13, 6, 14, 3.1)
    walls = [wall(8, 6, 14, 0.1, 3.0), wall(12, 6, 14, 0.1, 3.0)]
    for x in (kf("b0", 0, A, look((10, -6, 12), (10, 10, 0)), [ground, deck]),
              kf("b0", 10, A, look((26, 10, 12), (10, 10, 0)), [ground, deck]),
              kf("b0", 20, A, look((10, 2, 1.5), (10, 10, 1.5)), walls)):
        feed(m, x)
    return m, A


def test_bridge_over_tunnel_click_picks_the_surface_and_rejects_ambiguity():
    m, A = bridge()
    sc = m.scenes()[0]
    snap = m.render(sc, size=200)
    p = px(snap, (10, 10, 0))
    with pytest.raises(Pick) as e:
        m.click(snap, p)
    assert e.value.reason == "ambiguous" and len(e.value.surfaces) == 2
    low, high = sorted(e.value.surfaces, key=lambda s: s["elev"])
    assert abs(low["elev"] - 0.1) < V and abs(high["elev"] - 3.1) < V and low["surface"] != high["surface"]
    assert snap["surfaces"][snap["surface"][p[1], p[0]]] == high["surface"]
    assert snap["depth"][p[1], p[0]] < snap["depth"][px(snap, (2, 2, 0))[::-1]]
    g = m.click(snap, p, surface=low["surface"])
    h = m.click(snap, p, surface=high["surface"])
    assert g["surface"] == low["surface"] and abs(g["xyz"][2] - 0.1) < V and abs(g["xyz"][0] - 10) < V and abs(g["xyz"][1] - 10) < V
    assert h["surface"] == high["surface"] and abs(h["xyz"][2] - 3.1) < V
    assert np.allclose(m.resolve(g["anchor"])["xyz"], g["xyz"]) and not g["stale"]
    band = m.render(sc, layers=(-1, 1), size=200)
    assert m.click(band, px(band, (10, 10, 0)))["surface"] == low["surface"]
    out = px(snap, (3, 3, 0))
    assert m.click(snap, out)["surface"] == low["surface"]
    with pytest.raises(Pick):
        m.click(snap, out, surface=high["surface"])
    with pytest.raises(Pick):
        m.click(snap, (snap["rgb"].shape[1] + 5, 0))
    k = g["anchor"]["kid"]
    T = m.cam(k)[0] @ sim(0, 1, (0, 0, 0))
    T[0, 3] += 0.3
    m.add({"kind": "pose_update", "kid": k, "version": 1, "T": T, "unc": 0.02, "tick": 30})
    s = m.click(snap, p, surface=low["surface"])
    assert s["stale"] and s["picked"] == low["surface"] and abs(s["moved"] - 0.3) < 1e-6 and abs(s["xyz"][0] - g["xyz"][0] - 0.3) < 1e-6


def test_a_cut_starts_a_submap_without_fusion_and_masked_pixels_never_fuse():
    m = Map(ARM, voxel=V, stride=1, up=(0, 0, 1))
    A, B = sub("b0", 0), sub("b0", 50)
    blob = plate(4, 6, 4, 6, 1.6)
    a = kf("b0", 0, A, look((5, -6, 10), (5, 5, 0)), [plate(0, 10, 0, 10, 0.1), blob], static=[0])
    feed(m, a)
    alone = Map(ARM, voxel=V, stride=1, up=(0, 0, 1))
    feed(alone, a)
    feed(m, {"kind": "cut", "body": a.body, "tick": 50, "submap": B, "prev": A})
    feed(m, kf("b0", 60, B, look((5, -6, 10), (5, 5, 0)), [plate(2, 12, 2, 12, 0.1)]))
    assert m.scenes() == sorted([A, B])
    sa, sb = m.summary(A), m.summary(B)
    assert sa.digest() == alone.summary(A).digest() and sa.kids == [a.kid] and len(sb.kids) == 1
    assert not np.any(np.abs(sa.q[:, 2] - 1.6) < V) and len(sa.sid) == 1
    assert m.path(m.anchor(A, (5, 5, 0.1)), m.anchor(B, (5, 5, 0.1)))["status"].startswith("different scenes")


def scenario():
    G = sim(0.5, 1.5, (3, 4, 0.5))
    A, B = sub("b0", 0), sub("b0", 50)
    base = [kf("b0", 0, A, look((5, -6, 10), (5, 5, 0)), [plate(0, 10, 0, 10, 0.1), plate(3, 6, 3, 6, 2.1)]),
            kf("b0", 10, A, look((-6, 5, 10), (5, 5, 0)), [plate(0, 10, 0, 10, 0.1)]),
            {"kind": "cut", "body": nid(RUN, ARM, "i0", "b0"), "tick": 50, "submap": B, "prev": A},
            kf("b0", 60, B, look((13, -6, 10), (13, 5, 0)), [plate(8, 18, 0, 10, 0.1), plate(14, 16, 2, 4, 1.6)], world=G),
            kf("b0", 70, B, look((24, 5, 10), (13, 5, 0)), [plate(8, 18, 0, 10, 0.1)], world=G)]
    kb, ka = base[3].kid, base[0].kid
    labels = [{"kind": "place", "pid": nid(RUN, ARM, "thinker", 61, "p0"), "name": "ledge", "author": "thinker", "confidence": 0.8,
               "anchor": {"kid": kb, "offset": apply(inv(base[3].T), apply(inv(G), [15, 3, 1.6])).tolist()}, "extent": [1, 1, 0.5], "tick": 61},
              {"kind": "outcome", "id": nid(RUN, ARM, "i0", "b0", 72, "o0"), "outcome": "fall", "anchor": {"kid": base[4].kid, "offset": [0.5, 0.2, 9.0]},
               "tick": 72, "chunk": nid(RUN, ARM, "i0", "b0", 72, "c0"), "exposure": 1.0, "censored": False},
              {"kind": "note", "id": nid(RUN, ARM, "thinker", 12, "n0"), "anchor": {"kid": ka, "offset": [0.0, 0.0, 8.0]}, "text": "raised block here",
               "author": "thinker", "tick": 12}]
    T = base[4].T.copy()
    T[:3, 3] += [0.2, -0.1, 0.05]
    fix = {"kind": "pose_update", "kid": base[4].kid, "version": 1, "T": T, "unc": 0.02, "tick": 90}
    link = [{"kind": "constraint_add", "id": nid(RUN, ARM, "i0", "b0", 80, "c"), "submap_a": A, "submap_b": B, "S_ab": G, "unc": 0.05,
             "evidence": {"kids": [ka, kb], "residual": 0.01, "n_views": 3}, "tick": 80},
            {"kind": "merge", "components": [A, B], "tick": 81}]
    retract = {"kind": "constraint_retract", "id": link[0]["id"], "reason": "verification failed", "tick": 100}
    return base, labels, fix, link, retract, A, B


def resolved(m):
    out = []
    for kind in ("place", "outcome", "note", "goal"):
        for e in m.labels(kind):
            out.append((kind, e.get("scene"), np.round(e.get("xyz", []), 9).tolist(), e.get("surface_now")))
    return out


def test_merge_then_pose_correction_then_retraction_equals_a_clean_replay():
    base, labels, fix, link, retract, A, B = scenario()
    full, clean = Map(ARM, voxel=V, stride=1), Map(ARM, voxel=V, stride=1)
    for x in base + labels + link:
        feed(full, x)
    assert full.scenes() == [A] and len(full.summary(A).kids) == 4
    snap = full.render(A, layers=(1.0, 2.5), size=300)
    goal = full.click(snap, px(snap, (15, 3, 1.6)))
    assert goal["anchor"]["kid"] in (base[3].kid, base[4].kid)
    gev = {"kind": "goal", "id": nid(RUN, ARM, "thinker", 85, "g0"), "anchor": goal["anchor"], "surface": goal["surface"], "author": "thinker", "tick": 85}
    merged = resolved(full)
    for x in (gev, fix, retract):
        feed(full, x)
    for x in base + labels + [gev, fix]:
        feed(clean, x)
    assert full.scenes() == clean.scenes() == [A, B]
    for sc in (A, B):
        f, c = full.summary(sc), clean.summary(sc)
        assert f.digest() == c.digest() and f.vox.tobytes() == c.vox.tobytes() and f.q.tobytes() == c.q.tobytes() and f.sid == c.sid
    assert resolved(full) == resolved(clean) != merged
    a, b = full.resolve(goal["anchor"]), clean.resolve(goal["anchor"])
    assert a.pop("revision") != b.pop("revision") and a.pop("segmentation")["stale"] is b.pop("segmentation")["stale"] is False and a == b and a["scene"] == B
    assert full.labels("place")[0]["surface_now"] is not None
    d = full.render(B)["danger"]
    assert np.nanmax(d) == pytest.approx(2 / 3) and np.isnan(d).mean() > 0.9


def test_duplicate_and_out_of_order_events_are_idempotent():
    base, labels, fix, link, retract, A, B = scenario()
    fix2 = dict(fix, version=2, T=(np.asarray(fix["T"]) @ sim(0, 1, (0.1, 0, 0))).tolist(), tick=95)
    split = {"kind": "split", "component": A, "reason": "false merge", "tick": 120}
    again = {"kind": "merge", "components": [B, A], "tick": 140}
    evs = base + labels + link + [fix, fix2]
    ref = Map(ARM, voxel=V, stride=1)
    for x in evs:
        feed(ref, x)
    rng = np.random.default_rng(0)
    for order in range(3):
        m = Map(ARM, voxel=V, stride=1)
        seq = [evs[i] for i in rng.permutation(len(evs))]
        assert all(feed(m, x) for x in seq)
        assert not any(feed(m, x) for x in seq[::-1])
        assert m.rev == ref.rev and m.digest() == ref.digest() and m.scenes() == ref.scenes()
        assert all(m.summary(s).digest() == ref.summary(s).digest() for s in m.scenes()) and resolved(m) == resolved(ref)
        assert np.allclose(m.cam(fix["kid"])[0][:3, 3], ref.cam(fix["kid"])[0][:3, 3])
    assert np.allclose(ref.graph()["pose"][fix["kid"]]["T"], fix2["T"])
    with pytest.raises(ValueError):
        ref.add(dict(fix2, unc=0.5))
    m = Map(ARM, voxel=V, stride=1)
    for x in [again, split] + evs[::-1]:
        feed(m, x)
    assert m.scenes() == [A]
    feed(ref, split)
    assert ref.scenes() == [A, B]
    m = Map(ARM, voxel=V, stride=1)
    for x in [retract] + evs:
        feed(m, x)
    assert m.scenes() == [A, B]


def test_save_and_resume_are_equivalent(tmp_path):
    base, labels, fix, link, retract, A, B = scenario()
    m = Map(ARM, voxel=V, stride=1, tick_s=0.1)
    for x in base + labels + link + [fix]:
        feed(m, x)
    inst = nid(RUN, ARM, "i0")
    for t in range(5):
        m.observe(inst, "ep0", 100 + t, [{"cls": "mover", "anchor": {"kid": base[0].kid, "offset": [0.1 * t, 0, 9], "unc": 0.05}, "desc": [1, 0, 0]}])
    m.observe_self(base[0].body, inst, 104, {"kid": base[0].kid, "offset": [0, 0, 8]}, unc=0.1)
    m.save(tmp_path / "map")
    r = Map.load(tmp_path / "map")
    assert r.rev == m.rev and r.digest() == m.digest() and r.scenes() == m.scenes()
    assert all(r.summary(s).digest() == m.summary(s).digest() for s in m.scenes())
    assert resolved(r) == resolved(m) and r.entities(inst) == m.entities(inst) and r.where(base[0].body) == m.where(base[0].body)
    a, b = m.render(A, body=base[0].body), r.render(A, body=base[0].body)
    assert a["rgb"].tobytes() == b["rgb"].tobytes() and a["surface"].tobytes() == b["surface"].tobytes() and a["entities"] == b["entities"]
    for x in (m, r):
        feed(x, retract)
        x.observe(inst, "ep0", 105, [{"cls": "mover", "anchor": {"kid": base[0].kid, "offset": [0.5, 0, 9], "unc": 0.05}, "desc": [1, 0, 0]}])
    assert r.digest() == m.digest() and resolved(r) == resolved(m) and r.entities(inst) == m.entities(inst)
    assert all(r.summary(s).digest() == m.summary(s).digest() for s in m.scenes())


def test_instances_and_arms_are_isolated():
    m = Map(ARM, voxel=V, stride=1, tick_s=0.1)
    k0 = kf("b0", 0, sub("b0", 0), look((5, -6, 10), (5, 5, 0)), [plate(0, 10, 0, 10, 0.1)], instance="i0")
    k1 = kf("b0", 0, sub("b0", 0, "i1"), look((5, -6, 10), (5, 5, 0)), [plate(0, 10, 0, 10, 0.1)], instance="i1")
    feed(m, k0), feed(m, k1)
    i0, i1 = k0.instance, k1.instance
    det = lambda k, t: [{"cls": "mover", "anchor": {"kid": k.kid, "offset": [0.1 * t, 0, 9], "unc": 0.05}, "desc": [1, 0, 0]}]
    e0, e1 = set(), set()
    for t in range(6):
        e0 |= set(m.observe(i0, "ep0", t, det(k0, t)))
        if t < 3:
            e1 |= set(m.observe(i1, "ep0", t, det(k1, t)))
    assert len(e0) == len(e1) == 1 and e0 != e1 and all(e.startswith(i0 + "/ep0/") for e in e0) and all(e.startswith(i1 + "/ep0/") for e in e1)
    assert [w["eid"] for w in m.entities(i0)] == sorted(e0) and [w["eid"] for w in m.entities(i1)] == sorted(e1)
    new = m.observe(i0, "ep1", 6, det(k0, 6))
    assert new[0].startswith(i0 + "/ep1/") and new[0] not in e0 and [w["eid"] for w in m.entities(i0)] == new
    other = Map("shuffled", voxel=V, stride=1)
    with pytest.raises(ValueError):
        m.add_keyframe(kf("b0", 0, nid(RUN, "shuffled", "i0", "b0", 0, "sm"), np.eye(4), [plate(0, 1, 0, 1, 0)]))
    with pytest.raises(ValueError):
        other.add_keyframe(k0)
    assert m.rev == 2 and other.rev == 0


def test_occluded_tracks_predict_with_growing_uncertainty_and_reassociate():
    m = Map(ARM, voxel=V, stride=1, tick_s=0.1)
    k = kf("b0", 0, sub("b0", 0), np.eye(4), [plate(-5, 5, -5, 5, 10)])
    feed(m, k)
    inst, rng = k.instance, np.random.default_rng(1)
    at = lambda t, d=(1, 0, 0), x=None: [{"cls": "mover", "anchor": {"kid": k.kid, "offset": [1.0 * t * 0.1 if x is None else x, 0.01 * rng.standard_normal(), 5], "unc": 0.02},
                                         "desc": list(d), "extent": [0.3, 0.3, 0.3]}]
    eid = None
    for t in range(11):
        e = m.observe(inst, "ep0", t, at(t))
        eid = eid or e[0]
    assert len(m.tracks[inst]) == 1
    uncs = []
    for t in range(11, 21):
        m.observe(inst, "ep0", t, [])
        w = m.entity(eid)
        assert w["status"] == "prediction" and w["occluded_since"] == 11
        uncs.append(w["unc"])
    assert all(b > a for a, b in zip(uncs, uncs[1:])) and abs(w["xyz"][0] - 2.0) < 0.3
    m.observe_self(k.body, inst, 20, {"kid": k.kid, "offset": [3.0, 0, 5]}, unc=0.05, extent=[0.2, 0.2, 0.2])
    pr = m.predict(eid, (0.5, 1.0, 2.0), body=k.body)
    assert [p["unc"] for p in pr] == sorted(p["unc"] for p in pr) and pr[1]["contact"] > pr[2]["contact"] and pr[1]["contact"] > 0.3
    assert m.observe(inst, "ep0", 21, at(21)) == [eid] and m.entity(eid)["status"] == "measurement" and m.entity(eid)["occluded_since"] is None
    stranger = m.observe(inst, "ep0", 22, at(22, d=(0, 1, 0)) + at(22, x=-4.0))
    assert len(set(stranger)) == 2 and eid not in stranger


def test_learned_edge_scores_change_rankings_and_unsupported_edges_stay_unknown():
    m = Map(ARM, voxel=V, stride=1, reach=1)
    plates = {"S": plate(0, 4, 0, 4, 0.1), "B": plate(5, 9, 0, 4, 1.6), "C": plate(5, 9, 6, 10, 3.1), "G": plate(10, 14, 0, 10, 4.6), "E": plate(0, 4, 4, 8, 6.1)}
    A = sub("b0", 0)
    for i, (n, p) in enumerate(plates.items()):
        feed(m, kf("b0", i, A, look((7, -8 + i, 14), (7, 5, 0)), [p]))
    feed(m, kf("b0", 9, A, look((-8, 5, 14), (7, 5, 0)), [plates["S"]]))
    sc = m.scenes()[0]
    mid = {n: [(p[..., 0].min() + p[..., 0].max()) / 2, (p[..., 1].min() + p[..., 1].max()) / 2, p[0, 0, 2]] for n, p in plates.items()}
    sid = {n: m.surface_at(sc, x) for n, x in mid.items()}
    assert len(set(sid.values())) == 5
    n = 0
    for a, b, d, reps in (("S", "B", 10, 3), ("B", "G", 10, 3), ("S", "C", 12, 3), ("C", "G", 12, 3)):
        for _ in range(reps):
            n += 1
            feed(m, {"kind": "traversal", "id": nid(RUN, ARM, "i0", "b0", 100 + n, "t"), "start": m.anchor(sc, mid[a]), "end": m.anchor(sc, mid[b]),
                     "goal": m.anchor(sc, mid[b]), "ok": True, "tick": 100 + n, "tick_end": 100 + n + d, "chunk": None})
    p0 = m.path(m.anchor(sc, mid["S"]), sid["G"])
    assert [r["surfaces"] for r in p0["routes"]] == [[sid["S"], sid["B"], sid["G"]], [sid["S"], sid["C"], sid["G"]]]
    e = p0["routes"][0]["edges"][0]
    assert e["status"] == "evidence" and e["evidence"]["ok"] == 3 and e["dur"]["mean"] == 10 and 0 < e["p"]["mean"] < 1 and e["unc"] > 0
    r = p0["routes"][0]["p"]
    assert r["q10"] < r["q50"] < r["q90"]
    unk = [(u["from"], u["to"]) for u in p0["unknown"]]
    assert (sid["S"], sid["E"]) in unk and all(u["status"] == "unknown" for u in p0["unknown"])
    learned = {(sid["B"], sid["G"]): {"p": (1.0, 30.0), "version": "edge-model@7"}, (sid["C"], sid["G"]): {"p": (30.0, 1.0), "version": "edge-model@7"}}
    m.scorer = lambda f: learned.get((f["from"]["id"], f["to"]["id"]))
    p1 = m.path(m.anchor(sc, mid["S"]), sid["G"])
    assert [r["surfaces"] for r in p1["routes"]] == [[sid["S"], sid["C"], sid["G"]], [sid["S"], sid["B"], sid["G"]]]
    assert p1["routes"][0]["edges"][1]["status"] == "evidence+model" and p1["routes"][0]["versions"] == ["edge-model@7"]
    assert (sid["S"], sid["E"]) in [(u["from"], u["to"]) for u in p1["unknown"]]
    pe = m.path(m.anchor(sc, mid["S"]), sid["E"])
    assert pe["routes"] == [] and "unknown" in pe["status"] and "unreachable" not in str(pe) and (sid["S"], sid["E"]) in [(u["from"], u["to"]) for u in pe["unknown"]]
    m.scorer = None
    for i in range(6):
        feed(m, {"kind": "traversal", "id": nid(RUN, ARM, "i0", "b0", 200 + i, "t"), "start": m.anchor(sc, mid["B"]), "end": m.anchor(sc, mid["B"]),
                 "goal": m.anchor(sc, mid["G"]), "ok": False, "tick": 200 + i, "tick_end": 210 + i, "chunk": None})
    p2 = m.path(m.anchor(sc, mid["S"]), sid["G"])
    assert p2["routes"][0]["surfaces"][1] == sid["C"] and p2["routes"][1]["edges"][1]["evidence"]["fail"] == 6


def test_two_hundred_appends_are_incremental_and_a_retraction_still_equals_a_clean_replay():
    base, labels, fix, link, retract, A, B = scenario()
    G = sim(0.5, 1.5, (3, 4, 0.5))
    walk = [kf("b0", 90 + 5 * i, B, look((8 + 0.05 * i, -6, 10), (8 + 0.05 * i, 5, 0)),
               [plate(7 + 0.05 * i, 9 + 0.05 * i, -3 + i % 5, -1 + i % 5, 0.1 + 0.02 * (i % 3))], world=G) for i in range(200)]
    late = kf("b0", 333, B, look((12, -6, 10), (12, 5, 0)), [plate(11, 13, 11, 12, 0.1)], world=G)
    full, once = Map(ARM, voxel=V, stride=1), Map(ARM, voxel=V, stride=1)
    for x in base + labels + link:
        feed(full, x)
    full.summary(A)
    for x in walk + [late]:
        feed(full, x)
        full.summary(A)
    assert full.fusions["incremental"] >= 190 and full.fusions["full"] <= 8
    for x in base + labels + link + walk + [late]:
        feed(once, x)
    assert full.summary(A).digest() == once.summary(A).digest() and full.summary(A).kids == once.summary(A).kids
    n = full.fusions["full"]
    for x in (fix, retract):
        feed(full, x)
        full.summary(A)
    assert full.fusions["full"] == n + 2
    clean = Map(ARM, voxel=V, stride=1)
    for x in base + labels + walk + [late, fix]:
        feed(clean, x)
    assert full.scenes() == clean.scenes() == [A, B]
    assert all(full.summary(s).digest() == clean.summary(s).digest() for s in (A, B)) and resolved(full) == resolved(clean)


def test_voxel_size_comes_from_cross_view_agreement_or_an_injected_scale(tmp_path):
    A = sub("b0", 0)
    k0 = kf("b0", 0, A, look((2, -6, 10), (2, 2, 0)), [plate(0, 4, 0, 4, 0.0, step=0.05)])
    k1 = kf("b0", 10, A, look((-6, 2, 10), (2, 2, 0)), [plate(0, 4, 0, 4, 0.3, step=0.05)])
    one = Map(ARM, stride=1)
    feed(one, k0)
    assert one.summary(A).prov["voxel_source"].startswith("single-view") and abs(one.summary(A).v - 0.05) < 1e-6
    m = Map(ARM, stride=1)
    feed(m, k0), feed(m, k1)
    s = m.summary(A)
    assert abs(s.v - 0.3) < 0.01 and s.prov["voxel_source"].startswith("cross-view agreement") and s.prov["first"] == [k0.kid, k1.kid]
    m.save(tmp_path / "m")
    assert Map.load(tmp_path / "m").summary(A).v == s.v and "cross-view" in (tmp_path / "m" / "state.json").read_text()
    b = Map(ARM, stride=1, sizer=lambda P, N, up, prm: (0.7, {"voxel_source": "backend scale"}))
    feed(b, k0), feed(b, k1)
    assert b.summary(A).v == 0.7 and b.summary(A).prov["voxel_source"] == "backend scale"


def test_live_queries_serve_the_last_segmentation_while_one_refresh_runs_and_swaps_atomically(monkeypatch):
    base, labels, fix, link, retract, A, B = scenario()
    G = sim(0.5, 1.5, (3, 4, 0.5))
    walk = [kf("b0", 90 + 5 * i, B, look((8 + 0.5 * i, -6, 10), (8 + 0.5 * i, 5, 0)), [plate(7 + 0.5 * i, 9 + 0.5 * i, -4, -1, 0.1)], world=G) for i in range(6)]
    m, body = Map(ARM, voxel=V, stride=1, live=True), base[0].body
    for x in base + labels + link:
        feed(m, x)
    old = m.seg(A)
    assert m.where(body)["segmentation"]["stale"] is False
    started, gate, real = threading.Event(), threading.Event(), map3d.surfaces_of

    def slow(s):
        started.set()
        gate.wait(10)
        return real(s)
    monkeypatch.setattr(map3d, "surfaces_of", slow)
    feed(m, walk[0])
    w = m.where(body)
    assert w["segmentation"] == {"revision": old.rev, "stale": True, "keyframes_behind": 1, "revisions_behind": 1} and m._seg[A] is old
    assert started.wait(5) and m.worker.is_alive()
    for x in walk[1:]:
        t = time.perf_counter()
        feed(m, x)
        assert time.perf_counter() - t < 0.5
    assert m.refresh() is None and m.worker.is_alive()
    snap, w = m.render(A, body=body), m.where(body)
    assert m._seg[A] is old and old.s._s is not None and snap["revision"] == old.rev and snap["segmentation"]["stale"]
    pl = m.places()[0]
    assert w["segmentation"]["keyframes_behind"] == len(walk) and pl["surface_now"] is not None and pl["surface_now"] in old.s.sid
    gate.set()
    m.worker.join(10)
    new = m._seg[A]
    assert new is not old and new.rev == old.rev + 1 and new.s._s is not None
    fresh = Map(ARM, voxel=V, stride=1)
    for x in base + labels + link + walk[:1]:
        feed(fresh, x)
    assert new.s.digest() == fresh.summary(A).digest()
    assert m.where(body)["segmentation"]["keyframes_behind"] == len(walk) - 1
    monkeypatch.setattr(map3d, "surfaces_of", real)
    m.refresh(wait=True)
    for x in walk[1:]:
        feed(fresh, x)
    assert m.where(body)["segmentation"]["stale"] is False and m._seg[A].s.digest() == fresh.summary(A).digest()
