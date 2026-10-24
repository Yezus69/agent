import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from couch.agent import atlas_view as av
from couch.agent.map3d import Map, nid
from couch.agent.player import Notebook, Player, schema
from couch.tests.test_map3d import ARM, RUN, V, bridge, feed, px, scenario

GLOBAL = {"xyz", "T", "S_ab", "R", "origin", "elev", "scene"}
BUTTONS = ("A", "B", "Z")


def keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from keys(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from keys(v)


def local(g):
    json.dumps(g)
    assert not GLOBAL & set(keys(g)), GLOBAL & set(keys(g))
    return g


def world(tmp_path, events=None):
    base, labels, fix, link, retract, A, B = scenario()
    cv2.imwrite(str(tmp_path / "k0.png"), np.full((240, 320, 3), (30, 30, 200), np.uint8))
    base[0] = replace(base[0], frame_ref=str(tmp_path / "k0.png"))
    m = Map(ARM, voxel=V, stride=1, tick_s=0.1)
    for x in base + labels + (link if events is None else events(link, retract)):
        feed(m, x)
    body, ledge = base[0].body, labels[0]["anchor"]
    m.observe_self(body, base[0].instance, 75, ledge, unc=0.05)
    feed(m, {"kind": "outcome", "id": nid(RUN, ARM, "i0", "b0", 76, "o1"), "outcome": "attempt", "anchor": ledge, "tick": 76, "chunk": None, "exposure": 1.0, "censored": False})
    start = {"kid": base[0].kid, "offset": [0.0, 0.0, 9.0]}
    feed(m, {"kind": "traversal", "id": nid(RUN, ARM, "i0", "b0", 30, "t0"), "start": start, "end": start, "goal": ledge, "ok": False, "tick": 30, "tick_end": 40})
    return m, body, base, labels, link, A, B


def ids(v):
    return {n["map"]: k for k, n in v["legend"]["nodes"].items()}


def test_the_graph_has_one_card_per_patch_and_place_typed_edges_and_a_lookup_that_round_trips(tmp_path):
    m, body, base, labels, link, A, B = world(tmp_path)
    pid = labels[0]["pid"]
    v = av.graph(m, body=body)
    N, L = ids(v), v["legend"]
    assert set(N) == {A, B, pid} and len(L["nodes"]) == 3
    a, b, p = L["nodes"][N[A]], L["nodes"][N[B]], L["nodes"][N[pid]]
    assert (a["kind"], b["kind"], p["kind"], p["name"], p["parent"]) == ("patch", "patch", "place", "ledge", N[B])
    assert (a["visits"], a["attempts"], a["harm"], a["last"]) == (1, 1, 0, 10)
    assert (b["visits"], b["harm"], b["exposure"], b["outcomes"]) == (1, 1, 2.0, {"fall": 1, "attempt": 1})
    assert (p["visits"], p["attempts"], p["harm"], p["since"], p["here"]) == (1, 1, 0, 81 - 75, {body: 1.0}) and not a["here"]
    E = {(e["type"], e.get("from"), e.get("to")): e for e in L["edges"].values()}
    walked, ledge, never = E[("traversal", N[A], N[B])], E[("traversal", N[B], N[pid])], E[("traversal", N[A], N[pid])]
    assert (walked["count"], walked["time"], ledge["count"], ledge["time"], never["count"], never["fail"]) == (1, 60.0, 1, 15.0, 0, 1)
    al = E[("alignment", N[A], N[B])]
    assert al["map"] == link[0]["id"] and al["status"] == "verified" and al["unc"] == 0.05 and al["style"] != walked["style"] != never["style"]
    front = [e for e in L["edges"].values() if e["type"] == "unexplored"]
    assert front and all(e["from"] in L["nodes"] and e["id"] in L["nodes"][e["from"]]["stubs"] for e in front)
    rgb = v["rgb"]
    assert tuple(rgb[al["box"][1], al["box"][0]]) == av.ALIGN and tuple(rgb[walked["box"][1], walked["box"][0]]) == av.WALK and tuple(rgb[never["box"][1], never["box"][0]]) == av.NEVER
    for k, n in L["nodes"].items():
        x0, y0, x1, y1 = n["box"]
        assert av.under(v, ((x0 + x1) // 2, (y0 + y1) // 2 + 30)) == k and L["nodes"][k]["map"] in (A, B, pid)
    for k, e in L["edges"].items():
        x0, y0, x1, y1 = e["box"]
        assert av.under(v, ((x0 + x1) // 2, (y0 + y1) // 2)) == k
    assert av.under(v, (1, 1)) is None and av.under(v, (10 ** 5, 0)) is None
    x0, y0, x1, y1 = a["box"]
    assert np.abs(rgb[y0 + 60, x0 + 40].astype(int) - (200, 30, 30)).max() <= 2 and tuple(rgb[b["box"][1] + 60, b["box"][0] + 40]) == (64, 64, 70)
    text = av.brief(v)
    assert f"{walked['id']} {N[A]} -> {N[B]}: walked 1x" in text and f"{al['id']} {N[A]} ~ {N[B]}: verified alignment" in text and "not a way to walk" in text
    feed(m, {"kind": "relocalised", "body": body, "tick": 90, "submap": A, "T": np.eye(4), "hypotheses": [{"submap": A, "score": 0.6}, {"submap": B, "score": 0.2}]})
    assert av.graph(m, body=body)["legend"]["here"][body] == {N[A]: pytest.approx(0.75), N[B]: pytest.approx(0.25)}
    pending, _, _, _, _, _, _ = world(tmp_path, lambda link, retract: link[:1])
    assert [e["status"] for e in av.graph(pending)["legend"]["edges"].values() if e["type"] == "alignment"] == ["candidate"]
    gone, _, _, _, _, _, _ = world(tmp_path, lambda link, retract: link + [retract])
    assert not [e for e in av.graph(gone)["legend"]["edges"].values() if e["type"] == "alignment"]


def test_place_frontier_and_route_answers_are_keyframe_anchors_never_global_coordinates(tmp_path):
    m, body, base, labels, link, A, B = world(tmp_path)
    pid, kb = labels[0]["pid"], base[3].kid
    v = av.graph(m, body=body)
    N = ids(v)
    g = local(av.goal(m, v, {"kind": "place", "id": N[pid]}, body=body))
    surf = next(p for p in m.places() if p["pid"] == pid)["surface_now"]
    assert (g["patch"], g["keyframe"], g["surface"], g["node"]) == (B, kb, surf, N[pid]) and np.allclose(g["offset"], labels[0]["anchor"]["offset"])
    assert g["revision"] == m.rev and g["route"]["status"] == "already there"
    h = local(av.goal(m, v, {"kind": "place", "id": N[A]}, body=body))
    assert (h["patch"], h["keyframe"], h["offset"], h["surface"]) == (A, base[0].kid, [0.0, 0.0, 0.0], None) and "camera" in h["source"]
    assert h["route"]["nodes"] == [] and "no observed route" in h["route"]["status"]
    fid = next(k for k, e in v["legend"]["edges"].items() if e["type"] == "unexplored")
    f = local(av.goal(m, v, {"kind": "frontier", "id": fid}, body=body))
    assert f["anchor"] == {"kid": v["_front"][fid]["anchor"]["kid"], "offset": v["_front"][fid]["anchor"]["offset"]} and f["surface"] == v["_front"][fid]["surface"]
    assert f["node"] == v["legend"]["edges"][fid]["from"] and f["edge"] == fid and m.resolve(f["anchor"])["surface"] == f["surface"]
    r = local(av.route(v, N[A], N[pid]))
    assert r["nodes"] == [N[A], N[B], N[pid]] and r["time"] == 75.0
    h1, h2 = r["hops"]
    assert (m.graph()["kf"][h1["exit"]["kid"]]["submap"], m.graph()["kf"][h1["entry"]["kid"]]["submap"]) == (A, B)
    assert h2["entry"]["kid"] == kb and np.allclose(h2["entry"]["offset"], labels[0]["anchor"]["offset"])
    assert "no observed route" in av.route(v, N[pid], N[A])["status"]
    for bad in ({"kind": "place", "id": "N99"}, {"kind": "frontier", "id": "F99"}, {"kind": "teleport", "id": N[A]}):
        assert "error" in local(av.goal(m, v, bad, body=body))
    ap = av.approach(m, v, N[pid], n=4)
    assert [r["kids"] for r in ap["rows"]] == [[base[0].kid, base[1].kid, base[3].kid, base[4].kid]] and ap["rows"][0]["arrival"] == 75 and ap["rgb"] is not None
    assert [r["kids"] for r in av.approach(m, v, N[B], n=4)["rows"]] == [[base[0].kid, base[1].kid]] and av.approach(m, v, N[A])["rgb"] is None


def test_a_click_on_a_panel_resolves_through_map3d_click_and_an_ambiguous_column_returns_its_layers():
    m, A = bridge()
    v = av.graph(m)
    p = av.panel(m, v, "N1", size=200)
    assert v["panels"][p["id"]] is p and p["snap"]["surface"].shape == (p["map"][3] - 0, p["map"][2]) and p["rgb"].shape[0] == p["map"][1] + max(p["map"][3], p["view"][3])
    lx, ly = px(p["snap"], (10, 10, 0))
    P = (p["map"][0] + lx, p["map"][1] + ly)
    amb = local(av.goal(m, v, {"kind": "click", "id": p["id"], "px": P}))
    assert amb["error"] == "ambiguous" and [s["layer"] for s in amb["surfaces"]] == [0, 1] and abs(amb["surfaces"][0]["height"] - 3.0) < V
    high, low = amb["surfaces"][0]["surface"], amb["surfaces"][1]["surface"]
    g = local(av.goal(m, v, {"kind": "click", "id": p["id"], "px": P, "surface": low}))
    direct = m.click(p["snap"], (lx, ly), surface=low)
    assert g["anchor"] == {"kid": direct["anchor"]["kid"], "offset": direct["anchor"]["offset"]} and g["surface"] == low and g["patch"] == A and g["node"] == "N1"
    assert np.allclose(m.resolve(g["anchor"])["xyz"][:2], (10, 10), atol=V) and abs(m.resolve(g["anchor"])["xyz"][2] - 0.1) < V
    H, W = p["rgb"].shape[:2]
    r = av.goal(m, v, {"kind": "click", "id": p["id"], "rel": [P[0] * 1000 / W, P[1] * 1000 / H], "surface": high})
    assert r["surface"] == high and abs(m.resolve(r["anchor"])["xyz"][2] - 3.1) < V
    vx, vy, vw, vh = p["view"]
    s = local(av.goal(m, v, {"kind": "click", "id": p["id"], "px": (vx + vw // 2, vy + vh // 2)}))
    assert s["keyframe"] == p["kid"] and s["source"] == "view click" and m.resolve(s["anchor"]) is not None
    assert "outside" in av.goal(m, v, {"kind": "click", "id": p["id"], "px": (vx - 4, 2)})["error"]


def test_entity_and_relation_answers_use_the_tracked_anchor(tmp_path):
    m, body, base, labels, link, A, B = world(tmp_path)
    inst, det = base[0].instance, {"kid": base[0].kid, "offset": [0.2, 0.0, 9.0], "unc": 0.05}
    eid = m.observe(inst, "ep0", 80, [{"cls": "mover", "anchor": det, "desc": [1, 0, 0]}])[0]
    v = av.graph(m, body=body)
    E = next(k for k, e in v["legend"]["entities"].items() if e["map"] == eid)
    e = local(av.goal(m, v, {"kind": "entity", "id": E}, body=body))
    assert (e["entity"], e["keyframe"], e["offset"], e["patch"], e["relation"], e["status"]) == (eid, base[0].kid, det["offset"], A, None, "measurement")
    r = local(av.goal(m, v, {"kind": "relation", "id": E, "relation": "on_top"}, body=body))
    assert r["relation"] == "on_top" and r["entity"] == eid
    assert "relation must be" in av.goal(m, v, {"kind": "relation", "id": E, "relation": "under"})["error"]
    assert av.goal(m, v, {"kind": "entity", "id": "E9"})["error"] == "unknown entity"
    assert f"{E} tracked mover" in av.brief(v)


def test_the_thinker_gets_the_atlas_and_its_map_answers_while_old_kinds_stay(tmp_path):
    m, body, base, labels, link, A, B = world(tmp_path)
    old, new = schema(BUTTONS), schema(BUTTONS, atlas=True)
    act, act2 = old["properties"]["action"], new["properties"]["action"]
    assert act["properties"]["kind"]["enum"] == ["go", "program", "edge"] and "id" not in act["properties"]
    assert act2["properties"]["kind"]["enum"] == ["go", "program", "edge"] + list(av.KINDS) and {"id", "surface", "relation"} <= set(act2["required"])
    assert "TRAVERSALS" in av.PLAY and "ALIGNMENTS" in av.PLAY and "traversals" in av.COACH and "alignments" in av.COACH and "never a way to walk" in av.COACH
    atlas = av.Atlas(m, [body], live=False)
    pl = Player(None, "brief", 1, BUTTONS, [9, 2, 2, 2], Notebook(tmp_path / "nb"), atlas=atlas)
    assert pl.schema == new
    pics, text = atlas.show(0, 100)
    assert len(pics) == 3 and pics[0] is atlas.views[0]["rgb"] and "ATLAS revision" in text and av.PLAY in text and "Panels shown: P1." in text
    N = ids(atlas.views[0])
    base_act = {"x": 0, "y": 0, "use": [], "edge": "none", "then": [], "program": [], "cycles": 1, "surface": None, "relation": None}
    ans = lambda **k: {"worked": "yes", "where": "", "action": base_act | k, "intents": ["the ledge"], "expect": "", "note": "", "keep_frame": False}
    out = pl.decide(0, 100, 101, None, ans(kind="place", id=N[labels[0]["pid"]]))
    assert out[0] == "atlas" and out[1]["patch"] == B and out[2] == ["the ledge"] and local(out[1])
    assert pl.decide(0, 102, 103, None, ans(kind="frontier", id="F99")) is None and "could not be used: unknown id F99" in pl.outcome[0]
    go = pl.decide(0, 104, 105, None, ans(kind="go", x=10, y=20, id=None))
    assert go[0] == "goal" and go[1:3] == (10, 20)
    spec = importlib.util.spec_from_file_location("route", Path(__file__).resolve().parents[2] / "scripts" / "route.py")
    route = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(route)
    coach = route.shape(2, 4, atlas=True)["properties"]["bodies"]["items"]
    assert {"map", "relation"} <= set(coach["required"]) and "map" not in route.shape(2, 4)["properties"]["bodies"]["items"]["properties"]
    got, why = route.coaching({"bodies": [{"env": 0, "map": N[A], "relation": None, "note": "go back"}, {"env": 1, "map": "N99", "relation": None, "note": ""}]}, [], {}, [], 2,
                              atlas=(m, atlas.views[0]))
    assert got["0"]["goal"]["atlas"]["patch"] == A and local(got["0"]) and why == ["1: map N99: unknown id N99"]
