import json
import sys
from pathlib import Path

import numpy as np

from couch.agent.chain import AVATAR, ChainPointer, contact, load
from couch.tests.test_chain import BUTTONS, FACTORS, STEP, FakeNet, FakeProposer, FakeWords, Sim, entry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import route


def chain(tmp):
    wps = [{"id": "w0", "phrase": "the base of the tall post", "variants": [], "expect": "a short hop", "program": STEP, "cycles": 1, "timeout_s": 60, "entity": 2, "on": "side"},
           {"id": "w1", "phrase": "the red door", "variants": [], "expect": "at the door", "program": None, "cycles": 1, "timeout_s": 60, "entity": 3, "on": "near"},
           {"id": "w2", "phrase": "the top of the tall post", "variants": [], "expect": "post sinks", "program": STEP, "cycles": 1, "timeout_s": 60, "entity": 2, "on": "top"}]
    p = tmp / "chain.json"
    p.write_text(json.dumps({"objective": "test", "waypoints": wps, "entities": [{"id": 1, "phrase": "small man", "kind": "avatar"}, {"id": 2, "phrase": "tall post", "kind": "object"}, {"id": 3, "phrase": "red door", "kind": "object"}]}))
    return p


def slot(eid, x, y, w, h, vis=1.0, cls=3):
    return [eid, cls, x, y, w, h, 0, 0, 10, 0.9, vis]


def ent(n, *rows):
    e = np.zeros((n, 8, 11), np.float32)
    for k, r in enumerate(rows):
        e[:, k] = r
    return e


POST = slot(2, 100, 120, 20, 40)
FAR = slot(AVATAR, 200, 200, 12, 24, cls=1)


def make(tmp, n=1, luna=None):
    ptr = ChainPointer(chain(tmp), n, FakeProposer(n), (240, 320), words=FakeWords(), seed=3, log=tmp, mode="student", student=FakeNet(), buttons=BUTTONS, factors=FACTORS)
    ptr.luna = luna
    return ptr


def go(ptr, sim, t0, t1, e):
    outs = []
    for t in range(t0, t1):
        ptr.offer(sim.frame())
        ptr.tok3, ptr.foot3 = sim.tok3, sim.foot3
        outs.append(ptr(t, np.ones(sim.n, bool)))
    return outs


def enter(tmp, **kw):
    ptr, sim = make(tmp, **kw), Sim(kw.get("n", 1))
    sim.push(0, entry())
    go(ptr, sim, 0, 120, None)
    assert ptr.inside[0] and ptr.k[0] == 0
    return ptr, sim


def test_load_keeps_entity_and_on_and_drops_bad_ones(tmp_path):
    p = chain(tmp_path)
    c = json.loads(p.read_text())
    c["waypoints"][1] |= {"entity": 1, "on": "inside"}
    p.write_text(json.dumps(c))
    _, wps, _ = load(p, BUTTONS, FACTORS)
    assert [(w["entity"], w["on"]) for w in wps] == [(2, "side"), (None, "near"), (2, "top")]
    for w, c0 in zip(wps, c["waypoints"]):
        last = next((q["buttons"] for q in reversed(c0.get("program") or []) if q.get("buttons")), [])
        assert w["strike"] == list(c0.get("strike") or last)


def test_an_entity_waypoint_is_a_place_for_the_chain_and_only_the_judge_advances_it(tmp_path):
    ptr, sim = enter(tmp_path)
    ptr.net.done = 10.0
    outs = go(ptr, sim, 120, 160, ent(1, FAR, POST))
    goals = [o[0] for o in outs if o[0] is not None and o[0][0] == "goal"]
    assert goals and all(g[1:3] == (3 * 16 + 8.0, 5 * 16 + 8.0) and g[6] == ["the base of the tall post"] for g in goals)
    assert ptr.k[0] == 0 and not ptr.counts["entity_goals"] and not any(o[0] is not None and o[0][0] == "program" and len(o[0][1]) == len(ptr.wps[0]["pads"]) for o in outs)
    ptr.reached(0, 0)
    assert ptr.k[0] == 1


def test_contact_geometry():
    b = np.array([100.0, 120.0, 20.0, 40.0])
    assert contact(np.array([117.0, 128, 12, 24]), None, True, b, "side")[0]
    assert not contact(np.array([125.0, 128, 12, 24]), None, True, b, "side")[0]
    assert contact(np.array([125.0, 128, 12, 24]), None, True, b, "near")[0]
    assert not contact(np.array([117.0, 160, 12, 24]), None, True, b, "side")[0]
    assert all(type(contact(np.float32([117.0, 128, 12, 24]), np.float32([117.0, 140.0]), True, b.astype(np.float32), on)[1]) is float for on in ("side", "near"))
    assert not contact(np.array([117.0, 128, 12, 24]), np.array([117.0, 175.0]), True, b, "near")[0]
    assert contact(None, np.array([100.0, 105.0]), True, b, "top")[0]
    assert not contact(None, np.array([100.0, 135.0]), True, b, "top")[0]
    assert not contact(None, np.array([100.0, 105.0]), False, b, "top")[0]


def test_route_entities_schema_and_sanitizer():
    s = route.shape(3)
    assert "entities" in s["required"] and {"entity", "on"} <= set(s["properties"]["waypoints"]["items"]["required"])
    ans = {"entities": [{"id": 4, "phrase": "small man", "kind": "avatar"}, {"id": 1, "phrase": "tall post", "kind": "object"}, {"id": 7, "phrase": "red door", "kind": "object"},
                        {"id": 7, "phrase": "blue ball", "kind": "enemy"}, {"id": 9, "phrase": "", "kind": "pickup"}],
           "waypoints": [{"id": "a", "entity": 1, "on": "top"}, {"id": "b", "entity": 4, "on": "side"}, {"id": "c", "entity": 7, "on": "bogus"}, {"id": "d", "entity": None, "on": "top"}]}
    ents, wps, _ = route.entities(ans)
    assert ents == [{"id": 1, "phrase": "small man", "kind": "avatar"}, {"id": 2, "phrase": "tall post", "kind": "object"}, {"id": 7, "phrase": "red door", "kind": "object"}, {"id": 8, "phrase": "blue ball", "kind": "enemy"}]
    assert [(w["entity"], w["on"]) for w in wps] == [(2, "top"), (None, None), (7, "near"), (None, None)]
