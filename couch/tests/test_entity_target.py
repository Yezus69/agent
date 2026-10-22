import json
import sys
from pathlib import Path

import numpy as np

from couch.agent.chain import AVATAR, ChainPointer, aim, contact, load
from couch.tests.test_chain import BUTTONS, FACTORS, STEP, FakeNet, FakeProposer, FakeWords, Sim, entry, log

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


class Luna:
    def __init__(self):
        self.asks = []

    def ask(self, kind, mid, i, t, *a, **kw):
        self.asks.append((kind, mid))
        return True

    def verdicts(self, kinds):
        return []


def make(tmp, n=1, luna=None):
    ptr = ChainPointer(chain(tmp), n, FakeProposer(n), (240, 320), words=FakeWords(), seed=3, log=tmp, mode="student", student=FakeNet(), buttons=BUTTONS, factors=FACTORS)
    ptr.luna = luna
    return ptr


def go(ptr, sim, t0, t1, e):
    outs = []
    for t in range(t0, t1):
        ptr.offer(sim.frame())
        ptr.tok3, ptr.foot3 = sim.tok3, sim.foot3
        outs.append(ptr.step(t, np.ones(sim.n, bool), e(t) if callable(e) else e))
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
    _, wps, _, _ = load(p, BUTTONS, FACTORS)
    assert [(w["entity"], w["on"]) for w in wps] == [(2, "side"), (None, "near"), (2, "top")]
    for w, c0 in zip(wps, c["waypoints"]):
        last = next((q["buttons"] for q in reversed(c0.get("program") or []) if q.get("buttons")), [])
        assert w["strike"] == list(c0.get("strike") or last)


def test_tracked_entity_replaces_student_goal_and_untracked_falls_back(tmp_path):
    ptr, sim = enter(tmp_path)
    outs = go(ptr, sim, 120, 140, ent(1, FAR, POST))
    goals = [o[0] for o in outs if o[0] is not None and o[0][0] == "goal"]
    assert goals and all(g[1:3] == (100.0, 140.0) and g[5] is True and g[6] == ["the base of the tall post"] for g in goals)
    assert ptr.counts["entity_goals"] == len(goals) and ptr.k[0] == 0
    outs = go(ptr, sim, 140, 160, ent(1, FAR, slot(2, 100, 120, 20, 40, vis=0.0)))
    goals = [o[0] for o in outs if o[0] is not None and o[0][0] == "goal"]
    assert goals and goals[-1][1:3] == (3 * 16 + 8.0, 5 * 16 + 8.0)


def test_side_contact_three_ticks_fires_program_without_advancing(tmp_path):
    ptr, sim = enter(tmp_path)
    touch = ent(1, slot(AVATAR, 117, 128, 12, 24, cls=1), POST)
    flick = lambda t: ent(1, FAR, POST) if t % 3 == 2 else touch
    go(ptr, sim, 120, 135, flick)
    assert ptr.k[0] == 0 and ptr.counts["entity_seen"] >= 15
    outs = go(ptr, sim, 135, 138, touch)
    assert ptr.k[0] == 0 and outs[-1][0][0] == "program" and len(outs[-1][0][1]) == 5 and ptr.counts["standing"] == 1
    r = [x for x in log(tmp_path) if x["kind"] == "entity_arrive"]
    assert len(r) == 1 and r[0]["wp"] == "w0" and r[0]["on"] == "side" and r[0]["px"] <= 2


def test_near_waypoint_asks_luna_then_on_top_needs_grounded_feet_in_top_band(tmp_path):
    luna = Luna()
    ptr, sim = enter(tmp_path, luna=luna)
    ptr.frames = np.zeros((1, 240, 320, 3), np.uint8)
    ptr.advance(0, "test")
    door = slot(3, 60, 100, 30, 50)
    go(ptr, sim, 120, 123, ent(1, slot(AVATAR, 90, 110, 12, 24, cls=1), door))
    assert ptr.k[0] == 1 and luna.asks and luna.asks[-1][0] == "arrive" and ptr.confirm[0][0] == 1
    del ptr.confirm[0]
    ptr.luna = None
    go(ptr, sim, 123, 126, ent(1, slot(AVATAR, 90, 110, 12, 24, cls=1), door))
    assert ptr.k[0] == 2
    on = ent(1, slot(AVATAR, 102, 92, 12, 24, cls=1), POST)
    assert aim(POST[2:6], "top") == (100.0, 108.0)
    sim.foot3[..., 3] = 0.0
    go(ptr, sim, 126, 140, on)
    assert ptr.k[0] == 2
    sim.foot3[..., 3] = 1.0
    outs = go(ptr, sim, 140, 143, on)
    assert ptr.k[0] == 2 and outs[-1][0][0] == "program"


class Said(Luna):
    def __init__(self, yes):
        super().__init__()
        self.yes, self.out = yes, []

    def ask(self, kind, mid, i, t, *a, **kw):
        self.asks.append((kind, mid))
        self.out.append((mid, kind, self.yes))
        return True

    def verdicts(self, kinds):
        out, self.out = [v for v in self.out if v[1] in kinds], [v for v in self.out if v[1] not in kinds]
        return out


def test_a_program_waypoint_advances_only_on_a_judged_effect_and_fires_once_per_judgment(tmp_path):
    for yes, k in ((False, 0), (True, 1)):
        (tmp_path / str(yes)).mkdir()
        luna = Said(yes)
        ptr, sim = enter(tmp_path / str(yes), luna=luna)
        ptr.frames = np.zeros((1, 240, 320, 3), np.uint8)
        touch = ent(1, slot(AVATAR, 117, 128, 12, 24, cls=1), POST)
        outs = go(ptr, sim, 120, 160, touch)
        fired = [t for t, o in zip(range(120, 160), outs) if o[0] is not None and o[0][0] == "program"]
        assert fired and ptr.k[0] == k and [a[0] for a in luna.asks] == ["effect"] * len([a for a in luna.asks])
        assert len(fired) == (1 if yes else len(luna.asks) + (ptr.fx[0] is not None)) and all(b - a >= 30 for a, b in zip(fired, fired[1:]))
        adv = [r for r in log(tmp_path / str(yes)) if r["kind"] == "advance"]
        assert [r["why"] for r in adv] == ["effect"] * yes


def test_engaged_brakes_on_target_distance_not_on_top(tmp_path):
    ptr, sim = enter(tmp_path)
    go(ptr, sim, 120, 121, ent(1, slot(AVATAR, 130, 130, 12, 24, cls=1), POST))
    assert ptr.engaged()[0] and ptr.nearby()[0] and 13 < ptr.egap[0] < 15
    go(ptr, sim, 121, 122, ent(1, FAR, POST))
    assert not ptr.engaged()[0]
    ptr.advance(0, "t")
    ptr.advance(0, "t")
    go(ptr, sim, 122, 123, ent(1, slot(AVATAR, 100, 80, 12, 24, cls=1), POST))
    assert ptr.k[0] == 2 and not ptr.engaged()[0]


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
    ents, wps = route.entities(ans)
    assert ents == [{"id": 1, "phrase": "small man", "kind": "avatar"}, {"id": 2, "phrase": "tall post", "kind": "object"}, {"id": 7, "phrase": "red door", "kind": "object"}, {"id": 8, "phrase": "blue ball", "kind": "enemy"}]
    assert [(w["entity"], w["on"]) for w in wps] == [(2, "top"), (None, None), (7, "near"), (None, None)]
