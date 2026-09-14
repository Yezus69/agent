from types import SimpleNamespace

import numpy as np

from couch.configs import load
from couch.memory.replay import LEDGER_KIND, REQUEST_KIND, VERIFY_REASON, Table
from couch.perception.hud import HudSource
from couch.verifier.confirm import Verifier
from couch.verifier.typed import COUNTER, MENU, NODE, PLACE, STATE, TEACHER

CFG = load("sm64")
HZ = CFG["runtime"]["tick_hz"]


class Ledger:
    def __init__(self):
        self.rows = []

    def _row(self, **r):
        self.rows.append(r)
        return r

    def completion(self, t, inst, schema_id, args, success, confirmation, soft, paid, node, text, e_g, pre_region=()):
        return self._row(
            kind="completion",
            t=t,
            instance=inst,
            schema_id=schema_id,
            args=tuple(args),
            success=success,
            confirmation=confirmation,
            soft=soft,
            paid=paid,
            node=node,
            text=text,
            pre_region=np.asarray(pre_region),
        )

    def crossing(self, t, inst, from_node, to_node, pre_region):
        return self._row(
            kind="crossing", t=t, instance=inst, from_node=from_node, to_node=to_node, pre_region=pre_region
        )

    def root_event(self, t_inc, elem, elem_name, before, after, confirmation, node):
        return self._row(
            kind="root_event", t=t_inc, elem=elem, elem_name=elem_name, before=before, after=after, node=node
        )

    def life_lost(self, t, node, provisional):
        return self._row(kind="life_lost", t=t, node=node, provisional=provisional)

    def clear_life_lost(self, t):
        return self._row(kind="life_lost_cleared", t=t)

    def completions_since(self, schema_id, args, t_from):
        return sum(
            r["kind"] == "completion" and r["schema_id"] == schema_id and r["args"] == tuple(args) and r["t"] >= t_from
            for r in self.rows
        )

    def of(self, kind):
        return [r for r in self.rows if r["kind"] == kind]


def inst(iid, st, schema_id=7, hops_at_start=3, **s):
    success = dict(type=st, elem=None, elem_name="", k=None, node=None, evidence="Mario is inside")
    success.update(s)
    return SimpleNamespace(
        instance_id=iid,
        schema_id=schema_id,
        text="enter the castle",
        e_g=np.zeros(256, np.float32),
        success=success,
        hops_at_start=hops_at_start,
        n_attempts=0,
        encoder_inputs=np.zeros(945, np.float32),
    )


def make(tmp_path, draw=0.0, **kw):
    hud = HudSource(CFG["perception"]["hud"]["source"], HZ)
    hud.schema([dict(name="stars", type="counter"), dict(name="lives", type="counter")])
    tracker = SimpleNamespace(area_hist=np.zeros((6, 50), np.float32), changed=np.zeros(6, np.uint8))
    req, lw = Table.open(tmp_path, "requests", "w"), Table.open(tmp_path, "verify_labels", "w")
    led = Ledger()
    v = Verifier(
        CFG,
        HZ,
        led,
        hud,
        tracker,
        req,
        Table.open(tmp_path, "verify_labels", "r"),
        SimpleNamespace(random=lambda: draw),
        **kw,
    )
    return v, led, hud, tracker, req, lw


def run(v, i, ts, cur, hops, new_node=0, nocontrol=0, ctrl=1.0, psi=0.0, teacher_on=True, f_window=None):
    evs = [v.check(i, t, cur, new_node, nocontrol, ctrl, psi, hops, teacher_on, f_window) for t in ts]
    return [e for e in evs if e is not None]


def test_next_valid_damage_label_corrects_only_covered_provisional_deaths(tmp_path):
    from couch.memory.ledger import Ledger as EventLedger

    v, _, _, _, _, _ = make(tmp_path)
    v.ledger = ledger = EventLedger(Table.open(tmp_path, "ledger", "w"), HZ)
    for t in (100, 300, 500):
        v.life_lost(t, 2, False, True, False)
    v.life_lost(700, 2, True, False, False)

    def label(t, damage):
        return dict(t_start=t - 10, t_end=t + 10, damage=damage, query_t=800)

    rows = [label(50, 0), label(100, 0), label(300, 2), label(500, -1), label(700, 0)]
    assert [e["t"] for e in v.damage_labels(rows)] == [100]
    assert [e["t"] for e in v.provisional_due(800)] == [300, 500]
    assert [e["t"] for e in v.damage_labels([label(300, 0), label(500, 1)])] == [500]
    assert [e["t"] for e in ledger.events("life_lost")] == [300, 700]
    assert v.damage_labels(rows) == [] and len(ledger.events("life_lost_cleared")) == 2


def answer(lw, instance, before_t, after_t, ans, t):
    lw.append(instance=instance, before_t=before_t, after_t=after_t, answer=ans, query_t=t)


def test_root_verify_requires_yes_and_rearms_after_no(tmp_path):
    v, led, _, _, _, lw = make(tmp_path)
    for iid, before, after, ans in [
        (1, 0, 20, 1),
        (-1, 0, 10, 1),
        (-1, 0, 20, 2),
        (-1, 0, 30, 1),
        (-1, 0, 40, 1),
        (-1, 0, 50, 2),
        (-1, 0, 60, 1),
    ]:
        answer(lw, iid, before, after, ans, after + 10)
    events = v.root_verify(lw.rows, lambda t: t // 10)
    assert [(r["t"], r["node"]) for r in events] == [(30, 3)]
    assert v.root_verify(lw.rows, lambda t: t // 10) == []
    answer(lw, -1, 0, 70, 0, 80)
    answer(lw, -1, 70, 90, 1, 100)
    assert [r["t"] for r in v.root_verify(lw.rows, lambda t: 4)] == [90]
    assert len(led.of("root_event")) == 2 and all(r["elem"] == -1 for r in led.of("root_event"))


def test_verifier_typed_evidence(tmp_path):
    v, led, hud, tracker, req, lw = make(tmp_path)
    H = {(0, 3): 3, (0, 0): 0, (3, 3): 0}
    hops = lambda a, b: H.get((a, b), -1)  # noqa: E731
    i1 = inst(1, PLACE)
    v.start(i1, 1000, 0, None)
    hud.label(1000, 0, 0)
    assert run(v, i1, range(1000, 1010), 0, hops) == []
    hud.label(1010, 0, 1)
    assert hud.deltas(0, 1000, 1012) == 1 and run(v, i1, range(1010, 1020), 0, hops) == [] and len(req) == 0
    tracker.area_hist[0, -1] = 0.2
    assert run(v, i1, range(1020, 1025), 0, hops) == [] and len(req) == 0
    assert run(v, i1, [1025], 3, hops, new_node=1) == [] and len(req) == 1
    r = req.rows[0]
    assert (r["kind"], r["reason"], r["instance"]) == (
        REQUEST_KIND.index("VERIFY"),
        VERIFY_REASON.index("necessary"),
        1,
    )
    assert (r["before_t"], r["after_t"], r["t"]) == (1000, 1025, 1025)
    assert r["text"] == b"enter the castle" and r["evidence"] == b"Mario is inside"
    assert run(v, i1, range(1026, 1075), 3, hops) == [] and len(req) == 1
    assert run(v, i1, [1075], 3, hops) == [] and len(req) == 2 and req.rows[1]["after_t"] == 1075
    assert v.resolve() is None
    answer(lw, 1, 1000, 1025, 0, 1080)
    assert v.resolve() is None and not v.done and led.rows == []
    assert run(v, i1, range(1076, 1125), 3, hops) == [] and len(req) == 2
    assert run(v, i1, [1125], 3, hops) == [] and len(req) == 3 and req.rows[2]["after_t"] == 1125
    answer(lw, 1, 1000, 1075, 2, 1132)
    answer(lw, 9, 1000, 1125, 1, 1133)
    assert v.resolve() is None and led.rows == []
    answer(lw, 1, 1000, 1125, 1, 1135)
    ev = v.resolve()
    assert ev["kind"] == "completion" and (ev["confirmation"], ev["soft"], ev["paid"], ev["capped"]) == (1, 0, 1, False)
    assert (
        ev["crossing"]
        and ev["instance"] == 1
        and ev["node"] == 3
        and ev["success"] == PLACE
        and ev["args"] == (None, None, None)
    )
    c, x = led.of("completion"), led.of("crossing")
    assert len(c) == 1 and len(x) == 1 and c[0]["t"] == 1125 and c[0]["node"] == 3 and c[0]["pre_region"][0] == 0
    assert list(c[0]["pre_region"][1:]) == [-1] * 31 and x[0]["from_node"] == 0 and x[0]["to_node"] == 3
    assert list(x[0]["pre_region"]) == list(c[0]["pre_region"])
    assert run(v, i1, range(1136, 1140), 3, hops) == [] and len(req) == 3
    i2 = inst(2, PLACE)
    v.start(i2, 1200, 3, None)
    tracker.area_hist[:] = 0
    assert run(v, i2, range(1200, 1210), 3, hops, teacher_on=False) == []
    tracker.area_hist[0, -1] = 0.15
    (ev,) = run(v, i2, [1210, 1211, 1212], 4, hops, new_node=1, teacher_on=False)
    assert (ev["t"], ev["confirmation"], ev["soft"], ev["paid"], ev["crossing"], ev["node"]) == (
        1210,
        -1,
        1,
        0,
        False,
        4,
    )
    assert len(led.of("crossing")) == 1 and len(req) == 3 and list(led.of("completion")[1]["pre_region"][:2]) == [3, 0]
    i3 = inst(3, PLACE)
    f_a, f_b = np.zeros((8, 340)), np.ones((8, 340))
    v.kappa = lambda f0, f1, g, dt: 0.9 * (dt == 1.0 and f0 is f_a and f1 is f_b and g is i3.encoder_inputs)
    v.sidecar = lambda: dict(tau_K=0.6, kappa_validated=True)
    v.start(i3, 1300, 4, f_a)
    (ev,) = run(v, i3, [1310], 4, hops, new_node=1, teacher_on=False, f_window=f_b)
    assert (ev["t"], ev["confirmation"], ev["soft"], ev["crossing"], ev["paid"]) == (1310, 2, 0, True, 1)
    assert led.of("crossing")[1]["from_node"] == 4 and led.of("crossing")[1]["to_node"] == 4
    i4 = inst(4, PLACE)
    v.sidecar = lambda: dict(tau_K=0.95, kappa_validated=True)
    v.start(i4, 1400, 4, f_a)
    assert run(v, i4, [1400], 5, hops, new_node=1, teacher_on=False, f_window=f_b) == [] and not v.done
    v.sidecar = lambda: dict(kappa_validated=False)
    (ev,) = run(v, i4, [1401], 5, hops, new_node=1, teacher_on=False, f_window=f_b)
    assert (ev["confirmation"], ev["soft"], ev["paid"], ev["capped"]) == (-1, 1, 0, True)
    assert led.of("completion")[3]["paid"] == 0 and len(led.of("completion")) == 4
    v.start(inst(5, PLACE, schema_id=8), 1500, 5, None)
    (ev,) = run(v, inst(5, PLACE, schema_id=8), [1500], 6, hops, new_node=1, teacher_on=False)
    assert (ev["paid"], ev["capped"]) == (0, False)
    v.start(inst(6, PLACE), 40100, 6, None)
    (ev,) = run(v, inst(6, PLACE), [40100], 7, hops, new_node=1, teacher_on=False)
    assert (ev["paid"], ev["capped"]) == (0, False)
    i7 = inst(7, COUNTER, schema_id=9, elem=0, elem_name="stars", k=2)
    v.start(i7, 40200, 7, None)
    hud.label(40200, 0, 1)
    assert run(v, i7, range(40200, 40230), 7, hops) == []
    hud.label(40230, 0, 2)
    assert run(v, i7, range(40230, 40240), 7, hops) == []
    hud.label(40240, 0, 3)
    (ev,) = run(v, i7, range(40240, 40250), 7, hops)
    assert (ev["t"], ev["confirmation"], ev["soft"], ev["args"], ev["crossing"]) == (
        40240,
        0,
        0,
        ("stars", 2, None),
        False,
    )
    assert len(req) == 4 and req.rows[3]["reason"] == VERIFY_REASON.index("sample") and req.rows[3]["after_t"] == 40240
    assert led.of("completion")[-1]["pre_region"].size == 0
    i8 = inst(8, STATE, schema_id=10)
    v.start(i8, 40300, 7, None)
    tracker.changed[0] = 1
    assert run(v, i8, range(40300, 40319), 7, hops, teacher_on=False) == []
    (ev,) = run(v, i8, [40319], 7, hops, teacher_on=False)
    assert (ev["t"], ev["soft"], ev["crossing"]) == (40319, 1, False) and len(led.of("crossing")) == 2
    i9 = inst(9, MENU, schema_id=11)
    v.start(i9, 40400, 7, None)
    assert run(v, i9, range(40400, 40430), 7, hops, nocontrol=1, ctrl=0.1) == []
    assert run(v, i9, range(40430, 40449), 7, hops, nocontrol=0, ctrl=0.5) == []
    (ev,) = run(v, i9, [40449], 7, hops, nocontrol=0, ctrl=0.5)
    assert (ev["t"], ev["confirmation"], ev["soft"]) == (40449, 0, 0) and len(req) == 4
    i10 = inst(10, TEACHER, schema_id=12)
    v.start(i10, 40500, 7, None)
    assert run(v, i10, range(40500, 40510), 7, hops, psi=0.9) == [] and len(req) == 4
    assert run(v, i10, [40510, 40511], 7, hops, psi=0.5) == [] and run(v, i10, [40521], 7, hops, psi=0.85) == []
    assert len(req) == 5 and (req.rows[4]["reason"], req.rows[4]["before_t"], req.rows[4]["after_t"]) == (
        VERIFY_REASON.index("psi_cross"),
        40500,
        40521,
    )
    assert (
        run(v, i10, [40522, 40523], 7, hops, psi=0.5) + run(v, i10, [40524], 7, hops, psi=0.9) == [] and len(req) == 5
    )
    answer(lw, 10, 40500, 40510, 1, 40525)
    assert v.resolve() is None
    answer(lw, 10, 40500, 40521, 1, 40526)
    ev = v.resolve()
    assert (ev["confirmation"], ev["soft"], ev["success"], ev["t"]) == (1, 0, TEACHER, 40524)
    assert [r["kind"] for r in led.rows].count("completion") == 10 and len(led.of("crossing")) == 2
    assert all(k in LEDGER_KIND for k in {r["kind"] for r in led.rows})


def test_place_goal_requires_hops_ge_2(tmp_path):
    v, led, hud, tracker, req, lw = make(tmp_path)
    hops = lambda a, b: 0 if a == b else 2  # noqa: E731
    i1 = inst(1, NODE, hops_at_start=1, node=5)
    v.start(i1, 100, 2, None)
    assert run(v, i1, range(100, 200), 5, hops) == [] and led.rows == []
    i2 = inst(2, NODE, hops_at_start=2, node=5)
    v.start(i2, 200, 2, None)
    assert run(v, i2, range(200, 209), 5, hops) == []
    assert run(v, i2, [209], -1, hops) == [] and run(v, i2, range(210, 219), 5, hops) == []
    (ev,) = run(v, i2, [219], 5, hops)
    assert (ev["t"], ev["confirmation"], ev["args"], ev["paid"]) == (219, 0, (None, None, 5), 1)
    assert led.of("completion")[0]["pre_region"].size == 0 and led.of("crossing") == []
    i3 = inst(3, NODE, hops_at_start=-1, node=0)
    v.start(i3, 300, 0, None)
    assert run(v, i3, range(300, 400), 0, hops) == []


def rows(*tv):
    out = []
    for t, val in tv:
        vals, mask = np.zeros(8, np.float32), np.zeros(8, np.uint8)
        vals[0], mask[0] = val, 1
        out.append(dict(t=t, vals=vals, mask=mask, hud_changed=2))
    return out


def test_root_event_time_is_increment_tick(tmp_path):
    v, led, hud, tracker, req, lw = make(tmp_path)
    run(v, None, [500], 2, None)
    v.root(500, 0, "stars", 0, 1, 2)
    assert v.root_followups(rows((505, 1), (519, 1))) == [] and led.rows == []
    assert v.root_followups(rows((520, 1), (530, 1))) == []
    assert v.root_followups(rows((559, 1))) == [] and led.rows == []
    run(v, None, [560], 2, None)
    (ev,) = v.root_followups(rows((560, 1)))
    assert (ev["kind"], ev["t"], ev["elem"], ev["elem_name"], ev["value_before"], ev["value_after"], ev["node"]) == (
        "root_event",
        500,
        0,
        "stars",
        0,
        1,
        2,
    )
    assert ev["confirmation"] == 1 and led.of("root_event") == [ev["row"]] and ev["row"]["t"] == 500
    v.root(600, 0, "stars", 0, 1, 2)
    assert v.root_followups(rows((620, 1), (660, 1))) == [] and len(led.rows) == 1
    v.root(700, 0, "stars", 1, 2, 3)
    assert v.root_followups(rows((720, 1))) == []
    assert v.root_followups(rows((760, 2), (770, 2))) == [] and len(led.rows) == 1
    v.root(800, 0, "stars", 1, 2, 3)
    assert v.root_followups(rows((820, 2))) == []
    assert v.root_followups(rows((830, 1), (860, 2))) == [] and len(led.rows) == 1
    v.root(900, 0, "stars", 1, 2, 3)
    assert v.root_followups(rows((905, 2), (930, 2), (970, 2))) == []
    assert v.root_followups(rows((920, 2))) == []
    run(v, None, [960], 3, None, teacher_on=False)
    (ev,) = v.root_followups(rows((960, 3)))
    assert (ev["t"], ev["value_after"], ev["confirmation"]) == (900, 2, 1) and len(led.rows) == 2
    v.root(1000, 1, "lives", 4, 5, 3)
    run(v, None, [2000], 3, None)
    assert v.root_followups(rows((1020, 5), (1060, 5))) == [] and len(led.rows) == 2


def test_life_lost_sources(tmp_path):
    v, led, hud, tracker, req, lw = make(tmp_path)
    v.lives_drop(100, 0, "lives", 4, 3, 2)
    assert v.root_followups([dict(t=110, vals=[3] + [0] * 7, mask=[1] + [0] * 7, hud_changed=2)]) == []
    assert v.root_followups([dict(t=125, vals=[4] + [0] * 7, mask=[1] + [0] * 7, hud_changed=2)]) == []
    assert v.root_followups([dict(t=170, vals=[3] + [0] * 7, mask=[1] + [0] * 7, hud_changed=2)]) == []
    v.lives_drop(105, 0, "lives", 4, 3, 2)
    rows = [dict(t=t, vals=[3] + [0] * 7, mask=[1] + [0] * 7, hud_changed=2) for t in (125, 165)]
    assert v.root_followups(rows) == [dict(kind="life_lost", t=105, node=2, provisional=0, elem=0)]
    assert v.life_lost(200, 2, True, True, True) == dict(kind="life_lost", t=200, node=2, provisional=0)
    assert v.life_lost(300, 2, False, True, True) is None
    assert v.life_lost(300, 2, False, False, False) is None

    assert v.life_lost(300, 2, False, True, False) == dict(kind="life_lost", t=300, node=2, provisional=1)
    assert [(r["t"], r["provisional"]) for r in led.of("life_lost")] == [(105, 0), (200, 0), (300, 1)]
    assert v.provisional_due(350) == [] and v.provisional_due(399) == []
    assert v.provisional_due(400) == [dict(kind="life_lost", t=300, node=2, provisional=1, final=1)]
    assert v.provisional_due(500) == [] and led.of("life_lost_cleared") == []
    assert v.life_lost(600, 3, False, True, False)["provisional"] == 1
    i = inst(1, PLACE)
    v.start(i, 500, 2, None)
    tracker.area_hist[0, -1] = 0.5
    (ev,) = run(v, i, [630], 4, lambda a, b: -1, new_node=1, teacher_on=False)
    assert ev["soft"] == 1 and v.provisional_due(640) == []
    assert v.provisional_due(700) == [dict(kind="life_lost", t=600, node=3, provisional=1, final=1)]
    assert not led.of("life_lost_cleared")
    assert v.life_lost(800, 4, False, True, False)["provisional"] == 1
    v.start(inst(2, PLACE), 750, 4, None)
    v.complete(830, 5, 1, 0)
    assert v.provisional_due(840) == [dict(kind="life_lost_cleared", t=800, node=4)]
    assert v.life_lost(834, 5, False, True, False) is None
    assert v.life_lost(881, 5, False, True, False)["provisional"] == 1
    assert v.provisional_due(981) == [dict(kind="life_lost", t=881, node=5, provisional=1, final=1)]


def test_root_followups_require_registration_source(tmp_path):
    v, led, hud, tracker, req, lw = make(tmp_path)
    run(v, None, [100], 2, None)
    v.root(100, 0, "stars", 0, 1, 2, source=0)
    assert v.root_followups(rows((120, 1), (160, 1)), source=1) == []
    assert v.root_followups(rows((120, 1)), source=0) == []
    (ev,) = v.root_followups(rows((160, 1)), source=0)
    assert ev["t"] == 100 and ev["confirmation"] == 1
    v.root(200, 0, "stars", 1, 2, 2, source=1)
    assert not v.root_.pending
    run(v, None, [300], 2, None, teacher_on=False)
    v.root(300, 0, "stars", 1, 2, 2, source=1)
    assert v.root_followups(rows((320, 2), (360, 2)), source=0) == []
    (ev,) = v.root_followups(rows((320, 2), (360, 2)), source=1)
    assert ev["t"] == 300 and ev["confirmation"] == 0
    v.lives_drop(400, 0, "lives", 3, 2, 2, source=0)
    assert v.root_followups(rows((420, 2), (460, 2)), source=1) == []
    assert v.root_followups(rows((420, 2), (460, 2)), source=0) == [
        dict(kind="life_lost", t=400, node=2, provisional=0, elem=0)
    ]
