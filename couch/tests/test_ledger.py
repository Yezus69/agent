import numpy as np

from couch.adapter.sm64 import SPEC
from couch.configs import load
from couch.memory.ledger import MIN10, MIN30, TYPE_EMB, Ledger
from couch.memory.replay import Table
from couch.memory.schemas import SchemaTable
from couch.memory.topomap import TopoMap
from couch.student.goal_encoder import symlog
from couch.teacher.guards import SUCCESS, apply, macro_controls

CFG = load("sm64")
HZ = CFG["runtime"]["tick_hz"]
COUNTER, NR, PT, SC = (SUCCESS.index(s) for s in ("counter", "node_reached", "place_transition", "state_change"))


def e(k):
    v = np.zeros(256, np.float32)
    v[k] = 1
    return v


def desc(i):
    return e(i) if i < 256 else None


def ledger(root):
    return Ledger(Table.open(root, "ledger", "w"), HZ, desc)


def hops_of(table):
    return lambda a, b: table.get((a, b), -1)


def test_ledger_undone_predicate(tmp_path):
    L = ledger(tmp_path)
    L.completion(1000, 1, 7, (None, None, None), PT, 1, 0, 1, 5, "enter the castle", e(1), pre_region=[3, 2, 1])
    L.crossing(1000, 1, 3, 5, [3, 2, 1])
    (d,) = L.done()
    assert d == dict(
        schema_id=7,
        args=(None, None, None),
        t=1000,
        node=5,
        soft=0,
        row=0,
        success=PT,
        text="enter the castle",
        instance=1,
    )
    assert L.rows[1]["kind"] == 1 and L.rows[1]["from_node"] == 3 and L.rows[1]["to_node"] == L.rows[1]["node"] == 5
    assert L.rows[1]["pre_region"].tolist() == [3, 2, 1] + [-1] * 29
    hops = hops_of({(5, 5): 0, (6, 5): -1, (5, 6): 1, (5, 8): 3})
    for cur in (5, 6, 7, 8, -1):
        assert not L.undone(d, cur, hops)
    for cur in (3, 2, 1):
        assert L.undone(d, cur, hops)
    L.nocontrol(1100, 8, True)
    L.nocontrol(1120, 8, False)
    L.hazard_tag(1130, 8, "lava")
    L.place_name(1130, 5, "castle lobby")
    assert not L.undone(d, 8, hops)
    L.life_lost(1200, 8, 1)
    assert L.undone(d, 8, hops)
    L.clear_life_lost(1200)
    assert not L.undone(d, 8, hops)
    L.reset(1300, 0)
    assert L.undone(d, 8, hops)
    L2 = ledger(tmp_path / "b")
    L2.life_lost(900, 2, 0)
    L2.completion(1000, 1, 7, (None, None, None), PT, 1, 0, 1, 5, "enter the castle", e(1), pre_region=[3, 2, 1])
    (d2,) = L2.done()
    assert not L2.undone(d2, 8, hops)
    L2.life_lost(1000, 5, 0)
    assert not L2.undone(d2, 8, hops)
    L2.life_lost(1001, 5, 0)
    assert L2.undone(d2, 8, hops)

    L.completion(1400, 2, 8, (None, None, 9), NR, 0, 0, 1, 9, "reach place 9", e(2))
    d = L.done()[1]
    assert d["args"] == (None, None, 9) and d["row"] == 9 and L.rows[9]["arg_node"] == 9
    hops = hops_of({(9, 9): 0, (10, 9): 2, (11, 9): 3, (12, 9): 7})
    assert not L.undone(d, 9, hops) and not L.undone(d, 10, hops) and not L.undone(d, 13, hops)
    assert L.undone(d, 11, hops) and L.undone(d, 12, hops)
    L.reset(1500, 0)
    assert not L.undone(d, 10, hops)

    L.completion(1600, 3, 4, ("stars", 1, None), COUNTER, 0, 0, 1, 2, "collect a star", e(3), pre_region=[2, 11])
    L.completion(1600, 4, 6, (None, None, None), SC, 1, 0, 1, 2, "open the door", e(4), pre_region=[2, 11])
    L.life_lost(1700, 2, 0)
    L.reset(1710, 0)
    for d in L.done()[2:]:
        assert d["args"] in (("stars", 1, None), (None, None, None, 0))
        for cur in (2, 11, 12, -1):
            assert not L.undone(d, cur, hops)

    g = L.done_for_guards(2, hops)
    assert [x["undone"] for x in g] == [True, False, False, False]
    assert all({"schema_id", "args", "t", "node", "soft", "undone"} <= set(x) for x in g)

    hist = np.array([0, 0, 1, 1, 2, 2, -1, 3, 3, 5, 5])
    p = L.pre_region(hist, 9, 100)
    assert p.shape == (32,) and p.dtype == np.int32 and p.tolist() == [3, 2, 1, 0] + [-1] * 28
    assert L.pre_region(hist, 9, 3).tolist()[:2] == [3, -1]
    assert L.pre_region(hist, 11, 100).tolist()[:5] == [5, 3, 2, 1, 0]
    assert L.pre_region(hist.tolist(), 0, 100).tolist() == [-1] * 32

    st = SchemaTable(CFG["schemas"])
    x = dict(
        t=2000,
        hz=HZ,
        tag=dict(instance=1, t=1990),
        embed=lambda texts: np.stack([e(sum(map(ord, s)) % 256) for s in texts]),
        schemas=st,
        hud=["lives", "stars"],
        hud_boxes=[],
        reject_overlay_frac=CFG["perception"]["tracker"]["reject_overlay_frac"],
        shelved={},
        active=None,
        macro_controls=macro_controls(SPEC),
        action_spec=SPEC,
        hops=lambda n: 3,
        hud_vals={},
        desc=lambda n: None,
        cur_node=2,
        next_instance_id=lambda: 9,
        replay_F=lambda t: None,
        R=15,
        C=20,
    )
    door = dict(contract=dict(action="new", text="open the door", type="interact", success=dict(type="state_change")))
    door["targets"] = [dict(label="door", box_2d=[300, 300, 700, 700])]
    G = ledger(tmp_path / "g")
    c, reason = apply(door, dict(x, done=G.done_for_guards(2, hops)))
    assert reason == "new"
    G.completion(1900, 1, c.schema_id, c.args, SC, 1, 0, 1, 2, c.text, c.e_g)
    assert (
        apply(door, dict(x, done=G.done_for_guards(2, hops)))[1]
        == "dedup: completed at t=190 s, node 2; you are still there"
    )
    castle = dict(
        contract=dict(action="new", text="enter the castle", type="navigate", success=dict(type="place_transition")),
        targets=[dict(label="door", box_2d=[300, 300, 700, 700])],
    )
    c, reason = apply(castle, dict(x, done=G.done_for_guards(2, hops)))
    assert reason == "new"
    G.completion(1950, 2, c.schema_id, c.args, PT, 1, 0, 1, 5, c.text, c.e_g, pre_region=[2, 1])
    assert apply(castle, dict(x, done=G.done_for_guards(5, hops)))[1].startswith("dedup")
    c2, reason = apply(castle, dict(x, done=G.done_for_guards(2, hops)))
    assert reason == "new" and c2.justification == "completed at t=195 s, node 5; undone"


def walk(m, k):
    for _ in range(CFG["map"]["candidate_ticks"]):
        m.localize(e(k), None, m.t + 1)


def test_ledger_tokens_and_flags(tmp_path):
    L = ledger(tmp_path)
    x, m = L.tokens(0)
    assert x.shape == (8, 520) and x.dtype == np.float16 and m.shape == (8,) and m.dtype == np.uint8
    assert not m.any() and not x.any()
    L.root_event(100, 1, "stars", 0, 1, 1, 3)
    L.completion(300, 1, 4, ("stars", 1, None), COUNTER, 0, 0, 1, 3, "collect a star", e(9))
    L.crossing(300, 2, 3, 6, [3, 1])
    L.reset(400, 0)
    L.life_lost(500, 6, 1)
    L.life_lost(700, 6, 1)
    L.clear_life_lost(700)
    L.nocontrol(710, 6, True)
    assert L.rows[1]["elem_name"] == "stars" and L.rows[1]["k"] == 1 and L.rows[1]["text"] == "collect a star"
    x, m = L.tokens(600)
    x = x.astype(np.float32)
    assert m.tolist() == [1, 1, 1, 1, 0, 0, 0, 0] and not x[4:].any()
    for j, (emb, typ, node, age, out) in enumerate(
        [
            (TYPE_EMB["life_lost"], 3, 6, 100, 0),
            (TYPE_EMB["crossing"], 1, 6, 300, 1),
            (e(9), 0, 3, 300, 1),
            (TYPE_EMB["root_event"], 2, 3, 500, 1),
        ]
    ):
        assert np.allclose(x[j, :256], emb, atol=2e-3), j
        assert x[j, 256 + typ] == 1 and x[j, 256:262].sum() == 1
        assert np.array_equal(x[j, 262:518], e(node))
        assert np.isclose(x[j, 518], age / HZ / MIN30, rtol=2e-3) and x[j, 519] == out
    assert not x[:, 260].any() and not x[:, 261].any()
    x2, m2 = L.tokens(299)
    assert m2.tolist() == [1, 0, 0, 0, 0, 0, 0, 0] and x2[0, 258] == 1
    assert L.tokens(300)[1].tolist() == m2.tolist()
    x3, m3 = L.tokens(301)
    assert m3.tolist() == [1, 1, 1, 0, 0, 0, 0, 0] and x3[0, 257] == 1 and x3[1, 256] == 1 and x3[0, 518] < 1e-4
    assert not L.tokens(99)[1].any()
    x4, _ = L.tokens(36200)
    assert x4[3, 518] == 2 and 1.99 < x4[2, 518] < 2 and 1.98 < x4[0, 518] < 1.99
    assert (L.tokens(100 + 3 * HZ * MIN30)[0][:4, 518] == 2).all()
    L.completion(800, 3, 5, (None, None, None), PT, -1, 1, 1, 400, "enter", e(10), pre_region=[3])
    x5, _ = L.tokens(801)
    assert x5[0, 519] == 0 and not x5[0, 262:518].any() and x5[0, 256] == 1 and np.array_equal(x5[0, :256], e(10))
    for i in range(10):
        L.root_event(1000 + i, 0, "stars", i, i + 1, 1, i + 20)
    x6, m6 = L.tokens(2000)
    assert m6.all() and [int(x6[k, 262:518].argmax()) for k in range(8)] == [29 - k for k in range(8)]
    assert np.isclose(x6[0, 518], 991 / HZ / MIN30, rtol=2e-3)
    ts = np.arange(0, 2100, 7)
    xb, mb = L.tokens_batch(ts)
    assert (
        xb.shape == (len(ts), 8, 520) and xb.dtype == np.float16 and mb.shape == (len(ts), 8) and mb.dtype == np.uint8
    )
    for i, t in enumerate(ts):
        x, m = L.tokens(t)
        assert np.array_equal(xb[i], x) and np.array_equal(mb[i], m)
    assert mb.sum(1).max() == 8 and mb[0].sum() == 0 and mb[ts == 301].sum() == 3

    R = Ledger(Table.open(tmp_path, "ledger", "r"), HZ, desc)
    assert R.rows == [] and R.n == 0
    R.sync()
    assert len(R.rows) == len(L.rows) == R.n == L.n == 19
    for a, b in zip(R.rows, L.rows, strict=True):
        assert a.keys() == b.keys()
        for k in a:
            assert np.array_equal(a[k], b[k]) and type(a[k]) is type(b[k]), k
    assert R.done() == L.done() and R.cleared == L.cleared == {700}
    assert [r["t"] for r in R.events("life_lost")] == [500]
    assert np.array_equal(R.tokens_batch(ts)[0], xb) and np.array_equal(R.tokens_batch(ts)[1], mb)
    L.root_event(2100, 0, "stars", 10, 11, 1, 40)
    assert R.last("root_event") == 1009
    R.sync()
    assert R.last("root_event") == L.last("root_event") == 2100 and R.n == 20
    L.sync()
    assert L.n == 20 and len(L.rows) == 20

    tm = TopoMap(CFG["map"], HZ)
    tm.calibrate(np.linspace(0.5, 1.0, 101), e(0), 1500)
    for k in (1, 2, 3):
        walk(tm, k)
    assert tm.hops(0, 3) == 3 and tm.hops(3, 2) == -1 and tm.n_alive == 4
    F = ledger(tmp_path / "f")
    t, st = 50000, dict(recent=4, success_rate_last10=0.5)
    f = F.flags(t, 0, tm, st, 1, 0, 0, 2, 1.5)
    assert f.shape == (16,) and f.dtype == np.float32
    assert np.allclose(f, [0, 0, 0, 0, 4 / 1000, 1.5, symlog(4), 0.5, 1, 0, 2, 2, 2, symlog(1), symlog(2), 0])
    F.root_event(t - MIN30 * HZ - 1, 1, "stars", 0, 1, 1, 3)
    F.root_event(t - 100, 1, "stars", 1, 2, 1, 2)
    F.completion(t - 50, 1, 4, ("stars", 1, None), COUNTER, 0, 0, 1, 2, "x", e(1))
    F.completion(t - 40, 2, 5, (None, None, 3), NR, 0, 0, 1, 3, "y", e(2))
    F.completion(t - 30, 3, 6, (None, None, None), PT, -1, 1, 1, 3, "z", e(3))
    F.completion(t - MIN10 * HZ - 1, 4, 4, ("stars", 1, None), COUNTER, 0, 0, 1, 2, "x", e(1))
    F.life_lost(t - 20, 3, 1)
    F.life_lost(t - 10, 3, 0)
    F.life_lost(t - 5, 3, 1)
    F.clear_life_lost(t - 5)
    F.life_lost(t - MIN10 * HZ - 1, 3, 0)
    F.root_event(t + 1, 1, "stars", 2, 3, 1, 1)
    F.completion(t + 1, 5, 4, ("stars", 1, None), COUNTER, 0, 0, 1, 1, "x", e(1))
    exp = [1, 2, 1, 2, 4 / 1000, 0, 4, 0.5, 0, 1, 100 / HZ / MIN30, 30 / HZ / MIN10, 0.2, 1, 0, 1]
    exp = [symlog(v) if i in (0, 1, 2, 3, 6, 13, 14) else v for i, v in enumerate(exp)]
    assert np.allclose(F.flags(t, 0, tm, st, 0, 1, 1, 0, 0.0), exp)
    f3 = F.flags(t, 3, tm, st, 0, 1, 1, 0, 0.0)
    assert f3[12] == 0 and np.isclose(f3[13], symlog(1)) and np.allclose(f3[:12], exp[:12])
    tm.visits[3] = 7
    assert np.isclose(F.flags(t, 3, tm, st, 0, 1, 1, 0, 0.0)[13], symlog(7))
    fx = F.flags(t, -1, tm, st, 0, 1, 1, 0, 0.0)
    assert fx[12] == 2 and fx[13] == 0
    late = F.flags(t + 3 * HZ * MIN30, 0, tm, st, 0, 0, 0, 0, 0.0)
    assert late[10] == 2 and late[11] == 2 and late[2] == 0 and late[0] == 0 and late[3] == 0
    assert np.isclose(late[1], symlog(3)) and np.isclose(late[12], 0.1)


def test_completion_cap_counts(tmp_path):
    L = ledger(tmp_path)
    a = ("stars", 1, None)
    for inst, (t, soft, conf) in enumerate(((500, 0, 0), (600, 1, -1), (700, 0, 2))):
        L.completion(t, inst + 1, 2, a, COUNTER, conf, soft, 1, 1, "collect a star", e(1))
    L.completion(650, 5, 3, a, COUNTER, 0, 0, 1, 1, "collect a coin", e(2))
    L.completion(660, 6, 2, ("stars", 2, None), COUNTER, 0, 0, 1, 1, "collect two stars", e(1))
    L.completion(670, 7, 2, a, COUNTER, 0, 0, 0, 1, "collect a star", e(1))
    assert L.completions_since(2, a, 1000 - 3600 * HZ) == 4
    assert L.completions_since(2, list(a), 600) == 2 and L.completions_since(2, a, 599) == 3
    assert L.completions_since(2, a, 700) == 0 and L.completions_since(2, a, 499) == 4
    assert L.completions_since(3, a, 0) == 1 and L.completions_since(2, ("stars", 2, None), 0) == 1
    assert L.completions_since(9, a, 0) == 0 and L.completions_since(2, (None, None, None), 0) == 0
    t = 500 + 3600 * HZ
    guards = sum(t - d["t"] < 3600 * HZ for d in L.done() if d["schema_id"] == 2 and d["args"] == a)
    assert L.completions_since(2, a, t - 3600 * HZ) == guards == 3
    assert [d["soft"] for d in L.done()] == [0, 1, 0, 0, 0, 0] and L.rows[5]["paid"] == 0 and L.rows[0]["paid"] == 1


def test_life_lost_cleared(tmp_path):
    L = ledger(tmp_path)
    L.life_lost(400, 2, 1)
    L.life_lost(450, 2, 1)
    L.life_lost(460, 3, 0)
    assert [r["t"] for r in L.events("life_lost")] == [400, 450, 460] and L.rows[0]["provisional"] == 1
    L.clear_life_lost(400)
    assert [r["t"] for r in L.events("life_lost")] == [450, 460]
    assert [r["t"] for r in L.events("life_lost_cleared")] == [400] and L.rows[3]["kind"] == 9
    assert L.last("life_lost") == 460 and len(L.events()) == 3 and len(L.rows) == 4
    x, m = L.tokens(500)
    assert m.tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    assert np.allclose(x[:2, 518].astype(np.float32), [40 / HZ / MIN30, 50 / HZ / MIN30], rtol=2e-3)
    assert x[0, 519] == 1 and x[1, 519] == 0
    L.clear_life_lost(460)
    assert [r["t"] for r in L.events("life_lost")] == [450, 460]
    assert [r["t"] for r in L.events("life_lost", 455, 460)] == [460] and L.events("life_lost", 461) == []
    R = Ledger(Table.open(tmp_path, "ledger", "r"), HZ)
    R.sync()
    assert [r["t"] for r in R.events("life_lost")] == [450, 460] and R.cleared == {400, 460}
    assert np.array_equal(R.tokens(500)[1], m) and R.last("life_lost") == 460 and R.last("reset") == -1
    L.clear_life_lost(450)
    assert [r["t"] for r in L.events("life_lost")] == [460] and L.tokens(500)[1].sum() == 1
    R.sync()
    assert [r["t"] for r in R.events("life_lost")] == [460]
