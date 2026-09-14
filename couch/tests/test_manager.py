import json

import numpy as np
import pytest

from couch.configs import load
from couch.manager import candidates as cd
from couch.manager.attempts import DEATH, SUCCESS, SUPERSEDED, TIMEOUT, UNCONFIRMED, Manager
from couch.manager.scoring import p_intent, pick, scores
from couch.memory.ledger import Ledger as EventLedger
from couch.memory.replay import LIVE_REASON, Replay, Table
from couch.memory.schemas import SchemaTable
from couch.memory.topomap import TopoMap
from couch.runtime.actor import Actor
from couch.teacher.guards import FAMILY, SOURCE, TYPE
from couch.teacher.guards import SUCCESS as ST
from couch.verifier.confirm import Verifier

CFG = load("sm64")
HZ, T0 = CFG["runtime"]["tick_hz"], 1500
FLAGS = np.zeros(16, np.float32)
R, C = 15, 20


def unit(k):
    v = np.zeros(256, np.float32)
    v[k] = 1
    return v


def rand_unit(seed):
    v = np.random.default_rng(seed).standard_normal(256).astype(np.float32)
    return v / np.linalg.norm(v)


def chain(n=5):
    m = TopoMap(CFG["map"], HZ)
    m.calibrate(np.linspace(0.5, 1.0, 101), unit(0), T0)
    for k in range(1, n):
        for _ in range(CFG["map"]["candidate_ticks"]):
            m.localize(unit(k), None, m.t + 1)
    assert m.next_id == n and m.hops(0, n - 1) == n - 1
    return m


class Ledger:
    def __init__(self):
        self.done = []

    def done_for_guards(self, cur, hops):
        return self.done


def score_const(q=0.0, p=0.5):
    return lambda enc: (np.full(len(enc), q), np.full(len(enc), p))


def make(tmp_path, schemas=None):
    root = tmp_path / "replay"
    replay = Replay(root, R * C, 15, 67, 128)
    tables = {k: Table.open(root, k, "w") for k in ("attempts", "requests", "contracts")}
    m = chain()
    rng = np.random.default_rng(0)
    mgr = Manager(CFG, HZ, m, Ledger(), replay, tables["attempts"], tables["requests"], rng, unit(7), schemas)
    return mgr, m, tables


def test_cleared_provisional_death_becomes_unconfirmed_without_reopening_attempt(tmp_path):
    mgr, _, tables = make(tmp_path)
    propose(mgr, tables)
    active = commit(mgr, T0)
    mgr.on_event(dict(kind="life_lost", t=T0 + 50), T0 + 150, 0, FLAGS)
    assert tables["attempts"].rows[active.row]["outcome"] == DEATH
    mgr.on_event(dict(kind="life_lost_cleared", t=T0 + 50), T0 + 300, 0, FLAGS)
    assert tables["attempts"].rows[active.row]["outcome"] == UNCONFIRMED
    assert mgr.history[-1]["outcome"] == UNCONFIRMED and mgr.active is None


@pytest.mark.parametrize("final_when", ["never", "before", "after"])
def test_actor_preserves_final_death_when_provisional_evidence_is_cleared(tmp_path, final_when):
    mgr, _, tables = make(tmp_path)
    propose(mgr, tables)
    active = commit(mgr, T0)
    actor, verifier, td = Actor.__new__(Actor), Verifier.__new__(Verifier), T0 + 50
    actor.manager, actor.lf = mgr, FLAGS
    actor.ledger = EventLedger(Table.open(tmp_path, "ledger", "w"), HZ)
    verifier.ledger, verifier.provisional, verifier.damage_seen = actor.ledger, [(td, 0)], set()
    actor.ledger.life_lost(td, 0, 1)
    actor.boundary(dict(kind="life_lost", t=td, provisional=1), td + 100, 0)
    if final_when == "before":
        actor.ledger.life_lost(td, 0, 0)
        actor.boundary(dict(kind="life_lost", t=td, provisional=0), td + 200, 0)
    corrected = verifier.damage_labels([dict(t_start=td - 1, t_end=td + 1, damage=0)])
    assert len(corrected) == 1
    actor.boundary(corrected[0], td + 300, 0)
    expected = DEATH if final_when == "before" else UNCONFIRMED
    assert tables["attempts"].rows[active.row]["outcome"] == mgr.history[-1]["outcome"] == expected
    if final_when == "after":
        actor.ledger.life_lost(td, 0, 0)
        actor.boundary(dict(kind="life_lost", t=td, provisional=0), td + 400, 0)
        assert tables["attempts"].rows[active.row]["outcome"] == mgr.history[-1]["outcome"] == DEATH
    deaths = actor.ledger.events("life_lost")
    assert len(deaths) == (final_when != "never") and all(not e["provisional"] for e in deaths)
    assert mgr.active is None and len(tables["attempts"]) == 1 and not verifier.provisional


def row(table, **over):
    r = dict(
        proposal_id=len(table),
        schema_id=1,
        issued_t=T0,
        sent_frame_t=T0 - 20,
        tag_instance=0,
        ttl_s=40.0,
        source=SOURCE.index("teacher"),
        family=FAMILY.index("text"),
        type=TYPE.index("interact"),
        success=ST.index("state_change"),
        elem=-1,
        elem_name=b"",
        k=0,
        node=-1,
        target_node=-1,
        hops_at_start=-1,
        parent=-1,
        pre_at_node=-1,
        pre_elem=-1,
        pre_min=0,
        stale=0,
        justification=b"",
        text=b"open the big door",
        evidence=b"the door is open",
        macro=b"",
        e_g=rand_unit(1),
        encoder_inputs=np.zeros(945, np.float16),
        boxes=np.full((6, 4), -1, np.int16),
        tgt_feats=np.zeros((6, 128), np.float16),
        tgt_valid=np.zeros(6, np.uint8),
    )
    r.update(over)
    table.append(**r)
    return table.rows


def propose(mgr, tables, **over):
    return mgr.proposals(row(tables["contracts"], **over))


def commit(mgr, t, cur=0, student=None, at_boundary=True, score=None, eps_macro=0.0, recover_armed=False):
    cands = mgr.candidates(t, cur, student, recover_armed)
    c = mgr.decide(t, cur, cands, score or score_const(), at_boundary)
    return None if c is None else mgr.commit(c, t, cur, FLAGS, cands, eps_macro)


def test_self_mode_sustained_gate_audits_and_cooldown(tmp_path):
    mgr, m, _ = make(tmp_path)
    state = dict(agreement=[0.9] * 9, audits=[])
    mgr.validation["grounder_iou"] = 0.4
    mgr.autonomy(T0, 0.1, state)
    assert not mgr.self_mode and mgr.lambda_self == 0
    for values, iou, disagree in [
        ([0.9] * 9 + [0.8], 0.4, 0.1),
        ([0.9] * 10, 0.3, 0.1),
        ([0.9] * 10, 0.4, 0.2),
        ([0.9] * 9 + [float("nan")], 0.4, 0.1),
    ]:
        mgr.validation["grounder_iou"] = iou
        mgr.autonomy(T0, disagree, dict(agreement=values, audits=[]))
        assert not mgr.self_mode
    state["agreement"].append(0.9)
    mgr.autonomy(T0, 0.1, state)
    assert mgr.self_mode and mgr.lambda_self == 0.7
    assert not any(c.source == cd.SELF for c in mgr.candidates(T0, 0, student(m)))
    state["audits"] = [[1, T0, "regressed"]]
    mgr.autonomy(T0 + 1, 0.1, state)
    mgr.autonomy(T0 + 2, 0.1, state)
    assert mgr.self_mode and mgr.self_regressed == 1
    state["audits"] += [[2, T0 + 3, "partial"]]
    mgr.autonomy(T0 + 4, 0.1, state)
    assert mgr.self_mode and mgr.self_regressed == 0
    state["audits"] = [[3, T0 + 5, "regressed"], [4, T0 + 6, "regressed"], [5, T0 + 7, "partial"]]
    mgr.autonomy(T0 + 7, 0.1, state)
    assert not mgr.self_mode and mgr.lambda_self == 0
    until = T0 + 7 + CFG["teacher"]["self_mode"]["exit_min"] * 60 * HZ
    assert mgr.self_mode_until == until
    mgr.autonomy(until - 1, 0.1, state)
    assert not mgr.self_mode
    mgr.autonomy(until, 0.1, state)
    assert mgr.self_mode and mgr.self_regressed == 0


def test_strategy_shelving_reaches_active_manager(tmp_path):
    mgr, _, tables = make(tmp_path)
    propose(mgr, tables)
    a = commit(mgr, T0)
    until = T0 + 9000
    js = dict(restart=True, shelved=[[a.schema_id, list(a.args), until]])
    assert mgr.strategy(js, T0 + 1, 0, FLAGS) and mgr.active is None
    assert mgr.shelved[mgr.pair(a)] == until and tables["attempts"].rows["outcome"][0] == SUPERSEDED
    assert not mgr.strategy(js, T0 + 2, 0, FLAGS)
    propose(mgr, tables)
    assert all(c.kind != "teacher" for c in mgr.candidates(T0 + 2, 0))


def test_ttl_invariants(tmp_path):
    mgr, m, tables = make(tmp_path)
    lo, hi = CFG["teacher"]["guards"]["ttl_s"]
    assert not propose(mgr, tables)
    a = commit(mgr, T0)
    assert a.kind == "teacher" and a.ttl_s == 40 and a.instance_id == 1 and mgr.teacher is None
    assert tables["attempts"].rows["t_end"][0] == -1 and tables["attempts"].rows["outcome"][0] == -1
    assert mgr.replay.goals["valid"][1] == 1 and mgr.replay.goals["ttl_s"][1] == 40
    for k in range(5):
        assert mgr.tick(T0 + 1 + k, 0, 1, FLAGS) is None
    assert a.age_ticks == 0
    for k in range(399):
        assert mgr.tick(T0 + 6 + k, 0, 0, FLAGS) is None and mgr.active is a
    assert a.age_ticks == 399 and mgr.tick(T0 + 405, 0, 0, FLAGS) == "timeout" and mgr.active is None
    r = tables["attempts"].rows
    assert r["outcome"][0] == TIMEOUT and r["t_end"][0] == T0 + 405 and r["n_attempts"][0] == 1
    assert r["shelved_until"][0] == -1
    q = tables["requests"].rows
    assert len(q) == 1 and q["reason"][0] == LIVE_REASON.index("timeout") and q["n_attempts"][0] == 1
    assert q["shelved"][0] == 0 and q["text"][0] == b"open the big door"
    t = T0 + 405
    for n in (2, 3):
        propose(mgr, tables)
        b = commit(mgr, t)
        assert b.n_attempts == n - 1 and b.instance_id == n
        for k in range(400):
            mgr.tick(t + 1 + k, 0, 0, FLAGS)
        t += 401
        assert mgr.active is None and tables["requests"].rows["n_attempts"][-1] == n
    until = t + CFG["teacher"]["guards"]["shelve_min"] * 60 * HZ - 1
    assert mgr.shelved == {(1, (None, None, None, 0)): until} and tables["requests"].rows["shelved"][-1] == 1
    assert tables["attempts"].rows["shelved_until"][2] == until
    propose(mgr, tables)
    assert [c.kind for c in mgr.candidates(t, 0)] == ["frontier"] * 3
    assert [c.kind for c in mgr.candidates(until, 0)][0] == "teacher" and mgr.stats(until)["shelved"] == 0
    f = commit(mgr, t)
    assert f.kind == "frontier" and f.ttl_s == 60 and f.source == SOURCE.index("frontier") and f.hops_at_start >= 2
    node = f.target_node
    assert node not in [c.target_node for c in mgr.candidates(t + 1, 0) if c.kind == "frontier"]
    cool = CFG["map"]["frontier"]["cooldown_min"] * 60 * HZ
    assert node not in [c.target_node for c in mgr.candidates(t + cool - 1, 0) if c.kind == "frontier"]
    assert node in [c.target_node for c in mgr.candidates(t + cool, 0) if c.kind == "frontier"]
    for k in range(2, 6):
        for _ in range(5):
            m.localize(unit(k), None, m.t + 1)
    m.root_events_here[4] += 1
    ret = [c for c in mgr.candidates(t + cool, 0) if c.kind == "return"]
    assert [c.target_node for c in ret] == [4] and ret[0].ttl_s == 60 and ret[0].text == "return to place 4"
    mgr.tick(t, 0, 0, FLAGS)
    for k in range(3 * HZ):
        mgr.tick(t + 1 + k, 0, 1, FLAGS)
    assert mgr.armed and mgr.active is f and f.age_ticks == 1
    rc = commit(mgr, t + 31, recover_armed=True)
    assert rc.kind == "recover" and rc.ttl_s == 60 and rc.family == FAMILY.index("recover")
    assert tables["attempts"].rows["outcome"][f.row] == SUPERSEDED and tables["attempts"].rows["successor"][f.row] == 5
    for k in range(200):
        assert mgr.tick(t + 32 + k, 0, 1, FLAGS, wall_time=rc.wall_start + (k + 1) / HZ) is None
    assert abs(rc.age_ticks - 200) < 1e-6 and mgr.active is rc
    for a in (f, rc, b):
        assert lo <= a.ttl_s <= hi
    assert mgr.stats(t + 232) == dict(recent=5, success_rate_last10=0.0, shelved=1)


def test_place_goal_requires_hops_ge_2(tmp_path):
    mgr, m, tables = make(tmp_path)
    nav = dict(type=TYPE.index("navigate"), success=ST.index("node_reached"), family=FAMILY.index("place"))
    propose(mgr, tables, node=1, target_node=1, **nav)
    assert all(c.kind == "frontier" and c.hops >= 2 for c in mgr.candidates(T0, 0))
    assert all(c.target_node >= 2 for c in mgr.candidates(T0, 0))
    propose(mgr, tables, node=2, target_node=2, **nav)
    c = mgr.candidates(T0, 0)[0]
    assert c.kind == "teacher" and c.hops == 2 and c.args == (None, None, 2)
    propose(mgr, tables, node=3, target_node=3, **nav)
    assert mgr.candidates(T0, 3) == [] and [c.kind for c in mgr.candidates(T0, 2)] == ["frontier"]
    assert mgr.candidates(T0, 1)[0].kind == "teacher" and mgr.candidates(T0, 1)[0].hops == 2
    propose(mgr, tables, target_node=1, success=ST.index("place_transition"), type=TYPE.index("navigate"))
    c = mgr.candidates(T0, 0)[0]
    assert c.kind == "teacher" and c.family == FAMILY.index("text") and c.hops == 1
    a = mgr.commit(c, T0, 0, FLAGS, [c], 0.0)
    assert a.hops_at_start == 1 and a.target_node == 1
    bad = cd.place(1, m.views[1, 0], "frontier", 1, 60.0)
    try:
        mgr.commit(bad, T0, 0, FLAGS, [bad], 0.0)
        raise SystemExit
    except AssertionError:
        pass
    assert mgr.active is a


def test_manager_scoring(tmp_path):
    cfg, rng = CFG["manager"], np.random.default_rng(0)
    q = np.array([0.0, 2.0, 1.0, 5.0])
    ps = np.array([0.5, 0.1, 0.9, 0.2])
    pi = [0.7, 0.1, 0.1, 0.1]
    s = scores(q, ps, [1, 0, 0, 0], pi, [0, 0.8, 0, 0], 1.0, [0, 0, 1, 0], [0, 0, 0, 1], 0, 0.5, 0.7, 3.0, cfg)
    qn = (q - 1.5) / 3.0
    ref = qn + 0.5 * np.array([1, 0, 0, 0]) + 0.7 * np.array(pi) + 0.5 * np.array([0, 0.8, 0, 0]) * 0.5
    ref += 0.2 * np.log(ps + 0.05) - np.array([0, 0, 1, 0]) + 0.3 * np.array([0, 0, 0, 1])
    assert np.allclose(s, ref)
    s2 = scores(q, ps, [0] * 4, [0] * 4, [0, 1, 0, 0], 9.0, [0] * 4, [0] * 4, [0, 0, 1, 0], 1.0, 0, 0.5, cfg)
    assert np.allclose(s2, (q - 1.5) + 0.5 * np.array([0, 1, 0, 0]) + 0.2 * np.log(ps + 0.05) + [0, 0, 2, 0])
    e = np.stack([unit(0), unit(1)])
    assert np.allclose(p_intent(unit(0), e, 0.1), [1 / (1 + np.exp(-10)), np.exp(-10) / (1 + np.exp(-10))])
    assert p_intent(None, e, 0.1).tolist() == [0, 0]
    v = np.array([1.0, 3.0, 2.0, 0.5])
    assert pick(v, -1, -1, True, 0, np.random.default_rng(1), cfg | {"epsilon_top3_at_boundaries": 0.0}) == 1
    picks = [pick(v, -1, -1, True, 0, rng, cfg) for _ in range(3000)]
    frac = np.mean([p != 1 for p in picks])
    assert 0.04 < frac < 0.1 and set(picks) == {0, 1, 2}
    assert pick(v, 3, -1, True, 0, rng, cfg | {"epsilon_top3_at_boundaries": 0.0}) == 1
    assert pick(v, 1, -1, False, 11, rng, cfg) is None and pick(v + [0, 0, 1.5, 0], 1, -1, False, 11, rng, cfg) is None
    assert pick(v + [0, 0, 1.51, 0], 1, -1, False, 11, rng, cfg) == 2
    assert pick(v + [0, 0, 1.51, 0], 1, -1, False, 10, rng, cfg) is None
    assert pick(v, 1, 3, False, 0, rng, cfg) == 3 and pick(v, -1, 3, True, 0, rng, cfg) == 3
    assert pick(v[:1], 0, -1, False, 99, rng, cfg) is None
    mgr, m, tables = make(tmp_path)
    propose(mgr, tables)
    a = commit(mgr, T0)
    assert a.kind == "teacher"
    seen = {}

    def score(enc):
        q = np.array([seen.get(x.tobytes(), 0.0) for x in enc])
        return q, np.full(len(enc), 0.5)

    cands = mgr.candidates(T0, 0)
    assert [c.kind for c in cands] == ["frontier"] * 3 + ["keep"]
    fr = cands[0]
    seen[fr.encoder_inputs.astype(np.float32).tobytes()] = 1.0 + 0.3 + 0.49
    for k in range(9 * HZ):
        mgr.tick(T0 + 1 + k, 0, 0, FLAGS)
    assert mgr.decide(T0 + 100, 0, cands, score, False) is None
    for k in range(2 * HZ):
        mgr.tick(T0 + 91 + k, 0, 0, FLAGS)
    assert mgr.decide(T0 + 111, 0, cands, score, False) is None
    seen[fr.encoder_inputs.astype(np.float32).tobytes()] = 1.0 + 0.3 + 0.51
    assert mgr.decide(T0 + 111, 0, cands, score, False) is fr
    mgr.sidecar(dict(lambda_prior=0.5, S_H=1.0))
    assert mgr.decide(T0 + 111, 0, cands, score, False) is fr
    seen[fr.encoder_inputs.astype(np.float32).tobytes()] = 0.5 + 0.3 + 0.49
    assert mgr.decide(T0 + 111, 0, cands, score, False) is None
    cands = mgr.candidates(T0 + 111, 0, recover_armed=True)
    assert [c.kind for c in cands] == ["frontier"] * 3 + ["recover", "keep"]
    assert mgr.decide(T0 + 111, 0, cands, score_const(q=100.0), True).kind == "recover"
    assert mgr.decide(T0 + 111, 0, cands, score_const(q=100.0), False).kind == "recover"
    rc = mgr.commit(cands[3], T0 + 111, 0, FLAGS, cands, 0.0)
    assert mgr.active is rc and mgr.candidates(T0 + 112, 0, recover_armed=True)[-1].kind == "keep"
    assert "recover" not in [c.kind for c in mgr.candidates(T0 + 112, 0, recover_armed=True)]


def test_teacher_replacement_is_boundary(tmp_path):
    mgr, m, tables = make(tmp_path)
    boxes = np.full((6, 4), -1, np.int16)
    boxes[0] = [200, 200, 600, 600]
    propose(mgr, tables, boxes=boxes)
    a = commit(mgr, T0)
    assert not propose(mgr, tables, boxes=boxes) and mgr.teacher is None
    assert propose(mgr, tables, schema_id=2, text=b"kick the box") and mgr.teacher.text == "kick the box"
    assert propose(mgr, tables, schema_id=2, text=b"kick the box", k=2, elem=1, elem_name=b"stars")
    assert mgr.teacher.args == ("stars", 2, None, 0) and mgr.teacher.success["elem"] == 1
    cands = mgr.candidates(T0 + 5, 0)
    assert cands[0] is mgr.teacher and cands[-1].kind == "keep"
    b = mgr.commit(mgr.decide(T0 + 5, 0, cands, score_const(), True), T0 + 5, 0, FLAGS, cands, 0.0)
    r = tables["attempts"].rows
    assert b.instance_id == 2 and b.proposal_id == 3 and r["outcome"][a.row] == SUPERSEDED
    assert r["t_end"][a.row] == T0 + 5
    assert r["successor"][a.row] == 2 and r["successor"][b.row] == -1 and r["proposal_id"][b.row] == 3
    assert r["elem_name"][b.row] == b"stars" and r["k"][b.row] == 2 and r["elem"][b.row] == 1
    assert (r["cand_mask"][b.row] == [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]).all()
    assert np.allclose(r["cands"][b.row][:5].astype(np.float32), np.stack([c.encoder_inputs for c in cands]), atol=1e-3)
    assert len(tables["requests"]) == 0
    mgr.on_event(dict(kind="completion", instance=2), T0 + 50, 2, FLAGS)
    assert mgr.active is None and r["outcome"][b.row] == SUCCESS and r["node_end"][b.row] == 2
    f = commit(mgr, T0 + 51)
    assert f.kind == "frontier"
    assert not propose(mgr, tables, schema_id=3, text=b"jump") and mgr.teacher.text == "jump"
    assert mgr.candidates(T0 + 52, 0)[0].kind == "teacher"
    macro = [dict(control="forward", value="hold", ms=1000)]
    propose(mgr, tables, schema_id=4, macro=json.dumps(macro).encode(), stale=1)
    c = mgr.candidates(T0 + 53, 0)[0]
    assert c.macro == macro and c.stale == 1
    g = mgr.commit(c, T0 + 53, 0, FLAGS, [c], 1.0)
    r = tables["attempts"].rows
    assert g.macro_run == 0 and r["macro_run"][g.row] == 0 and r["macro_ms"][g.row] == 1000 and r["stale"][g.row] == 1
    propose(mgr, tables, schema_id=5, macro=json.dumps(macro).encode())
    h = commit(mgr, T0 + 54, eps_macro=1.0)
    r = tables["attempts"].rows
    assert h.macro_run == 1 and r["macro_run"][h.row] == 1 and r["outcome"][g.row] == SUPERSEDED
    mgr.on_event(dict(kind="life_lost", t=T0 + 60), T0 + 62, 0, FLAGS)
    assert r["outcome"][h.row] == DEATH and r["t_end"][h.row] == T0 + 60 and mgr.active is None
    assert mgr.on_event(dict(kind="completion", instance=9), T0 + 63, 0, FLAGS) is None
    assert mgr.on_event(dict(kind="life_lost", t=T0 + 53), T0 + 70, 0, FLAGS) == "death"
    assert r["outcome"][g.row] == DEATH and r["t_end"][g.row] == T0 + 53 and r["outcome"][h.row] == DEATH


def test_precondition_sequencing(tmp_path):
    mgr, m, tables = make(tmp_path)
    hv, hm = np.array([4.0, 0.0] + [0] * 6, np.float32), np.array([1, 1] + [0] * 6, np.uint8)
    propose(mgr, tables, pre_at_node=3)
    c = mgr.decide(T0, 0, mgr.candidates(T0, 0), score_const(), True)
    assert c.kind == "teacher" and c.preconditions == [dict(at_node=3)]
    ch = mgr.preconditions(c, 0, hv, hm, m.hops)
    assert ch.kind == "child" and ch.success["node"] == 3 and ch.family == FAMILY.index("place") and ch.hops == 3
    assert ch.source == SOURCE.index("teacher") and mgr.queued is c and mgr.teacher is None
    a = mgr.commit(ch, T0, 0, FLAGS, [ch], 0.0)
    assert a.kind == "child" and a.hops_at_start == 3 and a.target_node == 3 and a.instance_id == 1
    assert mgr.decide(T0 + 1, 0, mgr.candidates(T0 + 1, 0), score_const(), False) is None
    assert mgr.on_event(dict(kind="completion", instance=1), T0 + 40, 3, FLAGS) == "completion"
    p = mgr.decide(T0 + 40, 3, mgr.candidates(T0 + 40, 3), score_const(), True)
    assert p is c and mgr.queued is None and mgr.preconditions(p, 3, hv, hm, m.hops) is p
    b = mgr.commit(p, T0 + 40, 3, FLAGS, [p], 0.0)
    r = tables["attempts"].rows
    assert b.instance_id == 2 and b.proposal_id == 0 and r["successor"][a.row] == 2 and r["outcome"][a.row] == SUCCESS
    mgr.on_event(dict(kind="reset"), T0 + 50, 0, FLAGS)
    propose(mgr, tables, pre_at_node=4, sent_frame_t=T0 + 51, issued_t=T0 + 51)
    c = mgr.candidates(T0 + 51, 0)[0]
    ch = mgr.preconditions(c, 0, hv, hm, m.hops)
    mgr.commit(ch, T0 + 51, 0, FLAGS, [ch], 0.0)
    assert mgr.queued is c
    for k in range(600):
        mgr.tick(T0 + 52 + k, 0, 0, FLAGS)
    assert mgr.active is None and mgr.queued is None
    assert mgr.decide(T0 + 700, 0, mgr.candidates(T0 + 700, 0), score_const(), True).kind == "frontier"
    propose(mgr, tables, pre_at_node=1, sent_frame_t=T0 + 701, issued_t=T0 + 701)
    c = mgr.candidates(T0 + 701, 0)[0]
    assert mgr.preconditions(c, 0, hv, hm, m.hops) is None and mgr.teacher is None
    q = tables["requests"].rows
    assert q["reason"][-1] == LIVE_REASON.index("precondition") and q["text"][-1] == b"open the big door"
    propose(mgr, tables, pre_elem=1, pre_min=1, sent_frame_t=T0 + 702, issued_t=T0 + 702)
    c = mgr.candidates(T0 + 702, 0)[0]
    assert c.preconditions == [dict(counter_elem=1, counter_min=1)]
    assert mgr.preconditions(c, 0, hv, hm, m.hops) is None and len(q) + 1 == len(tables["requests"])
    hv[1] = 1
    propose(mgr, tables, pre_elem=1, pre_min=1, sent_frame_t=T0 + 703, issued_t=T0 + 703)
    c = mgr.candidates(T0 + 703, 0)[0]
    assert mgr.preconditions(c, 0, hv, hm, m.hops) is c
    hm[1] = 0
    assert mgr.preconditions(c, 0, hv, hm, m.hops) is None
    propose(mgr, tables, pre_at_node=0, sent_frame_t=T0 + 704, issued_t=T0 + 704)
    c = mgr.candidates(T0 + 704, 0)[0]
    assert mgr.preconditions(c, 0, hv, hm, m.hops) is c


def student(m, **over):
    st = dict(
        intent_next=rand_unit(3),
        type_logits=np.eye(8)[TYPE.index("navigate")],
        succ_logits=np.eye(6)[ST.index("place_transition")],
        elem_logits=np.eye(9)[8],
        k=1.0,
        tnode=m.views[2, 0],
        grounder=None,
        F=np.arange(R * C * 128, dtype=np.float32).reshape(R * C, 128) / 1000,
        grid=(R, C),
        hud=["lives", "stars"],
    )
    st.update(over)
    return st


def test_student_proposal_decoding(tmp_path):
    mgr, m, tables = make(tmp_path)
    mgr.sidecar(
        dict(intent_cos=0.5, intent_switches=50, contract_type_acc=0.7, contract_success_acc=0.7, grounder_iou=0.31)
    )
    st = student(m)
    c = mgr.candidates(T0, 0, st)[0]
    assert c.kind == "student" and c.success["type"] == ST.index("node_reached") and c.success["node"] == 2
    assert c.family == FAMILY.index("place") and c.target_node == 2 and c.hops == 2 and c.ttl_s == 60
    assert c.source == SOURCE.index("self") and c.target_source == 1 and c.targets == [] and c.text == "self proposal"
    assert np.allclose(c.e_g, st["intent_next"]) and c.encoder_inputs[672] == 1 and c.encoder_inputs[929] == 0
    assert np.allclose(c.encoder_inputs[416:672], unit(2)) and c.encoder_inputs[256 + FAMILY.index("place")] == 1
    assert c.encoder_inputs[940 + SOURCE.index("self")] == 1 and c.args == (None, None, 2)
    assert "student" not in [x.kind for x in mgr.candidates(T0, 0, student(m, tnode=rand_unit(9)))]
    assert "student" not in [x.kind for x in mgr.candidates(T0, 1, student(m))]
    assert "student" not in [x.kind for x in mgr.candidates(T0, 0, student(m, tnode=m.views[1, 0]))]
    logits = np.zeros(R * C)
    logits[5 * C + 7] = 9
    c = mgr.candidates(T0, 0, student(m, grounder=(logits, 0.9)))[0]
    assert c.success["type"] == ST.index("place_transition") and c.family == 0 and c.target_node == 2
    t = c.targets[0]
    idx = [(5 + dy) * C + 7 + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    assert np.allclose(t["tgt_feat"], st["F"][idx].mean(0)) and t["valid"] == 1 and t["area"] == 9 / (R * C)
    assert np.allclose([t["cx"], t["cy"]], [7.5 / C, 5.5 / R]) and t["box"] == [266, 300, 466, 450]
    assert np.allclose(c.encoder_inputs[284:412], t["tgt_feat"]) and c.encoder_inputs[415] == 1
    c = mgr.candidates(T0, 0, student(m, grounder=(logits, 0.4)))[0]
    assert c.success["type"] == ST.index("node_reached")
    tv = dict(succ_logits=np.eye(6)[ST.index("teacher_verify")], type_logits=np.eye(8)[TYPE.index("other")])
    assert mgr.candidates(T0, 0, student(m, **tv))[0].success["type"] == ST.index("teacher_verify")
    mgr.teacher_on = False
    assert "student" not in [x.kind for x in mgr.candidates(T0, 0, student(m, **tv))]
    mgr.teacher_on = True
    cnt = dict(succ_logits=np.eye(6)[ST.index("counter")], type_logits=np.eye(8)[TYPE.index("collect")], k=2.4)
    c = mgr.candidates(T0, 0, student(m, elem_logits=np.eye(9)[1], **cnt))[0]
    assert c.args == ("stars", 2, None) and c.success["elem"] == 1 and c.success["elem_name"] == "stars"
    assert c.family == 0 and c.encoder_inputs[282] == np.float32(np.log1p(2)) and c.encoder_inputs[283] == 1
    assert "student" not in [x.kind for x in mgr.candidates(T0, 0, student(m, **cnt))]
    table = SchemaTable(CFG["schemas"])
    e = st["intent_next"]
    table.assign(e, "collect a star", TYPE.index("collect"), ST.index("counter"), ("stars", 1, None))
    table.assign(rand_unit(11), "enter the castle", TYPE.index("navigate"), ST.index("place_transition"), (None,) * 3)
    table.update(2, "success", 50.0, 0.0)
    table.update(1, "timeout", 100.0, 0.0)
    mgr.schemas = table
    cs = [x for x in mgr.candidates(T0, 0, student(m, elem_logits=np.eye(9)[1], **cnt)) if x.kind == "student"]
    assert [x.text for x in cs] == ["collect a star", "collect a star", "enter the castle"]
    assert [x.schema_id for x in cs] == [1, 1, 2] and [x.ttl_s for x in cs] == [180, 180, 100]
    assert cs[2].success["type"] == ST.index("node_reached") and cs[2].target_node == 2
    assert cs[2].args == (None, None, 2)
    assert np.allclose(cs[2].e_g, table.c[1]) and cs[1].args == ("stars", 1, None)
    mgr.ledger.done = [
        dict(schema_id=2, args=(None, None, 2), success=cd.NODE_REACHED, t=T0 - 100, node=2, soft=False, undone=False)
    ]
    cs = [x for x in mgr.candidates(T0, 0, student(m, elem_logits=np.eye(9)[1], **cnt)) if x.kind == "student"]
    assert [x.schema_id for x in cs] == [1, 1]
    mgr.ledger.done[0]["undone"] = True
    cands = mgr.candidates(T0, 0, student(m, elem_logits=np.eye(9)[1], **cnt))
    assert len(cands) == 6 and mgr.e_g_hat is not None and [x.kind for x in cands] == ["student"] * 3 + ["frontier"] * 3
    a = mgr.commit(cands[0], T0, 0, FLAGS, cands, 0.0)
    assert a.source == SOURCE.index("self") and a.ttl_s == 180 and a.target_source == 1
    assert tables["attempts"].rows["target_source"][a.row] == 1 and tables["attempts"].rows["schema_id"][a.row] == 1


def test_student_candidates_gated(tmp_path):
    mgr, m, _ = make(tmp_path)
    metrics = dict(
        intent_cos=0.5, intent_switches=50, contract_type_acc=0.7, contract_success_acc=0.7, grounder_iou=0.3
    )
    assert mgr.lambda_self == 0
    assert not any(c.source == cd.SELF for c in mgr.candidates(T0, 0, student(m)))
    for key, value in (
        ("intent_cos", 0.49),
        ("intent_switches", 49),
        ("contract_type_acc", 0.69),
        ("contract_success_acc", 0.69),
    ):
        mgr.sidecar(dict(metrics, **{key: value}))
        assert not any(c.source == cd.SELF for c in mgr.candidates(T0, 0, student(m)))
    mgr.sidecar(metrics)
    logits = np.zeros(R * C)
    logits[42] = 8
    cs = [c for c in mgr.candidates(T0, 0, student(m, grounder=(logits, 1.0))) if c.source == cd.SELF]
    assert len(cs) == 1 and cs[0].success["type"] == cd.NODE_REACHED and cs[0].targets == []
    mgr.sidecar(dict(grounder_iou=0.31))
    cs = [c for c in mgr.candidates(T0, 0, student(m, grounder=(logits, 1.0))) if c.source == cd.SELF]
    assert len(cs) == 1 and cs[0].success["type"] == ST.index("place_transition") and cs[0].targets


def test_recover_ttl_wall_clock(tmp_path):
    mgr, _, tables = make(tmp_path)
    controls = dict(pause_controls=["START", "MENU"], back="B")
    now, tick = 1000.0, T0
    for _ in range(30):
        tick += 1
        mgr.tick(tick, 0, True, FLAGS, now)
    assert mgr.armed
    for step in range(3):
        cs = mgr.candidates(tick, 0)
        c = next(c for c in cs if c.kind == "recover")
        a = mgr.commit(c, tick, 0, FLAGS, cs, 0, now)
        assert mgr.recover_macro(controls) == (
            []
            if step == 0
            else [dict(control=n, value="tap", ms=100) for n in (controls["pause_controls"] if step == 1 else ["B"])]
        )
        assert mgr.tick(tick + 1, 0, True, FLAGS, now + 59.9) is None and mgr.active is a
        assert mgr.tick(tick + 2, 0, True, FLAGS, now + 60) == "timeout" and mgr.active is None
        assert not mgr.attempts and not mgr.shelved
        assert not any(c.kind == "recover" for c in mgr.candidates(tick + 3, 0))
        assert mgr.tick(tick + 3, 0, True, FLAGS, now + 89.9) is None
        assert mgr.tick(tick + 4, 0, True, FLAGS, now + 90) == "recover"
        now, tick = now + 90, tick + 4
    assert mgr.recover_stuck_long and mgr.recover_step == 3
    assert list(tables["attempts"].rows["outcome"]) == [TIMEOUT] * 3
    assert list(tables["requests"].rows["reason"]) == [LIVE_REASON.index("stuck")]


def test_unconfirmed_completion_pays_zero(tmp_path):
    from types import SimpleNamespace

    from couch.memory.ledger import Ledger as RealLedger
    from couch.perception.hud import HudSource
    from couch.verifier.confirm import Verifier

    mgr, m, tables = make(tmp_path)
    mgr.ledger = led = RealLedger(Table.open(tmp_path / "events", "ledger", "w"), HZ)
    h = HudSource(CFG["perception"]["hud"]["source"], HZ)
    tracker = SimpleNamespace(area_hist=np.full((6, 50), 0.2), changed=np.ones(6))
    labels = Table.open(tmp_path / "events", "verify_labels", "w")
    v = Verifier(CFG, HZ, led, h, tracker, tables["requests"], labels, np.random.default_rng(0))
    for attempt in range(3):
        propose(mgr, tables, success=ST.index("place_transition"), type=TYPE.index("navigate"))
        a = commit(mgr, T0 + attempt * 10)
        v.start(a, a.t_start, 0, None)
        v.hist.append(0)
        ev = v.check(a, a.t_start + 1, 3, True, False, 1, 0, m.hops, False)
        assert ev["soft"] and ev["paid"] == 0 and not ev["capped"] and not ev["crossing"]
        mgr.on_event(ev, ev["t"], 3, FLAGS)
        assert tables["attempts"].rows["outcome"][a.row] == 5
        assert tables["attempts"].rows["n_attempts"][a.row] == attempt + 1
    assert not led.events("crossing") and not any(r["paid"] for r in led.events("completion"))
    assert all(not r["undone"] for r in led.done_for_guards(3, m.hops))
    assert all(r["undone"] for r in led.done_for_guards(0, m.hops))
    assert mgr.shelved[mgr.pair(a)] == ev["t"] + 15 * 60 * HZ


def test_completion_cap(tmp_path):
    from types import SimpleNamespace

    from couch.memory.ledger import Ledger as RealLedger
    from couch.perception.hud import HudSource
    from couch.verifier.confirm import Verifier

    mgr, m, tables = make(tmp_path)
    mgr.ledger = led = RealLedger(Table.open(tmp_path / "events", "ledger", "w"), HZ)
    h = HudSource(CFG["perception"]["hud"]["source"], HZ)
    h.schema([dict(name="stars", type="counter")])
    tracker = SimpleNamespace(area_hist=np.zeros((6, 50)), changed=np.zeros(6))
    labels = Table.open(tmp_path / "events", "verify_labels", "w")
    v = Verifier(CFG, HZ, led, h, tracker, tables["requests"], labels, np.random.default_rng(0))
    for attempt in range(4):
        t = T0 + attempt * 100
        propose(mgr, tables, success=cd.COUNTER, elem=0, elem_name=b"stars", k=1)
        a = commit(mgr, t)
        v.start(a, t, 0, None)
        h.label(t, 0, attempt)
        h.label(t + 30, 0, attempt + 1)
        ev = v.check(a, t + 30, 0, False, False, 1, 0, m.hops, False)
        assert not ev["soft"] and ev["paid"] == (attempt < 3) and ev["capped"] == (attempt == 3)
        mgr.on_event(ev, ev["t"], 0, FLAGS)
    assert tables["attempts"].rows["outcome"].tolist() == [SUCCESS] * 4
    assert mgr.shelved[mgr.pair(a)] == ev["t"] + 3600 * HZ
    assert tables["attempts"].rows["shelved_until"][-1] == mgr.shelved[mgr.pair(a)]
    assert [e["paid"] for e in led.events("completion")] == [1, 1, 1, 0]


def test_state_change_completion_keeps_target_identity(tmp_path):
    from types import SimpleNamespace

    from couch.memory.ledger import Ledger as RealLedger
    from couch.perception.hud import HudSource
    from couch.verifier.confirm import Verifier

    mgr, m, tables = make(tmp_path)
    root = tmp_path / "events"
    mgr.ledger = led = RealLedger(Table.open(root, "ledger", "w"), HZ)
    h = HudSource(CFG["perception"]["hud"]["source"], HZ)
    tracker = SimpleNamespace(area_hist=np.zeros((6, 50)), changed=np.ones(6))
    v = Verifier(
        CFG, HZ, led, h, tracker, tables["requests"], Table.open(root, "verify_labels", "w"), np.random.default_rng(0)
    )
    for i, track in enumerate((15, 27)):
        propose(mgr, tables, target_track=track)
        a = commit(mgr, T0 + i * 100)
        assert a.args == (None, None, None, track)
        assert tables["attempts"].rows[a.row]["target_track"] == a.success["target_track"] == track
        v.start(a, a.t_start, 0, None)
        for offset in range(20):
            ev = v.check(a, a.t_start + offset, 0, False, False, 1, 0, m.hops, False)
        assert ev["soft"] and not ev["paid"] and ev["args"] == a.args
        mgr.on_event(ev, ev["t"], 0, FLAGS)
    reader = RealLedger(Table.open(root, "ledger"), HZ)
    reader.sync()
    assert [r["args"] for r in reader.done()] == [(None, None, None, t) for t in (15, 27)]
    assert reader.completions_since(1, (None, None, None, 15), 0) == 1
    assert reader.completions_since(1, (None, None, None, 28), 0) == 0
    assert mgr.attempts[(1, (None, None, None, 15))] == mgr.attempts[(1, (None, None, None, 27))] == 1
    mgr.schemas = SchemaTable(CFG["schemas"])
    mgr.schemas.assign(a.e_g, a.text, a.type, cd.STATE_CHANGE, a.args)
    mgr.sidecar(
        dict(intent_cos=0.5, intent_switches=50, contract_type_acc=0.7, contract_success_acc=0.7, grounder_iou=0.4)
    )
    st = student(
        m,
        intent_next=a.e_g,
        succ_logits=np.eye(6)[cd.STATE_CHANGE],
        type_logits=np.eye(8)[TYPE.index("interact")],
        grounder=(np.zeros(R * C), 0.9),
    )
    assert not any(c.source == cd.SELF for c in mgr.candidates(T0 + 200, 0, st))
