import copy
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from couch.adapter.sm64 import SPEC
from couch.manager import candidates as cd
from couch.memory import replay
from couch.memory.ledger import Ledger
from couch.memory.replay import LEDGER_KIND, TABLES, VERIFY_REASON, Table
from couch.memory.schemas import SchemaTable
from couch.runtime.actor import Actor
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher import guards
from couch.tests.test_guards import ctx, js
from couch.tests.test_manager import CFG, FLAGS, T0, commit, make, propose, row
from couch.tests.test_transition_review import enabled
from couch.tests.test_verifier import answer, run
from couch.verifier.typed import MENU, PLACE, TEACHER


@pytest.fixture(autouse=True)
def small_tables(monkeypatch):
    monkeypatch.setattr(replay, "CHUNK", 16)


def live_fixture(tmp_path):
    mgr, topomap, tables = make(tmp_path / "manager")
    propose(
        mgr,
        tables,
        type=guards.TYPE.index("navigate"),
        success=PLACE,
        text=b"Pass through the opening",
        evidence=b"The character is inside the room",
    )
    old = commit(mgr, T0)
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.tc = copy.deepcopy(CFG["teacher"])
    loop.tc["grounding"] = dict(enabled=True, menu_check=True)
    loop.hz, loop.spec, loop.elements = 10, SPEC, []
    loop.run_dir = tmp_path
    loop.schemas = SchemaTable(CFG["schemas"])
    tables["clip_labels"] = Table.open(tmp_path / "manager/replay", "clip_labels", "w")
    tables["ledger"] = Table.open(tmp_path / "manager/replay", "ledger", "w")
    loop.tables = tables
    loop.source = SimpleNamespace(
        rows=lambda name: tables[name].rows,
        jpeg=lambda tick: f"frame {tick}".encode(),
        active=lambda t: tables["attempts"].rows[old.row],
    )
    loop.root = dict(verify_text="", elems=[])
    loop.n = dict(rejected=0, requeried=0, proposed=0, stale=0)
    loop.verdicts, loop.proposals, loop.self_status = [], {}, {}
    loop.push, loop.ground_labels, loop.narrative = Mock(), Mock(), Mock()
    loop.guard_ctx = lambda job, t: ctx(
        t=t,
        tag=job["tag"],
        schemas=loop.schemas,
        idm_armed=True,
        ctrl=1.0,
        pause_recent=False,
        tracked=False,
        active_instance=old.instance_id,
    )
    job = dict(tag=dict(instance=old.instance_id, t=T0 + 200), payload={})
    job["grounding"] = [
        dict(
            kind="MENU_VISIBLE",
            accepted=True,
            explicit_absence=False,
            source_sha256=hashlib.sha256(loop.source.jpeg(job["tag"]["t"])).hexdigest(),
        )
    ]
    proposal = js(
        type="menu",
        text="Dismiss the readable panel",
        success=dict(type="menu_cleared"),
        macro=[dict(control="A", value="tap", ms=200)],
    )
    proposal.update(
        progress="partial",
        damage="none",
        situation="Readable dialogue is visible",
        hud_changed=False,
        narrative_delta={},
    )
    return mgr, topomap, tables, old, loop, job, proposal


@pytest.mark.parametrize("fault", ["missing", "rejected", "unknown", "wrong_source", "pre_reset", "disabled"])
def test_unverified_panel_never_gets_trusted_proposal(tmp_path, fault):
    mgr, topomap, tables, old, loop, job, proposal = live_fixture(tmp_path)
    proposal["menu_verified"] = True
    if fault == "missing":
        job["grounding"] = []
    elif fault in ("rejected", "unknown"):
        job["grounding"][0]["accepted"] = False
        job["grounding"][0]["explicit_absence"] = fault == "rejected"
    elif fault == "wrong_source":
        job["grounding"][0]["source_sha256"] = "0" * 64
    elif fault == "pre_reset":
        tables["ledger"].append(kind=LEDGER_KIND.index("reset"), t=T0 + 201)
    else:
        loop.tc["grounding"]["menu_check"] = False
    loop.live(proposal, job, T0 + 210)
    assert len(tables["contracts"]) == 1 and not loop.proposals
    assert loop.n["rejected"] == 1


def test_old_contract_layout_reads_without_acquiring_verification(tmp_path):
    legacy = [field for field in TABLES["contracts"] if field[0] != "menu_verified"]
    table = Table(tmp_path, "contracts", legacy, "w")
    row(table, type=guards.TYPE.index("menu"), success=MENU)
    opened = Table.open(tmp_path, "contracts", "r")
    assert "menu_verified" not in opened.dtype.names
    candidate = cd.from_row(opened.rows[0])
    assert candidate.menu_verified is False


@pytest.mark.parametrize("fault", ["legacy", "stale", "self", "reset"])
def test_manager_does_not_promote_untrusted_menu_proof(tmp_path, fault):
    mgr, topomap, tables = make(tmp_path)
    mgr.menu_blocked = True
    values = dict(type=guards.TYPE.index("menu"), success=MENU, menu_verified=1)
    if fault == "legacy":
        values["menu_verified"] = 0
    elif fault == "stale":
        values["stale"] = 1
    elif fault == "self":
        values["source"] = guards.SOURCE.index("self")
    else:
        mgr.reset_t = T0
    propose(mgr, tables, **values)
    assert mgr.teacher is None
    assert not any(c.type == guards.TYPE.index("menu") for c in mgr.candidates(T0, 0))


@pytest.mark.parametrize("fault", ["legacy", "stale", "self", "reset", "verified"])
def test_menu_proof_is_checked_before_same_goal_keep(tmp_path, fault):
    mgr, topomap, tables = make(tmp_path)
    values = dict(type=guards.TYPE.index("menu"), success=MENU, menu_verified=1)
    propose(mgr, tables, **values)
    active = commit(mgr, T0)
    assert active.menu_verified
    mgr.menu_blocked = True
    values.update(sent_frame_t=T0 + 10, tag_instance=active.instance_id)
    if fault == "legacy":
        values["menu_verified"] = 0
    elif fault == "stale":
        values["stale"] = 1
    elif fault == "self":
        values["source"] = guards.SOURCE.index("self")
    elif fault == "reset":
        mgr.reset_t = T0 + 11
    propose(mgr, tables, **values)
    assert (mgr.kept is not None) == (fault == "verified")
    assert mgr.active is active


@pytest.mark.parametrize("answer_value", [0, 1, 2])
def test_verified_panel_reaches_independent_completion_then_menu_and_next_goal(tmp_path, answer_value):
    mgr, topomap, tables, old, loop, job, proposal = live_fixture(tmp_path)
    mgr.menu_blocked = True
    loop.live(proposal, job, T0 + 210)
    record = tables["contracts"].rows[-1]
    assert job["verdict"] == "new" and record["menu_verified"] == 1 and not record["stale"]
    assert record["sent_frame_t"] == T0 + 200 and record["tag_instance"] == old.instance_id
    mgr.proposals(tables["contracts"].rows)
    candidate = mgr.teacher
    assert candidate.menu_verified and candidate in mgr.candidates(T0 + 210, 0)
    v, led, tr, req, labels, _ = enabled(tmp_path / "verify", PLACE)
    v.ledger = led = Ledger(tables["ledger"], 10)
    tables["verify_labels"] = labels
    v.start(old, T0, 0, None)
    run(v, old, [T0], 0, topomap.hops)
    actor = Actor.__new__(Actor)
    actor.manager, actor.map, actor.verifier, actor.hz = mgr, topomap, v, 10
    actor.rd, actor.replay = dict(contracts=tables["contracts"]), SimpleNamespace(m=dict(node_id=np.zeros(4000, int)))
    actor.forced, actor.req_t, actor.lf = True, T0, FLAGS
    actor.current_candidates = [candidate, cd.keep(old)]
    actor.result = dict(Q=np.zeros((1, 2)), succ=np.full((1, 2), 0.5))
    actor.eps_macro = lambda t: 1.0
    actor.on_commit = lambda active, t, node: v.start(active, t, node, None)
    Actor.decide(actor, T0 + 210, 0, None, None, True)
    assert mgr.active is old and v.waiting(T0 + 211) and not led.rows
    assert req.rows[-1]["reason"] == VERIFY_REASON.index("goal_switch")
    answer(labels, old.instance_id, T0, T0 + 199, 1, T0 + 215)
    assert v.resolve() is None and not led.rows
    answer(labels, old.instance_id, T0, T0 + 200, answer_value, T0 + 220)
    run(v, old, [T0 + 220], 0, topomap.hops)
    event = v.resolve()
    if answer_value != 1:
        assert event is None and not led.rows
        Actor.decide(actor, T0 + 220, 0, None, None, False)
        assert tables["attempts"].rows[old.row]["outcome"] == guards.OUTCOME.index("superseded")
        return
    assert event["paid"] == 1 and event["confirmation"] == 1 and event["crossing"]
    mgr.on_event(event, T0 + 220, 0, FLAGS)
    Actor.decide(actor, T0 + 220, 0, None, None, False)
    menu = mgr.active
    assert menu.type == guards.TYPE.index("menu") and menu.menu_verified and menu.macro_run
    assert tables["attempts"].rows[old.row]["outcome"] == guards.OUTCOME.index("success")
    completed = loop.done_str(led.done_for_guards(0, topomap.hops))
    assert "independent VERIFY confirmed this historical criterion" in str(completed)
    assert old.success["evidence"] in str(completed)
    actions, mask = guards.decode_macro(menu.macro, SPEC, 10, True)
    neutral = guards.neutral(SPEC)
    assert len(actions) == 2 and mask.all() and np.any(actions[0] != neutral) and np.array_equal(actions[1], neutral)
    propose(
        mgr,
        tables,
        issued_t=T0 + 260,
        sent_frame_t=T0 + 250,
        tag_instance=menu.instance_id,
        type=guards.TYPE.index("other"),
        success=TEACHER,
        text=b"Inspect the visible route",
        schema_id=2,
    )
    actor.current_candidates = [mgr.teacher, cd.keep(menu)]
    actor.forced = True
    run(v, menu, [T0 + 240], 0, topomap.hops)
    Actor.decide(actor, T0 + 260, 0, None, None, True)
    assert mgr.active is menu and v.waiting(T0 + 261)
    answer(labels, menu.instance_id, T0 + 220, T0 + 250, 1, T0 + 270)
    run(v, menu, [T0 + 270], 0, topomap.hops)
    event = v.resolve()
    assert event["success"] == MENU and event["confirmation"] == 1 and event["paid"] == 1
    mgr.on_event(event, T0 + 270, 0, FLAGS)
    Actor.decide(actor, T0 + 270, 0, None, None, False)
    assert mgr.active.text == "Inspect the visible route"
    assert tables["attempts"].rows[menu.row]["outcome"] == guards.OUTCOME.index("success")
    assert len(led.events("completion")) == 2
