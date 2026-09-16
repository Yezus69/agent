from types import SimpleNamespace

import numpy as np
import pytest

from couch.manager import candidates as cd
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher.guards import SOURCE, TYPE, apply, same_criterion
from couch.tests.test_guards import CFG, ctx, js
from couch.tests.test_manager import T0, commit, make, propose

TEXT = "Reach the visible open ground."
EVIDENCE = "The character stands on the visible open ground."
CHANGED = "The character faces the opening from the visible open ground."
BOX = [300, 300, 700, 700]


def waypoint(evidence=EVIDENCE, type_="navigate", boxed=False):
    return js(
        text=TEXT,
        type=type_,
        success=dict(type="teacher_verify", completion_evidence=evidence),
        targets=[dict(label="open ground", box_2d=BOX)] if boxed else [],
    )


@pytest.mark.parametrize("type_", ["navigate", "other"])
@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("lost", [False, True])
@pytest.mark.parametrize("evidence", [EVIDENCE, CHANGED])
def test_teacher_repeats_require_same_visual_predicate(type_, boxed, lost, evidence):
    context = ctx(full_contract=True)
    active, reason = apply(waypoint(type_=type_, boxed=boxed), context)
    assert reason == "new"
    context.update(active=active, active_instance=active.instance_id, lost=lost)
    proposal, reason = apply(waypoint(evidence, type_, boxed), context)
    if evidence == EVIDENCE:
        assert proposal is None and reason == "keep"
    else:
        assert reason == "new" and proposal.success["evidence"] == CHANGED
        assert proposal.instance_id != active.instance_id


@pytest.mark.parametrize("evidence", [None, ""])
def test_missing_predicate_does_not_match(evidence):
    active, _ = apply(waypoint(evidence), ctx())
    assert not same_criterion(evidence, active)
    assert not same_criterion(EVIDENCE, active)


def test_exact_visual_predicate_does_not_keep_non_teacher_goal():
    context = ctx(full_contract=True)
    active, _ = apply(waypoint(), context)
    active.source = SOURCE.index("self")
    context.update(active=active, active_instance=active.instance_id)
    proposal, reason = apply(waypoint(), context)
    assert reason == "new" and proposal.instance_id != active.instance_id


@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("evidence", [EVIDENCE, CHANGED])
def test_manager_repeats_require_same_stored_predicate(tmp_path, boxed, evidence):
    manager, _, tables = make(tmp_path)
    manager.full_contract = True
    fields = dict(text=TEXT.encode(), type=TYPE.index("navigate"), success=cd.TEACHER_VERIFY)
    if boxed:
        boxes = np.full((6, 4), -1, np.int16)
        boxes[0] = BOX
        fields["boxes"] = boxes
    propose(manager, tables, evidence=EVIDENCE.encode(), **fields)
    active = commit(manager, T0)
    changed = propose(manager, tables, evidence=evidence.encode(), tag_instance=active.instance_id, **fields)
    assert manager.active is active and active.success["evidence"] == EVIDENCE
    assert tables["attempts"].rows[active.row]["evidence"] == EVIDENCE.encode()
    assert changed == (evidence != EVIDENCE)
    if evidence == EVIDENCE:
        assert manager.teacher is None and manager.kept.success["evidence"] == EVIDENCE
    else:
        assert manager.kept is None and manager.teacher.success["evidence"] == CHANGED


@pytest.mark.parametrize("evidence", [EVIDENCE, CHANGED])
def test_queued_goal_does_not_hide_changed_visual_predicate(tmp_path, evidence):
    manager, _, tables = make(tmp_path)
    fields = dict(text=TEXT.encode(), type=TYPE.index("navigate"), success=cd.TEACHER_VERIFY)
    propose(manager, tables, evidence=EVIDENCE.encode(), **fields)
    manager.queued, manager.teacher = manager.teacher, None
    propose(manager, tables, evidence=evidence.encode(), **fields)
    assert manager.queued.success["evidence"] == EVIDENCE
    if evidence == EVIDENCE:
        assert manager.teacher is None
    else:
        assert manager.teacher.success["evidence"] == CHANGED


def test_visual_predicate_survives_teacher_storage_manager_and_active_context(tmp_path):
    context = ctx(full_contract=True, t=T0, tag=dict(instance=0, t=T0 - 20))
    contract, reason = apply(waypoint(), context)
    assert reason == "new"
    manager, _, tables = make(tmp_path, context["schemas"])
    teacher = TeacherLoop.__new__(TeacherLoop)
    teacher.tables, teacher.schemas, teacher.run_dir = tables, context["schemas"], tmp_path
    teacher.cfg, teacher.tc, teacher.hz = CFG, CFG["teacher"], 10
    teacher.source = SimpleNamespace(
        rows=lambda name: tables[name].rows,
        active=lambda t: tables["attempts"].rows[-1] if len(tables["attempts"]) else None,
        snapshot=lambda: None,
        node=lambda t: 0,
        stats=lambda: {},
        grid=(15, 20),
    )
    teacher.slot, teacher.proposals, teacher.n = lambda name: -1, {}, dict(proposed=0, stale=0)
    teacher.propose(contract, dict(tag=context["tag"]), T0)
    assert tables["contracts"].rows[0]["evidence"] == EVIDENCE.encode()
    assert cd.from_row(tables["contracts"].rows[0]).success["evidence"] == EVIDENCE
    manager.proposals(tables["contracts"].rows)
    active = commit(manager, T0)
    assert active.success["evidence"] == EVIDENCE
    assert tables["attempts"].rows[active.row]["evidence"] == EVIDENCE.encode()
    assert EVIDENCE in teacher.active_str(T0, {})
    teacher.hud = SimpleNamespace(current=lambda t: ([], [], []))
    teacher.elements, teacher.boxes, teacher.track_counts = [], [], {}
    teacher.embed, teacher.macro_controls = context["embed"], context["macro_controls"]
    teacher.spec = context["action_spec"]
    teacher.done, teacher.shelved_now = lambda cur: [], lambda t: {}
    guarded = teacher.guard_ctx(dict(tag=dict(instance=active.instance_id, t=T0), payload={}), T0)
    assert guarded["active"] is contract
    assert same_criterion(EVIDENCE, guarded["active"])
    assert not same_criterion(CHANGED, guarded["active"])
