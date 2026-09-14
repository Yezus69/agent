from types import SimpleNamespace

import numpy as np
import pytest

from couch.manager import candidates as cd
from couch.memory.replay import TABLES, VERIFY_REASON
from couch.runtime.actor import Actor
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher import guards, prompts
from couch.teacher.admission import Admission
from couch.tests.test_guards import ctx, js
from couch.tests.test_manager import FLAGS, T0, commit, propose
from couch.tests.test_manager import make as manager
from couch.tests.test_transition_review import enabled
from couch.tests.test_verifier import CFG, answer, run
from couch.verifier.typed import COUNTER, MENU, NODE, PLACE, STATE, TEACHER


def proposal(**over):
    return dict(tag_instance=1, sent_frame_t=1200, source=0, stale=0, **over)


@pytest.mark.parametrize("st", [PLACE, STATE, MENU, TEACHER])
@pytest.mark.parametrize("ans", [0, 1, 2])
def test_switch_requests_independent_evidence_without_live_achieved(tmp_path, st, ans):
    v, led, tr, req, labels, goal = enabled(tmp_path, st)
    goal.kind = "teacher"
    assert v.before_switch(proposal(), 1240, lambda tick: 3)
    assert v.waiting(1241) and len(req) == 1 and not led.rows
    row = req.rows[0]
    assert (row["before_t"], row["after_t"], row["reason"]) == (1000, 1200, VERIFY_REASON.index("goal_switch"))
    answer(labels, 2, 1000, 1200, 1, 1242)
    answer(labels, 1, 999, 1200, 1, 1242)
    answer(labels, 1, 1000, 1201, 1, 1242)
    assert v.resolve() is None and not led.rows
    answer(labels, 1, 1000, 1200, ans, 1245)
    run(v, goal, [1245], 3, lambda a, b: -1)
    event = v.resolve()
    assert bool(event) == (ans == 1)
    if event:
        assert event["instance"] == 1 and event["paid"] == 1 and event["confirmation"] == 1
        assert event["crossing"] == (st == PLACE)
    assert not v.waiting(1246)
    assert not v.before_switch(proposal(), 2000, lambda tick: 3)
    assert len(req) == 1


@pytest.mark.parametrize(
    "problem", ["tag", "early", "future", "stale", "source", "recover", "off", "disabled", "counter", "node"]
)
def test_switch_rejects_ineligible_or_unbound_source(tmp_path, problem):
    v, led, tr, req, labels, goal = enabled(tmp_path, MENU)
    goal.kind = "teacher"
    p = proposal()
    if problem == "tag":
        p["tag_instance"] = 2
    elif problem == "early":
        p["sent_frame_t"] = 1019
    elif problem == "future":
        p["sent_frame_t"] = 1300
    elif problem == "stale":
        p["stale"] = 1
    elif problem == "source":
        p["source"] = guards.SOURCE.index("self")
    elif problem == "recover":
        goal.kind = "recover"
    elif problem == "off":
        v.teacher_on = False
    elif problem == "disabled":
        v.review_gap = 0
    else:
        goal.success["type"] = COUNTER if problem == "counter" else NODE
    assert not v.before_switch(p, 1240, lambda tick: 3)
    assert not req.rows.size and not led.rows


def test_switch_expiry_releases_latch_and_rejects_late_yes(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path, MENU)
    goal.kind = "teacher"
    assert v.before_switch(proposal(), 1240, lambda tick: 3)
    assert v.waiting(1539) and not v.waiting(1540)
    assert not v.before_switch(proposal(), 1800, lambda tick: 3)
    answer(labels, 1, 1000, 1200, 1, 1801)
    run(v, goal, [1801], 3, lambda a, b: -1)
    assert v.resolve() is None and len(req) == 1 and not led.rows


@pytest.mark.parametrize("ans", [0, 1, 2, None])
def test_actor_holds_selected_switch_and_preserves_manager_outcome(tmp_path, ans):
    mgr, topomap, tables = manager(tmp_path / "manager")
    propose(mgr, tables, type=guards.TYPE.index("menu"), success=MENU, text=b"Clear the dialog")
    old = commit(mgr, T0)
    v, led, tr, req, labels, _ = enabled(tmp_path / "verify", MENU)
    v.start(old, T0, 0, None)
    run(v, old, [T0], 0, topomap.hops)
    propose(
        mgr,
        tables,
        issued_t=T0 + 210,
        sent_frame_t=T0 + 200,
        tag_instance=old.instance_id,
        type=guards.TYPE.index("other"),
        success=TEACHER,
        text=b"Reach the visible marker",
        schema_id=2,
    )
    candidate = mgr.teacher
    actor = Actor.__new__(Actor)
    actor.manager, actor.map, actor.verifier, actor.hz = mgr, topomap, v, 10
    actor.rd, actor.replay = dict(contracts=tables["contracts"]), SimpleNamespace(m=dict(node_id=np.zeros(3000, int)))
    actor.forced, actor.req_t, actor.lf = True, T0, FLAGS
    actor.current_candidates = [candidate, cd.keep(old)]
    actor.result = dict(Q=np.zeros((1, 2)), succ=np.full((1, 2), 0.5))
    actor.eps_macro = lambda t: 0
    actor.on_commit = lambda active, t, node: v.start(active, t, node, None)
    Actor.decide(actor, T0 + 210, 0, None, None, True)
    assert mgr.active is old and v.waiting(T0 + 211) and actor.forced
    assert tables["attempts"].rows[old.row]["t_end"] == -1 and not led.rows
    Actor.decide(actor, T0 + 211, 0, None, None, True)
    assert mgr.active is old and actor.forced and len(req) == 1
    resumed = T0 + (510 if ans is None else 220)
    if ans is not None:
        answer(labels, old.instance_id, T0, T0 + 200, ans, resumed)
    run(v, old, [resumed], 0, topomap.hops)
    event = v.resolve()
    if event is not None:
        mgr.on_event(event, resumed, 0, FLAGS)
    Actor.decide(actor, resumed, 0, None, None, False)
    assert mgr.active is not old and mgr.active.text == "Reach the visible marker"
    assert not actor.forced and not v.waiting(resumed + 1)
    assert tables["attempts"].rows[old.row]["outcome"] == guards.OUTCOME.index("success" if ans == 1 else "superseded")
    assert len(led.of("completion")) == (ans == 1)
    answer(labels, old.instance_id, T0, T0 + 200, 1, resumed + 1)
    assert v.resolve() is None and len(led.of("completion")) == (ans == 1)


def test_switch_verify_is_urgent_and_requires_change_for_teacher_predicate(tmp_path, monkeypatch):
    v, led, tr, req, labels, goal = enabled(tmp_path, TEACHER)
    goal.kind = "teacher"
    v.before_switch(proposal(), 1240, lambda tick: 3)
    loop = TeacherLoop.__new__(TeacherLoop)
    jobs = []
    loop.push = jobs.append
    loop.request(req.rows[0])
    job = jobs[0]
    assert job["forced"] and job["payload"]["transition"]
    attempts = np.zeros(1, dtype=TABLES["attempts"])
    attempts["instance"], attempts["success"] = 1, TEACHER
    loop.source = SimpleNamespace(
        t=1250,
        active=lambda t: attempts[0],
        rows=lambda name: attempts,
        jpeg=lambda t: bytes([t % 256]),
        instance_at=lambda t: 1,
    )
    context = loop.ctx(job)
    assert context["criterion_change"] and not context["transition"]
    monkeypatch.setattr(prompts, "labelled", lambda *args: [])
    assert "already satisfied in Image 1, answer no" in str(prompts.verify(context))
    assert "revealing or inspecting something is itself the stated goal" in str(prompts.verify(context))
    assert "Camera movement or a different view alone is insufficient" not in str(prompts.verify(context))
    queue = Admission(CFG["teacher"], lambda: 605)
    for item in (dict(kind="STRATEGY"), dict(kind="LIVE", forced=True), job, dict(kind="HUD_FOLLOWUP")):
        queue.push(item)
    assert [queue.pop()["kind"] for _ in range(3)] == ["HUD_FOLLOWUP", "VERIFY", "LIVE"]


def test_intermediate_teacher_predicate_passes_consistency_and_old_navigation_latch():
    context = ctx()
    old, reason = guards.apply(js(type="navigate", success=dict(type="place_transition")), context)
    assert reason == "new"
    context.update(active=old, active_instance=old.instance_id, full_contract=True)
    new, reason = guards.apply(
        js(
            type="other",
            text="Stand beside the visible marker",
            success=dict(type="teacher_verify", completion_evidence="The character stands beside the marker"),
        ),
        context,
    )
    assert reason == "new" and new.success["type"] == TEACHER
    assert not guards.repeat_goal(new.text, new.type, TEACHER, new.args, old)
