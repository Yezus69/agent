import pytest

from couch.memory.replay import VERIFY_REASON
from couch.runtime.actor import Actor
from couch.runtime.teacher_loop import TeacherLoop
from couch.teacher.admission import Admission
from couch.tests.test_verifier import CFG, answer, inst, make, run
from couch.verifier.typed import MENU, PLACE, STATE, TEACHER


def enabled(tmp_path, st=PLACE):
    v, led, hud, tr, req, labels = make(tmp_path)
    v.review_gap, v.review_wait = 200, 300
    goal = inst(1, st)
    v.start(goal, 1000, 0, None)
    run(v, goal, [1000], 0, lambda a, b: -1)
    return v, led, tr, req, labels, goal


def claim(after=1200, instance=1, kind=1, end_state=3):
    return dict(instance=instance, kind=kind, end_state=end_state, t_end=after)


@pytest.mark.parametrize("st", [PLACE, STATE, MENU, TEACHER])
@pytest.mark.parametrize("ans", [0, 1, 2])
def test_claim_only_requests_independent_exact_frame_confirmation(tmp_path, st, ans):
    v, led, tr, req, labels, goal = enabled(tmp_path, st)
    v.claims([claim()], 1240, lambda after: 3)
    assert len(req) == 1 and not led.rows and not v.done
    row = req.rows[0]
    assert (row["before_t"], row["after_t"], row["t"], row["reason"]) == (
        1000,
        1200,
        1240,
        VERIFY_REASON.index("achieved"),
    )
    assert v.waiting(1241)
    v.claims([claim(1241)], 1241, lambda after: 9)
    assert len(req) == 1
    answer(labels, 1, 999, 1200, 1, 1242)
    assert v.resolve() is None and not led.rows
    answer(labels, 1, 1000, 1200, ans, 1245)
    run(v, goal, [1245], 3, lambda a, b: -1)
    event = v.resolve()
    if ans == 1:
        assert event["paid"] == 1 and event["confirmation"] == 1 and not event["soft"]
        assert event["crossing"] == (st == PLACE) and event["node"] == 3 and event["instance"] == 1
        assert len(led.of("completion")) == 1 and len(led.of("crossing")) == (st == PLACE)
    else:
        assert event is None and not led.rows and not v.done
    assert not v.waiting(1246)


def test_scene_change_reviews_small_lost_target_without_awarding_completion(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path)
    tr.area_hist[0, -1] = 0.005
    run(v, goal, [1001], 0, lambda a, b: -1)
    tr.area_hist.fill(0)
    run(v, goal, [1199], 3, lambda a, b: -1, new_node=1)
    assert len(req) == 0
    run(v, goal, [1200], 3, lambda a, b: -1)
    assert len(req) == 1 and req.rows[0]["reason"] == VERIFY_REASON.index("scene_change")
    assert not led.rows and not v.done and v.waiting(1201)
    answer(labels, 1, 1000, 1200, 1, 1250)
    run(v, goal, [1250], 3, lambda a, b: -1)
    event = v.resolve()
    assert event["paid"] == 1 and event["crossing"] and event["confirmation"] == 1


def test_scene_review_requires_target_seen_and_changed_visual_scene(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path)
    run(v, goal, [1300], 3, lambda a, b: -1, new_node=1)
    assert len(req) == 0
    v.start(goal, 1400, 3, None)
    tr.area_hist[0, -1] = 0.005
    run(v, goal, [1700], 3, lambda a, b: -1)
    assert len(req) == 0
    tr.changed[0] = 1
    run(v, goal, [1701], 3, lambda a, b: -1)
    assert len(req) == 1 and not led.rows


def test_negative_scene_answer_releases_hold_and_bounds_next_review(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path)
    tr.area_hist[0, -1] = 0.005
    run(v, goal, [1200], 3, lambda a, b: -1, new_node=1)
    answer(labels, 1, 1000, 1200, 0, 1240)
    run(v, goal, [1240], 3, lambda a, b: -1)
    assert v.resolve() is None and not v.waiting(1241)
    run(v, goal, [1399], 3, lambda a, b: -1)
    assert len(req) == 1
    run(v, goal, [1400], 3, lambda a, b: -1)
    assert len(req) == 2 and not led.rows


def test_pending_review_has_bounded_goal_switch_hold_and_does_not_rearm_on_timeout(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path)
    tr.area_hist[0, -1] = 0.005
    run(v, goal, [1200], 3, lambda a, b: -1, new_node=1)
    actor = Actor.__new__(Actor)
    actor.verifier, actor.forced, actor.current_candidates, actor.req_t, actor.hz = v, True, [], 1499, 10
    Actor.decide(actor, 1499, 3, None, None, True)
    assert actor.forced and v.waiting(1499)
    run(v, goal, [1500], 3, lambda a, b: -1)
    assert not v.waiting(1500) and len(req) == 1 and not v.pending
    Actor.decide(actor, 1500, 3, None, None, True)
    assert not actor.forced
    v.claims([claim(1500)], 1500, lambda after: 3)
    assert len(req) == 1 and not led.rows
    answer(labels, 1, 1000, 1200, 1, 1501)
    assert v.resolve() is None and not led.rows
    run(v, goal, [1700], 3, lambda a, b: -1)
    assert len(req) == 2 and v.waiting(1701)


def test_claims_ignore_stale_future_short_and_non_live_sources(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path)
    for row in (claim(999), claim(1019), claim(2000), claim(instance=2), claim(kind=0), claim(end_state=2)):
        v.claims([row], 1200, lambda after: 3)
    assert len(req) == 0
    v.claims([claim()], 1200, lambda after: 3)
    v.start(inst(2, PLACE), 1210, 3, None)
    answer(labels, 1, 1000, 1200, 1, 1250)
    assert v.resolve() is None and not led.rows and not v.waiting(1250)


def test_review_remains_opt_in(tmp_path):
    v, led, hud, tr, req, labels = make(tmp_path)
    goal = inst(1, PLACE)
    v.start(goal, 1000, 0, None)
    tr.area_hist[0, -1] = 0.005
    run(v, goal, [1200], 3, lambda a, b: -1, new_node=1)
    v.claims([claim()], 1200, lambda after: 3)
    assert len(req) == 0 and not led.rows


def test_transition_verify_priority_keeps_forced_root_followups_first_and_escapes_strategy_window(tmp_path):
    v, led, tr, req, labels, goal = enabled(tmp_path)
    v.claims([claim()], 1200, lambda after: 3)
    loop = TeacherLoop.__new__(TeacherLoop)
    jobs = []
    loop.push = jobs.append
    loop.request(req.rows[0])
    assert jobs[0]["forced"] and jobs[0]["payload"]["after_t"] == 1200
    admission = Admission(CFG["teacher"], lambda: 605)
    for job in (dict(kind="STRATEGY"), dict(kind="LIVE", forced=True), jobs[0], dict(kind="HUD_FOLLOWUP")):
        admission.push(job)
    assert [admission.pop()["kind"] for _ in range(3)] == ["HUD_FOLLOWUP", "VERIFY", "LIVE"]


def test_transition_verify_explicitly_rejects_criterion_already_satisfied_before(monkeypatch):
    from couch.teacher import prompts

    monkeypatch.setattr(prompts, "labelled", lambda *args: [])
    parts = prompts.verify(
        dict(goal="enter the room", evidence="inside the room", before=b"a", after=b"b", transition=True)
    )
    line = str(parts)
    assert "source state in Image 1" in line and "destination state in Image 2" in line
    assert "already satisfied in Image 1, answer no" in line
    assert "Camera movement or a different view alone is insufficient" in line
    assert "answer unknown" in line
