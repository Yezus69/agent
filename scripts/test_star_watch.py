import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import star_watch as watch

lab = watch.lab


@pytest.fixture
def board(tmp_path, monkeypatch):
    base = tmp_path / "blank01"
    base.mkdir()
    (base / "enabled").touch()
    monkeypatch.setattr(lab, "BASE", base)
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    monkeypatch.setattr(lab.cycle, "LAB", tmp_path)
    monkeypatch.setattr(watch.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * watch.RESERVE))
    monkeypatch.setattr(lab.cycle, "ensure_quiet", lambda: True)
    monkeypatch.setattr(lab.neon, "quota", lambda: {"weekly": 0.9, "5h": 0.9})
    monkeypatch.setattr(lab.neon, "run", Mock(side_effect=AssertionError("unexpected model")))
    monkeypatch.setattr(watch.lab_peers, "review", Mock(side_effect=AssertionError("unexpected review")))
    monkeypatch.setattr(watch.lab_peers, "MODEL", "test-model")
    monkeypatch.setattr(watch.subprocess, "run", Mock(side_effect=AssertionError("unexpected system call")))
    metrics = dict(finished=False, issues=[], verifiedStars=0, candidateStars=None)
    monkeypatch.setattr(watch, "counts", lambda _: metrics)
    active, starts = set(), []
    monkeypatch.setattr(lab.dash, "external", lambda cmd: "active" if cmd[-1] in active else "inactive")

    def start(number, role):
        starts.append((number, role))
        active.add(lab.unit(number, role))
        (lab.folder(number, role) / "experiment.jsonl").touch(exist_ok=False)

    monkeypatch.setattr(lab, "start", start)

    def finish(number, role, success=True):
        folder = lab.folder(number, role)
        active.discard(lab.unit(number, role))
        if success:
            (folder / "experiment.md").write_text("Completed worker report")
            lab.cycle.save(folder / "experiment.usage.json", dict(model=lab.neon.MODEL, provider="google"))

    def lead(provider, prompt, receipt):
        receipt["model"] = "gemini-4-neon-high"
        return json.dumps(
            dict(decision="New hypothesis", field="Control test", specialists={"world": "Check transfer"})
        )

    review = Mock(side_effect=lead)
    monkeypatch.setattr(watch.lab_council, "review", review)
    return SimpleNamespace(root=base, finish=finish, starts=starts, review=review, metrics=metrics)


def test_handoff_once_only_to_open_running_teams(board):
    for role in lab.ROLES:
        lab.launch(1, role, "Independent")
    field, motor, world, audit = [lab.folder(1, k) for k in ("field", "motor", "world", "audit")]
    (world / "evidence/protocol.sha256").touch()
    note = motor / "evidence/handoff.md"
    note.write_text("Public interface token=private")
    (motor / "evidence/export").mkdir()
    (motor / "evidence/export/model.py").touch()
    watch.check()
    watch.check()
    assert len(list(field.glob("review-*.md"))) == 1
    assert "$LAB_OUT/../../motor/evidence/handoff.md" in next(field.glob("review-*.md")).read_text()
    assert not list(world.glob("review-*.md")) and not list(audit.glob("review-*.md"))
    assert len(lab.timeline()) == 1 and "private" not in str(lab.timeline())
    note.write_text("Tested export with SHA-256")
    watch.check()
    watch.check()
    assert len(list(field.glob("review-*.md"))) == 2
    board.review.assert_not_called()


def test_completed_round_advances_once_and_requires_independent_check(board):
    lab.launch(1, "field", "Practice")
    lab.launch(1, "world", "Predict")
    board.finish(1, "field")
    watch.check()
    board.review.assert_not_called()
    board.finish(1, "world")
    board.metrics.update(candidateStars=1)
    watch.check()
    watch.check()
    assert board.review.call_count == 1
    assert board.starts == [(1, "field"), (1, "world"), (2, "field"), (2, "world"), (2, "audit")]
    assert "ordinary reboot" in (lab.folder(2, "audit") / "assignment.md").read_text()
    assert (lab.folder(2, "field") / "question.md").read_text() == "Control test"


def test_partial_dispatch_only_starts_missing_roles(board, monkeypatch):
    lab.launch(1, "field", "First")
    monkeypatch.setattr(lab.cycle, "ensure_quiet", lambda: False)
    d = lab.folder(1, "field").parent
    lab.cycle.save(d / "plan.json", {"questions": {"field": "First", "motor": "Missing"}})
    watch.check()
    watch.check()
    assert board.starts == [(1, "field"), (1, "motor")]
    board.review.assert_not_called()


@pytest.mark.parametrize("block", ["field busy", "disk"])
def test_pending_field_obeys_reserves(board, block, monkeypatch):
    lab.launch(1, "motor", "Independent")
    d = lab.folder(1, "motor").parent
    lab.cycle.save(d / "plan.json", {"questions": {"field": "First", "motor": "Independent"}})
    if block == "disk":
        monkeypatch.setattr(watch.shutil, "disk_usage", lambda _: SimpleNamespace(free=watch.RESERVE - 1))
    else:
        monkeypatch.setattr(lab.cycle, "ensure_quiet", lambda: False)
    assert "pause" in watch.check()
    assert board.starts == [(1, "motor")]
    board.review.assert_not_called()


def test_preflight_exit_can_resume_but_started_worker_cannot(board):
    field = lab.folder(1, "field")
    (field / "evidence").mkdir(parents=True)
    (field / "assignment.md").write_text("Initial")
    (field / "log").write_text("startup failure")
    watch.check()
    assert board.starts == [(1, "field")]
    assert next(field.glob("startup-*.log")).read_text() == "startup failure"
    board.finish(1, "field", False)
    assert "field" in watch.check()["error"]
    assert board.starts == [(1, "field")]
    board.review.assert_not_called()


@pytest.mark.parametrize("block", ["STOP", "PAUSE", "complete", "evidence", "no capacity", "busy"])
def test_no_new_review_or_work_when_stopped_or_blocked(board, block, monkeypatch):
    lab.launch(1, "field", "First")
    board.finish(1, "field")
    if block == "STOP":
        (board.root / "STOP").touch()
    elif block == "PAUSE":
        (lab.cycle.LAB / "PAUSE").touch()
    elif block == "complete":
        board.metrics.update(finished=True)
    elif block == "evidence":
        board.metrics.update(issues=["Bad receipt"])
    elif block == "busy":
        monkeypatch.setattr(lab.cycle, "ensure_quiet", lambda: False)
    else:
        monkeypatch.setattr(lab.neon, "quota", lambda: {"weekly": 0.1, "5h": 0.99})
    result = watch.check()
    assert ("complete" if block == "complete" else "error" if block == "evidence" else "pause") in result
    board.review.assert_not_called()
    assert board.starts == [(1, "field")]


def test_failed_assessment_is_visible_without_repeating_model_call(board):
    lab.launch(1, "field", "First")
    board.finish(1, "field")
    board.review.side_effect = RuntimeError("incomplete report")
    watch.main()
    assert "error" in lab.dash.data(board.root / "watch.json")
    watch.main()
    assert "error" in lab.dash.data(board.root / "watch.json")
    assert board.review.call_count == 1 and board.starts == [(1, "field")]


def test_operator_stop_during_review_prevents_new_launch(board, monkeypatch):
    lab.launch(1, "field", "First")
    board.finish(1, "field")

    def stop(*args):
        (board.root / "STOP").touch()
        return {"decision": "Done", "questions": {"field": "New question"}}, "test"

    monkeypatch.setattr(watch, "review", stop)
    watch.check()
    assert board.starts == [(1, "field")]


def test_failed_specialist_is_reported_without_replaying_its_investigation(board):
    for role in ("field", "motor"):
        lab.launch(1, role, "Investigate")
    for filename in ("request.md", "findings.md", "handoff.md"):
        (lab.folder(1, "motor") / "evidence" / filename).write_text("unverified claim")
    board.finish(1, "motor", False)
    watch.check()
    assert not list(lab.folder(1, "field").glob("review-*.md"))
    board.finish(1, "field")
    watch.check()
    prompt = board.review.call_args.args[1]
    assert "motor incomplete" in prompt and "unverified claim" not in prompt
    assert any("motor" in row["body"] and "Incomplete" in row["title"] for row in lab.timeline())
    assert not any(r == 2 and k == "motor" for r, k in board.starts)


def test_non_object_lead_response_falls_back_to_neon_once(board):
    (lab.cycle.LAB / "CLAUDE_PLAN_REVIEW").touch()
    watch.lab_peers.review.side_effect = lambda *args: "[]"
    lab.launch(1, "field", "First")
    board.finish(1, "field")
    watch.check()
    watch.check()
    assert watch.lab_peers.review.call_count == board.review.call_count == 1
    assert board.starts == [(1, "field"), (2, "field"), (2, "world")]


def test_guarded_review_failure_records_receipt_and_suspends_future_claude_calls(board):
    (lab.cycle.LAB / "CLAUDE_PLAN_REVIEW").touch()
    watch.lab_peers.review.side_effect = RuntimeError("invalid provider receipt")
    lab.launch(1, "field", "First")
    board.finish(1, "field")
    watch.check()
    assert (lab.cycle.LAB / "CLAUDE_REVIEW_HOLD").exists()
    assert (board.root / "round-0001/synthesis/claude.error.json").is_file()
    for role in ("field", "world"):
        board.finish(2, role)
    watch.check()
    assert watch.lab_peers.review.call_count == 1 and board.review.call_count == 2


def test_completed_review_is_reused_after_interrupted_dispatch(board):
    lab.launch(1, "field", "First")
    board.finish(1, "field")
    d = board.root / "round-0001/synthesis"
    d.mkdir()
    (d / "closed").touch()
    lab.cycle.save(d / "decision.json", dict(decision="Already reviewed", questions={"field": "Same plan"}))
    watch.check()
    watch.check()
    board.review.assert_not_called()
    assert board.starts == [(1, "field"), (2, "field")]


def test_pending_role_waits_for_its_workspace_without_restarting_others(board):
    lab.launch(1, "world", "Prior work")
    watch.schedule(2, dict(decision="Continue", questions={"field": "Play", "world": "Use evidence"}))
    watch.check()
    assert board.starts == [(1, "world"), (2, "field")]
    board.finish(1, "world")
    watch.check()
    watch.check()
    assert board.starts == [(1, "world"), (2, "field"), (2, "world")]
    board.review.assert_not_called()


def test_review_includes_current_lead_evidence_only(board):
    for number in [1, 2]:
        lead = lab.folder(number, "field").parent / "lead"
        lead.mkdir(parents=True)
        (lead / "debrief.md").write_text(f"Findings for {number}. token=samplecredential")
    note = watch.facts(2, {}, board.metrics)
    assert "Findings for 2." in note
    assert "Findings for 1." not in note and "samplecredential" not in note


def archive_review(folder, source, text, **overrides):
    receipts = {
        "claude": dict(
            provider="claude-plan",
            model="claude-opus-5-5",
            subscription="max",
            used_percent={"week": 1},
            status="allowed",
            isUsingOverage=False,
            rateLimitType="seven_day",
            output_tokens=4121,
        ),
        "neon": dict(
            provider="agy",
            model="gemini-4-neon-high",
            credit_fallback=False,
            before={"gemini-weekly": 0.846, "gemini-5h": 0.84},
            output_tokens=14032,
        ),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{source}.md").write_text(text)
    (folder / f"{source}.usage.json").write_text(json.dumps(receipts[source] | overrides))


def test_preserve_long_verified_reviews_and_recover_legacy_plan_without_side_effects(board):
    folder = board.root / "round-0001/synthesis"
    claude = json.dumps(dict(decision="D" * 2500, field="F" * 1854))
    neon = json.dumps(dict(decision="D" * 2522, field="F" * 2563, specialists=dict(audit="A" * 3000)))
    reviews = {"claude": "```json\n" + claude + "\n```", "neon": neon}
    for name, body in reviews.items():
        archive_review(folder, name, body)
    (folder / "closed").touch()
    prior = {p: p.read_bytes() for p in folder.iterdir()}
    assert watch.recover_reviews(folder) == reviews
    assert watch.recover_plan(folder) == dict(
        model="claude-opus-5-5", decision="D" * 2500, questions={"field": "F" * 1854}
    )
    assert watch.plan_from(neon)["questions"] == {"field": "F" * 2563, "audit": "A" * 3000}
    assert prior == {p: p.read_bytes() for p in folder.iterdir()}


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("body", ["Some evidence. token=samplecredential", '{"decision":"memo","field":"old plan"}'])
def test_cached_reviews_do_not_reissue_or_launch_legacy_jobs(board, closed, body):
    lab.launch(1, "field", "Old study")
    board.finish(1, "field")
    folder = board.root / "round-0001/synthesis"
    archive_review(folder, "neon", body)
    if closed:
        (folder / "closed").touch()
    for _ in range(2):
        assert "pause" in watch.check()
    assert "samplecredential" not in watch.recover_reviews(folder)["neon"]
    assert board.starts == [(1, "field")]
    assert not (folder / "decision.json").exists()
    board.review.assert_not_called()
    watch.lab_peers.review.assert_not_called()


@pytest.mark.parametrize(
    "answer",
    ["prose", "[]", "{}", '{"decision":"D","field":" "}', '{"decision":"D","field":"X","specialists":{"invalid":"E"}}'],
)
def test_invalid_plans_remain_evidence_and_a_later_valid_plan_is_usable(board, answer):
    folder = board.root / "round-0001/synthesis"
    archive_review(folder, "claude", answer)
    assert watch.recover_reviews(folder) == {"claude": answer}
    assert watch.recover_plan(folder) is None
    archive_review(folder, "neon", '```\n{"decision":"D","field":"experiment"}\n```')
    assert watch.recover_plan(folder)["questions"] == {"field": "experiment"}


@pytest.mark.parametrize(
    "provider,bad",
    [
        ("neon", dict(credit_fallback=True)),
        ("neon", dict(model="other")),
        ("neon", dict(before=None)),
        ("claude", dict(isUsingOverage=True)),
        ("claude", dict(subscription="unknown")),
        ("claude", dict(output_tokens=0)),
        ("claude", dict(used_percent={"week": 1, "session": 91})),
    ],
)
def test_invalid_receipts_never_become_evidence_or_trigger_repeated_spend(board, provider, bad):
    lab.launch(1, "field", "Completed")
    board.finish(1, "field")
    folder = board.root / "round-0001/synthesis"
    archive_review(folder, provider, '{"decision":"D","field":"F"}', **bad)
    assert not watch.recover_reviews(folder)
    assert watch.recover_plan(folder) is None
    assert "error" in watch.check()
    assert board.starts == [(1, "field")]
    board.review.assert_not_called()
    watch.lab_peers.review.assert_not_called()


def test_archived_reviews_cannot_import_symlinks_or_corrupt_files(board):
    folder = board.root / "round-0001/synthesis"
    archive_review(folder, "neon", "secret")
    (folder / "neon.md").rename(board.root / "elsewhere.md")
    (folder / "neon.md").symlink_to(board.root / "elsewhere.md")
    archive_review(folder, "claude", "secret")
    (folder / "claude.usage.json").write_text("{")
    assert not watch.recover_reviews(folder)
    assert watch.recover_plan(folder) is None
