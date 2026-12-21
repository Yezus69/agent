import fcntl
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import star_competition as league
import star_evidence
import star_watch as watch

lab = watch.lab


@pytest.fixture
def board(tmp_path, monkeypatch):
    root = tmp_path / "blank01"
    root.mkdir()
    (root / "enabled").touch()
    monkeypatch.setattr(lab, "BASE", root)
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    monkeypatch.setattr(lab.cycle, "LAB", tmp_path)
    monkeypatch.setattr(lab.dash, "external", lambda cmd: "inactive")
    monkeypatch.setattr(lab.dash, "briefing", lambda: [])
    monkeypatch.setattr(league.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * league.RESERVE))
    monkeypatch.setattr(lab.cycle, "ensure_quiet", lambda: True)
    monkeypatch.setattr(lab.neon, "quota", lambda: {"weekly": 0.9, "5h": 0.9})
    monkeypatch.setattr(lab.neon, "run", Mock(side_effect=AssertionError("unexpected model")))
    monkeypatch.setattr(watch.lab_peers, "review", Mock(side_effect=AssertionError("unexpected review")))
    monkeypatch.setattr(watch.lab_council, "review", Mock(side_effect=AssertionError("unexpected review")))
    monkeypatch.setattr(watch.subprocess, "run", Mock(side_effect=AssertionError("unexpected system call")))
    monkeypatch.setattr(league, "start", Mock())
    metrics = dict(finished=False, issues=[], verifiedStars=0, candidateStars=None)
    monkeypatch.setattr(watch, "counts", lambda _: metrics)
    return SimpleNamespace(root=root, review=watch.lab_council.review, metrics=metrics)


@pytest.fixture
def field_ready(board):
    league.initialize(7, "Test a new mechanism.")
    root = league.base(7)
    for name in league.program.jobs(7):
        if name != "field":
            league.save(root / name, status="finished")
    return root


@pytest.mark.parametrize("state", ["", "unknown", "activating", "deactivating", "reloading", "active"])
def test_unconfirmed_exit_never_launches_a_second_worker(field_ready, monkeypatch, state):
    monkeypatch.setattr(lab.dash, "external", lambda cmd: state)
    assert lab.active(lab.unit(7, "field"))
    watch.check()
    league.start.assert_not_called()


@pytest.mark.parametrize("state", ["inactive", "failed"])
def test_confirmed_exit_permits_new_assignment_once(field_ready, monkeypatch, state):
    monkeypatch.setattr(lab.dash, "external", lambda cmd: state)
    assert not lab.active(lab.unit(7, "field"))
    watch.check()
    watch.check()
    league.start.assert_called_once_with(7, "field", 1)


@pytest.mark.parametrize("block", ["STOP", "PAUSE", "disabled", "complete", "evidence", "disk", "no capacity", "busy"])
def test_no_new_review_or_work_when_stopped_or_blocked(board, field_ready, block, monkeypatch):
    if block == "STOP":
        (board.root / "STOP").touch()
    elif block == "PAUSE":
        (lab.cycle.LAB / "PAUSE").touch()
    elif block == "disabled":
        (board.root / "enabled").unlink()
    elif block == "complete":
        board.metrics.update(finished=True)
    elif block == "evidence":
        board.metrics.update(issues=["Bad receipt"])
    elif block == "busy":
        monkeypatch.setattr(lab.cycle, "ensure_quiet", lambda: False)
    elif block == "disk":
        monkeypatch.setattr(league.shutil, "disk_usage", lambda _: SimpleNamespace(free=league.RESERVE - 1))
    else:
        monkeypatch.setattr(lab.neon, "quota", lambda: {"weekly": 0.1, "5h": 0.99})
    result = watch.check()
    if block == "complete":
        assert result["complete"]
    elif block == "evidence":
        assert result["error"]
    elif block != "busy":
        assert result["pause"]
    assert not (field_ready / "field").exists()
    league.start.assert_not_called()


@pytest.mark.parametrize("pending", [None, 1])
def test_pending_star_requires_verification_and_keeps_history(board, field_ready, monkeypatch, pending):
    league.save(field_ready / "field", status="finished")
    board.metrics.update(candidateStars=1, pendingStars=pending, starts=1, ticks=1, hours=0)
    monkeypatch.setattr(star_evidence, "counts", lambda _: board.metrics)
    view = lab.snapshot()
    assert view["candidateStars"] == pending and view["historicalCandidateStars"] == 1
    assert view["verifiedStars"] == 0
    assert "sourceBatch" in league.prompt(7, "field", league.program.jobs(7))
    watch.check()
    decision = (league.base(8) / "decision.md").read_text()
    assert ("No promotion until verified." in decision) == bool(pending)
    league.start.assert_not_called()


def test_timer_lock_prevents_overlapping_dispatch(board, field_ready):
    with (board.root / "supervisor.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            watch.main()
    league.start.assert_not_called()
    watch.main()
    state = lab.dash.data(board.root / "watch.json")
    assert state["next"] - state["time"] == watch.POLL == 30
    league.start.assert_called_once_with(7, "field", 1)


def test_invalid_manifest_stops_without_using_old_plans(board, field_ready):
    (field_ready / "competition.json").write_text("{")
    lab.cycle.save(field_ready / "plan.json", {"questions": {"field": "obsolete"}})
    for _ in range(2):
        assert "unreadable" in watch.check()["error"]
    league.start.assert_not_called()


def test_publish_only_finished_or_stable_clip_once(board):
    src = lab.folder(7, "field") / "evidence/showcase.mp4"
    src.parent.mkdir(parents=True)
    dest = lab.cycle.LAB / "briefing/evidence/Star campaign - round 0007.mp4"
    dest.parent.mkdir(parents=True)
    src.write_bytes(b"unverified movie")
    watch.publish_clip(7, True)
    assert not dest.exists()
    clip = b"0000ftypisom1234"
    src.write_bytes(clip)
    watch.publish_clip(7, False)
    assert not dest.exists()
    watch.publish_clip(7, True)
    src.write_bytes(clip + b"later")
    watch.publish_clip(7, True)
    assert dest.read_bytes() == clip


def test_review_includes_current_lead_evidence_only(board, field_ready):
    for number in [6, 7]:
        lead = league.base(number) / "lead"
        lead.mkdir(parents=True)
        (lead / "debrief.md").write_text(f"Findings for {number}. token=samplecredential")
    note = league.prompt(7, "synthesis", league.program.jobs(7))
    assert "Findings for 7." in note
    assert "Findings for 6." not in note and "samplecredential" not in note


def test_incomplete_archive_cannot_appear_as_a_running_competition_worker(field_ready, monkeypatch):
    lab.folder(6, "motor").mkdir(parents=True)
    monkeypatch.setattr(lab.dash, "external", lambda cmd: "")
    view = lab.snapshot()
    assert view["round"] == 7 and view["topology"] == "competition"
    assert view["status"] == "waiting"
    archived = [t for t in view["teams"] if t["round"] == 6]
    assert [(t["name"], t["status"]) for t in archived] == [("motor", "check needed")]


@pytest.mark.parametrize("status", ["pending", "incomplete", "closed", "reviewed"])
def test_archived_round_is_read_only_with_no_dispatch(board, status):
    d = lab.folder(6, "field")
    d.mkdir(parents=True)
    lab.cycle.save(d.parent / "plan.json", {"questions": {"field": "old", "motor": "missing"}})
    if status != "pending":
        (d / "assignment.md").write_text("Never restart")
        (d / "evidence").mkdir()
    if status in ("closed", "reviewed"):
        review = d.parent / "synthesis"
        review.mkdir()
        (review / "closed").touch()
        if status == "reviewed":
            lab.cycle.save(review / "decision.json", {"decision": "old", "questions": {"field": "old"}})
    prior = {p: p.read_bytes() for p in board.root.rglob("*") if p.is_file()}
    for _ in range(2):
        assert ("error" if status == "closed" else "pause") in watch.check()
    assert prior == {p: p.read_bytes() for p in board.root.rglob("*") if p.is_file()}
    assert not league.base(7).exists()
    league.start.assert_not_called()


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
    folder = board.root / "round-0001/synthesis"
    archive_review(folder, "neon", body)
    if closed:
        (folder / "closed").touch()
    for _ in range(2):
        assert "pause" in watch.check()
    assert "samplecredential" not in watch.recover_reviews(folder)["neon"]
    league.start.assert_not_called()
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
    folder = board.root / "round-0001/synthesis"
    archive_review(folder, provider, '{"decision":"D","field":"F"}', **bad)
    assert not watch.recover_reviews(folder)
    assert watch.recover_plan(folder) is None
    assert "error" in watch.check()
    league.start.assert_not_called()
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
