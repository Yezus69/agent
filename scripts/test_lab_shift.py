import json

import lab_shift as ls
import pytest


@pytest.fixture()
def board(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "BASE", tmp_path)
    monkeypatch.setattr(ls.cycle, "LAB", tmp_path)
    monkeypatch.setattr(ls, "ARCHIVE", tmp_path / "older")
    monkeypatch.setattr(ls.dash, "external", lambda cmd: "active")
    (tmp_path / "field").mkdir()
    return tmp_path


def test_archive_hides_private_messages_and_requires_completion_receipt(board):
    field = board / "field"
    with (field / "experiment.jsonl").open("w") as f:
        for phase in ("commentary", "analysis"):
            print(
                json.dumps(dict(type="item.completed", item=dict(type="agent_message", phase=phase, text=phase))),
                file=f,
            )
    assert ls.roster()[0]["update"] == "commentary"
    (field / "experiment.md").write_text("result")
    assert ls.roster()[0]["status"] == "running"
    (field / "experiment.usage.json").write_text('{"provider":"google"}')
    assert ls.roster()[0]["status"] == "finished"


def test_incomplete_field_needs_review(board, monkeypatch):
    monkeypatch.setattr(ls.dash, "external", lambda _: "")
    assert ls.roster()[0]["status"] == "check needed"


@pytest.fixture()
def effect_review(board, monkeypatch):
    worker = board / "effect5"
    (worker / "evidence").mkdir(parents=True)
    folder = board / "incident/effect5-review"
    folder.mkdir(parents=True)
    seal = folder / "hashes.json"
    hashes = {}
    for path, text in (
        (worker / "log", "Missing Neon report"),
        (worker / "evidence/event_inventory.json", "[]"),
        (worker / "evidence/full_audit_metrics.json", "{}"),
        (folder / "brief.md", "Closed as incomplete. No gain."),
    ):
        path.write_text(text)
        hashes[str(path.relative_to(board))] = ls.cycle.digest_file(path)
    seal.write_text(json.dumps(hashes))
    monkeypatch.setattr(ls, "EFFECT5_SEAL", ls.cycle.digest_file(seal))
    monkeypatch.setattr(ls.dash, "external", lambda _: "inactive")
    return worker, folder


def test_only_the_verified_effect5_stop_is_reviewed(effect_review, board):
    (board / "effect4").mkdir()
    row = ls.brief("effect5")
    assert row["status"] == "reviewed stop" and "incomplete" in row["finding"]
    assert not row["update"] and ls.brief("effect4")["status"] == "check needed"


@pytest.mark.parametrize("activity", ["active", "activating", "deactivating", ""])
def test_effect5_requires_a_confirmed_stop(effect_review, monkeypatch, activity):
    monkeypatch.setattr(ls.dash, "external", lambda _: activity)
    row = ls.brief("effect5")
    assert row["status"] == ("running" if activity == "active" else "check needed")
    assert "Closed as incomplete" not in row["finding"]


def test_effect5_cannot_be_completed_retroactively(effect_review):
    worker, _ = effect_review
    (worker / "experiment.md").write_text("late report")
    assert ls.brief("effect5")["status"] == "check needed"
    (worker / "experiment.usage.json").write_text('{"provider":"google"}')
    assert ls.brief("effect5")["status"] == "check needed"


@pytest.mark.parametrize("change", ["log", "seal", "forged", "symlink", "metrics", "dangling"])
def test_effect5_verifies_seal_and_original_evidence(effect_review, change):
    worker, folder = effect_review
    if change == "log":
        (worker / "log").write_text("changed")
    elif change == "seal":
        (folder / "hashes.json").write_text("{}")
    elif change == "forged":
        (folder / "brief.md").write_text("unverified conclusion")
    elif change == "symlink":
        src = worker / "evidence/event_inventory.json"
        src.rename(worker / "copy")
        src.symlink_to(worker / "copy")
    elif change == "metrics":
        (worker / "evidence/full_audit_metrics.json").unlink()
    else:
        (worker / "experiment.usage.json").symlink_to(worker / "missing")
    row = ls.brief("effect5")
    assert row["status"] == "check needed" and "unverified conclusion" not in row["finding"]


def test_low_disk_preserves_every_unique_recording(board):
    rel = "batch0/batch/frames.npy.zst"
    saved = board / rel
    temp = board / "temporary-originals/feedback-egfmvr" / rel
    saved.parent.mkdir(parents=True)
    temp.parent.mkdir(parents=True)
    saved.write_bytes(b"movie")
    temp.write_bytes(b"movie")
    assert ls.reclaim_copies(100 * 10**9, board) == [] and temp.exists()
    temp.write_bytes(b"other")
    assert ls.reclaim_copies(0, board) == [] and temp.exists()
    temp.write_bytes(saved.read_bytes())
    assert len(ls.reclaim_copies(0, board)) == 1
    assert not temp.exists() and saved.read_bytes() == b"movie"
    temp.symlink_to(saved)
    assert ls.reclaim_copies(0, board) == [] and temp.is_symlink()


def test_consultations_are_verified_and_routed_only_to_their_question(board):
    pool = board / "council"
    pool.mkdir()
    for name in ("peer4", "rival4"):
        (board / name).mkdir()
    (pool / "acquisition.request").write_text("private request")
    (pool / "acquisition.log").write_text("private log")
    (pool / "acquisition.md").write_text("public specialist result")
    assert ls.consultation("peer4")["body"] == ""
    assert ls.consultation("rival4") is None
    assert ls.consultation("peer5") is None
    receipt = pool / "acquisition.usage.json"
    info = dict(model="claude-fable-5-2", subscription="max", status="allowed", isUsingOverage=False)
    for invalid in [dict(isUsingOverage=True), dict(subscription="none"), dict(model="fake"), dict(status="failed")]:
        receipt.write_text(json.dumps({**info, **invalid}))
        assert not ls.consultation("peer4")["body"]
    receipt.write_text(json.dumps(info))
    report = ls.consultation("peer4")
    assert report["status"] == "review ready" and report["body"] == "public specialist result"
    (board / "peer4/review-41.md").write_text("other note about /council/transfer.md")
    assert ls.consultation("peer4")["status"] == "review ready"
    (board / "peer4/review-42.md").write_text("read $LAB_OUT/../../council/acquisition.md")
    rows = ls.roster()
    assert "private" not in str(rows)
    assert next(r for r in rows if r["name"] == "peer4")["consultation"]["status"] == "review posted"


def test_blinded_prediction_lock_prevents_advice(board):
    (board / "lock_sha256.txt").write_text("prediction and study design")
    assert ls.locked(board)


def test_dashboard_practice_uses_only_consistent_ledger_totals(board):
    d = board / "joint4/evidence"
    d.mkdir(parents=True)
    row = dict(starts=13, ticks=46800, all_start_sustained_6th_stars=0, run_dir="private path")
    for count in (12, 13):
        (d / "ledger.json").write_text(json.dumps(dict(total_starts=count, total_ticks=46800, runs=[row])))
        play = ls.brief("joint4")["play"]
        if count == 12:
            assert not play
        else:
            assert "13 starts" in play and "1.30 body-hours" in play and "private path" not in play


def test_archive_discloses_only_public_prediction(board):
    folder = board / "effect4"
    evidence = folder / "evidence"
    evidence.mkdir(parents=True)
    (evidence / "prediction.md").write_text("too few matched returns")
    (folder / "experiment.prompt").write_text("private input")
    rows = ls.roster()
    assert "private input" not in str(rows)
    effect = next(r for r in rows if r["name"] == "effect4")
    assert effect["prediction"] == "too few matched returns"


def test_consultation_avoids_symlinked_report(board):
    pool = board / "council"
    pool.mkdir()
    (pool / "methods.request").write_text("input")
    (pool / "methods.usage.json").write_text(
        json.dumps(dict(model="claude-opus-5-5", subscription="max", status="allowed", isUsingOverage=False))
    )
    (pool / "methods.md").symlink_to(pool / "methods.request")
    assert ls.consultation("rival4")["body"] == ""


def test_team_retains_late_falsification_and_sanitizes_machine_paths(board):
    d = board / "peer4/evidence"
    d.mkdir(parents=True)
    (d / "findings.md").write_text("α" * 13500 + "\nVisual selector lost. token=private")
    (d / "independent_prediction.md").write_text(
        "/home/participant/.codex/worktrees/family-motor/agent/scripts/compare.py"
    )
    (d / "request.md").write_text("a" * 3400 + "surviving gains")
    row = ls.brief("peer4")
    assert "Visual selector lost" in row["finding"] and "private" not in row["finding"]
    assert row["prediction"] == "scripts/compare.py" and row["request"].endswith("surviving gains")
