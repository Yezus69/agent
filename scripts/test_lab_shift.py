import json
from datetime import UTC, datetime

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


def test_finite_window():
    assert len(ls.SLOTS) == 6
    assert datetime.fromtimestamp(ls.SLOTS[0], UTC).isoformat() == "2026-12-20T21:39:00+00:00"
    assert datetime.fromtimestamp(ls.SLOTS[-1], UTC).isoformat() == "2026-12-21T02:39:00+00:00"
    for i, t in enumerate(ls.SLOTS, 1):
        assert ls.slot(t - 1) is None and ls.slot(t) == ls.slot(t + 45) == i
        assert ls.slot(t + 900) is None


def test_activity_hides_private_messages_and_prevents_overlap(board):
    field = board / "field"
    with (field / "experiment.jsonl").open("w") as f:
        for phase in ("commentary", "analysis"):
            print(
                json.dumps(dict(type="item.completed", item=dict(type="agent_message", phase=phase, text=phase))),
                file=f,
            )
    assert ls.roster()[0]["update"] == "commentary"
    assert not ls.should_start(1, ls.roster(), 1000)
    (field / "experiment.md").write_text("result")
    assert not ls.should_start(1, ls.roster(), 1000)
    (field / "experiment.usage.json").write_text('{"provider":"google"}')
    assert ls.should_start(1, ls.roster(), 1000)
    assert not ls.should_start(1, ls.roster(), 500)
    assert not ls.should_start(6, ls.roster(), 1000)
    (board / "STOP").touch()
    assert not ls.should_start(2, ls.roster(), 1000)


def test_dispatch_is_single_and_no_new_job_at_arrival(board, monkeypatch):
    calls = []
    monkeypatch.setattr(ls, "snapshot", lambda _: None)

    def lead(folder, rows, seats, active):
        req = [
            dict(to=t, question="Test access", test="Repeat on new images", read=[])
            for t in (["play", "analyze"] if seats else [])
        ]
        return json.dumps(dict(decision="A compact review", requests=req))

    monkeypatch.setattr(ls, "lead", lead)
    monkeypatch.setattr(ls, "roster", lambda: [dict(name=n, status="finished") for n in ("field", "crosscheck")])
    monkeypatch.setattr(ls.shutil, "disk_usage", lambda _: ls.shutil._ntuple_diskusage(10**13, 0, 10**13))
    monkeypatch.setattr(ls, "launch", lambda *a: calls.append(a[:2]))
    ls.review(1)
    ls.review(1)
    ls.review(6)
    assert calls == [("joint", 1), ("rival", 1)]
    assert (board / "check6/review.md").read_text().strip() == "A compact review"


def test_only_regular_designated_game_recordings_are_linked(board):
    folder = board / "field/evidence"
    folder.mkdir()
    out = board / "briefing/evidence"
    out.mkdir(parents=True)
    sample = board / "private.mp4"
    sample.write_bytes(b"0000ftypisom00000")
    movie = folder / "showcase.mp4"
    movie.symlink_to(sample)
    ls.publish("field")
    assert not list(out.iterdir())
    movie.unlink()
    movie.write_bytes(sample.read_bytes())
    ls.publish("field")
    ls.publish("field")
    assert [p.read_bytes() for p in out.iterdir()] == [sample.read_bytes()]


def test_no_automatic_retry_of_stopped_field(board, monkeypatch):
    monkeypatch.setattr(ls.dash, "external", lambda _: "")
    assert ls.roster()[0]["status"] == "check needed"
    assert not ls.should_start(2, ls.roster(), 1200)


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
    assert "effect" not in ls.routing.seats([row], False, True)[0]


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


def test_only_reviewed_first_stop_and_real_completed_successor_may_proceed(board, monkeypatch):
    old = dict(name="field", status="reviewed stop")
    done = dict(name="joint2", status="finished")
    assert not ls.should_start(3, [old, done], 1000)
    monkeypatch.setattr(ls, "reviewed_stop", lambda: True)
    assert not ls.should_start(3, [old], 1000)
    assert ls.should_start(3, [old, done], 1000)
    assert not ls.should_start(4, [old, done, dict(name="joint3", status="check needed")], 1000)


def test_minimum_routing_and_independent_contexts(board):
    rows = [dict(name=n, status="finished", finding=n + " opinion") for n in ["field", "motor", "belief", "crosscheck"]]
    rows.append(dict(name="joint2", status="running"))
    seats, active = ls.routing.seats(rows, False, True)
    assert set(seats) == {"rival", "study", "peer"} and active == ["joint2"]
    independent = dict(to="analyze", question="Predict what changes", test="Match evidence", read=[])
    connected = dict(independent, to="joint2", read=["motor"])

    def direct(messages):
        return ls.routing.interpret(json.dumps(dict(decision="review", requests=messages)), rows, seats, active)[1]

    assert direct([]) == []
    a, b = direct([independent, connected])
    assert "opinion" not in ls.routing.packet(a, rows)
    assert "motor opinion" in ls.routing.packet(b, rows) and "belief opinion" not in ls.routing.packet(b, rows)
    for bad in [
        [dict(independent, to="play")],
        [dict(independent, read=["../secret"])],
        [connected, connected],
        [independent] * 4,
    ]:
        with pytest.raises(ValueError):
            direct(bad)


def test_no_advice_to_locked_experiment(board, monkeypatch):
    (board / "field/evidence").mkdir()

    def lock_during_review(*args):
        assert args[-1] == ["field"]
        (board / "field/evidence/lock_phase0_pretrain.json").write_text("locked")
        msg = dict(to="field", question="What changed?", test="Same observations", read=[])
        return json.dumps(dict(decision="review", requests=[msg]))

    monkeypatch.setattr(ls, "lead", lock_during_review)
    ls.review(3)
    assert not list((board / "field").glob("review-*.md"))
    assert ls.routing.seats(ls.roster(), False, True) == ([], [])
    assert json.loads((board / "check3/routes.json").read_text())["deliveries"][0]["status"] == "locked"
    assert "What changed?" in ls.prior_tasks(board / "check4")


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
    request = dict(question="x", test="y", read=["peer4"])
    assert "public specialist result" in ls.routing.packet(request, rows)
    assert "public specialist result" not in ls.routing.packet(dict(request, read=["rival4"]), rows)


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


def test_later_dispatches_reach_next_decision_once(board):
    (board / "check4").mkdir()
    (board / "check4/routes.json").write_text(json.dumps(dict(deliveries=[dict(recipient="joint4")])))
    for name in ("joint4", "peer4", "rival4", "study4", "effect4", "study3"):
        (board / name).mkdir()
        (board / name / "assignment.md").write_text("task for " + name)
    text = ls.prior_tasks(board / "check5")
    assert "task for joint4" not in text and "task for study3" not in text
    for name in ("peer4", "rival4", "study4", "effect4"):
        assert text.count("task for " + name) == 1


def test_effect_worker_uses_its_own_seat_and_discloses_only_public_prediction(board):
    folder = board / "effect4"
    evidence = folder / "evidence"
    evidence.mkdir(parents=True)
    (evidence / "prediction.md").write_text("too few matched returns")
    (folder / "experiment.prompt").write_text("private input")
    rows = ls.roster()
    assert "private input" not in str(rows)
    effect = next(r for r in rows if r["name"] == "effect4")
    assert effect["prediction"] == "too few matched returns"
    assert "effect" not in ls.routing.seats(rows, False, True)[0]
    effect["status"] = "finished"
    assert "effect" in ls.routing.seats(rows, False, True)[0]


def test_consultation_avoids_symlinked_report(board):
    pool = board / "council"
    pool.mkdir()
    (pool / "methods.request").write_text("input")
    (pool / "methods.usage.json").write_text(
        json.dumps(dict(model="claude-opus-5-5", subscription="max", status="allowed", isUsingOverage=False))
    )
    (pool / "methods.md").symlink_to(pool / "methods.request")
    assert ls.consultation("rival4")["body"] == ""


def test_large_neon_fallback_keeps_every_team_and_its_request():
    rows = [
        dict(
            id=i, finding="start " + "π" * 16000 + " end", request=f"question {i}", prediction="", expert="", update=""
        )
        for i in range(8)
    ]
    prompt = ls.neon_packet("brief\n", rows)
    assert len(prompt.encode()) < 131072 and prompt.startswith("brief\n")
    sent = json.loads(prompt.split("\n", 1)[1])
    assert [r["request"] for r in sent] == [r["request"] for r in rows]
    assert all(r["finding"].startswith("start ") and r["finding"].endswith(" end") for r in sent)
    assert all("excerpt" not in r["finding"] for r in rows)
    assert json.loads(ls.neon_packet("", rows[:1])) == rows[:1]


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
