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
