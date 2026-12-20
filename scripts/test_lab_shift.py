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
    monkeypatch.setattr(ls, "lead", lambda *a: "A compact review")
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
