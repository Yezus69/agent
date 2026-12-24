import json
import runpy
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_three_provider_handoff(tmp_path, monkeypatch, capsys):
    build = pytest.importorskip("swarm.build")
    from scripts.swarm_agenda import Agenda

    class Team(Agenda, build.Build):
        pass

    team = Team.__new__(Team)
    team.folder, team.open = str(tmp_path), str(tmp_path / "open")
    team.round, team.told, team.over, team.ends = 1, True, False, time.time() + 60
    team.lock, team.rows, team.parts, team.seen = threading.RLock(), [], {}, {}
    team.goal = "Check the measurement"
    team.seats = ["codex-1", "claude-1", "gemini-1"]
    team.lives, team.going, team.partner, team.jobs = [], {}, {}, {}
    team.brain, team.judge = "base", SimpleNamespace(KINDS=["test"], UNIT="commands")
    Path(team.open).mkdir()
    (tmp_path / "private").mkdir()
    for who in team.seats:
        (tmp_path / "inbox" / who).mkdir(parents=True)
        (tmp_path / "rooms" / f"r1-{who}" / "in").mkdir(parents=True)

    def task(who, *args):
        inbox = tmp_path / "inbox" / who
        room = tmp_path / "rooms" / f"r1-{who}"
        me = json.dumps(dict(who="untrusted", inbox=str(inbox), room=str(room)))

        def pump(_):
            assert list(inbox.glob("*.json")), team.rows[-1]
            team.box(None)

        hand = str(Path(build.HERE) / "hand.py")
        with monkeypatch.context() as patch, pytest.raises(SystemExit) as done:
            patch.setattr(sys, "argv", [hand, "task", me, *args])
            patch.setattr(time, "sleep", pump)
            runpy.run_path(hand, run_name="__main__")
        assert not done.value.code
        return capsys.readouterr().out

    def evidence(run, result):
        team.write(kind="run", id=run, what="sieve", lives=2, short=result, broke=False)
        return str(len(team.rows))

    source = evidence(1, "One missing command")
    task("codex-1", "open", source, "Did a command go missing?", "A matching receipt would disprove it")
    assert "Did a command go missing?" in team.board()
    assert "./task take ID" in team.given("claude-1")
    notice = task("claude-1", "take", "2").partition("NEWS FOR YOU")[2]
    assert "#2 open by codex-1" in notice
    task("claude-1", "report", "2", evidence(2, "Both commands arrived"), "The count omitted a receipt")
    assert "Another provider" in task("claude-1", "take", "2")
    task("gemini-1", "take", "2")
    task("gemini-1", "confirm", "2", evidence(3, "Independent count matched"), "Both receipts are present")
    assert "Did a command go missing?" not in team.board()
    assert "No unclosed tasks." in task("codex-1")
    assert "Both receipts are present" in task("codex-1", "find", "receipt")

    rows = [json.loads(line) for line in (tmp_path / "open/record.jsonl").read_text().splitlines()]
    assert [(r["op"], r["who"], r["task"]) for r in rows if r["kind"] == "task"] == [
        ("open", "codex-1", 2),
        ("take", "claude-1", 2),
        ("report", "claude-1", 2),
        ("take", "gemini-1", 2),
        ("confirm", "gemini-1", 2),
    ]
