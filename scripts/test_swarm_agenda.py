import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from scripts import swarm_agenda as agenda


class Host(agenda.Agenda):
    def __init__(self, folder):
        self.folder = folder
        self.rows = [
            dict(kind="say", round=1, who="codex-1", text="Unmatched commands"),
            dict(kind="run", round=1, id=18, short="A"),
            dict(kind="run", round=1, id=19, short="B"),
            dict(kind="run", round=1, id=20, what="whole", short="Hidden"),
        ]
        self.seats = ["codex-1", "claude-1", "claude-2", "gemini-1"]
        self.lock = threading.RLock()
        self.round, self.ends, self.told, self.over = 1, time.time() + 60, True, False

    def write(self, **row):
        self.rows.append(dict(round=self.round, **row))

    def tell(self, to, text):
        self.write(kind="say", who="judge", to=to, text=text)

    def reply(self, ask, text):
        ask["result"] = text

    def send(self, who, *args, ticket=None):
        ask = dict(who=who, room=f"r1-{who}", args=args, kind="task", ticket=ticket or str(len(self.rows)))
        self.receive(ask)
        return ask["result"]


@pytest.fixture
def host(tmp_path):
    h = Host(tmp_path)
    assert "#5 open" in h.send("codex-1", "open", "L1", "Did delivery fail?", "Inspect wire")
    return h


def test_claim_race_ticket_retry_and_recovery(host):
    def take(seat):
        return host.send(seat, "take", "5", ticket="aabbccdd")

    with ThreadPoolExecutor(2) as pool:
        assert sum("busy" in reply for reply in pool.map(take, host.seats[:2])) == 1
    owner = agenda.tasks(host.rows, 1)[5]["owner"]
    assert "Already recorded" in take(owner)
    assert "Claim" in host.send("gemini-1", "release", "5", "wait")
    assert agenda.tasks(host.rows, 2)[5]["owner"] is None
    host.write(kind="event", text="round 1 stopped")
    assert agenda.tasks(json.loads(json.dumps(host.rows)), 1)[5]["owner"] is None


def test_independent_dispute_and_handoff(host):
    host.send("claude-1", "take", "5")
    assert "evidence" in host.send("claude-1", "report", "5", "1", "only a message")
    assert "final exams" in host.send("claude-1", "report", "5", "4", "held out")
    assert "Hidden" not in host.send("claude-1", "find", "Hidden")
    host.send("claude-1", "report", "5", "2", "No dropped commands")
    assert "Another provider" in host.send("claude-2", "take", "5")
    host.send("gemini-1", "take", "5")
    assert "separate" in host.send("gemini-1", "confirm", "5", "2", "same source")
    assert "Expected a review" in host.send("gemini-1", "report", "5", "3", "replacement")
    host.send("gemini-1", "dispute", "5", "3", "One trace absent")
    view = host.send("codex-1")
    assert "No dropped commands" in view and "One trace absent" in view and "available" in view
    host.send("codex-1", "take", "5")
    host.send("codex-1", "release", "5", "missing receipt")
    assert "missing receipt" in host.send("gemini-1", "take", "5")


def test_closed_for_writes_outside_assignment(host):
    for flag, value in (("told", False), ("ends", 0), ("over", True), ("round", 2)):
        before = getattr(host, flag)
        setattr(host, flag, value)
        assert "active assigned" in host.send("gemini-1", "take", "5")
        setattr(host, flag, before)
    (host.folder / "STOP").touch()
    assert "active assigned" in host.send("gemini-1", "take", "5")
    assert "available" in host.send("gemini-1")


def test_search_reads_only_complete_events(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(agenda, "RUNS", tmp_path)
    record = tmp_path / "brain/open/record.jsonl"
    record.parent.mkdir(parents=True)
    record.write_text('{"kind":"say","text":"first"}\n{"kind":"say","text":"second"}\n{"kind":')
    monkeypatch.setattr(sys, "argv", ["agenda", "brain", "--find", "SECOND"])
    agenda.main()
    assert capsys.readouterr().out.strip() == "L2 say second"


def test_launch_uses_existing_runner_without_adopting_other_runs(tmp_path, monkeypatch):
    build = pytest.importorskip("swarm.build")
    monkeypatch.setattr(agenda, "RUNS", tmp_path / "swarm")
    monkeypatch.setattr(build, "COMMANDS", ("board",))
    calls = []

    class FakeBuild:
        def __init__(self, folder, problem, seats, *args, **kwargs):
            self.round, self.seats = 3, seats

        def work(self):
            calls.append((self.rounds, self.seats, build.COMMANDS))

    monkeypatch.setattr(build, "Build", FakeBuild)
    monkeypatch.setattr(build, "report", lambda folder: "finished")
    args = SimpleNamespace(run="demo", build="toy", each=1, minutes=5, cards=[0], settle=0, rounds=2)
    folder = agenda.RUNS / args.run
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match="new name"):
        agenda.launch(args)
    args.run = "fresh"
    agenda.launch(args)
    assert calls == [(5, ["codex-1", "claude-1", "gemini-1"], ("board", "task"))]
    stop = agenda.RUNS / args.run / "STOP"
    stop.touch()
    with pytest.raises(SystemExit, match="paused"):
        agenda.launch(args)
    assert stop.exists() and len(calls) == 1
