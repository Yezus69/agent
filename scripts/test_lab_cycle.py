import json

import lab_cycle as lab
import lab_tools
import pytest


def test_caps():
    for stage, count, age, space, used in (
        ("hold", 1, 0, 500, 25),
        ("complete", 6, 0, 500, 33),
        ("complete", 28, 2, 500, 30),
        ("complete", 1, 0, 399, 10),
        ("complete", 1, 0, 500, 75),
    ):
        history = [dict(start=-age * lab.DAY, stage=stage)] * count
        assert lab.wait_reason(history, 0, space, used)
    assert not lab.wait_reason([dict(start=0, stage="complete")] * 28, 8 * lab.DAY, 500, 74)


def test_ledger():
    old = b'{"id":"R1146"}\n'
    new = b'{"id":"R1147"}\n'
    assert lab.next_row(old, old + new)["id"] == "R1147"
    for bad in (new, old + old, old + new + new):
        with pytest.raises((ValueError, RuntimeError)):
            lab.next_row(old, bad)


def test_director_policy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root, work, scratch = [tmp_path / name for name in ("repo", "work", "temp")]
    out = root / "runs/evidence"
    out.mkdir(parents=True)
    scratch.mkdir()
    for name in lab.RECORDS:
        p = work / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("existing")
    for mode in ("director", "write", "read"):
        paths, _ = lab_tools.policy(root, work, out, mode, scratch)
        writable = {p for p, mask in paths if mask & 2 and str(p).startswith(str(tmp_path))}
        expected = {"director": set(lab.record_paths(work)), "write": {work, out}, "read": set()}
        assert writable == expected[mode] | {scratch}
    record = work / "RESEARCH.md"
    record.unlink()
    record.symlink_to(work / "docs/STATE.md")
    with pytest.raises(RuntimeError):
        lab_tools.policy(root, work, out, "director", scratch)


def test_event_error(tmp_path):
    def fail(*args):
        raise RuntimeError("private diagnostic")

    with pytest.raises(RuntimeError):
        lab.invoke(fail, tmp_path, "google")
    lines = (tmp_path / "events.jsonl").read_text()
    assert "private diagnostic" not in lines
    assert [json.loads(line)["status"] for line in lines.splitlines()] == ["running", "failed"]


@pytest.mark.parametrize(
    "verdict",
    [
        "ACCEPT",
        "INCONCLUSIVE",
        "HOLD",
        "changed code",
        "changed protocol",
        "changed report",
        "changed audit",
        "new evidence",
        "linked protocol",
        "linked report",
    ],
)
def test_cycle(tmp_path, monkeypatch, verdict):
    work = tmp_path / "study"
    work.mkdir()
    data = work / "runs/lab/autonomy"
    data.mkdir(parents=True)
    for name in ("LAB", "WORK", "ROOT"):
        monkeypatch.setattr(lab, name, data if name == "LAB" else work)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    lab.git("init", "-b", lab.BRANCH)
    lab.git("config", "user.name", "Test")
    lab.git("config", "user.email", "local@example.invalid")
    (work / ".gitignore").write_text("runs/\n")
    (work / "scripts").mkdir()
    for name in lab.RECORDS:
        p = work / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(' {"id":"D122"}\n' if name.endswith("jsonl") else "## Current assignment\nOriginal\n")
    lab.git("add", ".")
    lab.git("commit", "-m", "Fixture")
    base = lab.git("rev-parse", "HEAD")
    roles = []

    def stub(folder, role, prompt, mode, timeout):
        roles.append(role)
        code = work / "scripts/experiment.py"
        evidence = folder / "evidence"
        if role == "experiment":
            assert mode == "write"
            code.write_text("pass\n")
            for name in ("protocol.md", "report.md"):
                if verdict == "linked " + name[:-3]:
                    (evidence / name).symlink_to(code)
                else:
                    (evidence / name).write_text(name)
        elif role == "audit":
            assert mode == "read"
            if verdict == "changed protocol":
                (evidence / "protocol.md").write_text("altered")
            result = verdict if verdict in ("INCONCLUSIVE", "HOLD") else "ACCEPT"
            (folder / "audit.md").write_text(result)
            return result
        else:
            assert role == "director" and mode == "director"
            if verdict == "changed code":
                code.write_text("changed\n")
            if verdict == "changed report":
                (evidence / "report.md").write_text("altered")
            if verdict == "changed audit":
                (folder / "audit.md").write_text("altered")
            if verdict == "new evidence":
                (evidence / "new.npy").write_bytes(b"x")
            (work / "RESEARCH.md").write_text("## Current assignment\nNext\n")
            for path in ("lab/results.jsonl", "lab/decisions.jsonl"):
                with (work / path).open("a") as f:
                    f.write(json.dumps(dict(id="D123", trial=folder.name)) + "\n")
            (folder / "director.md").write_text("CONTINUE\nNext")

    monkeypatch.setattr(lab, "ensure_quiet", lambda: True)
    monkeypatch.setattr(lab, "codex", stub)
    monkeypatch.setattr(lab, "advise", lambda folder, peer, *_: "completed" if peer == "google" else "skipped")
    monkeypatch.setattr(lab, "quota", lambda: dict(used=29))
    monkeypatch.setattr(lab.shutil, "disk_usage", lambda p: lab.shutil._ntuple_diskusage(10**12, 0, 10**12))
    if verdict not in ("ACCEPT", "INCONCLUSIVE"):
        with pytest.raises(RuntimeError):
            lab.tick()
        lab.tick()
        assert roles.count("experiment") == 1 and lab.git("rev-parse", "HEAD") == base
        assert not lab.claim_handoff()
        if verdict == "changed protocol":
            assert roles == ["experiment", "audit"]
        if verdict.startswith("linked"):
            assert roles == ["experiment"]
    else:
        lab.tick()
        assert roles == ["experiment", "audit", "director"]
        (lab.LAB / "PAUSE").touch()
        assert not lab.claim_handoff()
        (lab.LAB / "PAUSE").unlink()
        assert lab.claim_handoff()
        assert not lab.claim_handoff()
        assert lab.git("rev-parse", "HEAD") != base and not lab.paths()
        assert json.loads((data / "status.json").read_text())["stage"] == "complete"
        cycle = next(data.glob("cycle-*"))
        sealed = json.loads((cycle / "integrity.json").read_text())
        assert set(sealed["critical"]) == {"protocol.md", "report.md"}
        assert list(sealed["source"]) == ["scripts/experiment.py"]
        events = [json.loads(line) for line in (cycle / "events.jsonl").read_text().splitlines()]
        assert all(set(row) == {"at", "role", "status"} and row["at"] > 0 for row in events)
        assert len(events) == 10
        for role in ["google", "claude", *roles]:
            statuses = [row["status"] for row in events if row["role"] == role]
            assert statuses == ["running", "skipped" if role == "claude" else "completed"]


def test_slow_review_is_not_a_barrier(monkeypatch, tmp_path):
    from threading import Event

    folder = tmp_path / "study"
    folder.mkdir()
    for name in lab.LEDGERS:
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_text('{"id":"R01"}\n')
    started = Event()
    worker = Event()

    def peer(path, role, *_):
        if role == "google":
            started.set()
            assert worker.wait(3)
        return "completed"

    def implement(_):
        assert started.wait(1)
        worker.set()

    def finish(*_):
        assert worker.is_set()

    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "WORK", folder)
    monkeypatch.setattr(lab, "assignment", lambda: "Test")
    monkeypatch.setattr(lab, "advise", peer)
    monkeypatch.setattr(lab, "experiment", implement)
    monkeypatch.setattr(lab, "audit", lambda *_: (None, "ACCEPT", None))
    monkeypatch.setattr(lab, "direct", finish)
    monkeypatch.setattr(lab, "ensure_quiet", lambda: True)
    state = {}
    lab.cycle(folder, state, False)
    assert worker.is_set() and state["peers"]["google"] == "completed"
