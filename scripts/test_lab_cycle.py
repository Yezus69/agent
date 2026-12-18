import json

import lab_cycle as lab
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


@pytest.mark.parametrize("verdict", ["ACCEPT", "INCONCLUSIVE", "HOLD", "changed code"])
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
        p.write_text('{"id":"D122"}\n' if name.endswith("jsonl") else "## Current assignment\nOriginal\n")
    lab.git("add", ".")
    lab.git("commit", "-m", "Fixture")
    base = lab.git("rev-parse", "HEAD")
    roles = []

    def stub(folder, role, prompt, mode, timeout):
        roles.append(role)
        code = work / "scripts/experiment.py"
        if role == "experiment":
            code.write_text("pass\n")
            for name in ("protocol.md", "report.md"):
                (folder / "evidence" / name).write_text(name)
        elif role == "audit":
            assert mode == "read"
            return "ACCEPT" if verdict == "changed code" else verdict
        else:
            if verdict == "changed code":
                code.write_text("changed\n")
            (work / "RESEARCH.md").write_text("## Current assignment\nNext\n")
            for path in ("lab/results.jsonl", "lab/decisions.jsonl"):
                with (work / path).open("a") as f:
                    f.write(json.dumps(dict(id="D123", trial=folder.name)) + "\n")
            (folder / "director.md").write_text("CONTINUE\nNext")

    monkeypatch.setattr(lab, "ensure_quiet", lambda: True)
    monkeypatch.setattr(lab, "codex", stub)
    monkeypatch.setattr(lab, "advise", lambda *args: "skipped")
    monkeypatch.setattr(lab, "quota", lambda: dict(used=29))
    monkeypatch.setattr(lab.shutil, "disk_usage", lambda p: lab.shutil._ntuple_diskusage(10**12, 0, 10**12))
    if verdict in ("HOLD", "changed code"):
        with pytest.raises(RuntimeError):
            lab.tick()
        lab.tick()
        assert roles.count("experiment") == 1 and lab.git("rev-parse", "HEAD") == base
    else:
        lab.tick()
        assert roles == ["experiment", "audit", "director"]
        assert lab.git("rev-parse", "HEAD") != base and not lab.paths()
        assert json.loads((data / "status.json").read_text())["stage"] == "complete"
