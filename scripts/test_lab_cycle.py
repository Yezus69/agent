import json

import lab_cycle as lab
import lab_tools
import pytest


def test_resource_reserves():
    assert lab.wait_reason(399, 10)
    assert lab.wait_reason(500, 75)
    assert not lab.wait_reason(400, 74)


def test_methods_review_gets_end_of_long_assignment(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "WORK", tmp_path)
    (tmp_path / "AGENTS.md").write_text("full charter")
    prompts = []
    monkeypatch.setattr(lab, "review", lambda provider, prompt, usage: prompts.append(prompt) or "ok")
    brief = "a" * 15000 + " final execution constraints"
    assert lab.advise(tmp_path, "claude", brief) == "completed"
    assert "full charter" in prompts[0] and brief in prompts[0]


def test_director_stream_and_prompt(monkeypatch, tmp_path):
    import io
    from unittest.mock import MagicMock

    monkeypatch.setattr(lab, "WORK", tmp_path)
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.wait.return_value = proc.poll.return_value = 0
    raw = b'{"type":"turn.completed","usage":{"output_tokens":7}}\n'
    proc.stdout = io.BytesIO(raw)

    def launch(cmd, **kw):
        assert "audit evidence" in kw["stdin"].read().decode()
        (tmp_path / "director.md").write_text("CONTINUE")
        return proc

    monkeypatch.setattr(lab.subprocess, "Popen", launch)
    assert lab.codex(tmp_path, "director", "audit evidence", "director", 60) == "CONTINUE"
    assert (tmp_path / "director.jsonl").read_bytes() == raw
    assert json.loads((tmp_path / "director.usage.json").read_text()) == {"output_tokens": 7}
    proc.kill.assert_not_called()


@pytest.mark.parametrize("count", [6, 28])
def test_completed_cycles_do_not_block_admission(monkeypatch, tmp_path, count):
    import time

    data = tmp_path / "runs/lab/autonomy"
    data.mkdir(parents=True)
    last = time.time()
    for index in range(count):
        folder = data / f"cycle-{index:03d}"
        folder.mkdir()
        state = dict(start=last - count + index, stage="complete", commit="abc", funding="redirect")
        (folder / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr(lab, "LAB", data)
    monkeypatch.setattr(lab, "WORK", tmp_path)
    monkeypatch.setattr(lab, "record_paths", lambda _: [])
    monkeypatch.setattr(lab, "quota", lambda: dict(used=42))
    monkeypatch.setattr(lab.lab_neon, "quota", lambda: {"weekly": 0.85, "5h": 1.0})
    monkeypatch.setattr(lab, "ensure_quiet", lambda: True)
    monkeypatch.setattr(lab.shutil, "disk_usage", lambda p: lab.shutil._ntuple_diskusage(10**12, 0, 10**12))
    monkeypatch.setattr(lab, "git", lambda *args: lab.BRANCH if args[0] == "branch" else "abc")
    monkeypatch.setattr(lab, "paths", lambda: [])
    starts = []
    monkeypatch.setattr(lab, "cycle", lambda folder, state: starts.append(state))
    lab.tick()
    assert len(starts) == 1 and starts[0]["base"] == "abc"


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
        "gain",
        "INCONCLUSIVE",
        "scientific hold",
        "resume audit",
        "changed after interruption",
        "unearned extension",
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
        p.write_text('{"id":"D121"}\n' if name.endswith("jsonl") else "## Current assignment\nPrior\n")
    lab.git("add", ".")
    lab.git("commit", "-m", "Fixture")
    grant = dict(
        kind="redirect",
        evidence="no new skill",
        mechanism="feedback",
        player="retry",
        rival="direct practice",
        falsifier="no saved gain",
    )
    with (work / "lab/decisions.jsonl").open("a") as f:
        f.write(json.dumps(dict(id="D122", funding=grant)) + "\n")
    (work / "RESEARCH.md").write_text("## Current assignment\nOriginal\n")
    lab.git("commit", "-am", "Redirect")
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
            result += "\nGAIN" if verdict == "gain" else "\nNO GAIN"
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
            hold = verdict == "scientific hold"
            if not hold:
                (work / "RESEARCH.md").write_text("## Current assignment\nNext\n")
            kind = {
                "INCONCLUSIVE": "repair",
                "unearned extension": "extend",
                "gain": "extend",
                "scientific hold": "hold",
            }
            proposal = dict(grant, kind=kind.get(verdict, "redirect"), mechanism="goal conditioning")
            with (work / "lab/results.jsonl").open("a") as f:
                f.write(json.dumps(dict(id="D122", trial=folder.name)) + "\n")
            with (work / "lab/decisions.jsonl").open("a") as f:
                f.write(json.dumps(dict(id="D123", funding=proposal)) + "\n")
            (folder / "director.md").write_text("HOLD" if hold else "CONTINUE\nNext")

    monkeypatch.setattr(lab, "ensure_quiet", lambda: True)

    def director(*args):
        assert args[1] == "director" or (verdict == "resume audit" and args[1] == "audit")
        return stub(*args)

    monkeypatch.setattr(lab, "codex", director)
    monkeypatch.setattr(lab.lab_neon, "quota", lambda: {"weekly": 0.8, "5h": 0.7})
    monkeypatch.setattr(
        lab.lab_neon,
        "run",
        lambda folder, prompt, work, root, timeout: stub(folder, "experiment", prompt, "write", timeout),
    )
    monkeypatch.setattr(
        lab.lab_opus,
        "audit",
        lambda folder, prompt, work, root, timeout: stub(folder, "audit", prompt, "read", timeout),
    )
    monkeypatch.setattr(lab, "advise", lambda folder, peer, *_: "completed" if peer == "google" else "skipped")
    monkeypatch.setattr(lab, "quota", lambda: dict(used=29))
    monkeypatch.setattr(lab.shutil, "disk_usage", lambda p: lab.shutil._ntuple_diskusage(10**12, 0, 10**12))
    if verdict in ("resume audit", "changed after interruption"):
        folder = data / "cycle-1"
        (folder / "evidence").mkdir(parents=True)
        stub(folder, "experiment", "", "write", 1)
        lab.save(folder / "integrity.json", lab.snapshot(folder))
        lab.save(
            folder / "state.json",
            dict(
                folder=str(folder),
                base=base,
                stage="resume audit",
                failed_at="audit",
                error="billing unavailable",
            ),
        )
        (data / "CLAUDE_HOLD").touch()
        monkeypatch.setattr(lab.lab_neon, "quota", lambda: pytest.fail("Requested a new experiment"))
        if verdict == "changed after interruption":
            (folder / "evidence/report.md").write_text("altered")
            with pytest.raises(RuntimeError, match="Sealed evidence"):
                lab.tick()
            assert roles == ["experiment"] and not lab.claim_handoff()
        else:
            lab.tick()
            assert roles == ["experiment", "audit", "director"] and lab.claim_handoff()
    elif verdict == "scientific hold":
        lab.tick()
        lab.tick()
        assert lab.git("rev-parse", "HEAD") != base and lab.assignment() == "Original"
        assert not lab.claim_handoff() and roles.count("experiment") == 1
    elif verdict not in ("ACCEPT", "INCONCLUSIVE", "gain"):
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
        for role in ["claude", "google", *roles]:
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
        if role == "claude":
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
    lab.cycle(folder, state)
    assert worker.is_set() and state["peers"]["claude"] == "completed"


@pytest.mark.parametrize("reason", ["Opus subscription login required", "Opus overage protection unverified"])
def test_permissions_and_fallback(monkeypatch, tmp_path, reason):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    with pytest.raises(RuntimeError, match="not an experimenter"):
        lab.codex(tmp_path, "experiment", "", "write", 0)

    def failure(*args):
        (tmp_path / "audit.jsonl").write_text("partial")
        raise RuntimeError(reason)

    monkeypatch.setattr(lab.lab_opus, "audit", failure)
    state = dict(roster=lab.ROSTER.copy())

    def second(folder, role, prompt, mode, timeout):
        assert role == "audit" and mode == "read"
        assert state["roster"]["audit"]["model"] == lab.ROSTER["director"]["model"]
        assert not (folder / "audit.jsonl").exists()
        return "HOLD"

    monkeypatch.setattr(lab, "codex", second)
    assert lab.run_audit(tmp_path, "audit", "", state, lambda *_: None) == "HOLD"
    assert (tmp_path / "opus-incomplete/audit.jsonl").read_text() == "partial"
    assert state["audit_fallback"] == reason
    if "overage" in reason:
        assert (tmp_path / "CLAUDE_HOLD").exists()
        assert lab.advise(tmp_path, "claude", "").startswith("skipped")
        monkeypatch.setattr(lab.lab_opus, "audit", lambda *_: pytest.fail("Retried Claude"))
        assert lab.run_audit(tmp_path, "audit", "", state, lambda *_: None) == "HOLD"
    assert lab.ROSTER["audit"]["model"].startswith("Opus")


def test_no_rejudging_completed_verdict(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "LAB", tmp_path)

    def failure(*args):
        (tmp_path / "audit.md").write_text("HOLD")
        raise RuntimeError("Opus after response")

    monkeypatch.setattr(lab.lab_opus, "audit", failure)
    with pytest.raises(RuntimeError, match="after response"):
        lab.run_audit(tmp_path, "audit", "", {}, None)
    assert (tmp_path / "audit.md").read_text() == "HOLD"


def test_google_reserve_skips_entire_cycle(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "record_paths", lambda _: [])
    monkeypatch.setattr(lab, "quota", lambda: dict(used=30))
    monkeypatch.setattr(lab, "ensure_quiet", lambda: True)
    monkeypatch.setattr(lab.shutil, "disk_usage", lambda p: lab.shutil._ntuple_diskusage(10**12, 0, 10**12))
    monkeypatch.setattr(lab.lab_neon, "quota", lambda: {"weekly": 0.84, "5h": 0.2})
    lab.tick()
    assert json.loads((tmp_path / "status.json").read_text())["reason"] == "Neon allowance reserve"
    assert not list(tmp_path.glob("cycle-*"))


def test_redirect_binds_exact_hold_and_new_question(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    folder = tmp_path / "cycle-test"
    folder.mkdir()
    latest = folder / "state.json"
    old = dict(stage="hold", commit="old", folder=str(folder))
    lab.save(latest, old)
    (folder / "audit.md").write_text("HOLD")
    assert lab.reviewed_redirect(latest, old) is None
    (tmp_path / "redirects").mkdir()
    record = tmp_path / "redirects/cycle-test.json"
    lab.save(
        record,
        dict(
            state=lab.digest_file(latest),
            audit=lab.digest_file(folder / "audit.md"),
            integration="base",
            redirect="new",
            reason="audited distinct question",
        ),
    )
    monkeypatch.setattr(lab, "git", lambda *a: {"HEAD": "new", "HEAD^": "base", "old": "old"}[a[-1]])

    def check(state):
        assert state["commit"] == "base" and state["stage"] == "hold"
        return "new"

    monkeypatch.setattr(lab, "admission", check)
    assert lab.reviewed_redirect(latest, old) == "new"
    assert json.loads(latest.read_text()) == old
    (folder / "audit.md").write_text("changed")
    with pytest.raises(RuntimeError, match="audit changed"):
        lab.reviewed_redirect(latest, old)
    latest.write_text("{}")
    with pytest.raises(RuntimeError, match="review mismatch"):
        lab.reviewed_redirect(latest, old)


def test_plan_request_never_releases_long_audit_hold(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "WORK", tmp_path)
    (tmp_path / "AGENTS.md").write_text("brief")
    (tmp_path / "CLAUDE_HOLD").touch()
    (tmp_path / "CLAUDE_PLAN_REVIEW").touch()

    def failure(provider, prompt, usage):
        assert provider == "claude-plan"
        raise RuntimeError("Claude overage protection unverified")

    monkeypatch.setattr(lab, "review", failure)
    assert lab.advise(tmp_path, "claude", "memo").startswith("skipped")
    assert (tmp_path / "CLAUDE_REVIEW_HOLD").exists() and (tmp_path / "CLAUDE_HOLD").exists()
    monkeypatch.setattr(lab, "review", lambda *_: pytest.fail("retried after billing signal"))
    assert lab.advise(tmp_path, "claude", "memo").startswith("skipped")


def test_worker_gets_review_notice_only_before_lock(tmp_path):
    out = tmp_path / "evidence"
    out.mkdir()
    seen = set()
    assert not lab_tools.review_notice(out, seen)
    (tmp_path / "review-01.md").write_text("check feedback")
    (tmp_path / "review-02.md").symlink_to(tmp_path / "review-01.md")
    (tmp_path / "review-03.md").write_text("recheck")
    notices = lab_tools.review_notice(out, seen)
    assert len(notices) == 2 and "review-01.md" in notices[0]["text"]
    assert "check feedback" not in str(notices)
    assert not lab_tools.review_notice(out, seen)
    (out / "protocol.sha256").touch()
    (tmp_path / "review-04.md").write_text("post-lock")
    assert not lab_tools.review_notice(out, seen)


def test_audit_stop_needs_manual_hold_record_and_unchanged_seal(tmp_path, monkeypatch):
    state = dict(stage="hold", failed_at="audit", audit="HOLD", gain=False, base="old")
    new = "a" * 40
    record = dict(archive=new)
    seal = tmp_path / "integrity.json"
    info = dict(
        critical={"report.md": "original"},
        inventory="sealed",
        source={"couch/test.py": lab.hashlib.sha256(b"original").hexdigest()},
    )
    lab.save(seal, info)
    record["integrity"] = lab.digest_file(seal)
    monkeypatch.setattr(lab, "git", lambda *args: "old" if args[-1] == new + "^" else "")
    monkeypatch.setattr(lab, "snapshot", lambda directory: info)
    after = dict(id="R2", evidence=tmp_path.name)
    grant = dict(id="D2", funding=dict(kind="hold", evidence="Archive only"))
    files = {"couch/test.py": b"original"}

    def committed(args, **kwargs):
        revision, path = args[-1].split(":")
        if path in files:
            return files[path]
        row = after if path == lab.LEDGERS[0] else grant
        first = json.dumps({"id": row["id"][0] + "1"}) + "\n"
        return (first + (json.dumps(row) + "\n" if revision == new else "")).encode()

    monkeypatch.setattr(lab.subprocess, "check_output", committed)
    assert lab.held_archive(tmp_path, state, record) == new
    with pytest.raises(RuntimeError, match="Missing held"):
        lab.held_archive(tmp_path, dict(state, failed_at="experiment"), record)
    with pytest.raises(RuntimeError, match="Wrong archive"):
        lab.held_archive(tmp_path, state, dict(record, archive="b" * 40))
    with pytest.raises(RuntimeError, match="Changed archive seal"):
        lab.held_archive(tmp_path, state, dict(record, integrity="changed"))
    files["couch/test.py"] = b"edited"
    with pytest.raises(RuntimeError, match="Archived source changed"):
        lab.held_archive(tmp_path, state, record)
    info["inventory"] = "changed"
    with pytest.raises(RuntimeError, match="Held evidence changed"):
        lab.held_archive(tmp_path, state, record)
    grant["funding"]["kind"] = "extend"
    with pytest.raises(RuntimeError, match="Missing funding"):
        lab.held_archive(tmp_path, state, record)
