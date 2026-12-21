import json
from types import SimpleNamespace

import pytest
import star_competition as league
import star_watch

lab = league.lab
p = league.program


@pytest.fixture
def cycle(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "BASE", tmp_path)
    monkeypatch.setattr(lab.cycle, "LAB", tmp_path)
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    monkeypatch.setattr(lab, "WORK", tmp_path.parent / "work")
    monkeypatch.setattr(lab.dash, "briefing", lambda: [])
    (tmp_path / "enabled").touch()
    (tmp_path / "CLAUDE_PLAN_REVIEW").touch()
    monkeypatch.setattr(lab.cycle, "ensure_quiet", lambda: True)
    monkeypatch.setattr(lab.neon, "quota", lambda: {"weekly": 0.9, "5h": 0.9})
    monkeypatch.setattr(league.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * league.RESERVE))
    live = set()
    calls = []
    monkeypatch.setattr(lab, "active", live.__contains__)

    def launch(r, name, num):
        assert lab.unit(r, name) not in live
        live.add(lab.unit(r, name))
        calls.append((name, num))

    monkeypatch.setattr(league, "start", launch)
    league.initialize(7, "Compare alternative mechanisms.")

    def complete(name, success=True):
        d = lab.folder(7, name)
        st = league.state(d)
        model = st["model"]
        a = league.attempt(d, st["attempt"])
        live.discard(lab.unit(7, name))
        st["updated"] = 0
        lab.cycle.save(d / "state.json", st)
        if success:
            receipt = dict(model=model, provider="google", tools={"image": 1, "command": 1, "read_file": 1})
            if model in league.claude.MODELS:
                receipt = dict(
                    model=model,
                    provider="claude-plan",
                    status="allowed",
                    isUsingOverage=False,
                    num_turns=1,
                    subscription="max",
                    used_percent={"week": 1},
                    effort="max",
                    rateLimitType="seven_day",
                    tools={},
                    input_tokens=1,
                    output_tokens=1,
                )
            lab.cycle.save(a / "experiment.usage.json", receipt)
            (a / "experiment.md").write_text("Evidence from " + name + "\n" + "x" * 5000)

    return SimpleNamespace(live=live, calls=calls, done=complete, jobs=p.jobs(7), base=league.base(7))


def test_competing_teams_to_scientific_decision(cycle):
    current = lab.snapshot()
    assert current["topology"] == "competition" and len(current["teams"]) == 19
    for _ in range(36):
        star_watch.check()
        if league.base(8).exists():
            break
        active = [name for name in cycle.jobs if lab.unit(7, name) in cycle.live]
        assert active
        gpu = [league.state(cycle.base / n)["gpu"] for n in active if n.startswith("build-")]
        assert len(gpu) == len(set(gpu))
        for name in active:
            question = (cycle.base / name / "attempt-01/assignment.md").read_text()
            if name.startswith("proposal-"):
                assert "Evidence from proposal-" not in question
            if name.startswith("challenge-"):
                assert "Evidence from proposal-" in question
            if name.startswith("build-"):
                assert "Evidence from challenge-" in question
            if name == "audit":
                assert "Evidence from field" not in question
            if name == "field":
                assert "Evidence from selection" in question
            cycle.done(name)
    assert league.base(8).is_dir() and len(cycle.calls) == len(set(cycle.calls)) == 19
    assert (league.base(8) / "decision.md").stat().st_size > 2400
    assert cycle.jobs != p.jobs(8)


def test_interruption_is_isolated_and_alternate_resumes(cycle):
    star_watch.check()
    cycle.done("proposal-physics", False)
    cycle.done("proposal-practice")
    star_watch.check()
    assert ("proposal-transfer", 1) in cycle.calls
    assert league.state(cycle.base / "proposal-practice")["status"] == "finished"
    d = cycle.base / "proposal-physics"
    assert league.state(d)["status"] == "retrying"
    league.update(7, d.name, league.state(d), retryAt=0)
    star_watch.check()
    star_watch.check()
    assert cycle.calls.count((d.name, 2)) == 1
    assert league.state(d)["model"] == p.NEON
    assert (d / "attempt-01/assignment.md").exists()
    cycle.done(d.name, False)
    star_watch.check()
    assert league.state(d)["status"] == "blocked"
    assert league.state(cycle.base / "challenge-physics")["status"] == "skipped"


def test_recover_complete_answer_on_disk_once(cycle):
    star_watch.check()
    name = "proposal-practice"
    d = cycle.base / name
    cycle.done(name, False)
    a = league.attempt(d, 1)
    lab.cycle.save(
        a / "experiment.delivery.json",
        dict(
            answer="unstructured " * 3000,
            usage=dict(model=p.NEON, provider="agy", credit_fallback=False, output_tokens=4500),
        ),
    )
    star_watch.check()
    star_watch.check()
    assert league.state(d)["status"] == "finished" and (d / "experiment.md").stat().st_size > 30000
    assert (name, 2) not in cycle.calls


@pytest.mark.parametrize("flag", ["STOP", "PAUSE"])
def test_no_dispatch_after_pause(cycle, flag):
    (lab.BASE / flag).touch()
    assert star_watch.check()["pause"] and not cycle.calls


def test_capacity_is_local_to_provider(cycle, monkeypatch):
    monkeypatch.setattr(lab.neon, "quota", lambda: {"5h": 0.05})
    star_watch.check()
    assert cycle.calls == [("proposal-physics", 1), ("proposal-transfer", 1)]
    cycle.done("proposal-physics")
    star_watch.check()
    assert len(cycle.calls) == 3
    assert not any(name.startswith("build") for name, _ in cycle.calls)


def test_broken_launch_does_not_block_unrelated_jobs(cycle, monkeypatch):
    launch = league.start

    def broken(r, name, num):
        if name == "proposal-physics":
            raise OSError
        launch(r, name, num)

    monkeypatch.setattr(league, "start", broken)
    assert "error" in star_watch.check()
    assert ("proposal-practice", 1) in cycle.calls
    assert league.state(cycle.base / "proposal-physics")["status"] == "retrying"


def test_partial_game_is_never_reissued(cycle):
    d = cycle.base / "field"
    (d / "evidence/first").mkdir(parents=True)
    (d / "evidence/first/inputs.npy").touch()
    assert "No further launches" in league.prompt(7, "field", cycle.jobs, True)
    assert json.loads((cycle.base / "competition.json").read_text()) == cycle.jobs


def test_repeated_launch_failure_is_bounded(cycle, monkeypatch):
    attempts = []

    def fail(r, name, num):
        attempts.append((name, num))
        raise OSError

    monkeypatch.setattr(league, "start", fail)
    name = "proposal-physics"
    for _ in range(4):
        s = league.state(cycle.base / name)
        if s.get("status") == "retrying":
            league.update(7, name, s, retryAt=0)
        star_watch.check()
    assert [num for k, num in attempts if k == name] == [1, 2]
    assert league.state(cycle.base / name)["status"] == "blocked"


def test_recovery_observes_started_game_without_its_executable(cycle, monkeypatch):
    d = cycle.base / "field"
    (d / "evidence/prior/sims").mkdir(parents=True)
    a = league.attempt(d, 2)
    a.mkdir()
    (a / "assignment.md").write_text("Recovery")
    lab.cycle.save(a / "ticket.json", dict(model=p.NEON))
    league.save(d, status="running", attempt=2, model=p.NEON)
    (lab.cycle.LAB / "lease").touch()
    calls = []
    monkeypatch.setattr(league, "workspace", lambda r, k: k)
    monkeypatch.setattr(lab.neon, "run", lambda *args, evidence: calls.append((args[2], evidence)))
    league.job_worker(7, "field", 2)
    assert calls == [("recovery", d / "evidence/recovery-02")]


def test_neon_delivery_restores_without_another_call(cycle):
    a = cycle.base / "attempt-01"
    a.mkdir()
    lab.cycle.save(
        a / "experiment.delivery.json",
        dict(answer="result", usage=dict(provider="google", model=p.NEON, tools=dict(command=1, image=1, read_file=1))),
    )
    for _ in range(2):
        league.restore(a, p.NEON)
    assert league.verified(a, p.NEON)


def test_audit_access_and_recovery_isolation(tmp_path, monkeypatch):
    from pathlib import Path

    import lab_tools

    repo = tmp_path / "repo"
    stars = repo / "runs/lab/stars/blank01"
    current = stars / "round-0007"
    work, temp = tmp_path / "work", tmp_path / "temp"
    field = current / "field/evidence"
    audit = current / "audit/evidence"
    recovery = field / "recovery-02"
    batch = field / "practice"
    build = current / "build-transfer/evidence"
    for path in (work, temp, recovery, batch, audit, build):
        path.mkdir(parents=True)
    (current / "competition.json").touch()
    (batch / "run.json").touch()
    (field / "findings.md").write_text("Blind first")
    monkeypatch.chdir(tmp_path)
    paths, env = lab_tools.policy(repo, work, audit, "write", str(temp))
    assert (batch / "run.json", 4) in paths and (stars, 13) not in paths
    assert not any(Path(path) == field for path, _ in paths)
    (audit / "first_read.md").write_text("Independent observation")
    monkeypatch.setattr(lab_tools, "run", lambda *args: (0, b"OK", ""))
    lab_tools.call({"name": "command", "arguments": {"cmd": "true"}}, paths, env)
    assert (stars, 13) in paths
    paths, env = lab_tools.policy(repo, work, recovery, "write", str(temp))
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert (repo / "binaries", 13) not in paths and (field, 0x77BF) not in paths
    assert (recovery, 0x77BF) in paths
    lab.cycle.save(build.parent / "state.json", dict(gpu=2))
    paths, env = lab_tools.policy(repo, work, build, "write", str(temp))
    assert (repo / "binaries", 13) not in paths and env["CUDA_VISIBLE_DEVICES"] == "2"


def test_director_can_supply_early_falsifier_but_review_still_reaches_builder(cycle):
    star_watch.check()
    cycle.done("proposal-practice")
    lead = cycle.base / "lead"
    lead.mkdir()
    (lead / "build-practice.md").write_text("Check the matched alternative directly.")
    star_watch.check()
    assert ("build-practice", 1) in cycle.calls
    cycle.done("proposal-transfer")
    star_watch.check()
    assert ("challenge-practice", 1) in cycle.calls
    cycle.done("challenge-practice")
    star_watch.check()
    assert (cycle.base / "build-practice/review-01.md").exists()
    assert cycle.calls.count(("build-practice", 1)) == 1


def test_lost_state_rebuilt_from_immutable_ticket_and_delivery(cycle):
    star_watch.check()
    name = "proposal-practice"
    cycle.done(name)
    d = cycle.base / name
    (d / "state.json").write_text("{")
    star_watch.check()
    assert league.state(d)["status"] == "finished"
    assert [n for n, _ in cycle.calls].count(name) == 1


def test_recovered_field_does_not_accept_a_partial_candidate(cycle):
    for name in cycle.jobs:
        league.save(cycle.base / name, status="finished", model=p.NEON, attempt=1)
    league.save(cycle.base / "field", status="blocked", model=p.NEON, attempt=2)
    metrics = dict(issues=[], candidateStars=1, verifiedStars=0, pendingStars=1, finished=False)
    league.tick(7, cycle.jobs, metrics)
    direction = (league.base(8) / "decision.md").read_text()
    assert "Field handoff incomplete" in direction and "No promotion" in direction
    assert not cycle.calls


def test_requests_reach_named_peers_only_once(cycle):
    states = {k: dict(status="running") for k in cycle.jobs}
    for k in cycle.jobs:
        (cycle.base / k / "evidence").mkdir(parents=True)
    source = cycle.base / "build-open/evidence"
    (source / "request.md").write_text("For build-practice only. Do you have an intervention manifest?")
    for _ in range(2):
        league.route_requests(7, cycle.jobs, states)
    notes = list(cycle.base.glob("*/review-*.md"))
    assert len(notes) == 1 and notes[0].parent.name == "build-practice"
    assert "build-open" in notes[0].read_text() and not cycle.calls
    assert len(lab.timeline()) == 1


def test_completed_findings_reach_late_builders_without_another_call(cycle):
    states = {k: dict(status="queued") for k in cycle.jobs}
    for k in cycle.jobs:
        (cycle.base / k / "evidence").mkdir(parents=True)
    states["build-belief"]["status"] = "finished"
    states["proposal-transfer"]["status"] = "running"
    states["audit"]["status"] = "running"
    states["build-transfer"]["status"] = "running"
    for _ in range(2):
        league.route_requests(7, cycle.jobs, states)
    (pointer,) = cycle.base.glob("*/review-*.md")
    assert pointer.parent.name == "build-transfer"
    assert "build-belief/experiment.md" in pointer.read_text()
    assert not cycle.calls


def test_training_evidence_only_reaches_current_nonblind_prompts(cycle):
    handoff = cycle.base / "lead/teacher/handoff.md"
    handoff.parent.mkdir(parents=True)
    (cycle.base / "lead/reasoning.md").write_text("Lead correction for the transition.")
    old = league.base(6) / "lead/teacher/handoff.md"
    old.parent.mkdir(parents=True)
    old.write_text("Earlier round evidence")
    for name in ("field", "selection"):
        prompt = league.prompt(7, name, cycle.jobs)
        assert "Lead correction for the transition." in prompt
        assert "Earlier round evidence" not in prompt
    handoff.write_text("Verified training observation token=private")
    for name, job in cycle.jobs.items():
        prompt = league.prompt(7, name, cycle.jobs)
        assert ("Verified training observation" in prompt) == (job["kind"] != "audit")
        assert "Lead correction for the transition." not in prompt
        assert "token=private" not in prompt and "Earlier round evidence" not in prompt
        assert "Gemini Helium or Claude Sonnet" in prompt and "No worker API access" in prompt
        assert "no text, teacher calls" in prompt
        assert "Slow local reasoning" not in prompt and "VLM can reason during play" not in prompt
        assert prompt.endswith(p.TEACHING)
    assert not cycle.calls


def test_teacher_handoff_is_never_loaded_from_a_symlink(cycle):
    handoff = cycle.base / "lead/teacher/handoff.md"
    handoff.parent.mkdir(parents=True)
    memo = cycle.base / "other.md"
    memo.write_text("Unapproved teacher material")
    handoff.symlink_to(memo)
    assert "Unapproved teacher material" not in league.prompt(7, "field", cycle.jobs)


def test_busy_game_lease_does_not_consume_field_attempt(cycle):
    with (lab.cycle.LAB / "lease").open("a") as lease:
        league.fcntl.flock(lease, league.fcntl.LOCK_EX)
        assert not league.game_available()
    assert league.game_available()
