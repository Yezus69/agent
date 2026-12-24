import json
import sys
from unittest.mock import Mock

import director_decisions as science
import pytest
import research_director as director


def receipt(role):
    usage = dict(input_tokens=100, output_tokens=10)
    if role == "review":
        return dict(
            usage,
            provider="claude-plan",
            model=director.lab_peers.MODEL,
            effort="max",
            subscription="max",
            used_percent={"week": 2},
            num_turns=1,
            status="allowed",
            isUsingOverage=False,
            rateLimitType="seven_day",
            tools={},
        )
    if role == "experiment":
        return dict(usage, provider="google", model=director.providers.lab_neon.MODEL)
    return dict(usage, provider="codex", model=director.providers.CODEX_MODEL)


def proposal(**changes):
    return (
        dict(
            direction="world-model",
            action="new",
            mechanism="Learn return from executed actions",
            prior="docs/FAILED.md:523",
            change="sample training variation",
            failure="zero useful return",
            rival="frozen or shuffled",
            test="Can the policy act on the new prediction?",
            falsifier="unchanged control",
            why="cheap check",
            resource="cpu",
            card=None,
            minutes=5,
        )
        | changes
    )


def audit(status, **changes):
    return (
        dict(
            status=status,
            reason="Measured on archived attempts",
            next="Check action access",
            exposures=1,
            files=["sheet.jpg"],
        )
        | changes
    )


def comparison(seed=1, **changes):
    trial = dict(seed=seed, candidate=1, parent=0, rival=0, retained=1, prior_retained=1) | changes
    return dict(trials=[trial], min_hz=10, p95_ms=63, paid_test_calls=0, body_hours=0.1)


@pytest.fixture
def program(tmp_path, monkeypatch):
    lab = tmp_path / "lab"
    lab.mkdir()
    monkeypatch.setattr(director, "LAB", lab)
    monkeypatch.setattr(director, "BASE", lab / "director")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "director",
            "init",
            "case",
            "--goal",
            "Learn faster",
            "--calls",
            "16",
            "--gpu-minutes",
            "65",
            "--pilot-minutes",
            "10",
            "--cards",
            "2",
        ],
    )
    monkeypatch.setattr(director, "preflight", lambda *a: None)
    monkeypatch.setattr(director, "dispatch", Mock(side_effect=AssertionError("unexpected worker")))
    director.main()
    return director.BASE / "case"


def test_follow_evidence_across_rounds(program, monkeypatch):
    calls = []

    def run(step, seconds):
        request = director.load(step / "request.json")
        calls.append((request["provider"], step.name))
        n = int(step.parent.name.split("-")[1])
        usage = receipt(step.name)
        if step.name == "plan":
            if n == 1:
                answer = proposal()
            elif n == 2:
                assert "retired" in request["prompt"]
                answer = proposal(
                    direction="gather-evidence",
                    mechanism="Learn to choose a probe",
                    resource="game",
                    starts=1,
                    card=2,
                    minutes=10,
                )
            else:
                assert "replicate" in request["prompt"]
                answer = proposal(
                    direction="gather-evidence",
                    mechanism="Learn to choose a probe",
                    action="replicate",
                    resource="game",
                    starts=1,
                    card=2,
                    minutes=10 if n == 3 else 45,
                )
        elif step.name == "review":
            assert "Matched Dyn continuation" in request["prompt"]
            answer = dict(fund=True, reason="changed input", countertest="shuffle")
        elif step.name == "experiment":
            assert seconds == [300, 600, 600, 2700][n - 1]
            assert (step.parent / "contract.json").is_file()
            assert (step.parent / "work/couch").is_dir()
            (step / "evidence/sheet.jpg").write_bytes(b"test")
            if n > 1:
                assert (step.parent / "work/binaries/sm64.us.strict").is_symlink()
                director.save(
                    step / "evidence/comparison.json",
                    comparison(director.load(step.parent / "contract.json")["seeds"][0]),
                )
            answer = "worker narrative must never substitute for data"
        else:
            assert "worker narrative" not in request["prompt"]
            if n == 1:
                answer = audit("retired")
            else:
                sheet = step.parent / "experiment/evidence/sheet.jpg"
                usage["images"] = [str(sheet)]
                answer = audit("replicate", files=["comparison.json", "sheet.jpg"], verified=True)
        director.save(step / "experiment.delivery.json", dict(answer=json.dumps(answer), usage=usage))

    monkeypatch.setattr(director, "dispatch", run)
    director.run(program, False)
    assert [r["status"] for r in director.completed(program)] == ["retired", "replicate", "replicate", "replicate"]
    assert calls == [(provider, role) for role, provider in science.STEPS.items()] * 4
    assert director.budget(program, director.load(program / "program.json"))["gpu_minutes"] == 0
    assert director.cycle(program) is None


def test_reviewer_veto_and_delivery_recovery(program, monkeypatch):
    def run(step, seconds):
        assert step.name == "plan"
        director.save(
            step / "experiment.delivery.json",
            dict(answer=json.dumps(proposal()), usage=receipt(step.name)),
        )
        (program / "STOP").touch()

    monkeypatch.setattr(director, "dispatch", run)
    with pytest.raises(director.Waiting):
        director.cycle(program)
    (program / "STOP").unlink()

    def veto(step, seconds):
        assert step.name == "review"
        answer = dict(fund=False, reason="repeated", countertest="change the control")
        director.save(
            step / "experiment.delivery.json",
            dict(answer=json.dumps(answer), usage=receipt(step.name)),
        )

    monkeypatch.setattr(director, "dispatch", veto)
    assert director.cycle(program)["status"] == "rejected"
    assert director.budget(program, director.load(program / "program.json"))["calls"] == 14


def test_replay_and_budget(program):
    budget = director.load(program / "program.json")
    old = proposal(status="retired")
    for update in [dict(action="new"), dict(direction="another-name"), dict(action="revisit")]:
        with pytest.raises(ValueError):
            science.plan(proposal(**update), [old], budget, director.ROOT)
    science.plan(proposal(action="revisit", test="matched new intervention"), [old], budget, director.ROOT)
    for bad in [
        dict(minutes=11),
        dict(card=2),
        dict(resource="gpu", card=1),
        dict(minutes=False),
        dict(prior="docs/FAILED.md:230000"),
        dict(action="replicate"),
        dict(resource="command"),
    ]:
        with pytest.raises(ValueError):
            science.plan(proposal(**bad), [], budget, director.ROOT)


def test_zero_exposure_invalidates_negative(tmp_path):
    result = science.audit(audit("retired", exposures=0), proposal(), tmp_path, {}, [])
    assert result["status"] == "blocked"
    assert science.NEXT[result["status"]] == "repair"


def test_proxy_and_false_gains_cannot_expand(tmp_path):
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"test")
    usage = dict(images=[str(sheet)])
    verdict = audit("replicate", files=["comparison.json", "sheet.jpg"], verified=True)
    path = tmp_path / "comparison.json"
    director.save(path, comparison())

    def check(resource="game", counts=usage, prior=()):
        with pytest.raises(ValueError):
            science.audit(verdict, proposal(resource=resource, seeds=[1]), tmp_path, counts, prior)

    check("gpu")
    check(counts={})
    check(prior=[{"seeds": [1]}])
    for data in (
        comparison(parent=1),
        comparison(rival=1),
        comparison(retained=0),
        comparison() | {"min_hz": 9},
        comparison() | {"paid_test_calls": 1},
        comparison() | {"trials": comparison()["trials"] * 2},
    ):
        path.write_text(json.dumps(data))
        check()


def test_one_win_cannot_consume_replication_budget(program):
    budget = director.load(program / "program.json")
    larger = proposal(resource="game", card=2, minutes=30, starts=12, action="replicate")
    with pytest.raises(ValueError, match="replicated"):
        science.plan(larger, [proposal(status="replicate")], budget, director.ROOT)


def test_interruption_does_not_replay_or_credit(program, monkeypatch):
    calls = []

    def interrupted(step, seconds):
        calls.append(step.name)
        raise KeyboardInterrupt

    monkeypatch.setattr(director, "dispatch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        director.cycle(program)
    check = Mock(side_effect=director.Waiting("still running"))
    monkeypatch.setattr(director, "ensure_no_worker", check)
    with pytest.raises(director.Waiting):
        director.cycle(program)
    check.side_effect = None
    assert director.cycle(program)["status"] == "blocked"
    assert calls == ["plan"]


def test_stop_is_terminal(program, monkeypatch):
    def stop(step, seconds):
        director.save(
            step / "experiment.delivery.json",
            dict(answer=json.dumps(dict(action="stop", why="No discriminating test in budget")), usage=receipt("plan")),
        )

    monkeypatch.setattr(director, "dispatch", stop)
    director.run(program, False)
    assert director.cycle(program) is None
    assert director.completed(program)[0]["spent"] == dict(calls=1, gpu_minutes=0)


def test_wrong_provider_receipt():
    with pytest.raises(ValueError):
        director.verify_receipt("claude", dict(answer="fund", usage=receipt("plan")))


def test_funding_preserves_goal_and_never_launches(program, monkeypatch):
    before = (program / "program.json").read_bytes()
    monkeypatch.setattr(sys, "argv", ["director", "fund", "case", "--calls", "8", "--gpu-minutes", "10"])
    director.main()
    assert (program / "program.json").read_bytes() == before
    assert director.budget(program, director.load(program / "program.json")) == dict(
        calls=24, gpu_minutes=75, cards=[2], pilot_minutes=10
    )
    director.dispatch.assert_not_called()


def test_quota_wait_has_no_charge(program, monkeypatch):
    monkeypatch.setattr(director, "preflight", Mock(side_effect=director.Waiting("no capacity")))
    with pytest.raises(director.Waiting):
        director.run(program, False)
    assert director.budget(program, director.load(program / "program.json"))["calls"] == 16
    assert not director.completed(program)
    director.dispatch.assert_not_called()
