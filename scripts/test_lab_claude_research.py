import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import lab_claude_research as research
import lab_peers
import pytest


@pytest.fixture
def team(tmp_path, monkeypatch):
    lab = tmp_path / "runs/lab/autonomy"
    folder = tmp_path / "runs/lab/stars/blank01/round-0007/proposal"
    lab.mkdir(parents=True)
    (folder / "evidence").mkdir(parents=True)
    (lab / "CLAUDE_PLAN_REVIEW").touch()
    (lab / "CLAUDE_HOLD").write_text("Do not run a long Claude job")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "private")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    auth = dict(loggedIn=True, authMethod="claude.ai", apiProvider="firstParty", subscriptionType="max")
    meter = dict(status="allowed", rateLimitType="seven_day", isUsingOverage=False, overageStatus="allowed")
    result = dict(
        type="result",
        subtype="success",
        is_error=False,
        permission_denials=[],
        stop_reason="end_turn",
        num_turns=1,
        result="  Proposal " * 1000 + "done\n",
        usage=dict(input_tokens=1800, output_tokens=3201, private="private"),
    )
    message = dict(content=[dict(type="thinking", thinking="private")])
    events = [
        dict(type="system", subtype="init", tools=[]),
        dict(type="rate_limit_event", rate_limit_info=meter),
        dict(type="assistant", message=message),
        result,
    ]

    def cli(cmd, *, env, **kwargs):
        assert "private" not in str(env)
        assert env["CLAUDE_CODE_DISABLE_FAST_MODE"] == "1"
        assert "--restricted" in cmd and "--safe-mode" in cmd
        if "auth" in cmd:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(auth))
        model = cmd[cmd.index("--model") + 1]
        message.setdefault("model", model)
        result.setdefault("modelUsage", {model: {}})
        return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, events)))

    invoke = Mock(side_effect=cli)
    meter_fn = Mock(return_value={"week": 12, "session": 31})
    monkeypatch.setattr(lab_peers.subprocess, "run", invoke)
    monkeypatch.setattr(lab_peers, "allowance", meter_fn)

    def run(model=research.MODELS[0], prompt="Test the observed issue."):
        return research.run(folder, prompt, tmp_path / "work", tmp_path, 1200, model)

    return SimpleNamespace(
        lab=lab,
        folder=folder,
        meter=meter,
        message=message,
        run=run,
        result=result,
        events=events,
        auth=auth,
        invoke=invoke,
        preflight=meter_fn,
    )


@pytest.mark.parametrize("model", research.MODELS)
@pytest.mark.parametrize("turns", [1, 2, 3])
def test_max_effort_single_tool_free_request(team, model, turns):
    team.result.update(num_turns=turns)
    answer = team.run(model)
    assert answer == team.result["result"]
    assert team.invoke.call_count == 2
    assert team.preflight.call_args.args[-1] == model
    cmd = team.invoke.call_args.args[0]
    assert cmd[cmd.index("--model") + 1] == model
    assert cmd[cmd.index("--effort") + 1] == "max"
    assert cmd[cmd.index("--max-turns") + 1] == "1"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--no-session-persistence" in cmd and "--strict-mcp-config" in cmd
    assert "--fallback-model" not in cmd and "--mcp-config" not in cmd
    assert team.invoke.call_args.kwargs["timeout"] == 1200
    usage = json.loads((team.folder / "experiment.usage.json").read_text())
    assert usage["provider"] == "claude-plan" and usage["model"] == model and usage["effort"] == "max"
    assert usage["output_tokens"] == 3201 and usage["isUsingOverage"] is False
    assert usage["used_percent"] == team.preflight.return_value
    assert usage["tools"] == {}
    assert usage["num_turns"] == turns and usage["requested_turns"] == 1
    assert research.valid_usage(usage, model)
    assert (team.folder / "experiment.md").read_text() == (team.folder / "evidence/findings.md").read_text() == answer
    assert (team.lab / "CLAUDE_HOLD").read_text() == "Do not run a long Claude job"
    assert not (team.lab / "CLAUDE_REVIEW_HOLD").exists()
    assert all("private" not in p.read_text() for p in team.folder.glob("experiment.*"))
    assert team.run(model) == answer
    with pytest.raises(RuntimeError, match="Conflicting"):
        team.run(model, prompt="Some other assignment")
    assert team.invoke.call_count == 2


@pytest.mark.parametrize("fault", ["hold", "pause", "stop", "opt_out", "weak_model", "auth", "reserve", "during_check"])
def test_no_model_when_unverified(team, fault):
    model = research.MODELS[1]
    match fault:
        case "hold":
            (team.lab / "CLAUDE_REVIEW_HOLD").touch()
        case "pause":
            (team.lab / "PAUSE").touch()
        case "stop":
            (team.folder.parents[1] / "STOP").touch()
        case "opt_out":
            (team.lab / "CLAUDE_PLAN_REVIEW").unlink()
        case "weak_model":
            model = "sonnet"
        case "auth":
            team.auth.update(authMethod="api_key")
        case "reserve":
            team.preflight.side_effect = RuntimeError("Claude subscription reserve")
        case "during_check":

            def pause(*args):
                (team.lab / "PAUSE").touch()
                return {"week": 10}

            team.preflight.side_effect = pause
    with pytest.raises(RuntimeError):
        team.run(model)
    assert all("--print" not in call.args[0] for call in team.invoke.call_args_list)
    assert not (team.folder / "experiment.jsonl").exists()
    if fault == "reserve":
        assert json.loads((team.folder / "experiment.error.json").read_text())["requested"] is False
        team.preflight.side_effect = None
        assert team.run(model) == team.result["result"]
        assert len(list(team.folder.glob("preflight-*.json"))) == 1


@pytest.mark.parametrize(
    "fault", ["billing", "overage", "missing", "model", "denied", "tool", "duplicate", "bad_status", "turns"]
)
def test_uncertain_delivery_holds_only_claude_without_raw_stream(team, fault):
    match fault:
        case "billing":
            team.result.update(modelUsage={"other": {}})
        case "overage":
            team.meter.update(isUsingOverage=True)
        case "missing":
            team.events.pop(1)
        case "model":
            team.message.update(model="other")
        case "denied":
            team.result.update(permission_denials=["private"])
        case "tool":
            team.message["content"].append(dict(type="tool_use", name="Bash"))
        case "duplicate":
            team.events.append(team.result)
        case "bad_status":
            team.meter.update(status="rejected")
        case "turns":
            team.result.update(num_turns=True)
    with pytest.raises(RuntimeError):
        team.run()
    assert (team.lab / "CLAUDE_REVIEW_HOLD").exists() and not (team.lab / "PAUSE").exists()
    error = (team.folder / "experiment.error.json").read_text()
    assert "private" not in error and "Proposal" not in error
    assert json.loads(error)["requested"] is True
    assert not (team.folder / "experiment.md").exists()
    assert research.recover(team.folder, research.MODELS[0]) is None
    with pytest.raises(RuntimeError, match="already started"):
        team.run()
    assert team.invoke.call_count == 2


def test_crash_after_delivery_can_publish_without_another_model_call(team, monkeypatch):
    original = research.publish

    def crash(path, data):
        if path.name == "experiment.usage.json":
            raise OSError("disk")
        original(path, data)

    with monkeypatch.context() as m:
        m.setattr(research, "publish", crash)
        with pytest.raises(OSError):
            team.run()
    assert (team.folder / "experiment.delivery.json").is_file()
    assert not (team.folder / "experiment.md").exists()
    with pytest.raises(RuntimeError):
        research.recover(team.folder, research.MODELS[1])
    assert research.recover(team.folder, research.MODELS[0]) == team.result["result"]
    assert (team.folder / "experiment.md").read_text() == team.result["result"]
    assert team.invoke.call_count == 2


def test_malformed_delivery_never_triggers_fresh_spend(team):
    (team.folder / "experiment.delivery.json").write_text("partial")
    with pytest.raises(RuntimeError, match="delivery receipt"):
        team.run()
    team.invoke.assert_not_called()


def test_nonzero_exit_keeps_only_usage_and_error_class(team):
    original = team.invoke.side_effect

    def fail(cmd, **kwargs):
        response = original(cmd, **kwargs)
        if "--print" in cmd:
            response.returncode = 1
            response.stderr = "private"
        return response

    team.invoke.side_effect = fail
    with pytest.raises(RuntimeError, match="exited 1"):
        team.run()
    receipt = (team.folder / "experiment.error.json").read_text()
    assert "Proposal" not in receipt and "private" not in receipt
    assert json.loads(receipt)["receipt"]["output_tokens"] == 3201
    assert not (team.folder / "experiment.delivery.json").exists()


@pytest.mark.parametrize(
    "bad,reason,turns,denials",
    [
        (dict(num_turns=0), "turn count", 0, 0),
        (dict(num_turns=None), "turn count", None, 0),
        (dict(permission_denials=["private"]), "permission denial", 1, 1),
        (dict(modelUsage={"other": {}}), "billing model mismatch", 1, 0),
    ],
)
def test_rejected_final_answer_survives_without_becoming_research(team, bad, reason, turns, denials):
    team.result.update(bad)
    with pytest.raises(RuntimeError, match=reason):
        team.run()
    receipt = json.loads((team.folder / "experiment.error.json").read_text())["receipt"]
    assert receipt["num_turns"] == turns and receipt["denial_count"] == denials
    assert receipt["rate_verified"] and receipt["isUsingOverage"] is False
    assert receipt["billing_model_matches"] == ("modelUsage" not in bad)
    (saved,) = (team.lab / "review-archive").rglob("answer.txt")
    assert saved.read_text() == team.result["result"]
    assert "private" not in saved.read_text() and "private" not in str(receipt)
    assert not (team.folder / "experiment.delivery.json").exists()
    assert not (team.folder / "experiment.md").exists()
    assert not (team.folder / "evidence/findings.md").exists()
    assert (team.lab / "CLAUDE_REVIEW_HOLD").is_file()
    assert team.invoke.call_count == 2


@pytest.mark.parametrize(
    "fault",
    [
        "missing_rate",
        "missing_denials",
        "missing_completion",
        "denial",
        "tool",
        "tool_result",
        "enabled",
        "missing_assistant",
        "missing_init",
        "duplicate_init",
        "parent_tool",
        "message_error",
        "error",
        "failed",
        "billing",
        "overage",
        "duplicate",
        "stop",
        "truncated",
        "error_list",
        "no_usage",
        "empty_usage",
        "missing_input",
        "zero_output",
        "invalid_output",
    ],
)
def test_multiple_turns_require_verified_tool_free_success(team, fault):
    team.result.update(num_turns=2)
    match fault:
        case "missing_rate":
            team.events.pop(1)
        case "missing_denials":
            team.result.pop("permission_denials")
        case "missing_completion":
            team.result.pop("is_error")
        case "denial":
            team.result.update(permission_denials=["private"])
        case "tool":
            team.message["content"].append(dict(type="server_tool_use"))
        case "tool_result":
            team.events.insert(1, dict(type="user", message=dict(content=[dict(type="tool_result")])))
        case "enabled":
            team.events[0].update(tools=["Bash"])
        case "missing_assistant":
            team.events.pop(2)
        case "missing_init":
            team.events.pop(0)
        case "duplicate_init":
            team.events.insert(0, team.events[0])
        case "parent_tool":
            team.events[2].update(parent_tool_use_id="private")
        case "message_error":
            team.message.update(error="private")
        case "error":
            team.result.update(is_error=True)
        case "failed":
            team.result.update(subtype="error_max_turns")
        case "billing":
            team.result.update(modelUsage={"wrong": {}})
        case "overage":
            team.meter.update(isUsingOverage=True)
        case "duplicate":
            team.events.append(team.result)
        case "stop":
            team.result.update(stop_reason="max_tokens")
        case "truncated":
            team.message.update(stop_reason="max_tokens")
        case "error_list":
            team.result.update(errors=["private"])
        case "no_usage":
            team.result.pop("usage")
        case "empty_usage":
            team.result.update(usage={})
        case "missing_input":
            team.result["usage"].pop("input_tokens")
        case "zero_output":
            team.result["usage"].update(output_tokens=0)
        case "invalid_output":
            team.result["usage"].update(output_tokens=True)
    with pytest.raises(RuntimeError):
        team.run()
    assert not (team.folder / "experiment.delivery.json").exists()
    assert (team.lab / "CLAUDE_REVIEW_HOLD").is_file()
    assert "private" not in (team.folder / "experiment.error.json").read_text()


def test_extended_delivery_requires_complete_new_receipt(team):
    team.result.update(num_turns=2)
    team.run()
    usage = json.loads((team.folder / "experiment.usage.json").read_text())
    for missing in (
        "requested_turns",
        "subtype",
        "is_error",
        "denial_count",
        "rate_verified",
        "billing_model_matches",
        "output_tokens",
        "input_tokens",
        "tools",
        "rateLimitType",
    ):
        partial = usage.copy()
        partial.pop(missing)
        assert not research.valid_usage(partial, usage["model"])
    assert not research.valid_usage(dict(usage, num_turns=True), usage["model"])
    assert not research.valid_usage(dict(usage, stop_reason="max_tokens"), usage["model"])
    assert not research.valid_usage(dict(usage, denial_count=1), usage["model"])
    assert not research.valid_usage(dict(usage, isUsingOverage=True), usage["model"])
    legacy = usage.copy()
    legacy.update(num_turns=1)
    for key in (
        "requested_turns",
        "subtype",
        "is_error",
        "stop_reason",
        "denial_count",
        "rate_verified",
        "billing_model_matches",
    ):
        legacy.pop(key)
    assert research.valid_usage(legacy, usage["model"])
    assert not research.valid_usage(dict(legacy, num_turns=2), usage["model"])


def test_regular_review_still_rejects_multiple_turns(team):
    team.result.update(num_turns=2)
    with pytest.raises(RuntimeError, match="turn count"):
        lab_peers.review("claude-plan", "Review only", {})


def test_public_result_saved_before_validation_even_with_a_bad_stream(team):
    run = team.invoke.side_effect

    def malformed(cmd, **kwargs):
        response = run(cmd, **kwargs)
        if "--print" in cmd:
            response.stdout = "bad-event\n" + response.stdout
        return response

    team.invoke.side_effect = malformed
    with pytest.raises(RuntimeError):
        team.run()
    (saved,) = (team.lab / "review-archive").rglob("answer.txt")
    assert saved.read_text() == team.result["result"]
    assert "private" not in saved.read_text()
    assert not (team.folder / "experiment.delivery.json").exists()
    assert not (team.folder / "experiment.md").exists()
    assert (team.lab / "CLAUDE_REVIEW_HOLD").exists()
