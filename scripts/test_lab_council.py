import json
import subprocess
from unittest.mock import Mock

import lab_council as council
import pytest


@pytest.fixture
def run(monkeypatch):
    proc = Mock()
    monkeypatch.setattr(council.subprocess, "run", proc)
    return proc


def quota(**remaining):
    buckets = [dict(id=k, remaining_fraction=v) for k, v in remaining.items()]
    return subprocess.CompletedProcess([], 0, json.dumps(dict(command=dict(data=dict(groups=[dict(buckets=buckets)])))))


def response(*events):
    return subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, events)))


BEFORE = {"gemini-weekly": 0.25, "gemini-5h": 0.6}
INIT = dict(event="init", init=dict(model="gemini-4-neon-high", agent="scientist", permission_mode="strict"))
DONE = dict(
    event="result", result=dict(status="SUCCESS", response=" Memo ", usage=dict(output_tokens=5, raw="private"))
)


def test_google_only(run, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    private = dict(event="step_update", step_update=dict(step_type="agent_response", text_delta="private"))
    run.side_effect = [quota(**BEFORE, **{"3p-weekly": 0}), response(INIT, private, DONE)]
    usage = {}
    assert council.review("google", "brief", usage) == "Memo"
    assert usage["before"] == BEFORE and usage["credit_fallback"] is False
    assert usage["output_tokens"] == 5 and "private" not in json.dumps(usage)
    for call in run.call_args_list:
        assert call.args[0][0].name == "agy"
        assert "GEMINI_API_KEY" not in call.kwargs["env"]
        assert not call.kwargs["cwd"].exists() and call.kwargs["timeout"] > 0
    cmd = run.call_args.args[0]
    assert "--no-server" in cmd and "--disable-slash-commands" in cmd
    assert cmd[cmd.index("--model") + 1] == usage["model"] == INIT["init"]["model"]
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    assert settings["useG1Credits"] is False and settings["toolPermission"] == "strict"
    assert settings["allowNonWorkspaceAccess"] is False and "tools: []" in council.AGENT
    assert {"command(*)", "read_file(*)", "write_file(*)", "mcp(*)"} <= set(settings["permissions"]["deny"])


def test_no_other_provider(run):
    with pytest.raises(RuntimeError):
        council.review("theory", "brief", {})
    run.assert_not_called()


@pytest.mark.parametrize("bucket", BEFORE)
@pytest.mark.parametrize("bad", [None, 0.249, True, float("nan"), 1.1])
def test_both_reserves_required(run, bucket, bad):
    remaining = BEFORE | {bucket: bad}
    if bad is None:
        del remaining[bucket]
    run.return_value = quota(**remaining)
    with pytest.raises(RuntimeError):
        council.review("google", "brief", {})
    run.assert_called_once()


@pytest.mark.parametrize(
    "failure",
    [
        response(DONE),
        response(INIT, DONE, DONE),
        response(INIT, dict(event="tool_call"), DONE),
        response(INIT, dict(event="step_update", step_update=dict(step_type="tool")), DONE),
        response(dict(event="init", init=dict(model="unexpected", agent="scientist")), DONE),
        response(INIT, dict(event="result", result=dict(status="ERROR", response="private"))),
        response(INIT, dict(event="result", result=dict(status="SUCCESS", response="private", usage={}))),
        subprocess.CompletedProcess([], 0, "private"),
        subprocess.CompletedProcess([], 1, "private"),
        subprocess.TimeoutExpired(["private"], 600),
        FileNotFoundError("private"),
    ],
)
def test_no_retry_or_raw_diagnostics(run, failure):
    run.side_effect = [quota(**BEFORE), failure]
    usage = {}
    with pytest.raises(RuntimeError) as error:
        council.review("google", "brief", usage)
    assert run.call_count == 2 and not usage and "private" not in str(error.value)


def test_claude_reserve():
    from lab_peers import reserve

    view = "Usage tab\nCurrent week (all models)\n34% used\nResets Friday\nUsage credits\nUnlimited"
    assert reserve(view) == {"week": 34}
    assert reserve(view.replace("(all models)", "(all models) · Up to 2x")) == {"week": 34}
    for bad in [
        "",
        view.replace("34", "75"),
        view.replace("(all models)", "(all models) · Up to 2x").replace("34", "75"),
        view.replace("Resets", "error"),
        view + "\nCurrent session\n95% used\nResets soon",
        view + "\nNow using credits",
    ]:
        with pytest.raises(RuntimeError):
            reserve(bad)


@pytest.mark.parametrize("meter", [None, True, False])
def test_claude_one_turn_uses_subscription_only(tmp_path, monkeypatch, meter):
    import lab_peers

    monkeypatch.setattr(lab_peers, "allowance", lambda *_: {"week": 1})

    def run(cmd, **kwargs):
        assert "ANTHROPIC_API_KEY" not in kwargs["env"]
        if "auth" in cmd:
            return subprocess.CompletedProcess(
                [],
                0,
                json.dumps(
                    dict(loggedIn=True, authMethod="claude.ai", apiProvider="firstParty", subscriptionType="max")
                ),
            )
        assert cmd[cmd.index("--max-turns") + 1] == "1" and kwargs["env"]["CLAUDE_CODE_DISABLE_FAST_MODE"] == "1"
        limited = dict(
            type="rate_limit_event",
            rate_limit_info=dict(
                status="allowed", overageStatus="allowed", isUsingOverage=meter, rateLimitType="seven_day"
            ),
        )
        result = dict(
            type="result", result="evidence", modelUsage={lab_peers.MODEL: {}}, subtype="success", num_turns=1
        )
        return response(limited, result)

    monkeypatch.setattr(lab_peers.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        lab_peers._review("claude", "study", tmp_path, {})
    if meter is False:
        assert lab_peers._review("claude-plan", "study", tmp_path, {}) == "evidence"
    else:
        with pytest.raises(RuntimeError):
            lab_peers._review("claude-plan", "study", tmp_path, {})


def test_google_research_uses_only_neon():
    import lab_cycle
    import lab_neon

    assert lab_neon.MODEL == "gemini-4-neon-xhigh"
    assert council.MODELS == {"google": "gemini-4-neon-high", "neon": lab_neon.MODEL}
    assert all("Neon" in lab_cycle.ROSTER[role]["model"] for role in ("experiment", "google"))


def test_failed_review_preserves_counts_without_raw_content():
    import lab_peers

    raw = "\n".join(
        [
            "not json",
            "[]",
            json.dumps(dict(type="rate_limit_event", rate_limit_info={"isUsingOverage": True})),
            json.dumps(dict(type="rate_limit_event", rate_limit_info={"isUsingOverage": False})),
            json.dumps(
                dict(
                    type="result",
                    subtype="error_max_budget_usd",
                    result="private",
                    usage=dict(input_tokens=421, secret="text"),
                )
            ),
        ]
    )
    assert lab_peers.failure_receipt(raw) == dict(isUsingOverage=True, subtype="error_max_budget_usd", input_tokens=421)
