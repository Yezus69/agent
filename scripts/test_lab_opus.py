import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import lab_opus as opus
import pytest


@pytest.fixture
def cli(tmp_path, monkeypatch):
    (tmp_path / "evidence").mkdir()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "private")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    auth = dict(loggedIn=True, authMethod="claude.ai", apiProvider="firstParty", subscriptionType="max")
    limit = dict(isUsingOverage=False, overageStatus="rejected", rateLimitType="seven_day")
    result = dict(
        type="result",
        subtype="success",
        result="ACCEPT\nPublic finding",
        total_cost_usd=0.08,
        modelUsage={opus.MODEL: {}},
        usage=dict(output_tokens=77, internal="private"),
    )
    events = [
        dict(type="system", subtype="init", tools=list(opus.TOOLS)),
        dict(type="rate_limit_event", rate_limit_info=limit),
        dict(type="assistant", message=dict(model=opus.MODEL, content=[dict(type="thinking", thinking="private")])),
    ]
    for tool, content in zip(opus.TOOLS, ("text", "image"), strict=True):
        call = dict(type="tool_use", name=tool, id=tool, input="private")
        output = dict(type="tool_result", tool_use_id=tool, content=[dict(type=content, data="private")])
        events.append(dict(type="assistant", message=dict(model=opus.MODEL, content=[call])))
        events.append(dict(type="user", message=dict(content=[output])))
    events.append(result)
    process = MagicMock()
    process.__enter__.return_value = process
    process.wait.return_value = 0
    process.stdout = (json.dumps(e) for e in events)
    launch = MagicMock(return_value=process)
    monkeypatch.setattr(opus.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(auth)))
    monkeypatch.setattr(opus.subprocess, "Popen", launch)
    return SimpleNamespace(
        auth=auth,
        limit=limit,
        result=result,
        events=events,
        process=process,
        launch=launch,
        audit=lambda: opus.audit(tmp_path, "audit", tmp_path / "work", tmp_path / "root", 60),
    )


@pytest.mark.parametrize("verdict", ["ACCEPT", "INCONCLUSIVE", "HOLD"])
def test_subscription_and_output(cli, tmp_path, verdict):
    cli.result["result"] = verdict + "\nPublic finding"
    assert cli.audit() == cli.result["result"] == (tmp_path / "audit.md").read_text().strip()
    argv = cli.launch.call_args.args[0]
    env = cli.launch.call_args.kwargs["env"]
    assert not ({"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK"} & env.keys())
    assert env["CLAUDE_CODE_DISABLE_FAST_MODE"] == "1"
    assert "--strict-mcp-config" in argv and "--restricted" in argv and "--no-session-persistence" in argv
    assert "--bare" not in argv and "--safe-mode" not in argv and "--fallback-model" not in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    servers = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]
    assert servers == {
        "lab": dict(
            command="/usr/bin/python3",
            args=[
                "-I",
                "-B",
                str(tmp_path / "root/scripts/lab_tools.py"),
                str(tmp_path / "root"),
                str(tmp_path / "work"),
                str(tmp_path / "evidence"),
                "read",
            ],
        )
    }
    usage = json.loads((tmp_path / "audit.usage.json").read_text())
    assert usage["images"] == usage["commands"] == 1 and usage["output_tokens"] == 77
    events = list(map(json.loads, (tmp_path / "audit.jsonl").read_text().splitlines()))
    assert len(events) == 2 and all(
        e["type"] == "item.completed" and e["item"]["type"] == "agent_message" and e["item"]["phase"] == "commentary"
        for e in events
    )
    assert all("private" not in p.read_text() for p in tmp_path.glob("audit.*"))


def test_plain_text_command_result(cli, tmp_path):
    cli.events[4]["message"]["content"][0]["content"] = "private" * 9000
    assert cli.audit() == cli.result["result"]
    assert "private" not in (tmp_path / "audit.jsonl").read_text()


@pytest.mark.parametrize("event, content", [(4, "  "), (6, "not an image")])
def test_missing_evidence(cli, event, content):
    cli.events[event]["message"]["content"][0]["content"] = content
    with pytest.raises(RuntimeError, match="No evidence returned"):
        cli.audit()


@pytest.mark.parametrize("key", ["loggedIn", "authMethod", "apiProvider", "subscriptionType"])
def test_login_fails_before_invocation(cli, key):
    cli.auth.pop(key)
    with pytest.raises(RuntimeError, match="login"):
        cli.audit()
    cli.launch.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    [
        "overage",
        "missing",
        "funded",
        "model",
        "billing",
        "budget",
        "tools",
        "call",
        "no_image",
        "bad_image",
        "no_command",
        "denial",
        "error",
        "timeout",
        "invalid",
        "exit",
        "malformed",
    ],
)
def test_fails_closed(cli, tmp_path, fault):
    match fault:
        case "overage":
            cli.limit.update(isUsingOverage=True)
        case "missing":
            cli.events.pop(1)
        case "funded":
            cli.limit.update(overageStatus="allowed")
        case "model":
            cli.events[2]["message"]["model"] = "other"
        case "billing":
            cli.result["modelUsage"]["other"] = {}
        case "budget":
            cli.result["total_cost_usd"] = opus.BUDGET + 1
        case "tools":
            cli.events[0]["tools"].append("Bash")
        case "call":
            cli.events[3]["message"]["content"][0]["name"] = "Read"
        case "no_image":
            cli.events[6]["message"]["content"][0]["is_error"] = True
        case "bad_image":
            cli.events[6]["message"]["content"][0]["content"][0]["type"] = "text"
        case "no_command":
            del cli.events[3:5]
        case "denial":
            cli.result["permission_denials"] = ["private"]
        case "error":
            cli.result["is_error"] = True
        case "timeout":
            cli.events.pop()
        case "invalid":
            cli.result["result"] = "looks good"
        case "exit":
            cli.process.wait.return_value = 1
        case "malformed":
            cli.process.stdout = io.BytesIO(b"private")
    with pytest.raises(RuntimeError) as error:
        cli.audit()
    assert "private" not in str(error.value)
    assert not (tmp_path / "audit.md").exists()
