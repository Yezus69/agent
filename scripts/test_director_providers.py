import json
from unittest.mock import MagicMock, Mock

import director_providers as providers
import pytest


@pytest.fixture
def step(tmp_path, monkeypatch):
    folder = tmp_path / "runs/lab/director/research/round-001/worker"
    work = folder.parent / "work"
    (folder / "evidence").mkdir(parents=True)
    work.mkdir()
    (tmp_path / "runs/lab/autonomy").mkdir()
    monkeypatch.setattr(providers, "ROOT", tmp_path)
    monkeypatch.setattr(providers.subprocess, "Popen", Mock(side_effect=AssertionError("unexpected live call")))
    monkeypatch.setattr(providers.lab_peers, "allowance", Mock(return_value={"week": 15}))
    return folder, work


def test_provider_preflight(step, monkeypatch):
    lab = providers.ROOT / "runs/lab/autonomy"
    codex, gemini = Mock(return_value={"used": 74}), Mock(return_value={"weekly": 0.25, "5h": 0.8})
    monkeypatch.setattr(providers.lab_cycle, "quota", codex)
    monkeypatch.setattr(providers.lab_neon, "quota", gemini)
    providers.ready("codex")
    providers.ready("gemini")
    for provider, quota, bad in (("codex", codex, {"used": 75}), ("gemini", gemini, {"weekly": 1, "5h": 0.24})):
        for value in (bad, {}, None):
            quota.return_value = value
            with pytest.raises(RuntimeError):
                providers.ready(provider)
    with pytest.raises(RuntimeError):
        providers.ready("claude")
    (lab / "CLAUDE_PLAN_REVIEW").touch()
    providers.ready("claude")
    (lab / "CLAUDE_REVIEW_HOLD").touch()
    with pytest.raises(RuntimeError):
        providers.ready("claude")
    (lab / "PAUSE").touch()
    with pytest.raises(RuntimeError, match="paused"):
        providers.ready("codex")


def test_codex_read_only_filtered_receipt(step, monkeypatch):
    folder, work = step
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    image = dict(
        type="mcp_tool_call",
        server="lab",
        tool="image",
        arguments={"path": "replay.png"},
        result={"content": [{"type": "image", "data": "private"}]},
        status="completed",
    )
    events = [
        dict(type="item.completed", item=dict(type="agent_message", phase="commentary", text="private")),
        dict(type="item.completed", item=dict(image, status="failed")),
        dict(type="item.completed", item=image),
        dict(type="item.completed", item=dict(type="agent_message", phase="final_answer", text="Result")),
        dict(type="turn.completed", usage=dict(input_tokens=23, output_tokens=5, private="private")),
    ]

    def launch(cmd, *, env, stdin, **kwargs):
        text = stdin.read().decode()
        assert "study" in text and str(work) in text
        assert "OPENAI_API_KEY" not in env and "--ephemeral" in cmd and "read-only" in cmd
        server = next(arg for arg in cmd if str(arg).startswith("mcp_servers.lab="))
        assert str(work) in server and str(folder / "evidence") in server and '"read"' in server
        proc = MagicMock()
        proc.__enter__.return_value = proc
        proc.wait.return_value = proc.poll.return_value = 0
        proc.stdout = map(json.dumps, events)
        return proc

    monkeypatch.setattr(providers.subprocess, "Popen", launch)
    answer, usage = providers.call("codex", folder, "study", work, 60)
    assert answer == "Result" and usage["tools"]["image"] == 1 and usage["images"] == ["replay.png"]
    assert "private" not in "".join(p.read_text() for p in folder.iterdir() if p.is_file())
    with pytest.raises(RuntimeError, match="Invalid director request"):
        providers.call("codex", folder, "study", work, 60)
    for bad in (events[:-1], events[:1] + events[-1:], events + [{"type": "turn.failed"}], events + events):
        with pytest.raises(RuntimeError):
            providers._read_codex(map(json.dumps, bad))


def test_gemini_directories(step, monkeypatch):
    folder, work = step
    usage = dict(input_tokens=10, output_tokens=12, provider="google")

    def run(path, prompt, workspace, root, timeout, *, evidence):
        assert path == folder and workspace == work and evidence == path / "evidence" and root == providers.ROOT
        (path / "experiment.usage.json").write_text(json.dumps(usage))
        return "report"

    monkeypatch.setattr(providers.lab_neon, "run", run)
    assert providers.call("gemini", folder, "study", work, 90) == ("report", usage)
    with pytest.raises(RuntimeError):
        providers.call("gemini", folder, "study", providers.ROOT, 90)


@pytest.mark.parametrize("overage", [True, False])
def test_claude_guarded_text_only(step, monkeypatch, overage):
    folder, work = step
    (providers.ROOT / "runs/lab/autonomy/CLAUDE_PLAN_REVIEW").touch()

    def review(provider, prompt, usage, *, research_model, before_request, timeout):
        assert provider == "claude-plan" and "No tools" in prompt
        before_request()
        usage.update(
            model=research_model,
            provider=provider,
            subscription="max",
            effort="max",
            used_percent={"week": 11},
            status="allowed",
            isUsingOverage=overage,
            rateLimitType="five_hour",
            num_turns=1,
            tools={},
            input_tokens=12,
            output_tokens=13,
        )
        return "report"

    monkeypatch.setattr(providers.lab_peers, "review", review)
    if overage:
        with pytest.raises(RuntimeError, match="subscription receipt"):
            providers.call("claude", folder, "study", work, 90)
        assert not (folder / "experiment.md").exists()
    else:
        assert providers.call("claude", folder, "study", work, 90)[0] == "report"
