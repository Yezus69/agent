import base64
import io
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import paid_vision as teacher
import pytest
from PIL import Image, PngImagePlugin


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "ROOT", tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "private")
    lab = tmp_path / "runs/lab/autonomy"
    lab.mkdir(parents=True)
    (lab / "CLAUDE_PLAN_REVIEW").touch()
    (lab / "CLAUDE_HOLD").write_text("Long calls prohibited")
    images = [tmp_path / f"private-{i}.png" for i in range(2)]
    tags = PngImagePlugin.PngInfo()
    tags.add_text("description", "private")
    for i, p in enumerate(images):
        Image.new("RGB", (4, 4), (i, 60, 100)).save(p, pnginfo=tags)
    auth = dict(loggedIn=True, authMethod="claude.ai", apiProvider="firstParty", subscriptionType="max")
    meter = dict(isUsingOverage=False, status="allowed", rateLimitType="seven_day")
    msg = dict(model=teacher.MODEL, content=[dict(type="thinking", thinking="private")])
    result = dict(
        type="result",
        subtype="success",
        result=" Public answer " + ("Z" * 3500),
        num_turns=1,
        modelUsage={teacher.MODEL: {}},
        usage=dict(input_tokens=1222, output_tokens=1653, cache_read_input_tokens=18, private="private"),
        total_cost_usd=0.02,
    )
    events = [
        dict(type="system", subtype="init", tools=[]),
        dict(type="rate_limit_event", rate_limit_info=meter),
        dict(type="assistant", message=msg),
        result,
    ]

    def cli(cmd, **kw):
        assert not any(k.startswith("ANTHROPIC") for k in kw["env"])
        text = json.dumps(auth) if "auth" in cmd else "\n".join(map(json.dumps, events))
        return subprocess.CompletedProcess(cmd, 0, text.encode(), b"private")

    calls = Mock(side_effect=cli)
    preflight = Mock(return_value=dict(week=1, session=2))
    monkeypatch.setattr(teacher.subprocess, "run", calls)
    monkeypatch.setattr(teacher.lab_peers, "allowance", preflight)
    folder = lab / "training" / "trial1"

    def run():
        return teacher.review(folder, "Read the self-play sequence.", images)

    return SimpleNamespace(
        folder=folder,
        lab=lab,
        run=run,
        calls=calls,
        auth=auth,
        events=events,
        result=result,
        meter=meter,
        msg=msg,
        images=images,
        preflight=preflight,
    )


def test_visual_subscription_request(trial):
    answer = trial.run()
    assert answer == trial.result["result"] == trial.run()
    assert trial.calls.call_count == 2 and trial.preflight.call_count == 1
    cmd = trial.calls.call_args.args[0]
    assert set(teacher.FLAGS) <= set(cmd)
    for flag, expected in [
        ("--input-format", "stream-json"),
        ("--output-format", "stream-json"),
        ("--model", "claude-sonnet-5-5"),
        ("--max-turns", "1"),
        ("--effort", "max"),
        ("--tools", ""),
        ("--permission-mode", "dontAsk"),
    ]:
        assert cmd[cmd.index(flag) + 1] == expected
    assert "--no-session-persistence" in cmd and "--fallback-model" not in cmd and "--strict-mcp-config" in cmd
    kwargs = trial.calls.call_args.kwargs
    assert kwargs["env"]["CLAUDE_CODE_NO_MODEL_FALLBACK"] == "1"
    body = kwargs["input"]
    assert body.endswith(b"\n") and body.count(b"\n") == 1 and b"private-" not in body
    event = json.loads(body)
    assert event["type"] == "user" and event["message"]["role"] == "user"
    text, *photos = event["message"]["content"]
    assert "self-play" in text["text"] and len(photos) == 2
    for i, p in enumerate(photos):
        assert p["type"] == "image" and p["source"]["media_type"] == "image/png"
        with Image.open(io.BytesIO(base64.b64decode(p["source"]["data"]))) as img:
            assert img.getpixel((0, 0)) == (i, 60, 100) and not img.info
    receipt = json.loads((trial.folder / "receipt.json").read_text())
    assert receipt["provider"] == "claude-plan" and receipt["model"] == teacher.MODEL
    assert (
        receipt["isUsingOverage"] is False
        and receipt["overage_usd"] == 0
        and receipt["estimated_api_equivalent_usd"] == 0.02
    )
    assert receipt["input_tokens"] == 1222 and receipt["output_tokens"] == 1653 and receipt["images"] == 2
    assert (trial.lab / "CLAUDE_HOLD").read_text() == "Long calls prohibited"
    assert all("private" not in p.read_text() for p in trial.folder.iterdir())


@pytest.mark.parametrize(
    "failure",
    [
        "shape",
        "model",
        "billing",
        "turns",
        "denied",
        "tools",
        "overage",
        "missing",
        "badstatus",
        "duplicate",
        "malformed",
        "timeout",
        "exit",
    ],
)
def test_quarantine_before_validation_no_repeat(trial, failure):
    if failure == "shape":
        trial.events.insert(0, [])
    if failure == "model":
        trial.msg.update(model="other")
    if failure == "billing":
        trial.result.update(modelUsage={"other": {}})
    if failure == "turns":
        trial.result.update(num_turns=2)
    if failure == "denied":
        trial.result.update(permission_denials=["private"])
    if failure == "tools":
        trial.msg["content"].append(dict(type="tool_use", name="private"))
    if failure == "overage":
        trial.meter["isUsingOverage"] = True
    if failure == "missing":
        trial.events.pop(1)
    if failure == "badstatus":
        trial.meter["status"] = "rejected"
    if failure == "duplicate":
        trial.events.append(trial.result)
    call = trial.calls.side_effect

    def override(cmd, **kw):
        result = call(cmd, **kw)
        if "--print" in cmd:
            if failure == "malformed":
                result.stdout = b"badstream\n" + result.stdout
            if failure == "timeout":
                raise subprocess.TimeoutExpired(cmd, 5, output=result.stdout)
            if failure == "exit":
                result.returncode = 1
        return result

    trial.calls.side_effect = override
    with pytest.raises(RuntimeError, match="No replay"):
        trial.run()
    assert (trial.folder / "answer.txt").read_text() == trial.result["result"]
    assert not (trial.folder / "receipt.json").exists()
    assert (trial.lab / "CLAUDE_REVIEW_HOLD").exists()
    assert all("private" not in p.read_text() for p in trial.folder.iterdir())
    with pytest.raises(RuntimeError, match="No replay"):
        trial.run()
    assert trial.calls.call_count == 2


@pytest.mark.parametrize(
    "fault", ["auth", "review-hold", "missing-optin", "reserve", "paused", "no-images", "stop-during"]
)
def test_guards_before_any_model_call(trial, fault):
    if fault == "auth":
        trial.auth.update(authMethod="api_key")
    if fault == "review-hold":
        (trial.lab / "CLAUDE_REVIEW_HOLD").touch()
    if fault == "missing-optin":
        (trial.lab / "CLAUDE_PLAN_REVIEW").unlink()
    if fault == "reserve":
        trial.preflight.side_effect = RuntimeError("reserve")
    if fault == "paused":
        (trial.lab / "PAUSE").touch()
    if fault == "no-images":
        trial.images.clear()
    if fault == "stop-during":

        def stop(*args):
            (trial.lab / "PAUSE").touch()
            return {"week": 1}

        trial.preflight.side_effect = stop
    with pytest.raises((RuntimeError, ValueError)):
        trial.run()
    assert all("--print" not in c.args[0] for c in trial.calls.call_args_list)
    assert not (trial.folder / "request.json").exists()


@pytest.mark.parametrize("change", ["question", "images", "files", "receipt", "restart"])
def test_never_repeat_or_substitute_changed_inputs(trial, change):
    trial.run()
    if change == "images":
        trial.images.reverse()
    if change == "files":
        (trial.folder / "answer.txt").write_text("tampered")
    if change == "receipt":
        (trial.folder / "receipt.json").write_text("{}")
    if change == "restart":
        (trial.folder / "receipt.json").unlink()
    with pytest.raises(RuntimeError, match="No replay"):
        if change == "question":
            teacher.review(trial.folder, "Changed question.", trial.images)
        else:
            trial.run()
    assert trial.calls.call_count == 2


def test_late_overage_proof_never_masked(trial):
    trial.events.insert(-1, dict(type="rate_limit_event", rate_limit_info=trial.meter | {"isUsingOverage": True}))
    with pytest.raises(RuntimeError, match="Unverified subscription"):
        trial.run()
    receipt = json.loads((trial.folder / "failure.json").read_text())["receipt"]
    assert receipt["isUsingOverage"] is True and not receipt.get("verified")


def test_symlink_image_never_sent(trial):
    alias = trial.lab / "alias.png"
    alias.symlink_to(trial.images[0])
    trial.images[0] = alias
    with pytest.raises(ValueError, match="Invalid training image"):
        trial.run()
    trial.calls.assert_not_called()
