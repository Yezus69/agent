import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, PngImagePlugin

from scripts import helium_vision as helium


@pytest.fixture
def case(tmp_path, monkeypatch):
    images = [tmp_path / "sensitive.jpg", tmp_path / "sensitive.png"]
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("private", "sensitive")
    Image.new("RGB", (2, 2), "white").save(images[0])
    Image.new("RGB", (3, 3), "black").save(images[1], pnginfo=metadata)
    monkeypatch.setattr(helium, "LAB", tmp_path / "lab")
    folder = tmp_path / "lesson"
    usage = [dict(id=k, remaining_fraction=0.25) for k in ("gemini-5h", "gemini-weekly")]
    steps = [
        dict(
            event="step_update",
            step_update=dict(
                step_type="tool",
                state="DONE",
                step_index=k,
                tool_name="read_file",
                tool_info=dict(output="private", parameters=dict(Path=f"frames/{k:04d}.png")),
            ),
        )
        for k in range(len(images))
    ]
    answer = "Public answer. " * 800
    final = dict(
        event="result",
        result=dict(
            status="SUCCESS", response=answer, usage=dict(input_tokens=42, output_tokens=2501, private="private")
        ),
    )
    init = dict(event="init", init=dict(model=helium.MODEL, agent=helium.AGENT, permission_mode="request-review"))
    stream = [
        init,
        dict(event="step_update", step_update=dict(step_type="agent_response", text_delta="private")),
        *steps,
        final,
    ]

    def cli(args, *, cwd, env, **opts):
        assert "API_KEY" not in str(env) and "private" not in str(env)
        if args[1:] == ["usage", "--json"]:
            data = json.dumps(dict(command=dict(data=dict(groups=[dict(buckets=usage)]))))
            return subprocess.CompletedProcess(args, 0, data.encode())
        assert args[args.index("--model") + 1] == "gemini-helium-xhigh"
        assert args[args.index("--agent") + 1] == helium.AGENT and "--no-server" in args
        assert "sensitive" not in args[-1]
        assert "read_file" in (cwd / ".agents/agents" / f"{helium.AGENT}.md").read_text()
        config = json.loads(args[args.index("--settings") + 1])
        assert config["useG1Credits"] is False and config["allowNonWorkspaceAccess"] is False
        assert config["showThinking"] is False
        assert {"mcp(*)", "command(*)", "write_file(*)", "unsandboxed(*)", "read_url(*)"} <= set(
            config["permissions"]["deny"]
        )
        frames = sorted((cwd / "frames").iterdir())
        for path, image in zip(frames, images, strict=True):
            with Image.open(path) as staged, Image.open(image) as source:
                assert staged.tobytes() == source.convert("RGB").tobytes()
                assert "private" not in staged.info
        assert config["permissions"]["allow"] == [f"read_file({p})" for p in frames]
        data = "\n".join(json.dumps(item) if isinstance(item, dict) else item for item in stream)
        return subprocess.CompletedProcess(args, 0, data.encode())

    run = Mock(side_effect=cli)
    monkeypatch.setattr(helium.subprocess, "run", run)
    monkeypatch.setenv("GEMINI_API_KEY", "private")

    def invoke():
        return helium.review(folder, "Training question", images)

    return SimpleNamespace(**locals())


def test_one_call_in_order_and_durable_receipt(case):
    assert case.invoke() == case.invoke() == case.answer
    assert case.run.call_count == 2
    assert not case.run.call_args.kwargs["cwd"].exists()
    receipt = json.loads((case.folder / "receipt.json").read_text())
    assert receipt["images_read"] == 2 and receipt["credit_fallback"] is False
    assert receipt["verified"] and receipt["output_tokens"] == 2501 and receipt["request"]["training_only"]
    assert all("private" not in p.read_text() for p in case.folder.iterdir())
    with pytest.raises(RuntimeError):
        helium.review(case.folder, "Other", case.images)
    with pytest.raises(RuntimeError):
        helium.review(case.folder, "Training question", case.images[::-1])
    (case.folder / "response.txt").write_text("wrong")
    with pytest.raises(RuntimeError):
        case.invoke()
    assert case.run.call_count == 2


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("value", [None, True, 0.1, 1.1, float("nan")])
def test_no_spend_below_either_reserve(case, k, value):
    case.usage[k]["remaining_fraction"] = value
    with pytest.raises(RuntimeError):
        case.invoke()
    assert case.run.call_count == 1 and not (case.folder / "request.json").exists()


@pytest.mark.parametrize(
    "fault",
    ["tool", "outside", "image", "repeated", "model", "permission", "agent", "empty_usage", "bad_line", "multiple"],
)
def test_public_answer_survives_receipt_error_without_private_material_or_retry(case, fault):
    match fault:
        case "tool":
            case.steps[0]["step_update"]["tool_name"] = "command"
        case "outside":
            case.steps[0]["step_update"]["tool_info"]["parameters"]["Path"] = "/etc/hosts"
        case "image":
            case.stream.remove(case.steps[0])
        case "repeated":
            case.stream[-2] = case.steps[0]
        case "model":
            case.init["init"]["model"] = "gemini-4-hydrogen-high"
        case "permission":
            case.init["init"]["permission_mode"] = "auto"
        case "agent":
            case.init["init"]["agent"] = "other"
        case "empty_usage":
            case.final["result"]["usage"].clear()
        case "bad_line":
            case.stream.insert(0, "private")
        case "multiple":
            case.stream.append(case.final)
    for _ in range(2):
        with pytest.raises(RuntimeError) as exc:
            case.invoke()
        assert "private" not in str(exc.value)
    assert (case.folder / "response.txt").read_text() == case.answer
    assert not (case.folder / "receipt.json").exists()
    assert all("private" not in p.read_text() for p in case.folder.iterdir())
    assert case.run.call_count == 2


def test_no_read_of_nonimage_or_link(case, tmp_path):
    for data in [b"Text", b""]:
        case.images[0].write_bytes(data)
        with pytest.raises(RuntimeError):
            case.invoke()
    case.images[0].unlink()
    case.images[0].symlink_to(case.images[1])
    with pytest.raises(RuntimeError):
        case.invoke()
    case.run.assert_not_called()


@pytest.mark.parametrize("file", ["autonomy/PAUSE", "stars/blank01/STOP"])
def test_pause_before_or_during_preflight(case, file):
    pause = helium.LAB / file
    pause.parent.mkdir(parents=True)
    pause.touch()
    with pytest.raises(RuntimeError, match="paused"):
        case.invoke()
    case.run.assert_not_called()
    pause.unlink()
    old = case.run.side_effect

    def pause_after_quota(*args, **kwargs):
        result = old(*args, **kwargs)
        pause.touch()
        return result

    case.run.side_effect = pause_after_quota
    with pytest.raises(RuntimeError, match="paused"):
        case.invoke()
    assert case.run.call_count == 1 and not (case.folder / "request.json").exists()
