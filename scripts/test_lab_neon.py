import io
import json

import lab_neon as neon
import pytest


def test_private_workspace(tmp_path):
    settings = json.loads(neon.configure(tmp_path, tmp_path, tmp_path, tmp_path))
    assert settings["useG1Credits"] is False
    assert settings["allowNonWorkspaceAccess"] is False
    assert "command(*)" in settings["permissions"]["deny"]
    assert "write_file(*)" in settings["permissions"]["deny"]
    assert all(x.startswith(("read_file(", "mcp(lab/")) for x in settings["permissions"]["allow"])
    assert not any("KEY" in k for k in neon.environment())
    conf = json.loads((tmp_path / ".agents/mcp_config.json").read_text())
    assert list(conf["mcpServers"]) == ["lab"]
    assert conf["mcpServers"]["lab"]["args"][-1] == "neon"


def trace(tmp_path):
    preview = tmp_path / "previews"
    preview.mkdir()
    frame = preview / "source.png"
    frame.write_bytes(b"confirmed")
    yield dict(event="init", init=dict(agent=neon.AGENT, model=neon.MODEL, permission_mode="request-review"))
    yield dict(event="step_update", step_update=dict(step_type="agent_response", text_delta="undisclosed"))
    for i, name in enumerate(("mcp_lab_progress", "mcp_lab_command", "mcp_lab_image", "read_file")):
        params = dict(Path=str(frame), message="Public update", cmd="secret")
        yield dict(
            event="step_update",
            step_update=dict(
                step_type="tool",
                state="DONE",
                step_index=i,
                tool_name=name,
                tool_info=dict(parameters=params, output="private"),
            ),
        )
    yield dict(event="result", result=dict(status="SUCCESS", response="Complete", usage={"output_tokens": 126}))


def test_report_only_public_progress(tmp_path):
    log = io.StringIO()
    answer, usage = neon.consume(map(json.dumps, trace(tmp_path)), log, tmp_path, neon.MODEL)
    assert answer == "Complete" and usage["tools"] == {"command": 1, "image": 1, "read_file": 1}
    data = log.getvalue()
    assert "Public update" in data
    assert all(x not in data for x in ("private", "secret", "undisclosed"))


@pytest.mark.parametrize("fault", ["auth", "other", "read", "failed", "incomplete"])
def test_fail_closed(tmp_path, fault):
    lines = list(trace(tmp_path))
    if fault == "auth":
        lines[0]["init"]["model"] = "unknown"
    if fault == "other":
        lines[2]["step_update"]["tool_name"] = "run_command"
    if fault == "read":
        lines[5]["step_update"]["tool_info"]["parameters"]["Path"] = "/etc/passwd"
    if fault == "failed":
        lines[-1]["result"]["status"] = "ERROR"
    if fault == "incomplete":
        del lines[-2]
    with pytest.raises(RuntimeError):
        neon.consume(map(json.dumps, lines), io.StringIO(), tmp_path, neon.MODEL)
