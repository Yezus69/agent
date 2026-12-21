"""Run one isolated Antigravity CLI experiment on the signed-in Google plan."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from lab_stream import watch_stream

MODEL = "gemini-4-neon-xhigh"
AGENT = "lab-worker"
TOOLS = ("command", "image", "progress")
HOME = Path.home()
BINARY = HOME / ".local/bin/agy"


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def environment():
    return dict(
        HOME=str(HOME),
        USER=HOME.name,
        LANG="C.UTF-8",
        PATH=f"{HOME}/.local/bin:/usr/bin:/bin",
        SSH_CLIENT=os.environ.get("SSH_CLIENT", "headless"),
    )


def quota():
    try:
        with tempfile.TemporaryDirectory() as temp:
            raw = subprocess.check_output(
                [BINARY, "usage", "--json"], env=environment(), cwd=temp, stderr=-3, timeout=25
            )
        groups = json.loads(raw)["command"]["data"]["groups"]
        usage = {b["id"]: b["remaining_fraction"] for g in groups for b in g["buckets"]}
        return {key: float(usage["gemini-" + key]) for key in ("weekly", "5h")}
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Google subscription availability unverified") from exc


def configure(temp, root, work, out):
    config = temp / ".agents"
    (config / "agents").mkdir(parents=True)
    args = ["-I", "-B", str(root / "scripts/lab_tools.py"), str(root), str(work), str(out), "neon"]
    server = dict(
        command="/usr/bin/python3",
        args=args,
        timeoutSeconds=1550,
        enabledTools=TOOLS,
        tools={k: dict(eager=True) for k in TOOLS},
    )
    (config / "mcp_config.json").write_text(json.dumps({"mcpServers": {"lab": server}}))
    (config / "agents" / f"{AGENT}.md").write_text("""---
name: lab-worker
description: Independent embodied learning experimenter
mainAgent: true
subagent: false
excludeDefaultComponents: true
commandExecutionPolicy: off
tools:
  - read_file
---
You are the sole experimenter. Use mcp_lab_command for all code, files and execution. Use mcp_lab_image
to stage an image from the lab and read_file with the exact returned path to see it. Use mcp_lab_progress
for concise public updates. Work within the charter and the assignment, do not delegate or use other tools.
""")
    settings = dict(
        useG1Credits=False,
        agentMode="",
        toolPermission="request-review",
        showThinking=False,
        allowNonWorkspaceAccess=False,
        permissions=dict(
            allow=[*(f"mcp(lab/{tool})" for tool in TOOLS), f"read_file({temp}/previews)"],
            deny=[
                f"{action}(*)"
                for action in ("command", "unsandboxed", "write_file", "read_url", "execute_url", "download_url")
            ],
        ),
    )
    return json.dumps(settings)


def consume(lines, log, temp, model, *, written_report=None):
    ready = False
    result = None
    seen = set()
    counts = {"command": 0, "image": 0, "read_file": 0}

    def emit(item):
        print(json.dumps(dict(type="item.completed", item=item)), file=log, flush=True)

    for raw in lines:
        event = json.loads(raw)
        kind = event["event"]
        if kind == "init":
            init = event["init"]
            require(
                not ready
                and init["model"] == model
                and init["agent"] == AGENT
                and init["permission_mode"] == "request-review",
                "Unexpected Neon configuration",
            )
            ready = True
        elif kind == "step_update":
            step = event["step_update"]
            if step["step_type"] != "tool" or step["state"] != "DONE":
                continue
            key = step["step_index"]
            if key in seen:
                continue
            seen.add(key)
            name = step["tool_name"]
            args = step["tool_info"].get("parameters", {})
            require(ready, "Missing Neon configuration")
            if name == "read_file":
                p = Path(args.get("Path", ""))
                if not p.is_absolute():
                    p = temp / p
                require(p.parent == temp / "previews" and p.is_file() and not p.is_symlink(), "Unexpected preview path")
                counts[name] += 1
            elif name == "mcp_lab_progress":
                emit(dict(type="agent_message", phase="commentary", text=str(args["message"])[:1200]))
            elif name in ("mcp_lab_command", "mcp_lab_image"):
                tool = name.removeprefix("mcp_lab_")
                counts[tool] += 1
                emit(dict(type="mcp_tool_call", id=str(key), server="lab", tool=tool))
                if counts[tool] == 1:
                    text = (
                        "Neon started inspecting the workspace."
                        if tool == "command"
                        else "Neon requested visual evidence."
                    )
                    emit(dict(type="agent_message", phase="commentary", text=text))
            else:
                raise RuntimeError("Unexpected Neon tool")
        elif kind == "result":
            require(result is None, "Duplicate Neon response")
            result = event["result"]
    require(ready and result and result["status"] == "SUCCESS", "Incomplete Neon experiment")
    require(all(counts.values()), "Missing command, image or preview inspection")
    answer = (result.get("response") or "").strip()
    if not answer and written_report and written_report.resolve() == written_report and written_report.is_file():
        # A successful CLI turn can finish by writing the requested public report.
        if written_report.stat().st_nlink == 1 and 0 < written_report.stat().st_size <= 128000:
            answer = written_report.read_text().strip()
    require(answer, "Missing Neon report")
    usage = {k: v for k, v in result["usage"].items() if k.endswith("_tokens") and type(v) is int}
    return answer, dict(provider="google", model=model, tools=counts, **usage)


def run(folder, prompt, work, root, timeout, model=MODEL, *, evidence=None):
    out = evidence if evidence is not None else folder / "evidence"
    text = f"""Use mcp_lab_command(cmd) for ALL file reads and changes in {work}. This is the command working
directory. Never use the built-in terminal or file editors. Keep shell responses brief. The evidence folder is
{out}, also $LAB_OUT. Use mcp_lab_image(path) followed by read_file(Path) on its returned preview. You must
verify gameplay visually. Give public updates with mcp_lab_progress(message). Never expose private reasoning.
{prompt}"""
    (folder / "experiment.prompt").write_text(text)
    with tempfile.TemporaryDirectory() as directory, (folder / "experiment.jsonl").open("x") as log:
        temp = Path(directory)
        cmd = [
            BINARY,
            "--no-server",
            "--agent",
            AGENT,
            "--disable-slash-commands",
            "--settings",
            configure(temp, root, work, out),
            "--model",
            model,
            "--print-timeout",
            "0s",
            "--output-format",
            "stream-json",
            "--print",
            text,
        ]
        with subprocess.Popen(cmd, cwd=temp, env=environment(), stdin=-3, stdout=-1, stderr=-3) as proc:
            with watch_stream(proc, timeout) as lines:
                report = out / "findings.md" if folder.is_relative_to(root / "runs/lab/stars/blank01") else None
                reply, usage = consume(lines, log, temp, model, written_report=report)
                require(proc.wait() == 0, "Neon CLI failed")
    if evidence is not None:
        # Preserve a validated delivery even if the service dies while publishing its two files.
        staged = folder / "delivery.tmp"
        staged.write_text(json.dumps(dict(answer=reply, usage=usage)))
        staged.replace(folder / "experiment.delivery.json")
    (folder / "experiment.usage.json").write_text(json.dumps(usage, indent=2))
    staged = folder / "reply.tmp"
    staged.write_text(reply)
    staged.replace(folder / "experiment.md")
    return reply
