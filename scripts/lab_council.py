import json
import subprocess
import tempfile
import time
from pathlib import Path

from lab_neon import BINARY, environment, require

MODELS = {"google": "gemini-4-neon-high", "neon": "gemini-4-neon-xhigh"}
AGENT = """---
name: scientist
description: Independent research reviewer
mainAgent: true
subagent: false
excludeDefaultComponents: true
commandExecutionPolicy: off
tools: []
---
Use only the evidence provided. No tools, browsing, delegation, game solutions or controller inputs.
Return a concise public research memo without private reasoning.
"""
DENY = ("command", "unsandboxed", "read_file", "write_file", "read_url", "execute_url", "download_url", "mcp")
SETTINGS = json.dumps(
    dict(
        useG1Credits=False,
        agentMode="",
        toolPermission="strict",
        showThinking=False,
        allowNonWorkspaceAccess=False,
        permissions=dict(deny=[f"{tool}(*)" for tool in DENY]),
    )
)


def _run(directory, timeout, *args):
    proc = subprocess.run(
        [BINARY, *args],
        cwd=directory,
        env=environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=timeout,
    )
    require(proc.returncode == 0, "AGY request failed")
    return proc.stdout


def _reserve(directory):
    groups = json.loads(_run(directory, 25, "usage", "--json"))["command"]["data"]["groups"]
    keys = {"gemini-weekly", "gemini-5h"}
    before = {}
    for group in groups:
        for bucket in group["buckets"]:
            key = bucket["id"]
            if key in keys:
                value = bucket["remaining_fraction"]
                require(key not in before and type(value) in (int, float) and 0.25 <= value <= 1, "AGY quota reserve")
                before[key] = value
    require(before.keys() == keys, "Missing AGY quota")
    return before


def _read(raw, model):
    ready, result = False, None
    for line in raw.splitlines():
        event = json.loads(line)
        kind = event["event"]
        require(kind != "error" and not kind.startswith("tool") and not event.get("error"), "AGY tool call or error")
        if kind == "init":
            init = event["init"]
            require(
                not ready
                and init["model"] == model
                and init["agent"] == "scientist"
                and init.get("permission_mode", "strict") == "strict",
                "Unexpected AGY configuration",
            )
            ready = True
        elif kind == "step_update":
            require(not event["step_update"]["step_type"].startswith("tool"), "AGY tool call")
        elif kind == "result":
            require(ready and result is None and isinstance(event["result"], dict), "Unexpected AGY result")
            result = event["result"]
    require(result and result["status"] == "SUCCESS", "AGY review incomplete")
    reply = result["response"]
    require(isinstance(reply, str) and reply.strip(), "Empty AGY review")
    keys = {"input_tokens", "output_tokens", "thinking_tokens", "cache_read_tokens", "total_tokens"}
    counts = {k: v for k, v in result["usage"].items() if k in keys and type(v) is int and v >= 0}
    require(counts.get("output_tokens", 0) > 0, "Missing AGY usage")
    return reply.strip(), counts


def review(role: str, prompt: str, usage: dict) -> str:
    require(isinstance(role, str) and role in MODELS and isinstance(prompt, str) and prompt.strip(), "Invalid review")
    model = MODELS[role]
    try:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before = _reserve(root)
            agents = root / ".agents/agents"
            agents.mkdir(parents=True)
            (agents / "scientist.md").write_text(AGENT)
            start = time.monotonic()
            raw = _run(
                root,
                600,
                "--no-server",
                "--agent",
                "scientist",
                "--settings",
                SETTINGS,
                "--disable-slash-commands",
                "--model",
                model,
                "--print-timeout",
                "9m",
                "--output-format",
                "stream-json",
                "--print",
                prompt,
            )
            reply, counts = _read(raw, model)
    except subprocess.TimeoutExpired:
        raise RuntimeError("AGY review timed out") from None
    except (OSError, subprocess.SubprocessError, AttributeError, KeyError, TypeError, ValueError, RecursionError):
        raise RuntimeError("AGY review unavailable or invalid") from None
    usage.update(
        provider="agy",
        model=model,
        credit_fallback=False,
        before=before,
        wall_seconds=time.monotonic() - start,
        **counts,
    )
    return reply
