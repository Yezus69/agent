import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from lab_stream import IDLE_SECONDS

MODEL = "claude-opus-5-5"


def review(provider: str, prompt: str, usage: dict) -> str:
    if provider != "claude" or not prompt.strip():
        raise RuntimeError("Invalid reviewer or empty prompt")
    try:
        with tempfile.TemporaryDirectory() as directory:
            return _review(provider, prompt, directory, usage)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{provider} review timed out") from None
    except OSError:
        raise RuntimeError(f"{provider} CLI unavailable") from None
    except (AttributeError, TypeError, ValueError):
        raise RuntimeError(f"{provider} invalid CLI output") from None


def _review(provider, prompt, directory, usage):
    model = MODEL
    binary = Path.home() / ".local/bin/claude"
    env = {k: os.environ[k] for k in ("HOME", "USER", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ}
    env.update(PATH=f"{binary.parent}:/usr/bin:/bin", LANG="C.UTF-8")

    def run(*args, data=""):
        proc = subprocess.run(
            [binary, *args],
            cwd=directory,
            env=env,
            input=data,
            capture_output=True,
            encoding="utf-8",
            timeout=IDLE_SECONDS if "--print" in args else 20,
        )
        if proc.returncode:
            if "--print" in args:
                raise RuntimeError(f"{provider} review exited {proc.returncode}")
            raise RuntimeError(f"{provider} sign-in or usage check failed")
        return proc.stdout

    flags = ("--safe-mode", "--restricted")
    auth = json.loads(run(*flags, "auth", "status", "--json"))
    if not (
        auth.get("loggedIn") is True
        and auth.get("authMethod") == "claude.ai"
        and auth.get("apiProvider") == "firstParty"
        and auth.get("subscriptionType") in ("max", "ultra")
    ):
        raise RuntimeError("Claude Max subscription login required")
    raw = run(
        *flags,
        "--strict-mcp-config",
        "--tools",
        "",
        "--disable-slash-commands",
        "--permission-mode",
        "dontAsk",
        "--permission-prompts",
        "none",
        "--no-session-persistence",
        "--model",
        model,
        "--effort",
        "xhigh",
        "--max-turns",
        "1",
        "--max-budget-usd",
        "1",
        "--verbose",
        "--output-format",
        "stream-json",
        "--print",
        data=prompt,
    )

    result = {}
    info = {"provider": provider, "model": model}
    for line in raw.splitlines():
        event = json.loads(line)
        kind = event.get("type")
        if kind == "rate_limit_event":
            limit = event.get("rate_limit_info", {})
            for key in ("status", "isUsingOverage", "utilization", "rateLimitType", "overageStatus", "resetsAt"):
                if key in limit:
                    info[key] = limit[key]
            if limit.get("isUsingOverage") is not False or limit.get("overageStatus") != "rejected":
                raise RuntimeError("Claude overage protection unverified")
        if kind in ("tool_use", "tool_call", "tool_result", "error"):
            raise RuntimeError(f"{provider} tool request or error")
        if kind == "assistant" and event.get("message", {}).get("model") != model:
            raise RuntimeError("Claude model mismatch")
        if kind == "result":
            result = event
    success = result.get("subtype") == "success"
    reply = result.get("result")
    if not success or result.get("is_error") or not isinstance(reply, str) or not reply.strip():
        raise RuntimeError(f"{provider} did not complete review")
    if info.get("isUsingOverage") is not False or result.get("num_turns") != 1:
        raise RuntimeError("Claude usage could not be verified")
    info.update({k: v for k, v in result.get("usage", {}).items() if k.endswith("_tokens") and type(v) is int})
    usage.update(info)
    print(json.dumps(info), file=sys.stderr)
    return reply.strip()
