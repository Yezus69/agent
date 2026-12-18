import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODELS = {"claude": "claude-opus-5-5", "google": "gemini-4-neon-xhigh"}
GOOGLE_SETTINGS = {
    "useG1Credits": False,
    "toolPermission": "strict",
    "allowNonWorkspaceAccess": False,
    "permissions": {"deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"]},
}


def review(provider: str, prompt: str) -> str:
    if provider not in MODELS or not prompt.strip():
        raise RuntimeError("Invalid reviewer or empty prompt")
    try:
        with tempfile.TemporaryDirectory() as directory:
            return _review(provider, prompt, directory)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{provider} review timed out") from None
    except OSError:
        raise RuntimeError(f"{provider} CLI unavailable") from None
    except (AttributeError, TypeError, ValueError):
        raise RuntimeError(f"{provider} invalid CLI output") from None


def _review(provider, prompt, directory):
    model = MODELS[provider]
    claude = provider == "claude"
    binary = Path.home() / ".local/bin" / ("claude" if claude else "agy")
    env = {k: os.environ[k] for k in ("HOME", "USER", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ}
    env.update(PATH=f"{binary.parent}:/usr/bin:/bin", LANG="C.UTF-8")
    deadline = time.monotonic() + 600

    def run(*args, data=""):
        proc = subprocess.run(
            [binary, *args],
            cwd=directory,
            env=env,
            input=data,
            capture_output=True,
            encoding="utf-8",
            timeout=deadline - time.monotonic(),
        )
        if proc.returncode:
            if not claude and ("print timeout" in proc.stderr.lower() or "DEADLINE_EXCEEDED" in proc.stderr):
                raise RuntimeError("google review timed out")
            if "--print" in args:
                raise RuntimeError(f"{provider} review exited {proc.returncode}")
            raise RuntimeError(f"{provider} sign-in or usage check failed")
        return proc.stdout

    if claude:
        flags = ("--safe-mode", "--restricted")
        auth = json.loads(run(*flags, "auth", "status", "--json"))
        if not (
            auth.get("loggedIn") is True
            and auth.get("authMethod") == "claude.ai"
            and auth.get("apiProvider") == "firstParty"
            and auth.get("subscriptionType") == "max"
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
    else:
        # Antigravity uses its SSH sign-in store on this headless host.
        env["SSH_CLIENT"] = os.environ.get("SSH_CLIENT", "headless")
        run("login", "--status")
        groups = json.loads(run("usage", "--json"))["command"]["data"]["groups"]
        quotas = {b["id"]: b["remaining_fraction"] for g in groups for b in g["buckets"]}
        if min(quotas["gemini-weekly"], quotas["gemini-5h"]) < 0.25:
            raise RuntimeError("Google allowance reserve")
        raw = run(
            "--no-server",
            "--settings",
            json.dumps(GOOGLE_SETTINGS),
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

    result = {}
    info = {"provider": provider, "model": model}
    for line in raw.splitlines():
        event = json.loads(line)
        kind = event.get("type" if claude else "event")
        if kind == "rate_limit_event":
            limit = event.get("rate_limit_info", {})
            for key in ("status", "isUsingOverage", "utilization", "rateLimitType", "overageStatus", "resetsAt"):
                if key in limit:
                    info[key] = limit[key]
            if limit.get("isUsingOverage"):
                raise RuntimeError("Claude reports overage usage")
        if kind in ("tool_use", "tool_call", "tool_result", "error"):
            raise RuntimeError(f"{provider} tool request or error")
        if claude and kind == "assistant" and event.get("message", {}).get("model") != model:
            raise RuntimeError("Claude model mismatch")
        if kind == "result":
            result = event if claude else event.get("result", {})
    success = result.get("subtype") == "success" if claude else result.get("status") == "SUCCESS"
    reply = result.get("result" if claude else "response")
    if not success or result.get("is_error") or not isinstance(reply, str) or not reply.strip():
        raise RuntimeError(f"{provider} did not complete review")
    if claude and (info.get("isUsingOverage") is not False or result.get("num_turns") != 1):
        raise RuntimeError("Claude usage could not be verified")
    usage = result.get("usage", {})
    info.update({k: v for k, v in usage.items() if k.endswith("_tokens") and isinstance(v, int)})
    print(json.dumps(info), file=sys.stderr)
    return reply.strip()
