import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from lab_stream import IDLE_SECONDS

MODEL = "claude-opus-5-5"


def failure_receipt(stream):
    """Record only allowlisted operational fields, never raw CLI output or credentials."""
    details = {}
    for line in stream.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "rate_limit_event":
            info = event.get("rate_limit_info")
            if isinstance(info, dict) and type(info.get("isUsingOverage")) is bool:
                details["isUsingOverage"] = details.get("isUsingOverage", False) or info["isUsingOverage"]
        if event.get("type") == "result":
            subtype = event.get("subtype")
            if subtype in (
                "error_max_budget_usd",
                "error_max_turns",
                "error_during_execution",
                "error_max_structured_output_retries",
            ):
                details["subtype"] = subtype
            counts = event.get("usage")
            if isinstance(counts, dict):
                for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                    if type(counts.get(key)) is int:
                        details[key] = counts[key]
    return details


def reserve(screen):
    text = re.sub(r"\x1b\[[?\d;:]*[a-zA-Z]", "", screen)
    rates = {}
    for period, label in (("week", r"week \(all models\)"), ("session", "session")):
        header = rf"Current {label}\s+"
        if period == "session" and not re.search(header, text, re.I):
            continue
        matches = re.findall(header + r"(\d+)% used\s+Resets", text, re.I)
        if not matches:
            raise RuntimeError("Claude usage window unavailable")
        rates[period] = max(map(int, matches))
    if (
        "Usage tab" not in text
        or "Usage credits" not in text
        or re.search(r"now using credits|using extra usage|failed to (load|refresh)|usage limit reached", text, re.I)
    ):
        raise RuntimeError("Claude usage screen unavailable")
    if max(rates.values()) >= 75:
        raise RuntimeError("Claude subscription reserve")
    return rates


def allowance(binary, env):
    # /usage is a local CLI command. Never persist the surrounding terminal contents.
    try:
        import pexpect

        cli = pexpect.spawn(
            str(binary),
            [
                "--safe-mode",
                "--restricted",
                "--strict-mcp-config",
                "--tools",
                "",
                "--permission-mode",
                "dontAsk",
                "--permission-prompts",
                "none",
                "--ax-screen-reader",
                "--model",
                MODEL,
            ],
            cwd=str(Path(__file__).resolve().parents[1]),
            env=dict(env, TERM="xterm-256color"),
            encoding="utf-8",
            dimensions=(80, 132),
            timeout=15,
        )
        try:
            cli.expect("don.t ask on")
            time.sleep(0.5)
            cli.send("/usage\r")
            screen = ""
            end = time.monotonic() + 10
            while time.monotonic() < end:
                try:
                    screen += cli.read_nonblocking(8192, timeout=1)
                except pexpect.TIMEOUT:
                    if "Usage credits" in screen:
                        break
        finally:
            cli.close(force=True)
    except Exception:
        raise RuntimeError("Claude subscription preflight unavailable") from None
    return reserve(screen)


def review(provider: str, prompt: str, usage: dict) -> str:
    if provider not in ("claude", "claude-plan") or not prompt.strip():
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
    env.update(
        PATH=f"{binary.parent}:/usr/bin:/bin",
        LANG="C.UTF-8",
        CLAUDE_CODE_DISABLE_FAST_MODE="1",
        DISABLE_AUTOUPDATER="1",
        DISABLE_TELEMETRY="1",
    )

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
                receipt = failure_receipt(proc.stdout)
                usage.update(info, **receipt, exit_code=proc.returncode)
                reason = receipt.get("subtype", "no verified result")
                raise RuntimeError(f"{provider} review exited {proc.returncode} ({reason})")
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
    guarded = provider == "claude-plan"
    info = {"provider": provider, "model": model, "subscription": auth["subscriptionType"]}
    if guarded:
        info["used_percent"] = allowance(binary, env)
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
        "high" if guarded else "xhigh",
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
    for line in raw.splitlines():
        event = json.loads(line)
        kind = event.get("type")
        if kind == "rate_limit_event":
            limit = event.get("rate_limit_info", {})
            for key in ("status", "isUsingOverage", "utilization", "rateLimitType", "overageStatus", "resetsAt"):
                if key in limit:
                    info[key] = limit[key]
            if limit.get("isUsingOverage") is not False:
                raise RuntimeError("Claude overage protection unverified")
            if guarded:
                if limit.get("status") != "allowed" or limit.get("rateLimitType") not in ("seven_day", "five_hour"):
                    raise RuntimeError("Claude usage could not be verified")
            elif limit.get("overageStatus") != "rejected":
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
    if guarded and set(result.get("modelUsage", {})) != {model}:
        raise RuntimeError("Claude usage could not be verified")
    info.update({k: v for k, v in result.get("usage", {}).items() if k.endswith("_tokens") and type(v) is int})
    usage.update(info)
    print(json.dumps(info), file=sys.stderr)
    return reply.strip()
