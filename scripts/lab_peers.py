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
RESEARCH_MODELS = ("claude-fable-5-2", "claude-opus-5-5")
MAX_USED_PERCENT = 75


def valid_token_counts(counts):
    return (
        isinstance(counts, dict)
        and type(counts.get("input_tokens")) is int
        and counts["input_tokens"] >= 0
        and type(counts.get("output_tokens")) is int
        and counts["output_tokens"] > 0
    )


def preserve_final(stream, save):
    """Only keep the provider's public final text. Never store intermediate events."""
    if not save or not stream:
        return
    for line in stream.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(event, dict) or event.get("type") != "result":
            continue
        answer = event.get("result")
        if (
            event.get("subtype") == "success"
            and not event.get("is_error")
            and isinstance(answer, str)
            and answer.strip()
        ):
            save(answer)
            return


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
        header = rf"Current {label}(?:[ \t]+·[ \t]+Up to \d+x)?\s+"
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
    if max(rates.values()) >= MAX_USED_PERCENT:
        raise RuntimeError("Claude subscription reserve")
    return rates


def allowance(binary, env, model=None):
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
                model or MODEL,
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


def review(
    provider: str,
    prompt: str,
    usage: dict,
    *,
    research_model=None,
    before_request=None,
    timeout=IDLE_SECONDS,
    save_answer=None,
):
    if provider not in ("claude", "claude-plan") or not prompt.strip():
        raise RuntimeError("Invalid reviewer or empty prompt")
    if research_model is not None and (provider != "claude-plan" or research_model not in RESEARCH_MODELS):
        raise RuntimeError("Unsupported Claude research model")
    try:
        with tempfile.TemporaryDirectory() as directory:
            return _review(provider, prompt, directory, usage, research_model, before_request, timeout, save_answer)
    except subprocess.TimeoutExpired as exc:
        preserve_final(exc.stdout, save_answer)
        raise RuntimeError(f"{provider} review timed out") from None
    except OSError:
        raise RuntimeError(f"{provider} CLI unavailable") from None
    except (AttributeError, TypeError, ValueError):
        raise RuntimeError(f"{provider} invalid CLI output") from None


def _review(
    provider, prompt, directory, usage, research_model=None, before_request=None, timeout=IDLE_SECONDS, save_answer=None
):
    model = research_model or MODEL
    binary = Path.home() / ".local/bin/claude"
    env = {k: os.environ[k] for k in ("HOME", "USER", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ}
    env.update(
        PATH=f"{binary.parent}:/usr/bin:/bin",
        LANG="C.UTF-8",
        CLAUDE_CODE_DISABLE_FAST_MODE="1",
        CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK="1",
        CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK="1",
        CLAUDE_CODE_SKIP_PROMPT_HISTORY="1",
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
            timeout=timeout if "--print" in args else 20,
        )
        if "--print" in args:
            preserve_final(proc.stdout, save_answer)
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
        info["used_percent"] = allowance(binary, env, model)
    effort = "max" if research_model else "high" if guarded else "xhigh"
    if before_request:
        before_request()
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
        effort,
        "--max-turns",
        "1",
        *(() if research_model else ("--max-budget-usd", "1")),
        "--verbose",
        "--output-format",
        "stream-json",
        "--print",
        data=prompt,
    )

    result = {}
    saw_assistant = initialized = False
    last_stop = None
    if research_model:
        usage.update(info, effort=effort, **failure_receipt(raw))
    for line in raw.splitlines():
        event = json.loads(line)
        kind = event.get("type")
        if not isinstance(kind, str):
            raise RuntimeError("Malformed Claude event")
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
        if (
            "tool" in kind
            or kind == "error"
            or event.get("error")
            or event.get("tools")
            or event.get("parent_tool_use_id")
            or event.get("errors")
            or event.get("is_error")
        ):
            raise RuntimeError(f"{provider} tool request or error")
        if research_model and kind == "system" and event.get("subtype") == "init":
            if initialized or event.get("tools") != []:
                raise RuntimeError("Unverified Claude tool configuration")
            initialized = True
        if kind in ("assistant", "user"):
            message = event.get("message", {})
            if message.get("error") or message.get("is_error"):
                raise RuntimeError("Claude message error")
            content = message.get("content")
            if (
                message.get("stop_reason") == "tool_use"
                or not isinstance(content, list)
                or any(block.get("type") not in ("text", "thinking", "redacted_thinking", "image") for block in content)
            ):
                raise RuntimeError("Unexpected Claude tool call")
        if kind == "assistant":
            if message.get("model") != model:
                raise RuntimeError("Claude model mismatch")
            saw_assistant = True
            last_stop = message.get("stop_reason")
        if kind == "result":
            if result:
                raise RuntimeError("Duplicate Claude response")
            result = event
    success = result.get("subtype") == "success"
    reply = result.get("result")
    if not success or result.get("is_error") or not isinstance(reply, str) or not reply.strip():
        raise RuntimeError(f"{provider} did not complete review")
    turns = result.get("num_turns")
    denied = result.get("permission_denials", None if research_model else [])
    billing = result.get("modelUsage")
    matches = isinstance(billing, dict) and set(billing) == {model} and isinstance(billing[model], dict)
    if research_model:
        usage.update(
            num_turns=turns if type(turns) is int else None,
            denial_count=len(denied) if isinstance(denied, list) else None,
            billing_model_matches=matches,
            rate_verified=info.get("isUsingOverage") is False,
        )
    if info.get("isUsingOverage") is not False:
        raise RuntimeError("Missing Claude no-overage confirmation")
    if guarded and not matches:
        raise RuntimeError("Claude billing model mismatch")
    if type(turns) is not int or turns < 1 or (not research_model and turns != 1):
        raise RuntimeError("Unexpected Claude turn count")
    if not isinstance(denied, list) or denied:
        raise RuntimeError("Claude permission denial or malformed permission receipt")
    counts = result.get("usage", {})
    if research_model:
        if not initialized or not saw_assistant or not valid_token_counts(counts):
            raise RuntimeError("Missing Claude initialization, response or token receipt")
        if (
            last_stop not in (None, "end_turn")
            or result.get("stop_reason") not in (None, "end_turn")
            or result.get("is_error") is not False
        ):
            raise RuntimeError("Incomplete Claude response")
        # The CLI can report multiple turns for one successful tool-free invocation.
        info.update(
            effort=effort,
            tools={},
            requested_turns=1,
            num_turns=turns,
            subtype=result["subtype"],
            is_error=result["is_error"],
            stop_reason=result.get("stop_reason") or last_stop,
        )
    else:
        info.update({k: v for k, v in counts.items() if k.endswith("_tokens") and type(v) is int})
    usage.update(info)
    print(json.dumps(info), file=sys.stderr)
    return reply if research_model else reply.strip()
