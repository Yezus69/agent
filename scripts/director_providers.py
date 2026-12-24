import json
import subprocess
import tempfile
from pathlib import Path

import lab_claude_research as claude
import lab_cycle
import lab_neon
import lab_peers
from lab_stream import watch_stream

ROOT = lab_cycle.ROOT
CODEX_MODEL = "gpt-6.3-astra"


def _check(provider):
    lab = ROOT / "runs/lab/autonomy"
    if provider not in ("codex", "gemini", "claude"):
        raise RuntimeError("Unknown provider")
    if (lab / "PAUSE").exists() or (lab.parent / "director/STOP").exists():
        raise RuntimeError("Research paused")
    if provider == "claude":
        flag = lab / "CLAUDE_PLAN_REVIEW"
        if not flag.is_file() or flag.is_symlink() or (lab / "CLAUDE_REVIEW_HOLD").exists():
            raise RuntimeError("Claude subscription review unavailable")


def ready(provider: str):
    _check(provider)
    try:
        if provider == "codex":
            used = lab_cycle.quota()["used"]
            if type(used) not in (int, float) or not 0 <= used < 75:
                raise RuntimeError("Codex quota reserve")
        elif provider == "gemini":
            quota = lab_neon.quota()
            if not all(type(quota[k]) in (int, float) and 0.25 <= quota[k] <= 1 for k in ("weekly", "5h")):
                raise RuntimeError("Gemini quota reserve")
        else:
            lab_peers.allowance(Path.home() / ".local/bin/claude", lab_neon.environment(), lab_peers.MODEL)
    except (OSError, subprocess.SubprocessError, TypeError, KeyError, ValueError):
        raise RuntimeError(f"{provider} subscription availability unverified") from None


def _read_codex(lines):
    tools = dict(command=0, image=0)
    images, answer, counts = [], "", None
    for raw in lines:
        event = json.loads(raw)
        kind, item = event["type"], event.get("item", {})
        if kind in ("error", "turn.failed") or event.get("error"):
            raise RuntimeError("Codex turn failed")
        if kind == "turn.completed":
            if counts is not None:
                raise RuntimeError("Duplicate Codex turn")
            counts = {k: v for k, v in event["usage"].items() if k.endswith("_tokens") and type(v) is int and v >= 0}
        if kind != "item.completed":
            continue
        if item["type"] == "agent_message" and item.get("phase") == "final_answer":
            answer = item["text"].strip()
        if item["type"] == "mcp_tool_call":
            tool = item["tool"]
            if item["server"] != "lab" or tool not in tools:
                raise RuntimeError("Unexpected Codex tool")
            if item.get("error") or item.get("status") != "completed":
                continue
            if tool == "image":
                if not any(c.get("type") == "image" for c in (item.get("result") or {}).get("content", [])):
                    continue
                images.append(item["arguments"]["path"])
            tools[tool] += 1
    if not answer or not lab_peers.valid_token_counts(counts):
        raise RuntimeError("Incomplete Codex delivery")
    return answer, dict(provider="codex", model=CODEX_MODEL, tools=tools, images=images, **counts)


def _codex(prompt, work, evidence, timeout):
    paths = [str(ROOT / "scripts/lab_tools.py"), str(ROOT), str(work), str(evidence), "read"]
    server = f'{{command="/usr/bin/python3", args={json.dumps(["-I", "-B", *paths])}, required=true, '
    server += 'tool_timeout_sec=1550, default_tools_approval_mode="approve"}'
    flags = ["apps", "plugins", "hooks", "shell_tool", "unified_exec", "multi_agent", "view_image", "image_generation"]
    cmd = [
        lab_cycle.CODEX,
        "-a",
        "never",
        *[arg for k in flags for arg in ("--disable", k)],
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
        "-m",
        CODEX_MODEL,
        "-s",
        "read-only",
        "-c",
        'approval_policy="never"',
        "-c",
        'model_reasoning_effort="ultra"',
        "-c",
        'web_search="disabled"',
        "-c",
        'forced_login_method="chatgpt"',
        "-c",
        "mcp_servers.lab=" + server,
        "-",
    ]
    text = f"""Use only the lab MCP command and image tools. Your lab shell starts at {work}.
Access is read-only. Check the workspace, $SELF_PLAY/probe0/overview.jpg and, when present,
$DIRECTOR_ROUND/experiment/evidence. Resolve variables with command, then open relevant images
with image(path) before relying on measurements. Never delegate or contact other services.
Return your public result as the final answer.
{prompt}"""
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryFile() as source:
        source.write(text.encode())
        source.seek(0)
        with (
            subprocess.Popen(cmd, cwd=cwd, env=lab_neon.environment(), stdin=source, stdout=-1, stderr=-3) as proc,
            watch_stream(proc, timeout) as lines,
        ):
            reply = _read_codex(lines)
            if proc.wait():
                raise RuntimeError("Codex CLI failed")
    return reply


def call(provider: str, folder: Path, prompt: str, work: Path, timeout: int) -> tuple[str, dict]:
    _check(provider)
    evidence = folder / "evidence"
    base = ROOT / "runs/lab/director"
    if (
        not prompt.strip()
        or timeout <= 0
        or work != folder.parent / "work"
        or not all(p.is_dir() and p.resolve() == p and p.is_relative_to(base) for p in (evidence, work))
        or (folder / "experiment.delivery.json").exists()
    ):
        raise RuntimeError("Invalid director request")
    try:
        if provider == "gemini":
            answer = lab_neon.run(folder, prompt, work, ROOT, timeout, evidence=evidence)
            usage = json.loads((folder / "experiment.usage.json").read_text())
            if not lab_peers.valid_token_counts(usage):
                raise RuntimeError("Incomplete Gemini receipt")
            return answer, usage
        if provider == "codex":
            answer, usage = _codex(prompt, work, evidence, timeout)
        else:
            usage = {}
            answer = lab_peers.review(
                "claude-plan",
                claude.INSTRUCTIONS + "\n" + prompt,
                usage,
                research_model=lab_peers.MODEL,
                before_request=lambda: _check(provider),
                timeout=timeout,
            )
            if not claude.valid_usage(usage, lab_peers.MODEL):
                raise RuntimeError("Invalid Claude subscription receipt")
        claude.publish(folder / "experiment.delivery.json", json.dumps(dict(answer=answer, usage=usage)))
        claude.publish(folder / "experiment.usage.json", json.dumps(usage, indent=2))
        claude.publish(folder / "experiment.md", answer)
        return answer, usage
    except (OSError, subprocess.SubprocessError, TypeError, AttributeError, KeyError, ValueError):
        raise RuntimeError(f"{provider} failed or supplied an invalid response") from None
