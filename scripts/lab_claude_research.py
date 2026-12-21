"""One guarded Max research request with durable, replayable public output."""

import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

import lab_peers

MODELS = lab_peers.RESEARCH_MODELS
INSTRUCTIONS = """You are the independent research partner on a team building one general embodied learner.
Work from the supplied material only. No tools or live gameplay. Other researchers' claims are evidence to
challenge. Follow the assignment, distinguish predictions from results and leave a falsifiable proposal or
critique an implementation partner can test. Use precise code or tensor contracts where useful. Never supply a
game-specific solution, route, controller commands or test labels. Give only your public contribution.
"""


def publish(path, data):
    """Publish once. A second publisher may only finish an identical delivery."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "artifact"
        staged.write_text(data)
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_text() != data:
                raise RuntimeError(f"Conflicting Claude artifact {path.name}") from None


def valid_usage(usage, model):
    """A legacy single-turn delivery predates the explicit request and result fields."""
    if not isinstance(usage, dict):
        return False
    rates = usage.get("used_percent")
    turns = usage.get("num_turns")
    legacy = turns == 1 and "requested_turns" not in usage
    denials = usage.get("denial_count", 0 if legacy else None)
    return (
        model in MODELS
        and usage.get("model") == model
        and usage.get("provider") == "claude-plan"
        and usage.get("subscription") in ("max", "ultra")
        and usage.get("effort") == "max"
        and isinstance(rates, dict)
        and "week" in rates
        and all(type(rate) is int and 0 <= rate < lab_peers.MAX_USED_PERCENT for rate in rates.values())
        and usage.get("status") == "allowed"
        and usage.get("isUsingOverage") is False
        and usage.get("rateLimitType") in ("five_hour", "seven_day")
        and type(turns) is int
        and turns > 0
        and lab_peers.valid_token_counts(usage)
        and usage.get("tools") == {}
        and usage.get("rate_verified", legacy) is True
        and usage.get("billing_model_matches", legacy) is True
        and type(denials) is int
        and denials == 0
        and (legacy or (type(usage.get("requested_turns")) is int and usage["requested_turns"] == 1))
        and usage.get("subtype", "success" if legacy else None) == "success"
        and usage.get("is_error", False if legacy else None) is False
        and usage.get("stop_reason") in (None, "end_turn")
    )


def recover(folder, model):
    """Restore a verified response interrupted before publication. Never call the provider."""
    path = folder / "experiment.delivery.json"
    if not path.exists():
        return None
    if path.resolve() != path or (folder / "evidence").is_symlink():
        raise RuntimeError("Unsafe Claude delivery path")
    try:
        delivery = json.loads(path.read_text())
        answer, usage = delivery["answer"], delivery["usage"]
    except (KeyError, ValueError, TypeError):
        raise RuntimeError("Invalid Claude delivery receipt") from None
    if not valid_usage(usage, model) or not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Invalid Claude delivery receipt")
    publish(folder / "experiment.usage.json", json.dumps(usage, indent=2))
    publish(folder / "evidence/findings.md", answer)
    publish(folder / "experiment.md", answer)
    return answer


def run(folder, prompt, work, root, timeout, model):
    """Use the separate tool-free opt-in. Never release the hold on tool-enabled Claude."""
    if model not in MODELS or not prompt.strip() or timeout <= 0:
        raise RuntimeError("Invalid Claude research assignment")
    base = root / "runs/lab/stars/blank01"
    lab = root / "runs/lab/autonomy"
    hold = lab / "CLAUDE_REVIEW_HOLD"
    opt_in = lab / "CLAUDE_PLAN_REVIEW"
    if folder.resolve() != folder or (folder / "evidence").is_symlink() or not (folder / "evidence").is_dir():
        raise RuntimeError("Invalid Claude research directory")
    stream = folder / "experiment.jsonl"
    text = INSTRUCTIONS + "\n" + prompt

    def check():
        if (base / "STOP").exists() or (lab / "PAUSE").exists():
            raise RuntimeError("Claude research paused")
        if not opt_in.is_file() or opt_in.is_symlink() or hold.exists():
            raise RuntimeError("Claude subscription review unavailable")

    def save_answer(answer):
        # This is outside STAR_LAB. Only a verified delivery can reach a worker or the dashboard.
        archive = lab / "review-archive" / folder.relative_to(base)
        archive.mkdir(parents=True, exist_ok=True, mode=0o700)
        publish(archive / "answer.txt", answer)

    def mark():
        check()
        item = dict(type="agent_message", phase="commentary", text="Examining the evidence on the Claude subscription.")
        publish(stream, json.dumps(dict(type="item.completed", item=item)) + "\n")

    with (base / f"{model}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish(folder / "experiment.prompt", text)
        if (reply := recover(folder, model)) is not None:
            return reply
        if stream.exists() or (folder / "experiment.md").exists():
            raise RuntimeError("Claude request already started. Preserve pending evidence.")
        usage = {}
        error = folder / "experiment.error.json"
        if error.exists():
            error.rename(folder / f"preflight-{time.time_ns()}.json")
        try:
            check()
            reply = lab_peers.review(
                "claude-plan",
                text,
                usage,
                research_model=model,
                before_request=mark,
                timeout=timeout,
                save_answer=save_answer,
            )
        except RuntimeError as exc:
            requested = stream.exists()
            if requested:
                hold.touch(exist_ok=True)
            record = dict(model=model, requested=requested, error=str(exc), receipt=usage)
            publish(error, json.dumps(record, indent=2))
            raise
        publish(folder / "experiment.delivery.json", json.dumps(dict(answer=reply, usage=usage)))
        return recover(folder, model)
