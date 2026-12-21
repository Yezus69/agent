"""Supervise competition rounds and inspect archived reviews without replaying them."""

import fcntl
import json
import shutil
import subprocess
import time

import lab_council
import lab_peers
import star_campaign as lab
from star_evidence import counts

POLL = 30


def plan_from(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
        if text[:4].lower() == "json":
            text = text[4:]
    answer = json.loads(text)
    if not isinstance(answer, dict):
        raise ValueError("expected a decision object")
    specialists = answer.get("specialists", {})
    if not isinstance(specialists, dict) or not set(specialists) <= set(lab.ROLES) - {"field"}:
        raise ValueError("unknown destination")
    for value in [answer["decision"], answer["field"], *specialists.values()]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("invalid research question")
    return dict(decision=answer["decision"], questions={"field": answer["field"], **specialists})


def _verified(source, usage):
    if not isinstance(usage, dict) or type(usage.get("output_tokens")) is not int or usage["output_tokens"] <= 0:
        return False
    if source == "claude":
        rates = usage.get("used_percent")
        return (
            usage.get("provider") == "claude-plan"
            and usage.get("model") in lab_peers.RESEARCH_MODELS
            and usage.get("subscription") in ("max", "ultra")
            and usage.get("status") == "allowed"
            and usage.get("isUsingOverage") is False
            and usage.get("rateLimitType") in ("five_hour", "seven_day")
            and isinstance(rates, dict)
            and "week" in rates
            and all(type(v) is int and 0 <= v < lab_peers.MAX_USED_PERCENT for v in rates.values())
        )
    before = usage.get("before")
    return (
        usage.get("provider") == "agy"
        and usage.get("model") in lab_council.MODELS.values()
        and usage.get("credit_fallback") is False
        and isinstance(before, dict)
        and all(type(before.get(k)) in (float, int) and 0.25 <= before[k] <= 1 for k in ("gemini-weekly", "gemini-5h"))
    )


def _cached_reviews(directory):
    for source in ("claude", "neon"):
        answer = directory.absolute() / f"{source}.md"
        receipt = directory.absolute() / f"{source}.usage.json"
        try:
            if any(p.resolve() != p or not p.is_file() or p.stat().st_nlink != 1 for p in (answer, receipt)):
                continue
            usage = json.loads(receipt.read_text())
            if _verified(source, usage) and (text := lab.dash.public(answer.read_text().strip())):
                yield source, usage["model"], text
        except (OSError, ValueError, RuntimeError):
            continue


def recover_reviews(directory):
    """Read full public reviews as untrusted evidence, including non-JSON prose."""
    return {source: text for source, _, text in _cached_reviews(directory)}


def recover_plan(directory):
    """Decode an archived assignment for inspection only. Never dispatch it."""
    for _, model, text in _cached_reviews(directory):
        try:
            return dict(plan_from(text), model=model)
        except (KeyError, TypeError, ValueError, RecursionError):
            continue
    return None


def publish_clip(r, final):
    src = lab.folder(r, "field") / "evidence/showcase.mp4"
    dest = lab.cycle.LAB / "briefing/evidence" / f"Star campaign - round {r:04}.mp4"
    if src.resolve() != src or not src.is_file() or src.stat().st_nlink != 1 or dest.exists():
        return
    if not 12 < src.stat().st_size < 512 * 1024**2 or (not final and time.time() - src.stat().st_mtime < 90):
        return
    with src.open("rb") as stream:
        if stream.read(12)[4:8] != b"ftyp":
            return
    tmp = dest.with_suffix(".partial")
    shutil.copyfile(src, tmp)
    tmp.replace(dest)


def check():
    ids = lab.rounds()
    if not ids or not (lab.BASE / "enabled").is_file() or lab.stopped():
        return {"pause": "Dispatch paused"}
    r = ids[-1]
    base = lab.folder(r, "field").parent
    manifest = base / "competition.json"
    if not manifest.exists() and not manifest.is_symlink():
        reviews = base / "synthesis"
        if not (reviews / "decision.json").exists() and reviews.exists():
            if recover_reviews(reviews):
                return {"pause": "Recovered archived reviews for the research teams. No legacy dispatch."}
            if any(reviews.glob("claude.*")) or any(reviews.glob("neon.*")) or (reviews / "closed").exists():
                return {"error": "Unverified archived review. No duplicate model call."}
        return {"pause": "Archived round. No legacy dispatch."}

    jobs = lab.dash.data(manifest)
    if not jobs:
        return {"error": "Competition manifest unreadable. Retaining all assignments."}

    import star_competition

    result = star_competition.tick(r, jobs, counts(lab.BASE))
    publish_clip(r, star_competition.state(base / "field").get("status") == "finished")
    return result


def main():
    if not lab.BASE.is_dir():
        return
    with (lab.BASE / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            result = check()
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            result = {"error": f"Supervisor check failed ({type(exc).__name__}). See local service log."}
            print(type(exc).__name__, str(exc)[:200], flush=True)
        now = time.time()
        lab.cycle.save(lab.BASE / "watch.json", {"time": now, "next": now + POLL, **result})


if __name__ == "__main__":
    main()
