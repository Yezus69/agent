"""Research funding decisions. Nothing here promotes weights."""

import json
import math
import re
from pathlib import Path

from director_history import history

STEPS = {"plan": "codex", "review": "claude", "experiment": "gemini", "audit": "codex"}
NEXT = {
    "blocked": "repair",
    "inconclusive": "repair",
    "rejected": "repair",
    "retired": "revisit",
    "signal": "test",
    "replicate": "replicate",
}
FIELDS = ("failure", "mechanism", "prior", "change", "rival", "test", "falsifier", "why")
PLAN = """Choose the next investment for one learner. Read AGENTS.md, docs/FAILED.md and lab ledgers.
Inspect prior experiments and films. Identify the largest obstacle between experience and independent
play. Consider a different architecture, a targeted repair and buying no new data. Prefer the cheapest
test that changes which path wins. Avoid tuning proxies, renaming failed attempts or funding more
orchestration. Show how the learner changes actual inputs and subsequent useful consequences.
Use a stable direction slug. Use new only for a distinct mechanism. For existing directions use the
allowed next action or switch. Repair a missing prerequisite. Revisit only with new evidence or a
changed intervention. Replicate on independent seeds. Include cost of reaching the decision.
Return only JSON. To stop use {"action":"stop","why":"reason and what would change it"}.
Otherwise return
{"direction":"stable-slug","action":"new|repair|revisit|test|replicate",
 "failure":"measured failure and source","mechanism":"causal intervention",
 "prior":"docs/FAILED.md:LINE","change":"material difference from prior attempts",
 "rival":"best alternative, opposing prediction and matched control",
 "test":"implementation, outcome, denominator, exposure, opportunity for later action",
 "falsifier":"result retiring this setup, distinguish inadequate exposure",
 "why":"why this over the rival now and compute needed",
 "resource":"cpu|gpu|game","card":null,"minutes":5,"starts":0}
CPU is offline. gpu is single-card offline. game permits ordinary boots on one card.
Use null for CPU card and an allowed integer physical card otherwise. Minutes include implementation.
For game set starts to the feasible number of paired fresh starts per arm, 1 to 256. The host
supplies the seeds. Keep the first independent replication within the pilot ceiling. Only after
that also succeeds can you spend more on the same mechanism. Copy the exact mechanism text
when replicating. Never use these seeds in practice."""

REVIEW = """Independently try to falsify this funding proposal. Compare with the history,
including equivalent attempts under other names. Reject cosmetic revisits, weak controls,
unreachable tests, charter violations or tests with no link to independent play. An informative
cheap negative is valuable. Do not reject novelty merely because the family failed. For expansion
verify the effect was independently repeated and matters for learning speed. Distinguish reaching
the opportunity more often, starting stronger and learning faster at matched additional cost.
Return only JSON {"fund":true,"reason":"why or why not, closest precedent",
"countertest":"strongest cheap rival check or evidence needed to reconsider"}."""

EXPERIMENT = """Implement and run the approved test in work. Keep code changes there and put raw
evidence under $LAB_OUT. Do not change the contract, judge or outcomes. No external teachers,
privileged data, placement, use of evaluation cases as training data or previous assisted histories.
Read AGENTS.md. Use verified own practice, pixels and issued inputs. Clean probes are at $SELF_PLAY.
Earlier work and evidence are read-only. Preserve improvements with admissible provenance.
Only resource=game permits strict gameplay, ordinary blank boots. Use logical device 0 if granted.
Preserve failures, all starts and contact sheets. Inspect play. Write a short public report of what
actually ran, artifacts, cost, failure modes and next question. If blocked explain why."""

COMPARISON = """For a behavioral replication request provide comparison.json in experiment/evidence.
Use one row per assigned fresh seed including failures with binary outcomes for the frozen candidate,
parent, strongest matched rival and earlier skill retained by candidate and parent.
{"trials":[{"seed":1,"candidate":0,"parent":0,"rival":0,"retained":0,"prior_retained":0}],
 "min_hz":10,"p95_ms":80,"body_hours":1,"paid_test_calls":0}
Keep per-start traces, protocol, timing, retention evidence and films alongside. Other diagnostics
can inform a new pilot but cannot unlock a larger allocation."""

AUDIT = """Independently audit the locked question from raw evidence. Call image on absolute paths
of contact sheets from THIS experiment. Check commands, exposure, causal contrast, control independence,
retention, timing, cost and all starts. Never trust claimed conclusions. No telemetry or placement.
Return only JSON {"status":"blocked|inconclusive|retired|signal|replicate",
 "exposures":0,"reason":"what evidence establishes, including denominators",
 "next":"what would reverse this conclusion or which prerequisite failed",
 "files":["relative/path/in/experiment/evidence"]}
Blocked means broken measurement or no opportunity. Inconclusive includes noise or low power.
Retired requires an informative falsification of this setup. Signal is a promising diagnostic.
Replicate requires inspected frozen real-time play, unseen paired seeds, no paid test calls, retained
earlier ability and a gain over both controls. Check every row of comparison.json against raw data.
Only for replicate, include "verified":true if all those checks and the charter hold."""


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def text_fields(obj, keys):
    for key in keys:
        require(isinstance(obj.get(key), str) and obj[key].strip(), f"Missing {key}")


def parse(answer):
    body = answer.strip().strip(chr(96)).removeprefix("json")
    result = json.loads(body)
    require(isinstance(result, dict), "Expected a JSON object")
    return result


def portfolio(decisions):
    return {r["direction"]: r for r in decisions if "direction" in r}


def norm(s):
    return " ".join(s.casefold().split())


def plan(proposal, decisions, budget, root):
    text_fields(proposal, ("action", "why"))
    if proposal["action"] == "stop":
        return {"action": "stop", "why": proposal["why"]}
    text_fields(proposal, (*FIELDS, "direction", "resource"))
    key = proposal["direction"]
    require(re.fullmatch("[a-z][a-z0-9-]*", key), "Invalid direction")
    earlier = portfolio(decisions).get(key)
    action = NEXT[earlier["status"]] if earlier else "new"
    require(proposal["action"] == action, f"{key} requires {action} or a different direction")
    match = re.fullmatch(r"docs/FAILED.md:(\d+)(?:-(\d+))?", proposal["prior"])
    lines = (root / "docs/FAILED.md").read_text().splitlines()
    require(match and 1 <= int(match[1]) <= int(match[2] or match[1]) <= len(lines), "Missing failure citation")
    cited = lines[int(match[1]) - 1].strip()
    require(cited and not cited.startswith("#"), "Cite the measured failure itself")
    for prior in decisions:
        if "direction" not in prior:
            continue
        if norm(prior["mechanism"]) == norm(proposal["mechanism"]):
            require(key == prior["direction"], "Renamed mechanism. Keep the original direction.")
            if action != "replicate":
                require(norm(prior["test"]) != norm(proposal["test"]), "Unchanged test")
    resource, card, minutes = proposal["resource"], proposal.get("card"), proposal.get("minutes")
    require(resource in ("cpu", "gpu", "game"), "Invalid resource")
    require(type(minutes) is int and minutes > 0, "Invalid minutes")
    if resource == "cpu":
        require(card is None, "CPU has no card")
    else:
        require(type(card) is int and card in budget["cards"], "Unallocated card")
        require(minutes <= budget["gpu_minutes"], "Insufficient GPU minutes")
    if resource == "game":
        n = proposal.get("starts")
        require(type(n) is int and 1 <= n <= 256, "Choose the matched game denominator")
    if action == "replicate":
        require(resource == "game", "Replication requires gameplay")
        require(norm(earlier["mechanism"]) == norm(proposal["mechanism"]), "Replication changed the mechanism")
    if minutes > budget["pilot_minutes"]:
        require(action == "replicate" and earlier["action"] == "replicate", "No replicated gain for expansion")
    return {k: proposal.get(k) for k in ("direction", "action", "resource", "card", "minutes", "starts", *FIELDS)}


def precedents(root, contract):
    return history(root, " ".join(contract[k] for k in ("prior", "failure", "mechanism", "test")))


def comparison(evidence: Path, decisions):
    data = json.loads((evidence / "comparison.json").read_text())
    require(isinstance(data, dict) and isinstance(data.get("trials"), list) and data["trials"], "Missing trials")
    for field in ("min_hz", "p95_ms", "body_hours"):
        value = data.get(field)
        require(type(value) in (float, int) and math.isfinite(value) and value > 0, f"Invalid {field}")
    require(
        data["min_hz"] >= 10 and type(data.get("paid_test_calls")) is int and data["paid_test_calls"] == 0,
        "Unqualified play",
    )
    used = {seed for prior in decisions for seed in prior.get("seeds", [])}
    totals = dict.fromkeys(("candidate", "parent", "rival", "retained", "prior_retained"), 0)
    seeds = []
    for trial in data["trials"]:
        require(isinstance(trial, dict), "Invalid trial")
        seed = trial.get("seed")
        require(type(seed) is int and 0 <= seed < 2**32 and seed not in used, "Invalid or reused seed")
        used.add(seed)
        seeds.append(seed)
        for key in totals:
            require(type(trial.get(key)) is int and trial[key] in (0, 1), f"Invalid {key}")
            totals[key] += trial[key]
    require(totals["candidate"] > max(totals["parent"], totals["rival"]), "No win over both controls")
    require(totals["retained"] >= totals["prior_retained"] > 0, "Retention regressed or unmeasured")
    return dict(totals=totals, seeds=seeds, **{k: data[k] for k in ("body_hours", "p95_ms", "min_hz")})


def audit(answer, contract, evidence, usage, decisions):
    text_fields(answer, ("status", "reason", "next"))
    status = answer["status"]
    require(status in NEXT and status != "rejected", "Unknown verdict")
    n = answer.get("exposures")
    require(type(n) is int and n >= 0, "Invalid exposure count")
    result = {k: answer[k] for k in ("status", "reason", "next", "exposures")}
    if not n:
        return dict(result, status="blocked", reason="No eligible exposure. Check access and measurement.")
    if status == "blocked":
        return dict(result, status="blocked")
    files = answer.get("files")
    require(isinstance(files, list) and files, "Missing audit evidence")
    for name in files:
        require(isinstance(name, str) and not Path(name).is_absolute(), "Invalid evidence path")
        path = evidence / name
        require(
            path.resolve() == path and path.is_relative_to(evidence) and path.is_file() and path.stat().st_size,
            "Missing or unsafe evidence",
        )
    result["files"] = files
    if contract["resource"] == "game":
        seen = {Path(p).resolve() for p in usage.get("images", []) if isinstance(p, str) and Path(p).is_absolute()}
        require(any(evidence / f in seen for f in files), "No inspected gameplay sheet cited")
    if status == "replicate":
        require(contract["resource"] == "game" and answer.get("verified") is True, "No audited frozen comparison")
        require("comparison.json" in files, "Missing comparison citation")
        measured = comparison(evidence, decisions)
        require(set(measured["seeds"]) == set(contract["seeds"]), "Unmatched or missing assigned seeds")
        result.update(measured)
    return result
