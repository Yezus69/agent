"""elicit.py — M3/3d: the G3-PRIOR elicitation probe (K4 rule).

CONTRACT (build-plan Phase-3 G3-PRIOR gate + step 6 producer; spec
§13.9 elicitation chains; I-F; ledger item 3d):
- The 0c-pattern probe: GENERICALLY-PROMPTED VLM calls over the
  agent's own recorded route observations, eliciting three
  categories — CHAINS (subgoal sequences with closed-vocabulary
  terminals), HYPOTHESES (cause -> closed-vocabulary effect), and
  MOTOR SKETCHES (the §17.8 raw JSON contract; the template targets
  sketches.parse_sketch VERBATIM — parser strictness is the law,
  D13f). Templates name NO game object (I-F): "a 3D platform game";
  the game-knowledge channel is the VLM's own priors. Every call is
  logged as a machine-checkable elicitation chain (§13.9): session
  id + template sha256 + frame refs + raw reply.
- CLOSED VOCABULARIES declared in-template (the agent's own
  instrument vocabulary, not game content): terminals/effects use
  the sketches.py event-condition wire shapes (eye_event over
  {DEATH, TRANSITION, STAR} — the gated Eye instruments;
  screen_state over taskstate.SCREENS; hud_threshold over
  COUNTER_FIELDS with >=/<=); sketch steps use chunk_actions.NAMES
  + EDGE_BUTTONS (+ slot types). MACRO steps are NOT in the
  declared template vocabulary — a macro step scores
  unusable-by-vocabulary (recorded rule).
- SCORING (mechanical, pre-registered): chain usable = JSON parses,
  2-6 stages, every stage {goal: nonempty str <=120, terminal:
  passes sketches._check_event_condition}; hypothesis usable =
  {cause: nonempty str <=200, effect: passes the same check};
  sketch usable = sketches.parse_sketch(...) returns a sketch AND
  all steps are chunk|edge. A call whose reply yields no parseable
  JSON or an empty item list counts as ONE unusable item (failed
  calls stay in the denominator). JSON extraction: first ```json
  fence, else the first balanced {...} block — one leniency pass
  only (the template demands raw JSON).
- K4 DECISION RULE (work order, pre-registered): pooled usable
  fraction < 0.50 -> K4_FIRED (experiment/sketch spend capped at
  fallback ordering; recorded in the report and the phase report).
  Per-category fractions reported.
  K4 STATUS: UNRESOLVED (audit restatement 2026-08-09, D21-F6;
  runs/phase3/m3/prior/k4-status.json): v1 (.222, FIRED) is the
  only INDEPENDENT probe; v2 (.831) changed template + token budget
  after observing v1 fail and re-ran on the SAME four held boots —
  it is a parse/syntax-usability result for the redesigned prompt,
  NOT a K4 verdict. A fresh held validation (byte-identical v2
  templates, unseen boots/frames, rubric unchanged) is REQUIRED
  before any K4 verdict; the D18d operative ruling is VACATED for
  the gate verdict (it stands as construct-lineage bookkeeping).
  Truth-consistency DIAGNOSTIC (no bar) counts hypothesis effects
  that name ANY eye_event — it does NOT match effects against the
  ring-2 event the frame pair documented and is not evidence of
  correctness.
- FRAME SAMPLING (mechanical rule, recorded): the 4 held boots
  with painting entries (w34/w39/w42/w54 s0g0 — the route corpus
  grounds -> interior -> course). Chains: 4 keyframes at route
  fractions (.10/.35/.60/.85) of [612, entry+400], 3 calls/boot
  offset by 7 keyframes. Hypotheses: before/after pairs
  [flip-40, flip+60] around the 16->6 and 6->9 flips + a death
  pair when the boot has one (else the first 16->6 re-entry or
  repeated). Sketches: 2-frame sets at grounds/interior/course
  contexts per boot. 12 calls per category, <=3 items per call.
- VLM: vlm.LlamaVLM against the judge.ensure_server llama.cpp
  gemma-4-26b endpoint (4090, offline batch — never in a live
  loop, I10); thinking HIGH (owner directive); sampling pinned by
  the client (temp 1.0 / top-p .95 / top-k 64). The server is
  killed at run end (taskkill, verified).

Run: .venv/Scripts/python.exe scripts/core/elicit.py --run
Artifacts: runs/phase3/m3/prior/{elicitations.jsonl,
           g3prior-report.json, llama-server.log}
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import chunk_actions  # noqa: E402
import hudread  # noqa: E402  (unit table + truth loaders)
import sketches  # noqa: E402
from p1config import CONFIG as C  # noqa: E402
from taskstate import COUNTER_FIELDS, SCREENS  # noqa: E402

PRIOR = REPO / "runs" / "phase3" / "m3" / "prior"
ROWS_PATH = PRIOR / "elicitations.jsonl"
REPORT_PATH = PRIOR / "g3prior-report.json"

EYE_EVENTS = ("DEATH", "TRANSITION", "STAR")
PROBE_BOOTS = ("w34s0g0", "w39s0g0", "w42s0g0", "w54s0g0")
CALLS_PER_CATEGORY = 12
K4_BAR = 0.50
MAX_GOAL_LEN, MAX_CAUSE_LEN = 120, 200

_TERMINAL_SPEC = (
    'a terminal/effect is EXACTLY one of:\n'
    '{"kind": "eye_event", "event": "DEATH"|"TRANSITION"|"STAR"}\n'
    '{"kind": "screen_state", "screen": <one of ' +
    "|".join(SCREENS) + '>}\n'
    '{"kind": "hud_threshold", "counter": <one of ' +
    "|".join(COUNTER_FIELDS) + '>, "comparator": ">="|"<=", '
    '"value": <int>}')

T_CHAIN = (
    "You control a character in a 3D platform game. The attached "
    "frames are scenes from one play session, in time order. Propose "
    "a CHAIN of 2 to 6 subgoals the player should pursue from here "
    "to make progress, in order. Reply with ONLY a JSON object, no "
    "other text:\n"
    '{"stages": [{"goal": "<short description of a visible target '
    'or situation to reach>", "terminal": <terminal>}]}\n'
    "where " + _TERMINAL_SPEC)

T_HYP = (
    "You control a character in a 3D platform game. The first "
    "attached frame is BEFORE, the second is AFTER a short span of "
    "play. Propose up to 3 cause-effect hypotheses about what "
    "actions or interactions in this situation produce what "
    "measurable outcomes. Reply with ONLY a JSON object, no other "
    "text:\n"
    '{"hypotheses": [{"cause": "<short action or interaction '
    'description>", "effect": <effect>}]}\n'
    "where " + _TERMINAL_SPEC)

T_SKETCH = (
    "You control a character in a 3D platform game shown in the "
    "attached frames. Propose up to 3 MOTOR SKETCHES for how to act "
    "here to make progress. Reply with ONLY a JSON object, no other "
    "text:\n"
    '{"sketches": [{"steps": [<step>, ...]}]}\n'
    'a step is EXACTLY {"do": "chunk"|"edge", "ref": <ref>, '
    '"params": {<name>: <slot>}|null, "when": <terminal>|null, '
    '"repeat": <int>|{"until": <terminal>}}\n'
    '"chunk" refs (held control chunks): ' +
    ", ".join(chunk_actions.NAMES) + "\n"
    '"edge" refs (button presses): ' +
    ", ".join(sketches.EDGE_BUTTONS) + " — an edge step carries "
    'exactly one param of type edge_frame_offset\n'
    'a slot is {"type": <one of ' + ", ".join(sketches.SLOT_TYPES) +
    '>, "value": <number>} or {"type": ..., "low": <number>, '
    '"high": <number>}\n'
    "where " + _TERMINAL_SPEC)

TEMPLATES = {"chain": T_CHAIN, "hypothesis": T_HYP,
             "sketch": T_SKETCH}

# v2 REDESIGN (recorded, the E2v2 pattern — v1 verdict stands in its
# report): v1 failures were format-mechanical (kind/event conflation,
# repeat:null, ref-in-do) plus 17/45 EMPTY replies from the thinking
# channel eating the 3600-token budget (the vlm.py-documented gemma-4
# failure; harness defect, fixed to 6000). v2 adds explicit examples
# and the repeat rule; the rubric/scorer is UNCHANGED (registered).
_EX_TERMINAL = ('\nEXAMPLE terminal: {"kind": "eye_event", '
                '"event": "TRANSITION"}\n'
                'Output raw JSON only — no other text.')
_EX_STEPS = (
    '\nEXAMPLE steps:\n'
    '{"do": "chunk", "ref": "walk0", "params": null, "when": null, '
    '"repeat": 2}\n'
    '{"do": "edge", "ref": "A", "params": {"press": {"type": '
    '"edge_frame_offset", "value": 1}}, "when": null, "repeat": 1}\n'
    '"repeat" must be an integer (use 1 for once) or {"until": '
    '<terminal>} — never null.')
TEMPLATES_V2 = {"chain": T_CHAIN + _EX_TERMINAL,
                "hypothesis": T_HYP + _EX_TERMINAL,
                "sketch": T_SKETCH + _EX_STEPS + _EX_TERMINAL}
MAX_TOKENS = {1: 3600, 2: 6000}

# ---------------- route-refinement elicitation (4b repair round 2,
# D22 R1c) ----------------
# NOT part of G3-PRIOR / K4 (that gate's status is UNRESOLVED and
# untouched). This is the 4b route continuation re-elicited at finer
# grain: per-stage DIALECT (locomotion / interaction / outcome),
# per-stage FRAME HINT (the agent's own frame->stage anchor — the
# selection-provenance trigger the evaluator-side candidate-frame
# tool consumes), and per-TRANSITION visual style (BLACK_CUT = the
# instrument construct E2v2's covered class; OTHER = anything else).
# All vocabularies are closed and agent-side; the template names no
# game object (I-F). Frame sampling is builder-mechanical and
# DISCLOSED (manifest waiver W3): stratified over the recorded route
# span [last flip-into-6 before course entry, entry+400] — ring-2
# flip ticks are disclosed labels, never agent inputs.

ROUTE_DIR = REPO / "runs" / "phase3" / "m4" / "route"
ROUTE_ROWS_PATH = ROUTE_DIR / "route-elicitations.jsonl"
ROUTE_REPORT_PATH = ROUTE_DIR / "route-elicit-report.json"
DIALECTS = ("LOCOMOTION", "INTERACTION", "OUTCOME")
TRANSITION_STYLES = ("BLACK_CUT", "OTHER")
ROUTE_STAGE_RANGE = (3, 8)
ROUTE_FRAMES_PER_CALL = 6
ROUTE_CALLS_PER_BOOT = 3
MAX_TOKENS_ROUTE = 5800     # 6 images ~1536 tok + template < 8192 ctx

T_ROUTE = (
    "You control a character in a 3D platform game. The attached "
    "frames are scenes from one play session, in TIME ORDER, "
    "numbered 0 to " + str(ROUTE_FRAMES_PER_CALL - 1) + " in the "
    "order attached. Propose a CHAIN of "
    + str(ROUTE_STAGE_RANGE[0]) + " to " + str(ROUTE_STAGE_RANGE[1])
    + " subgoals the player should pursue IN ORDER, starting from "
    "the situation in frame 0, to make progress through and beyond "
    "what the frames show. Reply with ONLY a JSON object, no other "
    "text:\n"
    '{"stages": [{"goal": "<short description>", "dialect": '
    '"LOCOMOTION"|"INTERACTION"|"OUTCOME", "frame_hint": '
    '<int|null>, "terminal": <terminal>, "transition_style": '
    '"BLACK_CUT"|"OTHER"|null}]}\n'
    "stage rules:\n"
    "- dialect LOCOMOTION: the stage moves the character TO one "
    "visible object or landmark; the goal text must NAME that "
    "visible thing.\n"
    "- dialect INTERACTION: the stage acts on one visible object; "
    "the goal text must NAME it.\n"
    "- dialect OUTCOME: the stage achieves an outcome or event, "
    "not a place or object to reach.\n"
    "- frame_hint: for LOCOMOTION and INTERACTION stages, the "
    "number of the attached frame where the named visible thing is "
    "best visible — REQUIRED, an integer. Use null only for "
    "OUTCOME stages.\n"
    '- transition_style: REQUIRED when terminal is {"kind": '
    '"eye_event", "event": "TRANSITION"}: "BLACK_CUT" if the whole '
    "screen cuts to black for a moment at that transition, "
    '"OTHER" for any other visual effect (fade, wipe, warp). Use '
    "null for non-TRANSITION terminals.\n"
    "where " + _TERMINAL_SPEC + _EX_TERMINAL)

# ROUTE v2 (recorded, the D18d/E2v2 construct-iteration pattern —
# the v1 record stands in its bank/report): v1 failed 0/12 with the
# documented gemma-4 thinking-channel budget exhaustion (every call
# consumed the full 5800-token budget without completing the JSON;
# server log truncated=0, n_predict cap). v2 = budget 7200 (fits
# the measured ~810-token prompt inside the 8192 ctx) + a compact
# FORM-ONLY example (generic objects, agent-side vocabulary only —
# the D18d amendment-watch dimension). SCORER BYTE-IDENTICAL.
_EX_ROUTE = (
    '\nEXAMPLE (form only):\n'
    '{"stages": ['
    '{"goal": "walk to the red platform", "dialect": "LOCOMOTION", '
    '"frame_hint": 2, "terminal": {"kind": "screen_state", '
    '"screen": "WORLD"}, "transition_style": null}, '
    '{"goal": "open the round hatch", "dialect": "INTERACTION", '
    '"frame_hint": 4, "terminal": {"kind": "eye_event", "event": '
    '"TRANSITION"}, "transition_style": "BLACK_CUT"}, '
    '{"goal": "finish the level", "dialect": "OUTCOME", '
    '"frame_hint": null, "terminal": {"kind": "eye_event", '
    '"event": "STAR"}, "transition_style": null}]}\n'
    'Answer with the JSON object DIRECTLY — no analysis before it.')
T_ROUTE_V2 = T_ROUTE + _EX_ROUTE
MAX_TOKENS_ROUTE_V2 = 7200

# ROUTE v3 (recorded lineage; scorer STILL byte-identical): v2
# replies that completed were format-perfect EXCEPT "terminal":
# null on LOCOMOTION stages (the model read intermediate terminals
# as optional) — scored unusable by the registered rubric, which is
# CORRECT (§7 stages carry agent-supplied terminals; the compiler
# never invents one — absent-not-guessed). v3 teaches the FORM
# (terminal required, closed vocabulary) without naming content,
# and runs with ctx 12288 (fresh-launch only) + budget 9000 so the
# thinking channel stops truncating replies (v1: 11/12 empty at
# 5800; v2: residual empties at the 8192-ctx bound).
_TERMINAL_REQUIRED = (
    '\nIMPORTANT: "terminal" is REQUIRED on EVERY stage — never '
    "null. If no DEATH/TRANSITION/STAR event marks the stage's "
    'completion, use {"kind": "screen_state", "screen": <the '
    "screen the game is in when the subgoal completes>}.")
T_ROUTE_V3 = T_ROUTE + _TERMINAL_REQUIRED + _EX_ROUTE
MAX_TOKENS_ROUTE_V3 = 9000
ROUTE_TEMPLATES = {1: T_ROUTE, 2: T_ROUTE_V2, 3: T_ROUTE_V3}
ROUTE_MAX_TOKENS = {1: MAX_TOKENS_ROUTE, 2: MAX_TOKENS_ROUTE_V2,
                    3: MAX_TOKENS_ROUTE_V3}
ROUTE_CTX = {1: 8192, 2: 8192, 3: 12288}


# ---------------- route-referents elicitation (S18 item 1, audit
# round 3) ----------------
# The round-3 finding: the r3 compiler used whole ACTION PHRASES as
# entity classes. Repair: the VISIBLE REFERENT is elicited as its
# OWN field — the agent names the distinct visible THINGS its own
# route steps are directed at, and stages sharing a thing share one
# referent entry. Canonicalization is AGENT-AUTHORED (the roster
# grouping), never builder string-munging. Inputs are the agent's
# own banked route stages + the same banked frames (no new frame
# selection — no new W3 surface). Templates name no game object.

REF_ROWS_PATH = ROUTE_DIR / "route-referents.jsonl"
REF_REPORT_PATH = ROUTE_DIR / "route-referents-report.json"
REFERENT_CALLS = 8
MAX_REFERENT_NAME = 60
MAX_TOKENS_REFERENTS = 9000     # the v3-proven thinking-budget
REF_CTX = 12288                 # anatomy (D23a)

# Closed generic-English verb list (REGISTERED pre-run; form check
# only — a referent names a THING, so a leading verb is unusable).
REF_VERBS = frozenset((
    "reach", "enter", "walk", "go", "jump", "collect", "get",
    "climb", "open", "press", "run", "move", "head", "approach",
    "cross", "find", "grab", "push", "pull", "hit", "use", "take",
    "leave", "exit", "avoid", "defeat", "talk", "read", "swim",
    "fly", "ride", "follow", "gather", "obtain", "touch", "explore",
    "look", "turn", "pick", "step", "stand", "swing", "throw"))

T_REFERENTS = (
    "You control a character in a 3D platform game. The attached "
    "frames are scenes from one play session, in TIME ORDER. "
    "Earlier you proposed this ordered chain of subgoals (your own "
    "words, numbered):\n{stages}\n"
    "Identify the DISTINCT VISIBLE THINGS those steps are directed "
    "at. Reply with ONLY a JSON object, no other text:\n"
    '{{"referents": [{{"name": "<short noun phrase naming ONE '
    'visible thing>", "stages": [<step numbers directed at it>], '
    '"per_stage_phrase": {{"<step number>": "<the words in that '
    'step that name it>"}}}}]}}\n'
    "rules:\n"
    "- name must be a NOUN PHRASE naming the thing itself, NEVER "
    "an action (say \"the red platform\", not \"reach the red "
    "platform\").\n"
    "- if two steps are directed at the SAME visible thing, they "
    "MUST share ONE referent entry listing both step numbers.\n"
    "- every step directed at a visible thing appears in EXACTLY "
    "ONE referent's stages.\n"
    "- omit steps that are pure outcomes with no single visible "
    "thing.\n"
    'EXAMPLE (form only): {{"referents": [{{"name": "the red '
    'platform", "stages": [0, 2], "per_stage_phrase": {{"0": "the '
    'red platform", "2": "the platform"}}}}]}}\n'
    "Answer with the JSON object DIRECTLY — no analysis before it.")


def _ref_name_ok(name) -> bool:
    if not isinstance(name, str) or not name.strip():
        return False
    words = name.strip().split()
    return (len(name) <= MAX_REFERENT_NAME and len(words) <= 6
            and words[0].lower() not in REF_VERBS)


def score_referents(obj, non_outcome: frozenset,
                    n_stages: int) -> list[dict]:
    """Pure scorer (rule 6: golden-tested BEFORE any run consumed
    it). usable = a referent roster that PARTITIONS the non-OUTCOME
    stages: every non-outcome stage covered exactly once; every
    name and per-stage phrase a non-verb-led noun phrase; stage
    refs in range. Outcome-only entries are legal (recorded; the
    ingester never mints a class for them)."""
    if not isinstance(obj, dict) \
            or not isinstance(obj.get("referents"), list) \
            or not obj["referents"]:
        return [{"usable": False, "reason": "no referents list"}]
    seen: dict = {}
    for i, r in enumerate(obj["referents"]):
        if not isinstance(r, dict) or not _ref_name_ok(r.get("name")):
            return [{"usable": False, "reason": f"referent {i} name"}]
        st = r.get("stages")
        if not isinstance(st, list) or not st or any(
                not isinstance(s, int) or isinstance(s, bool)
                or not 0 <= s < n_stages for s in st):
            return [{"usable": False,
                     "reason": f"referent {i} stages"}]
        psp = r.get("per_stage_phrase")
        if psp is not None:
            if not isinstance(psp, dict):
                return [{"usable": False,
                         "reason": f"referent {i} per_stage_phrase"}]
            for k, v in psp.items():
                if not str(k).isdigit() or int(k) not in st \
                        or not _ref_name_ok(v):
                    return [{"usable": False,
                             "reason": f"referent {i} phrase {k}"}]
        for s in st:
            if s in seen:
                return [{"usable": False,
                         "reason": f"stage {s} in two referents"}]
            seen[s] = i
    covered = {s for s in seen if s in non_outcome}
    if covered != set(non_outcome):
        return [{"usable": False,
                 "reason": f"non-outcome coverage {sorted(covered)}"
                           f" != {sorted(non_outcome)}"}]
    return [{"usable": True, "n_referents": len(obj["referents"])}]


def referent_partition(obj, non_outcome: frozenset) -> frozenset:
    """The grouping STRUCTURE of a usable roster over the
    non-outcome stages (name-blind — used by the selection rule)."""
    parts = []
    for r in obj["referents"]:
        p = frozenset(s for s in r["stages"] if s in non_outcome)
        if p:
            parts.append(p)
    return frozenset(parts)


def select_referent_call(scored: list) -> tuple:
    """Recorded selection rule (registered pre-run): among USABLE
    calls, take the MODAL partition (most frequent grouping
    structure); ties break to the partition whose earliest usable
    call has the lowest call index; the representative call is that
    earliest call. -> (row, partition, histogram)."""
    usable = [(row["call"], row, part) for row, part in scored
              if row["items"][0]["usable"]]
    if not usable:
        raise RuntimeError("no usable referent roster")
    hist: dict = {}
    first: dict = {}
    for call, _row, p in usable:
        hist[p] = hist.get(p, 0) + 1
        first.setdefault(p, call)
    best = sorted(hist, key=lambda p: (-hist[p], first[p]))[0]
    row = next(r for c, r, p in usable
               if p == best and c == first[best])
    return row, best, {str(sorted(sorted(x) for x in p)): n
                       for p, n in hist.items()}


def run_referents() -> int:
    """S18 item 1 elicitation (offline batch, I10; server killed
    after). Distinct per-call salt — identical requests are cache
    hits (the vlm.py majority-vote lesson), so repeats MUST salt."""
    import judge
    from options import DurableJournal
    from vlm import LlamaVLM

    import routechain

    if REF_ROWS_PATH.exists() or REF_REPORT_PATH.exists():
        raise RuntimeError(
            "refusing to overwrite a banked route-referents record; "
            "records are immutable — version the run")
    bank = next(p for p in routechain.BANK_PATHS if p.exists())
    rows_bank = routechain.load_bank(bank)
    sel, _cands = routechain.select_route_chain(rows_bank)
    stages_e = routechain.elicited_stages(sel)
    non_outcome = frozenset(
        i for i, s in enumerate(stages_e)
        if s.get("dialect") != "OUTCOME")
    stages_block = "\n".join(
        f"{i}: {s['goal']}" for i, s in enumerate(stages_e))
    prompt = T_REFERENTS.format(stages=stages_block)
    frames = [REPO / f for f in sel["frames"]]
    for p in frames:
        assert p.exists(), p
    judge.ensure_server(ROUTE_DIR / "llama-server.log", ctx=REF_CTX)
    vlm = LlamaVLM(thinking=True)
    session = uuid.uuid4().hex[:12]
    _log(f"referents session {session}: {REFERENT_CALLS} calls "
         f"over the selected route (bank {bank.name}, call "
         f"{sel['call']})")
    rows, scored = [], []
    for i in range(REFERENT_CALLS):
        reply = vlm._generate([str(p) for p in frames], prompt,
                              MAX_TOKENS_REFERENTS,
                              salt=f"{session}:{i}")
        obj = extract_json(reply)
        items = ([{"usable": False, "reason": "no JSON"}]
                 if obj is None
                 else score_referents(obj, non_outcome,
                                      len(stages_e)))
        row = {"session": session, "call": i,
               "category": "route_referents",
               "template_hash": template_hash(prompt),
               "template_version": 1,
               "stages_source": {"bank": bank.name,
                                 "session": sel["session"],
                                 "call": sel["call"]},
               "non_outcome_stages": sorted(non_outcome),
               "frames": list(sel["frames"]),
               "model": vlm.model_id, "thinking": True,
               "reply": reply[-8000:], "items": items}
        rows.append(row)
        part = (referent_partition(obj, non_outcome)
                if items[0]["usable"] else frozenset())
        scored.append((row, part))
        _log(f"referents call {i}: {items[0]}")
    j = DurableJournal(REF_ROWS_PATH)
    for r in rows:
        j.append(r)
    j.close()
    n_usable = sum(1 for r, _p in scored if r["items"][0]["usable"])
    report = {
        "module": "elicit", "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version, "session": session,
        "artifact": ("route-referents elicitation (S18 item 1) — "
                     "NOT a G3-PRIOR/K4 probe; K4 stays UNRESOLVED "
                     "and untouched"),
        "model": vlm.model_id, "thinking": True,
        "template_version": 1,
        "template_hash": template_hash(prompt),
        "template_format_hash": template_hash(T_REFERENTS),
        "max_tokens": MAX_TOKENS_REFERENTS, "ctx": REF_CTX,
        "n_calls": REFERENT_CALLS, "n_usable": n_usable,
        "stages_source": {"bank": bank.name,
                          "session": sel["session"],
                          "call": sel["call"],
                          "stages": [s["goal"] for s in stages_e]},
        "frames_note": ("the SAME banked frames the selected route "
                        "was elicited from — no new frame "
                        "selection, no new W3 surface"),
        "selection_rule": ("modal name-blind partition over usable "
                           "rosters; ties to the earliest usable "
                           "call; representative = that call "
                           "(select_referent_call, rule-6 "
                           "golden-tested before this run)"),
        "salt_note": ("per-call salt (vlm cache law: identical "
                      "requests are cache hits — repeats must "
                      "salt)"),
    }
    if n_usable:
        rep_row, part, hist = select_referent_call(scored)
        report["selected_call"] = rep_row["call"]
        report["modal_partition"] = [sorted(p) for p in
                                     sorted(part, key=min)]
        report["partition_histogram"] = hist
    with open(REF_REPORT_PATH, "w") as f:
        json.dump(report, f, indent=1)
    _log(f"referents usable {n_usable}/{REFERENT_CALLS} -> "
         f"{REF_REPORT_PATH}")
    _kill_server()
    return 0


def template_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def extract_json(reply: str):
    """One leniency pass: ```json fence, else first balanced {...}."""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", reply, re.S)
    cand = [m.group(1)] if m else []
    i = reply.find("{")
    if i >= 0:
        depth = 0
        for j in range(i, len(reply)):
            if reply[j] == "{":
                depth += 1
            elif reply[j] == "}":
                depth -= 1
                if depth == 0:
                    cand.append(reply[i:j + 1])
                    break
    for c in cand:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def _terminal_ok(t) -> bool:
    try:
        sketches._check_event_condition(t)
    except sketches.SketchValidationError:
        return False
    if isinstance(t, dict) and t.get("kind") == "eye_event" \
            and t.get("event") not in EYE_EVENTS:
        return False
    return True


def score_chain(obj) -> list[dict]:
    """One chain per call; returns item verdicts."""
    if not isinstance(obj, dict) \
            or not isinstance(obj.get("stages"), list):
        return [{"usable": False, "reason": "no stages list"}]
    st = obj["stages"]
    if not 2 <= len(st) <= 6:
        return [{"usable": False,
                 "reason": f"stage count {len(st)}"}]
    for i, s in enumerate(st):
        if not isinstance(s, dict) \
                or not isinstance(s.get("goal"), str) \
                or not 0 < len(s["goal"]) <= MAX_GOAL_LEN:
            return [{"usable": False, "reason": f"stage {i} goal"}]
        if not _terminal_ok(s.get("terminal")):
            return [{"usable": False,
                     "reason": f"stage {i} terminal"}]
    return [{"usable": True, "n_stages": len(st)}]


def score_hypotheses(obj) -> list[dict]:
    if not isinstance(obj, dict) \
            or not isinstance(obj.get("hypotheses"), list) \
            or not obj["hypotheses"]:
        return [{"usable": False, "reason": "no hypotheses list"}]
    out = []
    for i, h in enumerate(obj["hypotheses"][:3]):
        if not isinstance(h, dict) \
                or not isinstance(h.get("cause"), str) \
                or not 0 < len(h["cause"]) <= MAX_CAUSE_LEN:
            out.append({"usable": False, "reason": f"hyp {i} cause"})
        elif not _terminal_ok(h.get("effect")):
            out.append({"usable": False,
                        "reason": f"hyp {i} effect"})
        else:
            out.append({"usable": True,
                        "effect": h["effect"]})
    return out


def score_sketches(obj) -> list[dict]:
    if not isinstance(obj, dict) \
            or not isinstance(obj.get("sketches"), list) \
            or not obj["sketches"]:
        return [{"usable": False, "reason": "no sketches list"}]
    out = []
    for i, raw in enumerate(obj["sketches"][:3]):
        pr = sketches.parse_sketch(
            raw, sketch_id=f"pr{i:04d}", maneuver_ref="probe",
            source={"session": "probe", "template_hash": "probe",
                    "frames": ["probe"]})
        if pr.sketch is None:
            out.append({"usable": False,
                        "reason": (pr.issues[0]["reason"]
                                   if pr.issues else "parse")})
        elif any(s.primitive_kind not in ("chunk", "edge")
                 for s in pr.sketch.body):
            out.append({"usable": False,
                        "reason": "macro not in declared vocab"})
        else:
            out.append({"usable": True,
                        "n_steps": len(pr.sketch.body)})
    return out


def score_route_chain(obj, n_frames: int) -> list[dict]:
    """Pure scorer for the route-refinement template (rule 6:
    golden-tested BEFORE any run consumes it). One chain per call.
    usable = stages list within ROUTE_STAGE_RANGE and EVERY stage
    carries {goal, dialect, frame_hint, terminal, transition_style}
    per the template rules; the nearest wrong neighbours are pinned
    by the golden test (OUTCOME may omit the hint, LOCOMOTION may
    not; style is required exactly for TRANSITION terminals)."""
    if not isinstance(obj, dict) \
            or not isinstance(obj.get("stages"), list):
        return [{"usable": False, "reason": "no stages list"}]
    st = obj["stages"]
    lo, hi = ROUTE_STAGE_RANGE
    if not lo <= len(st) <= hi:
        return [{"usable": False,
                 "reason": f"stage count {len(st)}"}]
    for i, s in enumerate(st):
        if not isinstance(s, dict) \
                or not isinstance(s.get("goal"), str) \
                or not 0 < len(s["goal"]) <= MAX_GOAL_LEN:
            return [{"usable": False, "reason": f"stage {i} goal"}]
        if s.get("dialect") not in DIALECTS:
            return [{"usable": False,
                     "reason": f"stage {i} dialect"}]
        term = s.get("terminal")
        if not _terminal_ok(term):
            return [{"usable": False,
                     "reason": f"stage {i} terminal"}]
        hint = s.get("frame_hint")
        hint_ok = (isinstance(hint, int)
                   and not isinstance(hint, bool)
                   and 0 <= hint < n_frames)
        if s["dialect"] in ("LOCOMOTION", "INTERACTION"):
            if not hint_ok:
                return [{"usable": False,
                         "reason": f"stage {i} frame_hint"}]
        elif hint is not None and not hint_ok:
            return [{"usable": False,
                     "reason": f"stage {i} frame_hint"}]
        style = s.get("transition_style")
        is_transition = (isinstance(term, dict)
                         and term.get("kind") == "eye_event"
                         and term.get("event") == "TRANSITION")
        if is_transition:
            if style not in TRANSITION_STYLES:
                return [{"usable": False,
                         "reason": f"stage {i} transition_style"}]
        elif style is not None:
            return [{"usable": False,
                     "reason": f"stage {i} transition_style "
                               f"on non-transition"}]
    return [{"usable": True, "n_stages": len(st)}]


SCORERS = {"chain": score_chain, "hypothesis": score_hypotheses,
           "sketch": score_sketches}


def score_reply(category: str, reply: str) -> list[dict]:
    obj = extract_json(reply)
    if obj is None:
        return [{"usable": False, "reason": "no JSON"}]
    return SCORERS[category](obj)


def k4_verdict(items: list[bool]) -> dict:
    frac = (sum(items) / len(items)) if items else 0.0
    return {"n_items": len(items), "n_usable": int(sum(items)),
            "usable_fraction": round(frac, 4),
            "K4_FIRED": bool(frac < K4_BAR)}


# ---------------- probe run (VLM; offline batch) ----------------

def _entry_flips(level):
    f16 = np.flatnonzero((np.diff(level) != 0) & (level[1:] == 6)) + 1
    f9 = [int(t) for t in
          np.flatnonzero((np.diff(level) != 0) & (level[1:] == 9)) + 1
          if level[t - 1] == 6]
    return ([int(t) for t in f16], f9)


def _kf(fdir: Path, t: int, n: int) -> Path:
    t = min(max(0, t), n - 20)
    return fdir / f"t{t - t % 20:05d}.jpg"


def build_calls() -> list[dict]:
    units = {u[1]: u for u in hudread._units()}
    calls = []
    for boot in PROBE_BOOTS:
        corpus, uid, fdir, npz, split = units[boot]
        level, death, _ = hudread._load_truth(npz)
        f16s, f9s = _entry_flips(level)
        entry = f9s[0]
        span = (612, min(entry + 400, len(level) - 1))
        for j in range(3):
            ts = [int(span[0] + f * (span[1] - span[0])) + j * 140
                  for f in (0.10, 0.35, 0.60, 0.85)]
            frames = [_kf(fdir, t, len(level)) for t in ts]
            calls.append({"category": "chain", "boot": boot,
                          "frames": frames})
        pairs = [(f16s[0] - 40, f16s[0] + 60),
                 (entry - 40, entry + 60)]
        rises = np.flatnonzero(np.diff(death) == 1) + 1
        pairs.append((int(rises[0]) - 40, int(rises[0]) + 260)
                     if len(rises) else
                     (f16s[-1] - 40, f16s[-1] + 60))
        for a, b in pairs:
            calls.append({"category": "hypothesis", "boot": boot,
                          "frames": [_kf(fdir, a, len(level)),
                                     _kf(fdir, b, len(level))]})
        ctx = [(1000, 1400), (f16s[0] + 300, f16s[0] + 700),
               (entry + 300, entry + 700)]
        for a, b in ctx:
            calls.append({"category": "sketch", "boot": boot,
                          "frames": [_kf(fdir, a, len(level)),
                                     _kf(fdir, b, len(level))]})
    per = {c: [k for k in calls if k["category"] == c]
           for c in TEMPLATES}
    assert all(len(v) == CALLS_PER_CATEGORY for v in per.values()), \
        {c: len(v) for c, v in per.items()}
    for k in calls:
        for p in k["frames"]:
            assert p.exists(), p
    return calls


def _log(msg: str) -> None:
    print(f"[elicit] {msg}", flush=True)


def run(version: int = 1) -> int:
    import judge
    from vlm import LlamaVLM

    PRIOR.mkdir(parents=True, exist_ok=True)
    judge.ensure_server(PRIOR / "llama-server.log")
    vlm = LlamaVLM(thinking=True)
    templates = TEMPLATES if version == 1 else TEMPLATES_V2
    session = uuid.uuid4().hex[:12]
    calls = build_calls()
    _log(f"session {session}: {len(calls)} calls")
    rows, flat = [], []
    hyp_effects = []
    for i, k in enumerate(calls):
        tpl = templates[k["category"]]
        reply = vlm._generate([str(p) for p in k["frames"]], tpl,
                              MAX_TOKENS[version])
        items = score_reply(k["category"], reply)
        row = {"session": session, "call": i,
               "category": k["category"], "boot": k["boot"],
               "template_hash": template_hash(tpl),
               "frames": [str(p.relative_to(REPO)) for p in
                          k["frames"]],
               "model": vlm.model_id, "thinking": True,
               "reply": reply[-4000:], "items": items}
        rows.append(row)
        for it in items:
            flat.append((k["category"], bool(it["usable"])))
            if k["category"] == "hypothesis" and it["usable"]:
                hyp_effects.append(it["effect"])
        _log(f"call {i} {k['category']} {k['boot']}: "
             f"{[it['usable'] for it in items]}")
    rows_path = (ROWS_PATH if version == 1
                 else PRIOR / "elicitations-v2.jsonl")
    report_path = (REPORT_PATH if version == 1
                   else PRIOR / "g3prior-report-v2.json")
    # §18.1 durable write path (audit repair D21-F7): elicitation
    # records are evidence — journaled, never overwritten. The
    # pre-repair v1/v2 banks stay plain-jsonl records (immutable);
    # consumers use routechain.load_bank (dual-format).
    if rows_path.exists() or report_path.exists():
        raise RuntimeError(
            f"refusing to overwrite a banked record "
            f"({rows_path.name}/{report_path.name}); records are "
            f"immutable — version the run")
    from options import DurableJournal
    j = DurableJournal(rows_path)
    for r in rows:
        j.append(r)
    j.close()
    overall = k4_verdict([u for _c, u in flat])
    per_cat = {c: k4_verdict([u for cc, u in flat if cc == c])
               for c in TEMPLATES}
    hyp_ev = sum(1 for e in hyp_effects
                 if e.get("kind") == "eye_event")
    report = {
        "module": "elicit", "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version, "session": session,
        "model": vlm.model_id, "thinking": True,
        "template_version": version,
        "max_tokens": MAX_TOKENS[version],
        "template_hashes": {c: template_hash(t)
                            for c, t in templates.items()},
        "n_calls": len(calls),
        "calls_per_category": CALLS_PER_CATEGORY,
        "per_category": per_cat, "overall": overall,
        "K4_bar": K4_BAR,
        "diag_hyp_eye_event_effects": hyp_ev,
        "diag_hyp_usable_total": len(hyp_effects),
        "note": ("usable = mechanical parse+resolve per the module "
                 "contract; failed/empty calls count as one "
                 "unusable item; elicitations banked for the step-6 "
                 "skill-gap naming producer"),
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)
    _log(f"overall {overall} per-cat "
         f"{ {c: v['usable_fraction'] for c, v in per_cat.items()} }"
         f" -> {report_path}")
    _kill_server()
    return 0


def _route_span(level):
    """Mechanical span rule (recorded, W3): the course entry = the
    first 6->9 flip; the span start = the LAST 16->6 flip before it
    (the entry that led to the course). Ring-2, disclosed labels."""
    f9s = [int(t) for t in
           np.flatnonzero((np.diff(level) != 0) & (level[1:] == 9)) + 1
           if level[t - 1] == 6]
    entry = f9s[0]
    f16s = [int(t) for t in
            np.flatnonzero((np.diff(level) != 0) & (level[1:] == 6)) + 1
            if level[t - 1] == 16 and t < entry]
    return f16s[-1], entry


def build_route_calls() -> list[dict]:
    """3 calls per probe boot; 6 frames per call, stratified over
    the recorded route span (mechanical rule, recorded in the
    report): 3 across (f16, f9) at fractions .25/.55/.80, 2 in the
    pre-entry window [f9-100, f9-40], 1 at f9+150; per-call tick
    offset (j-1)*24."""
    units = {u[1]: u for u in hudread._units()}
    calls = []
    for boot in PROBE_BOOTS:
        _corpus, _uid, fdir, npz, _split = units[boot]
        level, _death, _ = hudread._load_truth(npz)
        f16, f9 = _route_span(level)
        span_len = f9 - f16
        for j in range(ROUTE_CALLS_PER_BOOT):
            off = (j - 1) * 24
            ts = [f16 + int(span_len * f) + off
                  for f in (0.25, 0.55, 0.80)]
            ts += [f9 - 100 + off, f9 - 40 + off, f9 + 150 + off]
            frames = [_kf(fdir, t, len(level)) for t in ts]
            calls.append({"boot": boot, "frames": frames,
                          "ticks": [int(p.stem[1:]) for p in frames],
                          "span": {"f16": f16, "f9": f9}})
    for k in calls:
        assert len(k["frames"]) == ROUTE_FRAMES_PER_CALL
        for p in k["frames"]:
            assert p.exists(), p
    return calls


def run_route(version: int = 1) -> int:
    """The 4b-repair route-refinement elicitation (offline batch,
    I10; server killed after). Banked via the §18.1 durable path;
    banked records are immutable — refuses overwrite; construct
    iterations get NEW versioned banks (v1 record stands)."""
    import judge
    from vlm import LlamaVLM
    from options import DurableJournal

    tpl = ROUTE_TEMPLATES[version]
    max_tokens = ROUTE_MAX_TOKENS[version]
    suffix = "" if version == 1 else f"-v{version}"
    rows_path = ROUTE_DIR / f"route-elicitations{suffix}.jsonl"
    report_path = ROUTE_DIR / f"route-elicit-report{suffix}.json"
    ROUTE_DIR.mkdir(parents=True, exist_ok=True)
    if rows_path.exists() or report_path.exists():
        raise RuntimeError(
            "refusing to overwrite a banked route-elicitation "
            "record; records are immutable — version the run")
    judge.ensure_server(ROUTE_DIR / "llama-server.log",
                        ctx=ROUTE_CTX[version])
    vlm = LlamaVLM(thinking=True)
    session = uuid.uuid4().hex[:12]
    calls = build_route_calls()
    _log(f"route session {session} v{version}: {len(calls)} calls")
    rows, usable = [], 0
    for i, k in enumerate(calls):
        reply = vlm._generate([str(p) for p in k["frames"]], tpl,
                              max_tokens)
        obj = extract_json(reply)
        items = ([{"usable": False, "reason": "no JSON"}]
                 if obj is None
                 else score_route_chain(obj, ROUTE_FRAMES_PER_CALL))
        usable += sum(1 for it in items if it["usable"])
        rows.append({
            "session": session, "call": i,
            "category": "route_chain", "boot": k["boot"],
            "template_hash": template_hash(tpl),
            "template_version": version,
            "frames": [str(p.relative_to(REPO).as_posix())
                       for p in k["frames"]],
            "frame_ticks": k["ticks"], "span": k["span"],
            "n_frames": ROUTE_FRAMES_PER_CALL,
            "model": vlm.model_id, "thinking": True,
            "reply": reply[-8000:], "items": items})
        _log(f"route call {i} {k['boot']}: "
             f"{[it['usable'] for it in items]}"
             f"{[it.get('n_stages') for it in items]}")
    j = DurableJournal(rows_path)
    for r in rows:
        j.append(r)
    j.close()
    report = {
        "module": "elicit", "date": time.strftime("%Y-%m-%d"),
        "config_version": C.config_version, "session": session,
        "artifact": "route-refinement elicitation (4b repair round "
                    "2) — NOT a G3-PRIOR/K4 probe; K4 stays "
                    "UNRESOLVED and untouched",
        "model": vlm.model_id, "thinking": True,
        "template_version": version,
        "template_hash": template_hash(tpl),
        "max_tokens": max_tokens,
        "n_calls": len(calls), "n_usable": usable,
        "boots": list(PROBE_BOOTS),
        "spans": {k["boot"]: k["span"] for k in calls},
        "frame_rule": ("stratified over the recorded route span: "
                       "3 frames at fractions .25/.55/.80 of "
                       "(f16, f9), 2 at f9-100/f9-40, 1 at f9+150; "
                       "per-call offset (j-1)*24; f16/f9 per "
                       "_route_span (ring-2, disclosed labels)"),
        "selection_provenance": (
            "builder-mechanical frame sampling under manifest "
            "waiver W3; triggered by audit-response round 2 item 1 "
            "(D22 R1c: the v2 bank holds no usable chain with a "
            "traverse/approach leg)"),
        "note": ("usable = mechanical parse+resolve per "
                 "score_route_chain (rule-6 golden-tested before "
                 "this run); the 4b compiler consumes this bank "
                 "via its recorded selection rule"),
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)
    _log(f"route usable {usable}/{len(calls)} -> {report_path}")
    _kill_server()
    return 0


def _kill_server() -> None:
    """Session-end discipline: llama never outlives the batch."""
    import subprocess
    subprocess.run(["taskkill", "/IM", "llama-server.exe", "/F"],
                   capture_output=True)
    alive = True
    for _ in range(10):
        out = subprocess.run(["tasklist", "/FI",
                              "IMAGENAME eq llama-server.exe"],
                             capture_output=True, text=True).stdout
        alive = "llama-server.exe" in out
        if not alive:
            break
        time.sleep(2)
    _log(f"llama-server killed; survivors: {alive}")
    if alive:
        raise RuntimeError("llama-server survived taskkill")


if __name__ == "__main__":
    if "--referents" in sys.argv:
        sys.exit(run_referents())
    if "--route" in sys.argv:
        v = 3 if "--v3" in sys.argv else (2 if "--v2" in sys.argv
                                          else 1)
        sys.exit(run_route(v))
    if "--run" in sys.argv:
        sys.exit(run(2 if "--v2" in sys.argv else 1))
    print(__doc__)
    sys.exit(2)
