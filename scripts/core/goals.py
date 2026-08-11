"""CONTRACT — Goal / Event / MapDelta schemas + validation (v1 spec §2,
§7; v2 spec §4.3/§17.2/§18.3 — schema_version 2, TASK dialect).

Inputs:  plain dicts (jsonl rows) or constructor args; an AtlasView
         protocol object for validation (duck-typed, injected).
Outputs: dataclasses with lossless to_row()/from_row() round-trip for
         goals.jsonl / events.jsonl / MapDelta records.
Invariants touched:
  I7  — a goal already in the connected map must be NODE, never REGION:
        validate_goal() enforces by attempted CONVERSION (patch_sig +
        confident-small d-hat match => the NODE goal is returned).
  I10 — pure data module: no torch, no VLM, no client handles.
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_goals.py

v2 (build step 1c): kind TASK — terminal = a condition over TaskState
(a buckets.Predicate), declaring terminal_class at issue: LIVE (HUD
thresholds, screen states, live Eye events — the ONLY class that may
drive live goal switching) or OFFLINE (predicate-tier conditions
adjudicated offline; live execution runs on budget only). The two-plane
rule rides on terminal_class; WHICH fields count as live-terminal is
enforced by consumers/registries (1e+), not decidable at schema level.
MIGRATION (§18.3): Goal.from_row() transparently migrates v1 rows
(schema_version <= 1 -> 2; extra v1 harness keys like type/from_node
are ignored as before; a v1 row claiming TASK is invalid). On-disk
logs are append-only history and are never rewritten. GoalOutcome/
Event rows are schema-unchanged and load as stored.

The d-hat needed for REGION->NODE conversion is an injected callable
(sig_a[384], sig_b[384]) -> (mean_ticks, std_ticks) so this module
stays pure and testable without the Odometer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from buckets import Predicate

SCHEMA_VERSION = 2

KINDS = ("NODE", "REGION", "TASK")
TERMINAL_CLASSES = ("LIVE", "OFFLINE")
MODES = ("GOTO", "EXPLORE", "INTERACT")
VERBS = ("NONE", "PRESS_A", "GRAB", "THROW", "GROUND_POUND")
SOURCES = ("director_retrieval", "director_point", "scheduler_frontier",
           "route_next_hop", "hindsight_relabel", "drill",
           "scheduler_trial", "scheduler_suite", "scheduler_return",
           "planner_composed")   # v2 §6.7 composed chains (step 1g)
OUTCOMES = ("reached", "timeout", "death", "superseded")
EVENT_TYPES = ("BOOT", "WORLD", "DEATH", "TRANSITION", "STAR", "STALL",
               "STOP")


class GoalValidationError(ValueError):
    pass


class AtlasView(Protocol):
    """The minimal read surface validation needs (atlas.py implements)."""

    def has_node(self, node_id: str) -> bool: ...
    def connected(self, a: str, b: str) -> bool: ...
    def nearest_by_sig(self, sig: Sequence[float]
                       ) -> tuple[str, float] | None:
        """(node_id, cosine similarity) of best sig match, or None."""


@dataclass
class Goal:
    goal_id: str
    kind: str                       # NODE | REGION
    mode: str                       # GOTO | EXPLORE | INTERACT
    node_id: str | None = None      # kind == NODE
    box: list | None = None         # kind == REGION, [x0,y0,x1,y1] norm
    patch_sig: list | None = None   # kind == REGION, float[384]
    verb: str = "NONE"
    deadline_ticks: float = 0.0
    source: str = "scheduler_frontier"
    bind: dict | None = None
    boot_id: str = ""
    slot: int = -1
    issued_tick: int = -1
    # G1 trial linkage: scored node may differ from the INPUT sig the
    # Pilot receives (scrambled arm). None => input == node_id.
    input_node_id: str | None = None
    trial_id: str | None = None
    # action policy while pursuing: "pilot" | "babble" (babble arm of
    # the frozen-suite baseline, G2; terminal detection identical)
    policy: str = "pilot"
    # kind == TASK only (v2 §17.2): terminal condition over TaskState
    terminal_class: str | None = None   # LIVE | OFFLINE
    condition: Predicate | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise GoalValidationError(f"bad kind {self.kind!r}")
        if self.mode not in MODES:
            raise GoalValidationError(f"bad mode {self.mode!r}")
        if self.verb not in VERBS:
            raise GoalValidationError(f"bad verb {self.verb!r}")
        if self.source not in SOURCES:
            raise GoalValidationError(f"bad source {self.source!r}")
        if self.kind == "NODE" and not self.node_id:
            raise GoalValidationError("NODE goal needs node_id")
        if self.kind == "REGION":
            if self.box is None or len(self.box) != 4:
                raise GoalValidationError("REGION goal needs box[4]")
            if self.patch_sig is None or len(self.patch_sig) != 384:
                raise GoalValidationError("REGION goal needs patch_sig[384]")
        if self.kind == "TASK":
            if self.terminal_class not in TERMINAL_CLASSES:
                raise GoalValidationError(
                    f"TASK goal needs terminal_class in {TERMINAL_CLASSES}, "
                    f"got {self.terminal_class!r}")
            if not isinstance(self.condition, Predicate):
                raise GoalValidationError("TASK goal needs a Predicate "
                                          "condition")
            if not self.condition.atoms:
                raise GoalValidationError(
                    "TASK condition must have >= 1 atom (an empty "
                    "conjunction is vacuously true — degenerate terminal)")
            if (self.node_id is not None or self.box is not None
                    or self.patch_sig is not None):
                raise GoalValidationError(
                    "TASK goal carries no node_id/box/patch_sig")
        elif self.terminal_class is not None or self.condition is not None:
            raise GoalValidationError(
                f"terminal_class/condition are TASK-only, kind is "
                f"{self.kind!r}")
        if self.verb != "NONE" and self.mode != "INTERACT":
            raise GoalValidationError("verb requires INTERACT mode")

    def to_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if v is not None}
        if self.condition is not None:
            row["condition"] = self.condition.to_row()
        return row

    @classmethod
    def from_row(cls, row: dict) -> "Goal":
        if row.get("schema_version", 1) < 2:
            row = migrate_v1_row(row)
        kw = {k: row.get(k) for k in cls.__dataclass_fields__ if k in row}
        if isinstance(kw.get("condition"), dict):
            kw["condition"] = Predicate.from_row(kw["condition"])
        return cls(**kw)


@dataclass
class GoalOutcome:
    goal_id: str
    outcome: str                    # reached | timeout | death | superseded
    realized_ticks: float
    end_tick: int
    reached_input: bool = False     # scrambled arm: hit the INPUT node
    track_ref: str | None = None    # REGION only (Phase 3)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise GoalValidationError(f"bad outcome {self.outcome!r}")

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "GoalOutcome":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


@dataclass
class Event:
    tick: int
    type: str
    payload: dict = field(default_factory=dict)
    boot_id: str = ""
    slot: int = -1
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise GoalValidationError(f"bad event type {self.type!r}")

    def to_row(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_row(cls, row: dict) -> "Event":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


@dataclass
class MapDelta:
    """One offline merge-pass result (§3 typed channel; single writer)."""

    batch: int
    nodes_added: list = field(default_factory=list)   # node rows
    edge_observations: list = field(default_factory=list)
    merges: list = field(default_factory=list)        # [kept, absorbed]
    schema_version: int = SCHEMA_VERSION

    def to_row(self) -> dict:
        return dict(self.__dict__)


def migrate_v1_row(row: dict) -> dict:
    """v1 goal row -> v2 (§18.3). Pure; returns a NEW dict, source logs
    stay immutable. v1 harness extras (type, from_node, ...) pass
    through and are ignored at construction, exactly as before."""

    if row.get("schema_version", 1) >= 2:
        return dict(row)                    # idempotent on v2+ rows
    if row.get("kind") == "TASK":
        raise GoalValidationError("TASK kind cannot exist in a v1 row")
    out = dict(row)
    out["schema_version"] = 2
    return out


def validate_goal(goal: Goal, atlas: AtlasView, agent_node: str | None,
                  dhat: Callable[[Sequence[float], Sequence[float]],
                                 tuple[float, float]] | None = None,
                  node_sig: Callable[[str], Sequence[float]] | None = None,
                  t_convert_ticks: float = 30.0,
                  convert_cos: float = 0.945,
                  conf_std_max: float = 0.55) -> Goal:
    """Validate (and possibly CONVERT) a goal before issue.

    NODE: node must exist and be in the agent's connected component.
    REGION: if patch_sig matches an existing connected node (cos >=
    convert_cos) AND d-hat(sig, node) is confident and small, the goal
    is CONVERTED to that NODE goal (I7). Genuinely beyond-map regions
    pass through unchanged (Phase 3 wires pursuit).
    TASK: no atlas semantics — the terminal lives on the TaskState
    plane (v2 §4.3); passes through unchanged.
    """

    if goal.kind == "TASK":
        return goal
    if goal.kind == "NODE":
        if not atlas.has_node(goal.node_id):
            raise GoalValidationError(f"unknown node {goal.node_id}")
        if agent_node is not None and not atlas.connected(agent_node,
                                                          goal.node_id):
            raise GoalValidationError(
                f"node {goal.node_id} not in agent's connected component")
        return goal

    hit = atlas.nearest_by_sig(goal.patch_sig)
    if hit is not None and dhat is not None and node_sig is not None:
        node_id, cos = hit
        if cos >= convert_cos and (
                agent_node is None or atlas.connected(agent_node, node_id)):
            mean, std = dhat(goal.patch_sig, node_sig(node_id))
            if std <= conf_std_max and mean <= t_convert_ticks:
                return Goal(
                    goal_id=goal.goal_id, kind="NODE", mode=goal.mode,
                    node_id=node_id, verb=goal.verb,
                    deadline_ticks=goal.deadline_ticks, source=goal.source,
                    bind=goal.bind, boot_id=goal.boot_id, slot=goal.slot,
                    issued_tick=goal.issued_tick, trial_id=goal.trial_id)
    return goal


def append_jsonl(path, rows: list[dict]) -> bool:
    """Best-effort append (Windows cross-process discipline: try/skip)."""

    try:
        with open(path, "a", encoding="ascii") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return True
    except OSError:
        return False


def read_jsonl(path) -> list[dict]:
    try:
        with open(path, encoding="ascii") as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []
