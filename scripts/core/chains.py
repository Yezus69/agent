"""CONTRACT — Chain objects + executor semantics + compile rule (spec
§7 v2.0-in-full + v2.1/v2.2 deltas, §17.2; build step 1g).

Inputs:  Stage specs (goal of any dialect + precondition + option_hint
         + budget_ticks + max_retries), an EntityRegistry for the
         visible-referent bind, TaskState field views for evaluation.
Outputs: Chain/Stage (lossless to_row/from_row), compile_chain() with
         NAMED CLASS GAPS, ChainExecutor — a pure state machine the
         live harness (M2/2a) will drive; replaying the Phase-2 entry
         chain is its golden fixture (offline, event-driven).
Invariants touched:
  I10 — pure module: no torch, no I/O, no emulator.
  I-T — claim scoring stays VERIFIED-only; executor preconditions are
        ADVISORY (below), never claim-bearing.
The §7 laws implemented here, exactly:
  - Stage block verbatim: {goal (any dialect), precondition:
    predicate|null, option_hint, budget_ticks, max_retries};
    chain_budget_ticks budgets the CHAIN (Phase 2 measured: cycles
    exceed per-stage sums); on_death = named re-entry stage index,
    default None = the dynamic rule (earliest stage whose termination
    no longer holds; a NODE/REGION or UNKNOWN termination counts as
    NOT holding — conservative redo, D12).
  - PRECONDITION ADVISORY SEMANTICS: HYPOTHESIS/UNKNOWN preconditions
    RUN, tagged as_experiment (the attempt is itself a logged
    experiment); VERIFIED-false BLOCKS (precondition-blocked);
    re-routing is the replanner's job (§6.7 precedence: replanner is
    the outer loop; this executor owns only local semantics).
  - VISIBLE-REFERENT COMPILE RULE (conservation-critical): every
    locomotion stage (goal.mode == GOTO) must bind to a live-
    detectable referent — an EntityRegistry class whose
    perception_link is wired — or the compiler records a NAMED CLASS
    GAP and either REJECTS the chain or downgrades the stage to
    EXPLORE (gap_policy). A raw NODE pursuit can never compile, and
    Chain validation enforces the bind even on hand-built chains.
    Gap rows are the selection-provenance triggers of build-plan
    step 5 (§13.9c).
  - Provenance: elicited | discovered | compiled | composed (§6.7's
    'planned' is the same source as 'composed' — ledger D12).
Semi-Markov chain statistics (§3) are read-side and NOT built here
(deferred, recorded); hindsight minting's independent-replication
rule is a portfolio-entry rule (chooser-side, deferred).
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_chains.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core",):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from buckets import FALSE, TRUE, UNKNOWN, Predicate, evaluate_predicate  # noqa: E402
from buckets import _SAFE as SAFE_ID  # noqa: E402
from goals import Goal  # noqa: E402
from registries import RegistryViolationError  # noqa: E402

SCHEMA_VERSION = 1

CHAIN_PROVENANCE = ("elicited", "discovered", "compiled", "composed")
FAIL_REASONS = ("stage-retries-exhausted", "precondition-blocked",
                "budget-exhausted")


class ChainValidationError(ValueError):
    pass


@dataclass
class Stage:
    """One §7 stage. bind is filled by the compiler for GOTO stages:
    {referent_class (EntityRegistry id), perception_link}."""

    goal: Goal
    budget_ticks: int
    max_retries: int
    precondition: Predicate | None = None
    option_hint: str | None = None
    bind: dict | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.goal, Goal):
            raise ChainValidationError("stage goal must be a Goal")
        if not isinstance(self.budget_ticks, int) \
                or isinstance(self.budget_ticks, bool) \
                or self.budget_ticks <= 0:
            raise ChainValidationError(
                f"bad budget_ticks {self.budget_ticks!r}")
        if not isinstance(self.max_retries, int) \
                or isinstance(self.max_retries, bool) \
                or self.max_retries < 0:
            raise ChainValidationError(
                f"bad max_retries {self.max_retries!r}")
        if self.precondition is not None \
                and not isinstance(self.precondition, Predicate):
            raise ChainValidationError("precondition must be Predicate")
        if self.bind is not None and not isinstance(self.bind, dict):
            raise ChainValidationError("bind must be a dict")

    def termination_holds(self, fields) -> bool:
        """TRUE only for a TASK goal whose condition evaluates TRUE;
        NODE/REGION and UNKNOWN count as NOT holding (D12)."""

        if self.goal.kind == "TASK":
            return evaluate_predicate(self.goal.condition, fields) == TRUE
        return False

    def to_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if v is not None}
        row["goal"] = self.goal.to_row()
        if self.precondition is not None:
            row["precondition"] = self.precondition.to_row()
        return row

    @classmethod
    def from_row(cls, row: dict) -> "Stage":
        kw = {k: row.get(k) for k in cls.__dataclass_fields__ if k in row}
        kw["goal"] = Goal.from_row(row["goal"])
        if isinstance(kw.get("precondition"), dict):
            kw["precondition"] = Predicate.from_row(kw["precondition"])
        return cls(**kw)


@dataclass
class Chain:
    """§17.2 Chain block verbatim + v2.1/2.2 provenance."""

    chain_id: str
    objective_ref: str
    chain_budget_ticks: int
    stages: list
    provenance: str
    on_death: int | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _id = self.chain_id
        if not isinstance(_id, str) or not SAFE_ID.match(_id):
            raise ChainValidationError(f"unsafe chain_id {_id!r}")
        if not isinstance(self.objective_ref, str) or not \
                self.objective_ref:
            raise ChainValidationError("objective_ref required")
        if not isinstance(self.chain_budget_ticks, int) \
                or isinstance(self.chain_budget_ticks, bool) \
                or self.chain_budget_ticks <= 0:
            raise ChainValidationError("bad chain_budget_ticks")
        if not self.stages:
            raise ChainValidationError("chain needs >= 1 stage")
        for s in self.stages:
            if not isinstance(s, Stage):
                raise ChainValidationError("stages must be Stage")
            if s.goal.mode == "GOTO" and not (
                    isinstance(s.bind, dict)
                    and s.bind.get("referent_class")
                    and s.bind.get("perception_link")):
                raise ChainValidationError(
                    "locomotion stage without a visible-referent bind "
                    "— a raw NODE pursuit can never compile (§7)")
        if self.provenance not in CHAIN_PROVENANCE:
            raise ChainValidationError(
                f"bad provenance {self.provenance!r}")
        if self.on_death is not None and (
                not isinstance(self.on_death, int)
                or isinstance(self.on_death, bool)
                or not 0 <= self.on_death < len(self.stages)):
            raise ChainValidationError(f"bad on_death {self.on_death!r}")

    def to_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if v is not None}
        row["stages"] = [s.to_row() for s in self.stages]
        return row

    @classmethod
    def from_row(cls, row: dict) -> "Chain":
        kw = {k: row.get(k) for k in cls.__dataclass_fields__ if k in row}
        kw["stages"] = [Stage.from_row(r) for r in row["stages"]]
        return cls(**kw)


def compile_chain(chain_id: str, objective_ref: str, stages: list,
                  chain_budget_ticks: int, entity_registry,
                  provenance: str = "compiled", on_death: int | None = None,
                  gap_policy: str = "reject") -> dict:
    """The §7 visible-referent compile rule.

    -> {"chain": Chain|None, "gaps": [gap rows]}. Every GOTO stage
    must name bind["referent_class"] resolving through the
    EntityRegistry to an entry whose perception_link is wired; a
    stage that cannot bind mints a NAMED CLASS GAP row (the §13.9c
    selection-provenance trigger). gap_policy: "reject" -> chain is
    None when any gap exists; "explore" -> gapped stages are
    downgraded to EXPLORE (bind dropped, option_hint cleared) and the
    chain still compiles. Gaps are returned either way.
    """

    if gap_policy not in ("reject", "explore"):
        raise ChainValidationError(f"bad gap_policy {gap_policy!r}")
    gaps, compiled = [], []
    for i, s in enumerate(stages):
        if s.goal.mode != "GOTO":
            compiled.append(s)
            continue
        wanted = (s.bind or {}).get("referent_class")
        entry = None
        if wanted:
            try:
                entry = entity_registry.entry(wanted)
            except RegistryViolationError:
                entry = None
        if entry is not None and entry.perception_link:
            compiled.append(Stage(
                goal=s.goal, budget_ticks=s.budget_ticks,
                max_retries=s.max_retries, precondition=s.precondition,
                option_hint=s.option_hint,
                bind={"referent_class": entry.class_id,
                      "perception_link": dict(entry.perception_link)}))
            continue
        gaps.append({
            "gap_id": f"gap.{chain_id}.s{i}",
            "chain_id": chain_id, "stage_index": i,
            "wanted_class": wanted,
            "goal_kind": s.goal.kind, "goal_ref": s.goal.goal_id,
            "reason": ("unregistered-or-unlinked referent class"
                       if wanted else "no referent named"),
            "schema_version": SCHEMA_VERSION})
        if gap_policy == "explore":
            g = s.goal
            explore_goal = Goal.from_row(
                dict(g.to_row(), mode="EXPLORE", verb="NONE"))
            compiled.append(Stage(
                goal=explore_goal, budget_ticks=s.budget_ticks,
                max_retries=s.max_retries, precondition=s.precondition,
                option_hint=None))
    if gaps and gap_policy == "reject":
        return {"chain": None, "gaps": gaps}
    return {"chain": Chain(
        chain_id=chain_id, objective_ref=objective_ref,
        chain_budget_ticks=chain_budget_ticks, stages=compiled,
        provenance=provenance, on_death=on_death), "gaps": gaps}


@dataclass
class Directive:
    """What the harness should run next."""

    stage_index: int
    goal: Goal
    option_hint: str | None
    budget_ticks: int
    as_experiment: bool = False         # §7 advisory: UNKNOWN precond


class ChainExecutor:
    """Pure §7 chain state machine. The harness reports outcomes and
    deaths; this object owns stage advance, per-stage retries, the
    chain tick budget, advisory preconditions, and on_death re-entry.
    Replanning is the OUTER loop (§6.7); local semantics only here."""

    def __init__(self, chain: Chain) -> None:
        self.chain = chain
        self.stage_index = 0
        self.retries_used = [0] * len(chain.stages)
        self.ticks_used = 0
        self.status = "RUNNING"         # RUNNING|SUCCEEDED|FAILED|ABORTED
        self.failure_reason: str | None = None
        self.failed_stage: int | None = None
        self.history: list = []

    # -- internals -------------------------------------------------------
    def _terminal(self, status: str, reason: str | None = None,
                  stage: int | None = None):
        self.status = status
        self.failure_reason = reason
        self.failed_stage = stage
        self.history.append((status, reason, stage))
        return None

    def _enter(self, index: int, fields) -> Directive | None:
        if self.ticks_used > self.chain.chain_budget_ticks:
            return self._terminal("FAILED", "budget-exhausted",
                                  self.stage_index)
        self.stage_index = index
        stage = self.chain.stages[index]
        as_experiment = False
        if stage.precondition is not None:
            verdict = evaluate_predicate(stage.precondition, fields)
            if verdict == FALSE:        # VERIFIED-false blocks (§7)
                return self._terminal("FAILED", "precondition-blocked",
                                      index)
            as_experiment = verdict == UNKNOWN
        d = Directive(stage_index=index, goal=stage.goal,
                      option_hint=stage.option_hint,
                      budget_ticks=stage.budget_ticks,
                      as_experiment=as_experiment)
        self.history.append(("enter", index, as_experiment))
        return d

    # -- API --------------------------------------------------------------
    def start(self, fields) -> Directive | None:
        if self.status != "RUNNING" or self.history:
            raise ChainValidationError("start() is once, at the start")
        return self._enter(0, fields)

    def advance_on_fields(self, fields, ticks_used: int = 0):
        """THE EXECUTOR ITSELF evaluates the current stage's
        terminal over a produced fieldview snapshot (S18 D24; the
        round-3 item-3 criterion 'a producer the executor actually
        evaluates'). A TASK stage whose termination HOLDS advances
        exactly as a reported success; anything else is a no-op —
        UNKNOWN never advances (I-T), and non-TASK stages remain
        the harness's business. -> (advanced: bool,
        directive: Directive | None). Additive method: report()
        semantics are untouched (the M2 driver is unaffected)."""

        if self.status != "RUNNING":
            raise ChainValidationError(f"chain is {self.status}")
        stage = self.chain.stages[self.stage_index]
        if stage.goal.kind != "TASK" \
                or not stage.termination_holds(fields):
            return False, None
        return True, self.report("success", ticks_used, fields)

    def report(self, outcome: str, ticks_used: int,
               fields) -> Directive | None:
        """Outcome of the directive's option: success | fail."""

        if self.status != "RUNNING":
            raise ChainValidationError(f"chain is {self.status}")
        if outcome not in ("success", "fail"):
            raise ChainValidationError(f"bad outcome {outcome!r}")
        self.ticks_used += ticks_used
        i = self.stage_index
        if outcome == "success":
            if i + 1 >= len(self.chain.stages):
                return self._terminal("SUCCEEDED")
            return self._enter(i + 1, fields)
        if self.retries_used[i] < self.chain.stages[i].max_retries:
            self.retries_used[i] += 1
            return self._enter(i, fields)
        return self._terminal("FAILED", "stage-retries-exhausted", i)

    def on_death(self, ticks_used: int, fields) -> Directive | None:
        """Re-entry: the named stage, else the EARLIEST stage whose
        termination no longer holds (§7 default)."""

        if self.status != "RUNNING":
            raise ChainValidationError(f"chain is {self.status}")
        self.ticks_used += ticks_used
        if self.chain.on_death is not None:
            target = self.chain.on_death
        else:
            target = self.stage_index
            for j in range(self.stage_index + 1):
                if not self.chain.stages[j].termination_holds(fields):
                    target = j
                    break
        self.history.append(("death", self.stage_index, target))
        return self._enter(target, fields)

    def abort(self, reason: str) -> None:
        """Harness-level censoring (STOP, supersession §6.7)."""

        if self.status == "RUNNING":
            self._terminal("ABORTED", reason, self.stage_index)
