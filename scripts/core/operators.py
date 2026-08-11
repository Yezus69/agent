"""CONTRACT — Operators in OUTCOME-MODE form + miner + elicited
ingestion + minimal hypothesis rows (spec §6.6, §17.6, §17.12, §17.4
subset; build step 1f).

Inputs:  ExecutionTrace fixtures (synthetic or harness-derived) with
         per-delta instrument events; pre-registered instrument lags;
         a matched no-op/wander BASE-RATE arm; a BaseRateTest whose
         constants are REQUIRED (frozen-constant discipline §13.4a);
         registries for elicited ingestion.
Outputs: Operator / OutcomeMode / Precondition / ModeObservation /
         Hypothesis dataclasses (lossless to_row/from_row);
         mine_operators() — the §6.6 ATTRIBUTION CONTRACT as code;
         ingest_elicited_operator() — VLM proposals enter at elicited
         grade THROUGH the registries (canonicalization law).
Invariants touched:
  I10 — pure module: no torch, no I/O; journaling is the caller's
        (DurableJournal, operators ledger is a DURABLE class §18.1).
  I12 — operators carry provenance + version.
  I-R — ModeObservation rows carry ring tags; ring-3 quarantine is
        read-side and enforced by grade 'diagnosed-r3' exclusion.
The §6.6 laws implemented here, exactly:
  - MODE IDENTITY = (termination code, canonicalized joint-effect set,
    registry ids only). Novel (code, delta-set) mints a new mode; a
    mode is planner-eligible only at n >= n_min (recorded in
    provenance.planner_eligible_modes).
  - Modes are MUTUALLY EXCLUSIVE; one Dirichlet count vector per
    operator (mode_counts, ints, observations only — see D11).
  - CENSORED executions -> censored(reason) observation, EXCLUDED
    from mode_counts. PARTIAL (any in-window candidate delta not
    VERIFIED on both sides) -> flagged-partial, EXCLUDED. No third
    treatment exists.
  - ATTRIBUTION: (1) an effect observation is an argmax change at
    VERIFIED on both sides whose instrument event falls in
    [start, end + instrument's pre-registered lag] — tier decay and
    belief diffusion are never deltas (input schema requires an
    instrument event per delta); (2) leaf options only — non-leaf
    traces are never mined (chain operators compose, later step);
    (3) BASE-RATE test at MODE grain: a delta joins a mode bundle
    only if its per-tick rate under the option beats the matched
    no-op arm per the registered test; failing or arm-less deltas are
    PRUNED from mode identity, executions re-assigned under the
    pruned bundle set, test results recorded in provenance.
NOT in 1f (deferred to their own steps, recorded): learned-
precondition feature-split tests and lifted family pooling/divergence
splits — both CONSUME the §17.12 ledger this step mints; chain-level
composition (§6.7).
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_operators.py
"""

from __future__ import annotations

import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core",):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from buckets import Atom, _SAFE as SAFE_ID  # noqa: E402
from options import RINGS  # noqa: E402
from registries import PERSISTENCE_CLASSES, check_provenance  # noqa: E402

SCHEMA_VERSION = 1
MINER_VERSION = 1

MODE_EVIDENCE = ("mined", "elicited", "confirmed-direct",
                 "confirmed-contrastive", "diagnosed-r3")
PRECONDITION_GRADES = ("elicited", "learned", "confirmed", "diagnosed-r3")
LIFT_LEVELS = ("option", "family", "class", "class+context")
LIFECYCLES = ("untested", "class_needed", "testable", "supported",
              "falsified", "starved")
HYP_EVIDENCE = ("direct", "contrastive")
REFERENT_KINDS = ("entity", "node", "region")


class OperatorValidationError(ValueError):
    pass


def _safe(what: str, s) -> None:
    if not isinstance(s, str) or not SAFE_ID.match(s):
        raise OperatorValidationError(f"unsafe {what} {s!r}")


def effect_of(f: str, pre, post) -> dict:
    """Canonical §17.6 joint-effect atom: numeric -> delta, else value."""

    if isinstance(pre, (int, float)) and isinstance(post, (int, float)) \
            and not isinstance(pre, bool) and not isinstance(post, bool):
        return {"field": f, "delta": post - pre}
    return {"field": f, "value": post}


def effect_sig(e: dict) -> str:
    if "delta" in e:
        return f"{e['field']}~delta~{e['delta']!r}"
    return f"{e['field']}~value~{e['value']!r}"


def _check_effect(e: dict) -> None:
    if not isinstance(e, dict) or not e.get("field") \
            or ("delta" in e) == ("value" in e) \
            or set(e) - {"field", "delta", "value"}:
        raise OperatorValidationError(f"bad joint effect {e!r}")


@dataclass
class OutcomeMode:
    """One mutually-exclusive termination bundle (§6.6). duration_q is
    None when no duration measurement exists: elicited modes and frozen
    preregistered modes with zero observations both use this honest value."""

    mode_id: str
    joint_effects: list
    duration_q: list | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.mode_id, str) or not self.mode_id:
            raise OperatorValidationError("empty mode_id")
        fields_seen = set()
        for e in self.joint_effects:
            _check_effect(e)
            if e["field"] in fields_seen:
                raise OperatorValidationError(
                    f"duplicate field in joint_effects: {e['field']}")
            fields_seen.add(e["field"])
        sigs = [effect_sig(e) for e in self.joint_effects]
        if sigs != sorted(sigs):
            raise OperatorValidationError(
                "joint_effects must be in canonical (sorted) order")
        if self.duration_q is not None:
            q = self.duration_q
            if len(q) != 3 or any(not isinstance(x, (int, float))
                                  or isinstance(x, bool) for x in q) \
                    or not q[0] <= q[1] <= q[2]:
                raise OperatorValidationError(f"bad duration_q {q!r}")

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "OutcomeMode":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


@dataclass
class Precondition:
    """{atom (registry ids only), grade} (§17.6)."""

    atom: Atom
    grade: str
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.atom, Atom):
            raise OperatorValidationError("precondition needs an Atom")
        if self.grade not in PRECONDITION_GRADES:
            raise OperatorValidationError(f"bad grade {self.grade!r}")

    def to_row(self) -> dict:
        return {"atom": self.atom.to_row(), "grade": self.grade,
                "schema_version": self.schema_version}

    @classmethod
    def from_row(cls, row: dict) -> "Precondition":
        return cls(atom=Atom.from_row(row["atom"]), grade=row["grade"],
                   schema_version=row.get("schema_version",
                                          SCHEMA_VERSION))


@dataclass
class Operator:
    """§17.6 row. mode_counts are OBSERVATIONS (ints, Dirichlet);
    elicited prior-confidence lives in provenance, never in counts
    (ledger D11)."""

    operator_id: str
    option_id: str
    option_version: object
    context_class: str
    outcome_modes: list
    mode_counts: list
    evidence_grades: list
    provenance: dict
    target_class: str | None = None
    preconditions: list = field(default_factory=list)
    lift_level: str = "option"
    version: int = 1
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _safe("operator_id", self.operator_id)
        _safe("option_id", self.option_id)
        _safe("context_class", self.context_class)
        if self.target_class is not None:
            _safe("target_class", self.target_class)
        if self.lift_level not in LIFT_LEVELS:
            raise OperatorValidationError(
                f"bad lift_level {self.lift_level!r}")
        n = len(self.outcome_modes)
        if len(self.mode_counts) != n or len(self.evidence_grades) != n:
            raise OperatorValidationError(
                "outcome_modes / mode_counts / evidence_grades must "
                "align")
        ids = set()
        for m in self.outcome_modes:
            if not isinstance(m, OutcomeMode):
                raise OperatorValidationError("modes must be OutcomeMode")
            if m.mode_id in ids:
                raise OperatorValidationError(
                    f"duplicate mode {m.mode_id}")
            ids.add(m.mode_id)
        for c in self.mode_counts:
            if not isinstance(c, int) or isinstance(c, bool) or c < 0:
                raise OperatorValidationError(f"bad mode count {c!r}")
        for g in self.evidence_grades:
            if g not in MODE_EVIDENCE:
                raise OperatorValidationError(f"bad evidence grade {g!r}")
        for p in self.preconditions:
            if not isinstance(p, Precondition):
                raise OperatorValidationError(
                    "preconditions must be Precondition")
        if not isinstance(self.provenance, dict) or not self.provenance:
            raise OperatorValidationError("provenance required (I12)")

    def to_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if v is not None}
        row["outcome_modes"] = [m.to_row() for m in self.outcome_modes]
        row["preconditions"] = [p.to_row() for p in self.preconditions]
        return row

    @classmethod
    def from_row(cls, row: dict) -> "Operator":
        kw = {k: row.get(k) for k in cls.__dataclass_fields__ if k in row}
        kw["outcome_modes"] = [OutcomeMode.from_row(r)
                               for r in row.get("outcome_modes", [])]
        kw["preconditions"] = [Precondition.from_row(r)
                               for r in row.get("preconditions", [])]
        return cls(**kw)


@dataclass
class ModeObservation:
    """One §17.12 outcome-modes ledger row: exactly one of an assigned
    mode_id, flagged-partial, or censored(reason)."""

    execution_ref: str
    operator_id: str
    ring: str
    mode_id: str | None = None
    partial: bool = False
    censor_reason: str | None = None
    target_id: str | None = None
    target_class: str | None = None
    context: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.execution_ref:
            raise OperatorValidationError("execution_ref required")
        _safe("operator_id", self.operator_id)
        if self.ring not in RINGS:
            raise OperatorValidationError(f"bad ring {self.ring!r}")
        kinds = sum((self.mode_id is not None, bool(self.partial),
                     self.censor_reason is not None))
        if kinds != 1:
            raise OperatorValidationError(
                "exactly one of mode_id | partial | censored(reason)")
        if not isinstance(self.context, dict):
            raise OperatorValidationError("context must be a dict")

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "ModeObservation":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


@dataclass
class Hypothesis:
    """Minimal §17.4-subset hypothesis row (build-plan step 1)."""

    hyp_id: str
    referent: dict                      # exactly one of entity|node|region
    action: str
    expected_observable: str
    where_to_look: str
    prior_confidence: float
    persistence: str = "BOOT_LOCAL"
    lifecycle: str = "untested"
    evidence_grade: str | None = None
    linked_experiments: list = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _safe("hyp_id", self.hyp_id)
        if not isinstance(self.referent, dict) or len(self.referent) != 1 \
                or next(iter(self.referent)) not in REFERENT_KINDS \
                or not next(iter(self.referent.values())):
            raise OperatorValidationError(
                f"referent needs exactly one of {REFERENT_KINDS}, got "
                f"{self.referent!r}")
        for s in (self.action, self.expected_observable,
                  self.where_to_look):
            if not isinstance(s, str) or not s:
                raise OperatorValidationError("empty hypothesis field")
        if not 0.0 <= self.prior_confidence <= 1.0:
            raise OperatorValidationError(
                f"bad prior_confidence {self.prior_confidence!r}")
        if self.persistence not in PERSISTENCE_CLASSES:
            raise OperatorValidationError(
                f"bad persistence {self.persistence!r}")
        if self.lifecycle not in LIFECYCLES:
            raise OperatorValidationError(
                f"bad lifecycle {self.lifecycle!r}")
        if self.evidence_grade is not None \
                and self.evidence_grade not in HYP_EVIDENCE:
            raise OperatorValidationError(
                f"bad evidence_grade {self.evidence_grade!r}")

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "Hypothesis":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


# ---------------------------------------------------------------------
# The miner (§6.6 attribution contract)
# ---------------------------------------------------------------------

@dataclass
class DeltaObservation:
    """One instrument-evented field change candidate. Diffusion/decay
    carries no instrument event and so can never enter (contract 1)."""

    field: str
    pre_value: object
    pre_tier: str
    post_value: object
    post_tier: str
    event_tick: int
    instrument: str


@dataclass
class ExecutionTrace:
    """Miner input: one option execution + its delta candidates."""

    execution_ref: str
    option_id: str
    option_version: object
    context_class: str
    is_leaf: bool
    ring: str
    started_tick: int
    ended_tick: int
    outcome: str                        # success | fail | censored
    code: str | None = None
    censor_reason: str | None = None
    target_id: str | None = None
    target_class: str | None = None
    context_snapshot: dict = field(default_factory=dict)
    deltas: list = field(default_factory=list)


@dataclass(frozen=True)
class BaseRateTest:
    """The registered §6.6 clause-3 test. NO defaults (§13.4a): the
    constants are frozen per campaign, never hand-tuned in code."""

    min_ratio: float
    min_count: int

    def __post_init__(self) -> None:
        if self.min_ratio <= 1.0:
            raise OperatorValidationError("min_ratio must exceed 1.0")
        if not isinstance(self.min_count, int) or self.min_count < 1:
            raise OperatorValidationError("min_count must be >= 1")


def _duration_q(durations: list) -> list:
    if len(durations) == 1:
        d = float(durations[0])
        return [d, d, d]
    return [float(q) for q in statistics.quantiles(
        durations, n=4, method="inclusive")]


def mine_operators(traces: list, instrument_lags: dict,
                   base_rates: dict, test: BaseRateTest,
                   legal_fields: set, n_min: int) -> tuple:
    """-> (operators, mode_observations, report). See module contract.

    base_rates: {(context_class, effect_sig): per-tick rate under the
    matched no-op/wander arm}. A sig with NO arm entry cannot pass
    (clause 3: never move off zero without a measured arm)."""

    if n_min < 1:
        raise OperatorValidationError("n_min must be >= 1")
    groups: dict = {}
    n_nonleaf = 0
    for t in traces:
        if not t.is_leaf:
            n_nonleaf += 1              # contract 2: leaves only
            continue
        key = (t.option_id, str(t.option_version), t.context_class,
               t.target_class)
        groups.setdefault(key, []).append(t)

    operators, observations = [], []
    report = {"n_traces": len(traces), "n_nonleaf_skipped": n_nonleaf,
              "n_censored": 0, "n_partial": 0, "n_assigned": 0,
              "pruned_sigs": []}

    for (opt, ver, ctx, tclass), members in sorted(
            groups.items(), key=lambda kv: tuple(x or "" for x in kv[0])):
        operator_id = f"{opt}.{ver}.{ctx}.{tclass or '-'}"
        assigned: list = []             # (trace, code, [sigs], effects)
        for t in members:
            if t.outcome == "censored":
                report["n_censored"] += 1
                observations.append(ModeObservation(
                    execution_ref=t.execution_ref,
                    operator_id=operator_id, ring=t.ring,
                    censor_reason=t.censor_reason or "unspecified",
                    target_id=t.target_id, target_class=t.target_class,
                    context=dict(t.context_snapshot)))
                continue
            partial = False
            effects = {}
            for d in t.deltas:
                if d.field not in legal_fields:
                    raise OperatorValidationError(
                        f"field {d.field!r} is not registry-legal "
                        "(§6.6 mode identity: registry ids only)")
                if d.instrument not in instrument_lags:
                    raise OperatorValidationError(
                        f"instrument {d.instrument!r} has no "
                        "pre-registered lag (contract 1)")
                lag = instrument_lags[d.instrument]
                if not (t.started_tick <= d.event_tick
                        <= t.ended_tick + lag):
                    continue            # not this option's effect
                if d.pre_tier != "VERIFIED" or d.post_tier != "VERIFIED":
                    partial = True      # in-window but unverified side
                    continue
                if d.pre_value == d.post_value:
                    continue            # no argmax change
                e = effect_of(d.field, d.pre_value, d.post_value)
                effects[effect_sig(e)] = e
            if partial:
                report["n_partial"] += 1
                observations.append(ModeObservation(
                    execution_ref=t.execution_ref,
                    operator_id=operator_id, ring=t.ring, partial=True,
                    target_id=t.target_id, target_class=t.target_class,
                    context=dict(t.context_snapshot)))
                continue
            code = "success" if t.outcome == "success" else \
                (t.code or "fail")
            assigned.append((t, code, sorted(effects), effects))

        # clause 3 — base-rate test at MODE grain, then prune+reassign
        total_ticks = max(1, sum(t.ended_tick - t.started_tick
                                 for t, _, _, _ in assigned))
        sig_counts: dict = {}
        for _, _, sigs, _ in assigned:
            for s in sigs:
                sig_counts[s] = sig_counts.get(s, 0) + 1
        passing, tests = set(), []
        for s in sorted(sig_counts):
            count = sig_counts[s]
            rate = count / total_ticks
            arm = base_rates.get((ctx, s))
            if arm is None:
                passed, reason = False, "no-base-rate-arm"
            elif count < test.min_count:
                passed, reason = False, "below-min-count"
            elif arm == 0.0 or rate / arm >= test.min_ratio:
                passed, reason = True, "ok"
            else:
                passed, reason = False, "below-min-ratio"
            tests.append({"sig": s, "context": ctx, "count": count,
                          "option_rate": rate, "base_rate": arm,
                          "passed": passed, "reason": reason})
            if passed:
                passing.add(s)
            else:
                report["pruned_sigs"].append(s)

        modes: dict = {}                # mode_id -> [effects, durations]
        counts: dict = {}
        for t, code, sigs, effects in assigned:
            kept = [s for s in sigs if s in passing]
            mode_id = f"{code}|{'&'.join(kept)}"
            eff = sorted((effects[s] for s in kept),
                         key=effect_sig)
            modes.setdefault(mode_id, [eff, []])[1].append(
                t.ended_tick - t.started_tick)
            counts[mode_id] = counts.get(mode_id, 0) + 1
            report["n_assigned"] += 1
            observations.append(ModeObservation(
                execution_ref=t.execution_ref, operator_id=operator_id,
                ring=t.ring, mode_id=mode_id, target_id=t.target_id,
                target_class=t.target_class,
                context=dict(t.context_snapshot)))

        mode_ids = sorted(modes)
        operators.append(Operator(
            operator_id=operator_id, option_id=opt, option_version=ver,
            context_class=ctx, target_class=tclass,
            outcome_modes=[OutcomeMode(
                mode_id=m, joint_effects=modes[m][0],
                duration_q=_duration_q(modes[m][1])) for m in mode_ids],
            mode_counts=[counts[m] for m in mode_ids],
            evidence_grades=["mined"] * len(mode_ids),
            lift_level="class+context" if tclass else "option",
            provenance={
                "source": "miner", "miner_version": MINER_VERSION,
                "n_min": n_min, "base_rate_tests": tests,
                "planner_eligible_modes": [
                    m for m in mode_ids if counts[m] >= n_min],
                "attribution": {
                    "n_members": len(members),
                    "n_assigned": sum(counts.values()),
                    "n_censored_excluded": sum(
                        1 for t in members if t.outcome == "censored"),
                }}))
    return operators, observations, report


def ingest_elicited_operator(pred_registry, ent_registry, option_id: str,
                             option_version, context_class: str,
                             proposed_modes: list, prior_confidence: float,
                             preconditions: list, provenance: dict,
                             target_class_name: str | None = None,
                             extra_fields: set = frozenset()) -> Operator:
    """VLM proposal -> Operator at elicited grade, THROUGH the
    registries (§4.5 canonicalization; unregistered strings raise).

    proposed_modes: [{code, effects: [(field_name, delta|('value', v))]}]
    preconditions:  [(name_or_id, comparator, args, literal)]
    prior_confidence lands in provenance (D11), never in mode_counts.
    """

    check_provenance(provenance)
    if provenance.get("source") != "elicitation":
        raise OperatorValidationError(
            "elicited operators need elicitation provenance (I-F)")
    if not 0.0 <= prior_confidence <= 1.0:
        raise OperatorValidationError(
            f"bad prior_confidence {prior_confidence!r}")
    tclass = None
    if target_class_name is not None:
        tclass = ent_registry.resolve(target_class_name)
    pcs = [Precondition(
        atom=pred_registry.canonical_atom(name, comp, args, literal),
        grade="elicited")
        for name, comp, args, literal in preconditions]
    modes = []
    for pm in proposed_modes:
        effects = []
        for f, spec in pm["effects"]:
            if f not in extra_fields:
                f = pred_registry.resolve(f)
            if isinstance(spec, tuple) and spec[0] == "value":
                effects.append({"field": f, "value": spec[1]})
            else:
                effects.append({"field": f, "delta": spec})
        effects.sort(key=effect_sig)
        modes.append(OutcomeMode(
            mode_id=f"{pm['code']}|" + "&".join(
                effect_sig(e) for e in effects),
            joint_effects=effects, duration_q=None))
    operator_id = (f"{option_id}.{option_version}.{context_class}"
                   f".{tclass or '-'}.elicited")
    return Operator(
        operator_id=operator_id, option_id=option_id,
        option_version=option_version, context_class=context_class,
        target_class=tclass, preconditions=pcs, outcome_modes=modes,
        mode_counts=[0] * len(modes),
        evidence_grades=["elicited"] * len(modes),
        lift_level="class+context" if tclass else "option",
        provenance=dict(provenance, prior_confidence=prior_confidence))
