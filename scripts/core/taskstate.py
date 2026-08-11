"""CONTRACT — TaskState v0: belief-valued fields + wire wrapper (spec
§4.2, §17.1; build step 1b — MINIMAL field set only).

Inputs:  constructor args / jsonl rows; observations routed through an
         EvidenceRegistry of per-field EvidenceSources (measured
         confusion tables with pre-registered pseudo-counts).
Outputs: TaskState {screen, course, act as DISCRETE BELIEFS; star_count
         point counter; save_slot; save_lineage} with lossless
         to_row()/from_row(); as_fieldviews() exports the
         {(name, args) -> buckets.FieldView} snapshot the §17.5
         predicate evaluator consumes (the 1a seam).
Invariants touched:
  I-T — tier is DERIVED from the belief per §4.2: VERIFIED = p(argmax)
        >= tau with margin AND no unwashed unmeasured injection; STALE
        = entropy above threshold; HYPOTHESIS otherwise. Gate-bearing
        reads take argmax at VERIFIED only (enforced downstream by
        buckets evaluation).
  I10 — pure data module: no torch, no I/O, no client handles.
§4.2 mechanics implemented here, all as pure updates:
  (i)   observe(): Bayes update with a FULL likelihood column from the
        source's measured confusion table, pseudo-counted so zero-count
        cells stay finite — one detection never snaps a belief to
        certainty. Sources contribute only inside their MEASURED SCOPE
        CLASS (scope_tag checked mechanically — the E2v2 scoping
        lesson). Ungated/VLM sources cannot Bayes-update.
  (ii)  echo(): own-action echo as a MEASURED likelihood — diagonal =
        the policy's measured self-verification rate (act's echo rate
        = MenuPolicy's measured rate, supplied at wiring time, never
        hardcoded here); VERIFIED is reachable only if the implied
        posterior clears tau.
  (iii) diffuse(): geometric relaxation toward a PERSISTENCE-CLASS-
        CONSISTENT stale prior — never uniform; absorbing states
        (IRREVERSIBLE/consumed) hold their mass exactly.
  VLM writes enter via inject() as HYPOTHESIS mass only; the field
  cannot read VERIFIED again until >=1 measured update (gated observe
  or echo) arrives after the injection (D5 ruling, phase-3 ledger).
TierPolicy carries tau/margin/h_stale with NO defaults: §13.4a
frozen-constant discipline — values are calibrated from corpora and
frozen per campaign, never hand-tuned in code.
NOT in 1b (recorded, not forgotten): predicates/entities rows (§17.1)
arrive with the 1e registries; the consolidated cross-boot plane keyed
by save lineage arrives with options/journal work; durable-journal
writes are step 1d.
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_taskstate.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core",):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from buckets import FieldView, field_key  # noqa: E402

SCHEMA_VERSION = 1

SCOPES = ("SAVE_FILE", "BOOT", "COURSE_VISIT")
TIERS = ("VERIFIED", "HYPOTHESIS", "STALE")
SOURCE_KINDS = ("instrument", "own_action", "vlm", "experiment")
ORIGINS = ("earned", "blank")
# the slice's screen enum (build-plan Phase-3 step 2; instruments gate
# in M3 — the support exists first so blank boots have a home for it)
SCREENS = ("TITLE", "FILE_SELECT", "WORLD", "ACT_SELECT", "DIALOG",
           "SAVE_PROMPT", "CUTSCENE", "GAME_OVER")
BELIEF_FIELDS = ("screen", "course", "act")
COUNTER_FIELDS = ("star_count", "coin_count", "life_count", "health",
                  "red_coin_count")


class TaskStateValidationError(ValueError):
    pass


@dataclass(frozen=True)
class TierPolicy:
    """§4.2 tier thresholds. No defaults by design (§13.4a)."""

    tau: float
    margin: float
    h_stale: float

    def __post_init__(self) -> None:
        if not 0.0 < self.tau <= 1.0:
            raise TaskStateValidationError(f"bad tau {self.tau!r}")
        if self.margin < 0.0 or self.h_stale < 0.0:
            raise TaskStateValidationError("margin/h_stale must be >= 0")


@dataclass
class Field:
    """Point-valued §17.1 wrapper (counters; writer sets tier)."""

    value: object
    scope: str
    tier: str
    provenance: str
    confidence: float
    updated_tick: int
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.value, (bool, int, float, str)):
            raise TaskStateValidationError(f"bad value {self.value!r}")
        if self.scope not in SCOPES:
            raise TaskStateValidationError(f"bad scope {self.scope!r}")
        if self.tier not in TIERS:
            raise TaskStateValidationError(f"bad tier {self.tier!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise TaskStateValidationError(
                f"bad confidence {self.confidence!r}")

    def to_row(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_row(cls, row: dict) -> "Field":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


class EvidenceSource:
    """One measured evidence channel for one field (§4.2(i)).

    table: {state: {obs: count}} on ring-2 truth; pseudo_count applies
    per (state, obs) cell over obs_domain. gated=False or kind='vlm'
    sources hold no usable table and may only inject HYPOTHESIS mass.
    """

    def __init__(self, source_id: str, kind: str, scope_tags,
                 obs_domain=None, table=None, pseudo_count: float = 0.0,
                 gated: bool = False) -> None:
        if kind not in SOURCE_KINDS:
            raise TaskStateValidationError(f"bad source kind {kind!r}")
        if kind == "vlm" and gated:
            raise TaskStateValidationError("vlm sources are never gated")
        if gated:
            if not table or not obs_domain or pseudo_count <= 0.0:
                raise TaskStateValidationError(
                    "gated source needs table + obs_domain + pseudo_count")
            for state, row in table.items():
                for obs, c in row.items():
                    if obs not in obs_domain:
                        raise TaskStateValidationError(
                            f"obs {obs!r} outside obs_domain")
                    if c < 0:
                        raise TaskStateValidationError("negative count")
        self.source_id = source_id
        self.kind = kind
        self.scope_tags = tuple(scope_tags)
        self.obs_domain = tuple(obs_domain) if obs_domain else ()
        self.table = table
        self.pseudo_count = pseudo_count
        self.gated = gated

    def likelihood(self, obs, support) -> list:
        """P(obs | state) per support state, pseudo-counted (finite)."""

        if not self.gated:
            raise TaskStateValidationError(
                f"source {self.source_id} has no measured table")
        if obs not in self.obs_domain:
            raise TaskStateValidationError(f"obs {obs!r} not in domain")
        out = []
        for state in support:
            row = self.table.get(state)
            if row is None:
                raise TaskStateValidationError(
                    f"source {self.source_id}: no measured row for "
                    f"state {state!r}")
            denom = sum(row.values()) + self.pseudo_count * len(
                self.obs_domain)
            out.append((row.get(obs, 0) + self.pseudo_count) / denom)
        return out


class EvidenceRegistry:
    """Each field NAMES its evidence sources (§4.2(i))."""

    def __init__(self) -> None:
        self._by_field: dict = {}

    def register(self, field_name: str, source: EvidenceSource) -> None:
        self._by_field.setdefault(field_name, {})[source.source_id] = source

    def source_for(self, field_name: str, source_id: str) -> EvidenceSource:
        src = self._by_field.get(field_name, {}).get(source_id)
        if src is None:
            raise TaskStateValidationError(
                f"source {source_id!r} not registered for field "
                f"{field_name!r}")
        return src


@dataclass
class BeliefField:
    """Discrete belief over a fixed finite support (§4.2)."""

    support: list
    probs: list
    scope: str
    provenance: str = ""
    updated_tick: int = -1
    measured_since_injection: bool = True
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise TaskStateValidationError(f"bad scope {self.scope!r}")
        for s in self.support:
            if s is not None and not isinstance(s, (bool, int, float, str)):
                raise TaskStateValidationError(f"bad support value {s!r}")
        if not self.support or len(set(self.support)) != len(self.support):
            raise TaskStateValidationError("support empty or duplicated")
        if len(self.probs) != len(self.support):
            raise TaskStateValidationError("probs/support length mismatch")
        if any(p < 0.0 for p in self.probs):
            raise TaskStateValidationError("negative probability")
        if abs(sum(self.probs) - 1.0) > 1e-6:
            raise TaskStateValidationError(
                f"probs sum {sum(self.probs)} != 1")

    @classmethod
    def uniform(cls, support, scope: str) -> "BeliefField":
        n = len(list(support))
        return cls(support=list(support), probs=[1.0 / n] * n, scope=scope)

    # -- reads ---------------------------------------------------------
    def _argmax_i(self) -> int:
        return max(range(len(self.probs)),
                   key=lambda i: (self.probs[i], -i))   # ties -> lowest i

    def p_max(self) -> float:
        return self.probs[self._argmax_i()]

    def argmax(self):
        return self.support[self._argmax_i()]

    def entropy(self) -> float:
        return -sum(p * math.log(p) for p in self.probs if p > 0.0)

    def tier(self, policy: TierPolicy) -> str:
        """§4.2 tier semantics; precedence pinned by golden test (D6)."""

        top = sorted(self.probs, reverse=True)
        second = top[1] if len(top) > 1 else 0.0
        verified = (top[0] >= policy.tau
                    and (top[0] - second) >= policy.margin
                    and self.measured_since_injection)
        if verified:
            return "VERIFIED"
        if self.entropy() > policy.h_stale:
            return "STALE"
        return "HYPOTHESIS"

    def read(self, policy: TierPolicy) -> FieldView | None:
        """FieldView for the §17.5 evaluator; None-argmax fields are
        not exportable (no null literal in the grammar — D4 ruling)."""

        value = self.argmax()
        if value is None:
            return None
        return FieldView(value=value, tier=self.tier(policy))

    # -- updates (all pure-python, all renormalizing) -------------------
    def observe(self, source: EvidenceSource, obs, scope_tag: str,
                tick: int) -> None:
        if source.kind == "vlm":
            raise TaskStateValidationError(
                "vlm sources inject HYPOTHESIS mass only (§4.2 writers)")
        if scope_tag not in source.scope_tags:
            raise TaskStateValidationError(
                f"source {source.source_id} not measured for scope "
                f"{scope_tag!r} (measured-scope law)")
        like = source.likelihood(obs, self.support)
        post = [p * L for p, L in zip(self.probs, like)]
        total = sum(post)
        if total <= 0.0:
            raise TaskStateValidationError("zero posterior mass")
        self.probs = [p / total for p in post]
        self.provenance = source.source_id
        self.updated_tick = tick
        self.measured_since_injection = True

    def echo(self, claimed, rate: float, tick: int,
             source_id: str = "own-action") -> None:
        if claimed not in self.support:
            raise TaskStateValidationError(f"claimed {claimed!r} not in "
                                           "support")
        if not 0.0 < rate < 1.0:
            raise TaskStateValidationError(f"bad echo rate {rate!r}")
        k = len(self.support)
        if k > 1:
            off = (1.0 - rate) / (k - 1)
            post = [p * (rate if s == claimed else off)
                    for p, s in zip(self.probs, self.support)]
            total = sum(post)
            self.probs = [p / total for p in post]
        self.provenance = source_id
        self.updated_tick = tick
        self.measured_since_injection = True

    def inject(self, value, weight: float, source_id: str,
               tick: int) -> None:
        if value not in self.support:
            raise TaskStateValidationError(f"{value!r} not in support")
        if not 0.0 < weight < 1.0:
            raise TaskStateValidationError(f"bad inject weight {weight!r}")
        self.probs = [(1.0 - weight) * p + (weight if s == value else 0.0)
                      for p, s in zip(self.probs, self.support)]
        self.provenance = source_id
        self.updated_tick = tick
        self.measured_since_injection = False

    def diffuse(self, dt: float, rate: float, stale_prior: dict,
                absorbing=()) -> None:
        """p <- a*p + (1-a)*prior, a=(1-rate)^dt, on NON-absorbing
        states only; absorbing states hold their mass exactly
        (§4.2(iii)); prior renormalized over non-absorbing support."""

        if dt < 0 or not 0.0 <= rate < 1.0:
            raise TaskStateValidationError("bad dt/rate")
        absorbing = set(absorbing)
        if not absorbing.issubset(set(self.support)):
            raise TaskStateValidationError("absorbing not in support")
        idx_free = [i for i, s in enumerate(self.support)
                    if s not in absorbing]
        m_free = sum(self.probs[i] for i in idx_free)
        if m_free <= 0.0:
            return                          # all mass absorbed: holds
        pi = [max(0.0, stale_prior.get(self.support[i], 0.0))
              for i in idx_free]
        z = sum(pi)
        if z <= 0.0:
            raise TaskStateValidationError(
                "stale_prior has no mass on non-absorbing support")
        alpha = (1.0 - rate) ** dt
        for j, i in enumerate(idx_free):
            self.probs[i] = (alpha * self.probs[i]
                             + (1.0 - alpha) * m_free * pi[j] / z)

    # -- wire ------------------------------------------------------------
    def to_row(self, policy: TierPolicy | None = None) -> dict:
        row = {"support": list(self.support), "probs": list(self.probs),
               "scope": self.scope, "provenance": self.provenance,
               "updated_tick": self.updated_tick,
               "measured_since_injection": self.measured_since_injection,
               "schema_version": self.schema_version,
               "value": self.argmax(), "confidence": self.p_max()}
        if policy is not None:
            row["tier"] = self.tier(policy)
        return row

    @classmethod
    def from_row(cls, row: dict) -> "BeliefField":
        keep = ("support", "probs", "scope", "provenance", "updated_tick",
                "measured_since_injection", "schema_version")
        return cls(**{k: row[k] for k in keep if k in row})


@dataclass
class SaveLineage:
    """save_lineage_id: earned|blank + chain of custody (§17.1)."""

    lineage_id: str
    origin: str
    custody: list = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.origin not in ORIGINS:
            raise TaskStateValidationError(f"bad origin {self.origin!r}")
        for c in self.custody:
            if set(c) != {"boot_id", "tick", "event"}:
                raise TaskStateValidationError(f"bad custody row {c!r}")

    def append(self, boot_id: str, tick: int, event: str) -> None:
        self.custody.append(
            {"boot_id": boot_id, "tick": tick, "event": event})

    def to_row(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_row(cls, row: dict) -> "SaveLineage":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


@dataclass
class TaskState:
    """The 1b MINIMAL set: screen/course/act beliefs, star_count-class
    counters, save_slot, save_lineage. Blank boots inherit NOTHING."""

    boot_id: str
    beliefs: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)
    save_slot: int | None = None
    save_lineage: SaveLineage | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, bf in self.beliefs.items():
            if name not in BELIEF_FIELDS:
                raise TaskStateValidationError(f"bad belief field {name!r}")
            if not isinstance(bf, BeliefField):
                raise TaskStateValidationError(f"{name} not a BeliefField")
        for name, f in self.counters.items():
            if name not in COUNTER_FIELDS:
                raise TaskStateValidationError(f"bad counter {name!r}")
            if not isinstance(f, Field):
                raise TaskStateValidationError(f"{name} not a Field")

    @classmethod
    def blank_boot(cls, boot_id: str) -> "TaskState":
        """Fresh power-on: uniform screen belief (an enum home, zero
        knowledge), no course/act/counters, blank lineage (§4.2)."""

        lineage = SaveLineage(lineage_id=boot_id, origin="blank")
        lineage.append(boot_id, 0, "blank_boot")
        return cls(boot_id=boot_id,
                   beliefs={"screen": BeliefField.uniform(SCREENS, "BOOT")},
                   save_lineage=lineage)

    def ensure_belief(self, name: str, support, scope: str) -> BeliefField:
        if name not in self.beliefs:
            if name not in BELIEF_FIELDS:
                raise TaskStateValidationError(f"bad belief field {name!r}")
            self.beliefs[name] = BeliefField.uniform(support, scope)
        return self.beliefs[name]

    def observe(self, field_name: str, registry: EvidenceRegistry,
                source_id: str, obs, scope_tag: str, tick: int) -> None:
        if field_name not in self.beliefs:
            raise TaskStateValidationError(
                f"no belief field {field_name!r} (ensure_belief first)")
        src = registry.source_for(field_name, source_id)
        self.beliefs[field_name].observe(src, obs, scope_tag, tick)

    def set_counter(self, name: str, value, tier: str, provenance: str,
                    confidence: float, tick: int,
                    scope: str = "SAVE_FILE") -> None:
        if name not in COUNTER_FIELDS:
            raise TaskStateValidationError(f"bad counter {name!r}")
        self.counters[name] = Field(value=value, scope=scope, tier=tier,
                                    provenance=provenance,
                                    confidence=confidence,
                                    updated_tick=tick)

    def as_fieldviews(self, policy: TierPolicy) -> dict:
        """The 1a seam: {field_key(name): FieldView} for buckets.py."""

        out = {}
        for name, bf in self.beliefs.items():
            fv = bf.read(policy)
            if fv is not None:
                out[field_key(name)] = fv
        for name, f in self.counters.items():
            out[field_key(name)] = FieldView(value=f.value, tier=f.tier)
        return out

    def to_row(self, policy: TierPolicy | None = None) -> dict:
        return {"boot_id": self.boot_id,
                "beliefs": {k: v.to_row(policy)
                            for k, v in self.beliefs.items()},
                "counters": {k: v.to_row()
                             for k, v in self.counters.items()},
                "save_slot": self.save_slot,
                "save_lineage": (self.save_lineage.to_row()
                                 if self.save_lineage else None),
                "schema_version": self.schema_version}

    @classmethod
    def from_row(cls, row: dict) -> "TaskState":
        lineage = row.get("save_lineage")
        return cls(
            boot_id=row["boot_id"],
            beliefs={k: BeliefField.from_row(v)
                     for k, v in row.get("beliefs", {}).items()},
            counters={k: Field.from_row(v)
                      for k, v in row.get("counters", {}).items()},
            save_slot=row.get("save_slot"),
            save_lineage=SaveLineage.from_row(lineage) if lineage else None,
            schema_version=row.get("schema_version", SCHEMA_VERSION))
