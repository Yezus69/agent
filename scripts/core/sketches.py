"""CONTRACT — motor-sketch IR + parser (spec §17.8, §8.3.1; build
step 1h — the last M1 foundation).

Inputs:  raw elicited sketches (the generic elicitation template's
         JSON contract, documented at parse_sketch) + sketch identity
         (sketch_id, maneuver_ref, §17.8 source triple).
Outputs: Sketch/SketchStep/ParamSlot dataclasses (lossless
         to_row/from_row); parse_sketch() — a golden-tested PURE
         function; sketch_family_ready() — the k >= 3 entry check.
Invariants touched:
  I13/I-F — the maneuver arrives through the agent's own naming
         channel: maneuver_ref points at an elicited operator or
         hypothesis row id, and source carries the machine-checkable
         elicitation triple {session, template_hash, frames} (§17.8).
         Nothing here names game content.
  I10  — pure module: no torch, no I/O, no clients.
The §17.8 laws implemented here, exactly:
  - body = sequence of steps over the CLOSED primitive vocabulary:
    chunk (must name a chunk_actions.NAMES id — the append-only
    40-chunk hold grammar), edge (a §8.1 button edge; MUST carry
    exactly one edge_frame_offset slot, 0..2 within the 3-native-
    frame decision chunk; START is not an edge button — menu
    ownership stays with MenuPolicy, D13), macro (safe ref, resolved
    at drill compile).
  - params are TYPED SLOTS (§8.3.1's list): edge_frame_offset,
    hold_duration, approach_speed, approach_angle, approach_position
    (screen space), trigger_threshold, rotation_param (§8.1 rotation
    primitive class). A slot carries a fixed value and/or search
    bounds — the CEM (§8.3.2, later step) searches bounds; this
    module only types and validates them.
  - event_condition is restricted to LIVE-TERMINAL observables:
    eye_event | screen_state (taskstate.SCREENS) | hud_threshold
    (taskstate.COUNTER_FIELDS) — nothing else parses.
  - repeat: int >= 1 | {"until": event_condition}.
  - PARSE_WARNINGS MUST BE EMPTY — a lossy parse is ILLEGAL. The
    parser returns sketch=None with an ISSUES list whenever any
    element is unmappable or would be silently dropped; issues are
    the §8.3.1 work orders. There is no partial sketch, ever.
  - k >= 3 independent sketches per maneuver; sketch identity is the
    outermost search dimension. sketch_family_ready() counts
    DISTINCT BODIES (identical bodies are one search point, D13).
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_sketches.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from buckets import _SAFE as SAFE_ID  # noqa: E402
from chunk_actions import NAMES as CHUNK_NAMES  # noqa: E402
from taskstate import COUNTER_FIELDS, SCREENS  # noqa: E402

SCHEMA_VERSION = 1

PRIMITIVE_KINDS = ("chunk", "edge", "macro")
EDGE_BUTTONS = ("A", "B", "Z", "CU", "CD", "CL", "CR")
SLOT_TYPES = ("edge_frame_offset", "hold_duration", "approach_speed",
              "approach_angle", "approach_position", "trigger_threshold",
              "rotation_param")
EVENT_KINDS = ("eye_event", "screen_state", "hud_threshold")
SOURCE_KEYS = ("session", "template_hash", "frames")
RAW_STEP_KEYS = ("do", "ref", "params", "when", "repeat")


class SketchValidationError(ValueError):
    pass


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and math.isfinite(x)


def _check_point(slot_type: str, x) -> None:
    ok = False
    if slot_type == "edge_frame_offset":
        ok = isinstance(x, int) and not isinstance(x, bool) \
            and 0 <= x <= 2                  # 3 native frames per chunk
    elif slot_type == "hold_duration":
        ok = isinstance(x, int) and not isinstance(x, bool) and x >= 1
    elif slot_type == "approach_speed":
        ok = _num(x) and x >= 0
    elif slot_type in ("approach_angle", "trigger_threshold",
                       "rotation_param"):
        ok = _num(x)
    elif slot_type == "approach_position":
        ok = (isinstance(x, list) and len(x) == 2
              and all(_num(v) and 0.0 <= v <= 1.0 for v in x))
    if not ok:
        raise SketchValidationError(
            f"bad {slot_type} point {x!r}")


def _le(slot_type: str, a, b) -> bool:
    if slot_type == "approach_position":
        return all(u <= v for u, v in zip(a, b))
    return a <= b


@dataclass
class ParamSlot:
    """One typed §8.3.1 slot: fixed value and/or search bounds."""

    name: str
    slot_type: str
    value: object = None
    low: object = None
    high: object = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not SAFE_ID.match(self.name):
            raise SketchValidationError(f"bad slot name {self.name!r}")
        if self.slot_type not in SLOT_TYPES:
            raise SketchValidationError(
                f"unknown slot type {self.slot_type!r}")
        if (self.low is None) != (self.high is None):
            raise SketchValidationError(
                f"{self.name}: bounds need both low and high")
        if self.value is None and self.low is None:
            raise SketchValidationError(
                f"{self.name}: needs a value and/or bounds")
        for x in (self.value, self.low, self.high):
            if x is not None:
                _check_point(self.slot_type, x)
        if self.low is not None and not _le(self.slot_type, self.low,
                                            self.high):
            raise SketchValidationError(f"{self.name}: low > high")

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "ParamSlot":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


def _check_event_condition(ec) -> None:
    if not isinstance(ec, dict) or ec.get("kind") not in EVENT_KINDS:
        raise SketchValidationError(f"bad event condition {ec!r}")
    kind = ec["kind"]
    if kind == "eye_event":
        if set(ec) != {"kind", "event"} or not isinstance(
                ec.get("event"), str) or not SAFE_ID.match(ec["event"]):
            raise SketchValidationError(f"bad eye_event {ec!r}")
    elif kind == "screen_state":
        if set(ec) != {"kind", "screen"} or ec.get("screen") not in \
                SCREENS:
            raise SketchValidationError(f"bad screen_state {ec!r}")
    else:                                   # hud_threshold
        if set(ec) != {"kind", "counter", "comparator", "value"} \
                or ec.get("counter") not in COUNTER_FIELDS \
                or ec.get("comparator") not in (">=", "<=") \
                or not isinstance(ec.get("value"), int) \
                or isinstance(ec.get("value"), bool):
            raise SketchValidationError(f"bad hud_threshold {ec!r}")


@dataclass
class SketchStep:
    """One §17.8 body element over the closed primitive vocabulary."""

    primitive_kind: str
    primitive_ref: str
    params: list = field(default_factory=list)
    event_condition: dict | None = None
    repeat: object = 1                       # int >= 1 | {"until": ec}

    def __post_init__(self) -> None:
        if self.primitive_kind not in PRIMITIVE_KINDS:
            raise SketchValidationError(
                f"unknown primitive kind {self.primitive_kind!r}")
        if self.primitive_kind == "chunk":
            if self.primitive_ref not in CHUNK_NAMES:
                raise SketchValidationError(
                    f"unknown chunk {self.primitive_ref!r} (closed "
                    "vocabulary: chunk_actions.NAMES)")
        elif self.primitive_kind == "edge":
            if self.primitive_ref not in EDGE_BUTTONS:
                raise SketchValidationError(
                    f"unknown edge button {self.primitive_ref!r} "
                    f"(vocabulary {EDGE_BUTTONS}; START is MenuPolicy's)")
        elif not isinstance(self.primitive_ref, str) \
                or not SAFE_ID.match(self.primitive_ref):
            raise SketchValidationError(
                f"unsafe macro ref {self.primitive_ref!r}")
        names = []
        for p in self.params:
            if not isinstance(p, ParamSlot):
                raise SketchValidationError("params must be ParamSlot")
            names.append(p.name)
        if len(set(names)) != len(names):
            raise SketchValidationError("duplicate param names")
        offsets = [p for p in self.params
                   if p.slot_type == "edge_frame_offset"]
        if self.primitive_kind == "edge" and len(offsets) != 1:
            raise SketchValidationError(
                "edge steps carry exactly one edge_frame_offset slot "
                "(§8.1 native-frame offsets)")
        if self.primitive_kind != "edge" and offsets:
            raise SketchValidationError(
                "edge_frame_offset is edge-only")
        if self.event_condition is not None:
            _check_event_condition(self.event_condition)
        r = self.repeat
        if isinstance(r, dict):
            if set(r) != {"until"}:
                raise SketchValidationError(f"bad repeat {r!r}")
            _check_event_condition(r["until"])
        elif not isinstance(r, int) or isinstance(r, bool) or r < 1:
            raise SketchValidationError(f"bad repeat {r!r}")

    def to_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if v is not None}
        row["params"] = [p.to_row() for p in self.params]
        return row

    @classmethod
    def from_row(cls, row: dict) -> "SketchStep":
        kw = {k: row.get(k) for k in cls.__dataclass_fields__ if k in row}
        kw["params"] = [ParamSlot.from_row(r)
                        for r in row.get("params", [])]
        return cls(**kw)


@dataclass
class Sketch:
    """§17.8 row. parse_warnings MUST be empty — lossy parse illegal;
    the field exists on the wire and is pinned [] by validation."""

    sketch_id: str
    maneuver_ref: str
    source: dict
    body: list
    parse_warnings: list = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for what, s in (("sketch_id", self.sketch_id),
                        ("maneuver_ref", self.maneuver_ref)):
            if not isinstance(s, str) or not SAFE_ID.match(s):
                raise SketchValidationError(f"bad {what} {s!r}")
        if not isinstance(self.source, dict) \
                or set(self.source) != set(SOURCE_KEYS) \
                or not self.source["session"] \
                or not self.source["template_hash"] \
                or not isinstance(self.source["frames"], list) \
                or not self.source["frames"]:
            raise SketchValidationError(
                f"source needs {SOURCE_KEYS} with non-empty frames "
                f"(§17.8/I-F), got {self.source!r}")
        if not self.body:
            raise SketchValidationError("empty sketch body")
        for s in self.body:
            if not isinstance(s, SketchStep):
                raise SketchValidationError("body must be SketchStep")
        if self.parse_warnings != []:
            raise SketchValidationError(
                "parse_warnings must be empty — a lossy parse is "
                "ILLEGAL (§17.8); reject and mint work orders instead")

    def to_row(self) -> dict:
        row = dict(self.__dict__)
        row["body"] = [s.to_row() for s in self.body]
        return row

    @classmethod
    def from_row(cls, row: dict) -> "Sketch":
        kw = {k: row.get(k) for k in cls.__dataclass_fields__ if k in row}
        kw["body"] = [SketchStep.from_row(r) for r in row.get("body", [])]
        return cls(**kw)


# ---------------------------------------------------------------------
# The parser (§17.8: golden-tested pure function)
# ---------------------------------------------------------------------

@dataclass
class ParseResult:
    """sketch is None whenever issues exist — no partial sketch, ever.
    issues are the §8.3.1 work orders (unmappable or silently-
    droppable elements)."""

    sketch: Sketch | None
    issues: list


def _parse_params(raw_params, issues, i) -> list:
    slots = []
    if raw_params is None:
        return slots
    if not isinstance(raw_params, dict):
        issues.append({"step_index": i, "element": repr(raw_params),
                       "reason": "params must be a mapping"})
        return slots
    for name, spec in sorted(raw_params.items()):
        if not isinstance(spec, dict) or "type" not in spec \
                or set(spec) - {"type", "value", "low", "high"}:
            issues.append({"step_index": i, "element": f"param {name}",
                           "reason": f"unmappable param spec {spec!r}"})
            continue
        try:
            slots.append(ParamSlot(
                name=name, slot_type=spec["type"],
                value=spec.get("value"), low=spec.get("low"),
                high=spec.get("high")))
        except SketchValidationError as e:
            issues.append({"step_index": i, "element": f"param {name}",
                           "reason": str(e)})
    return slots


def parse_sketch(raw, sketch_id: str, maneuver_ref: str,
                 source: dict) -> ParseResult:
    """Elicitation-template JSON contract -> typed IR.

    raw = {"steps": [{"do": chunk|edge|macro, "ref": str,
           "params": {name: {"type": slot_type, "value"|"low"/"high"}},
           "when": event_condition|null,
           "repeat": int|{"until": event_condition}}]}
    Any unknown key, unknown ref, or malformed element becomes an
    ISSUE and the whole sketch is rejected (lossy parse illegal)."""

    issues: list = []
    if not isinstance(raw, dict) or "steps" not in raw:
        return ParseResult(None, [{"step_index": None,
                                   "element": "raw",
                                   "reason": "no steps sequence"}])
    extra = set(raw) - {"steps"}
    if extra:
        issues.append({"step_index": None,
                       "element": ",".join(sorted(extra)),
                       "reason": "unmappable top-level keys"})
    steps = []
    for i, rs in enumerate(raw["steps"]):
        if not isinstance(rs, dict):
            issues.append({"step_index": i, "element": repr(rs),
                           "reason": "step must be a mapping"})
            continue
        unknown = set(rs) - set(RAW_STEP_KEYS)
        if unknown:
            issues.append({"step_index": i,
                           "element": ",".join(sorted(unknown)),
                           "reason": "silently-droppable keys are "
                                     "illegal (§17.8)"})
        slots = _parse_params(rs.get("params"), issues, i)
        try:
            steps.append(SketchStep(
                primitive_kind=rs.get("do"), primitive_ref=rs.get("ref"),
                params=slots, event_condition=rs.get("when"),
                repeat=rs.get("repeat", 1)))
        except SketchValidationError as e:
            issues.append({"step_index": i,
                           "element": f"{rs.get('do')}:{rs.get('ref')}",
                           "reason": str(e)})
    if issues:
        return ParseResult(None, issues)
    try:
        sketch = Sketch(sketch_id=sketch_id, maneuver_ref=maneuver_ref,
                        source=source, body=steps)
    except SketchValidationError as e:
        return ParseResult(None, [{"step_index": None,
                                   "element": "sketch",
                                   "reason": str(e)}])
    return ParseResult(sketch, [])


def sketch_family_ready(sketches: list, k_min: int = 3) -> dict:
    """The §17.8 k >= 3 entry check for a maneuver's sketch family.
    DISTINCT BODIES count (identical bodies are one search point,
    D13); mixed maneuver_refs or duplicate sketch_ids are errors."""

    if not sketches:
        raise SketchValidationError("empty sketch family")
    refs = {s.maneuver_ref for s in sketches}
    if len(refs) != 1:
        raise SketchValidationError(f"mixed maneuver_refs {refs}")
    ids = [s.sketch_id for s in sketches]
    if len(set(ids)) != len(ids):
        raise SketchValidationError("duplicate sketch_ids")
    bodies = {tuple(repr(step.to_row()) for step in s.body)
              for s in sketches}
    return {"maneuver_ref": sketches[0].maneuver_ref,
            "n_sketches": len(sketches), "n_distinct": len(bodies),
            "k_min": k_min, "ready": len(bodies) >= k_min}
