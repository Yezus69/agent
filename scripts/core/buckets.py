"""CONTRACT — predicate grammar v1 + versioned bucket_of (spec §17.5, §3).

Inputs:  plain dicts (jsonl rows) or constructor args; evaluation reads
         a Mapping[(name, args-tuple) -> FieldView] snapshot (taskstate.py
         supplies the real one from build step 1b on; tests use dicts).
Outputs: Atom / Predicate dataclasses with lossless to_row()/from_row();
         tri-valued evaluation over {TRUE, FALSE, UNKNOWN};
         bucket_of(...) -> canonical versioned bucket-key string;
         parse_bucket_key() -> structured inverse (for the later
         posterior-recompute backoff, so no consumer string-hacks keys).
Invariants touched:
  I-T — atoms evaluate over VERIFIED, non-STALE fields only; a missing
        field or a HYPOTHESIS/STALE tier evaluates UNKNOWN, and UNKNOWN
        PROPAGATES: a predicate with any UNKNOWN atom is UNKNOWN, never
        silently false (spec §17.5 letter). This is deliberately NOT
        Kleene AND — FALSE does not shadow UNKNOWN, so consumers (§7
        advisory semantics) always see that verification is missing.
  I10 — pure data module: no torch, no I/O, no client handles.
Versioning: BUCKET_OF_VERSION is embedded in every key ("b1|...") so
        every derived artifact records the bucketing version (§3);
        bucket_of stays FROZEN per campaign.
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_buckets.py

v1 strict-evaluation ruling (recorded in the phase-3 ledger defect
notes): under the §17.5 blanket rule every atom already requires a
VERIFIED field, so is_true and is_verified_true coincide extensionally
here. Both ship; the distinction is reserved for §7 relaxed consumers
(HYPOTHESIS-tier advisory reads), which do not exist yet and are NOT
built here.

Type discipline: comparator/value type mismatches RAISE (schema
violation upstream — fail loudly per §18.1), they never return UNKNOWN;
UNKNOWN is reserved for missing/unverified evidence, not for bugs.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Mapping

SCHEMA_VERSION = 1
BUCKET_OF_VERSION = 1

COMPARATORS = ("==", ">=", "<=", "is_true", "is_verified_true")
TIERS = ("VERIFIED", "HYPOTHESIS", "STALE")
TRUE, FALSE, UNKNOWN = "TRUE", "FALSE", "UNKNOWN"

# ids/names/str-args/str-literals share one charset with NO key
# separator characters ("|", "=", ":", "&", "(", ")", ",") so bucket
# keys stay parseable by construction — validation over escaping.
_SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")
_INT_LEXEME = re.compile(r"^-?\d+$")
_NUM_LEXEME = re.compile(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$")


class PredicateValidationError(ValueError):
    pass


class BucketKeyError(ValueError):
    pass


def _safe(what: str, s: str) -> str:
    if not isinstance(s, str) or not _SAFE.match(s):
        raise BucketKeyError(f"unsafe {what} {s!r} (charset [A-Za-z0-9_.-])")
    return s


def _ambiguous_str(s: str) -> bool:
    """String lexemes that would collide with bool/int/float in a key."""

    return s in ("true", "false") or bool(_NUM_LEXEME.match(s))


def field_key(name: str, args=()) -> tuple:
    """Canonical evaluation-context key for a TaskState field/predicate."""

    return (name, tuple(args))


@dataclass(frozen=True)
class FieldView:
    """The minimal read surface evaluation needs (taskstate implements).

    value: bool | int | float | str (argmax for belief fields, §4.2);
    tier:  VERIFIED | HYPOTHESIS | STALE (absent field == UNKNOWN).
    """

    value: object
    tier: str

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise PredicateValidationError(f"bad tier {self.tier!r}")
        if not isinstance(self.value, (bool, int, float, str)):
            raise PredicateValidationError(
                f"bad field value type {type(self.value).__name__}")


@dataclass
class Atom:
    """(name, args, comparator, literal) per spec §17.5."""

    name: str
    comparator: str
    args: list = field(default_factory=list)
    literal: object = None          # bool | int | float | str | None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        try:
            _safe("atom name", self.name)
        except BucketKeyError as e:
            raise PredicateValidationError(str(e)) from None
        if not isinstance(self.args, list):
            raise PredicateValidationError("args must be a list")
        for a in self.args:
            if isinstance(a, bool) or not isinstance(a, (str, int)):
                raise PredicateValidationError(
                    f"arg {a!r}: strings + ints only (§17.1)")
            if isinstance(a, str):
                if not _SAFE.match(a):
                    raise PredicateValidationError(f"unsafe str arg {a!r}")
                if _INT_LEXEME.match(a):
                    raise PredicateValidationError(
                        f"str arg {a!r} is an int lexeme (ambiguous in key)")
        if self.comparator not in COMPARATORS:
            raise PredicateValidationError(
                f"bad comparator {self.comparator!r}")
        lit = self.literal
        if self.comparator in ("is_true", "is_verified_true"):
            if lit is not None:
                raise PredicateValidationError(
                    f"{self.comparator} takes no literal, got {lit!r}")
        elif self.comparator in (">=", "<="):
            if isinstance(lit, bool) or not isinstance(lit, (int, float)):
                raise PredicateValidationError(
                    f"{self.comparator} needs a numeric literal, got {lit!r}")
            if isinstance(lit, float) and not math.isfinite(lit):
                raise PredicateValidationError("non-finite literal")
        else:                                   # "=="
            if lit is None or not isinstance(lit, (bool, int, float, str)):
                raise PredicateValidationError(f"bad == literal {lit!r}")
            if isinstance(lit, str):
                if not _SAFE.match(lit):
                    raise PredicateValidationError(
                        f"unsafe str literal {lit!r}")
                if _ambiguous_str(lit):
                    raise PredicateValidationError(
                        f"str literal {lit!r} is a bool/number lexeme "
                        "(ambiguous in key)")

    def key(self) -> tuple:
        return field_key(self.name, self.args)

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "Atom":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


@dataclass
class Predicate:
    """Conjunction of atoms (§17.5). Empty conjunction is vacuously TRUE
    (always-runnable initiations, e.g. wander-class options)."""

    atoms: list = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.atoms, list):
            raise PredicateValidationError("atoms must be a list")
        for a in self.atoms:
            if not isinstance(a, Atom):
                raise PredicateValidationError(
                    f"atoms must be Atom instances, got {type(a).__name__}")

    def to_row(self) -> dict:
        return {"atoms": [a.to_row() for a in self.atoms],
                "schema_version": self.schema_version}

    @classmethod
    def from_row(cls, row: dict) -> "Predicate":
        return cls(atoms=[Atom.from_row(r) for r in row.get("atoms", [])],
                   schema_version=row.get("schema_version", SCHEMA_VERSION))


def _require_comparable(value, literal) -> None:
    v_bool, l_bool = isinstance(value, bool), isinstance(literal, bool)
    if v_bool or l_bool:
        if v_bool and l_bool:
            return
    elif isinstance(value, (int, float)) and isinstance(literal, (int, float)):
        return
    elif isinstance(value, str) and isinstance(literal, str):
        return
    raise PredicateValidationError(
        f"type mismatch: field value {value!r} vs literal {literal!r}")


def evaluate_atom(atom: Atom, fields: Mapping) -> str:
    """TRUE | FALSE | UNKNOWN over a {field_key: FieldView} snapshot.

    I-T: missing field, HYPOTHESIS, or STALE => UNKNOWN. Comparisons
    happen only on VERIFIED values; type mismatches raise (see module
    contract).
    """

    fv = fields.get(atom.key())
    if fv is None:
        return UNKNOWN
    if fv.tier != "VERIFIED":                   # HYPOTHESIS | STALE
        return UNKNOWN
    v, c = fv.value, atom.comparator
    if c in ("is_true", "is_verified_true"):
        # tier is VERIFIED here by the blanket rule above, so the two
        # comparators coincide in v1 strict evaluation (module contract).
        if not isinstance(v, bool):
            raise PredicateValidationError(
                f"{c} on non-bool field value {v!r}")
        return TRUE if v else FALSE
    if c == "==":
        _require_comparable(v, atom.literal)
        return TRUE if v == atom.literal else FALSE
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PredicateValidationError(f"{c} on non-numeric value {v!r}")
    if c == ">=":
        return TRUE if v >= atom.literal else FALSE
    return TRUE if v <= atom.literal else FALSE


def evaluate_predicate(pred: Predicate, fields: Mapping) -> str:
    """UNKNOWN-propagating conjunction (§17.5 letter): any UNKNOWN atom
    makes the predicate UNKNOWN (even alongside a FALSE atom); else any
    FALSE atom makes it FALSE; else TRUE."""

    results = [evaluate_atom(a, fields) for a in pred.atoms]
    if UNKNOWN in results:
        return UNKNOWN
    if FALSE in results:
        return FALSE
    return TRUE


def version_major(option_version) -> int:
    """Extract the version-major component (§3 bucket key)."""

    if isinstance(option_version, bool):
        raise BucketKeyError(f"bad option_version {option_version!r}")
    if isinstance(option_version, int):
        if option_version < 0:
            raise BucketKeyError(f"negative option_version {option_version}")
        return option_version
    if isinstance(option_version, str):
        s = option_version[1:] if option_version[:1] in ("v", "V") \
            else option_version
        major = s.split(".", 1)[0]
        if major.isdigit():
            return int(major)
    raise BucketKeyError(f"unparseable option_version {option_version!r}")


def _serialize_literal(lit) -> str:
    if lit is None:
        return ""
    if isinstance(lit, bool):
        return "true" if lit else "false"
    return lit if isinstance(lit, str) else repr(lit)


def _parse_literal(s: str):
    if s == "":
        return None
    if s in ("true", "false"):
        return s == "true"
    if _INT_LEXEME.match(s):
        return int(s)
    if _NUM_LEXEME.match(s):
        return float(s)
    return s


def _atom_token(atom: Atom, truth: str) -> str:
    head = atom.name
    if atom.args:
        head += "(" + ",".join(str(a) for a in atom.args) + ")"
    return (f"{head}:{atom.comparator}:{_serialize_literal(atom.literal)}"
            f":{'T' if truth == TRUE else 'F'}")


def bucket_of(option_id: str, option_version, screen: str,
              course: int | None, place_tag: str | None,
              initiation: Predicate | None, fields: Mapping) -> str:
    """The §3 bucket key, canonical string, bucket_of-version embedded.

    key = (option_id, version-major, screen, course|null, place-tag)
    + only the VERIFIED atoms named in the option's initiation, each
    with its evaluated truth (UNKNOWN atoms are omitted — they are not
    VERIFIED context). Deterministic: atoms deduped + sorted. The
    backoff hierarchy over these keys is read-side (posterior
    recompute, later build step), not minted here.
    """

    _safe("option_id", option_id)
    _safe("screen", screen)
    if course is not None and (isinstance(course, bool)
                               or not isinstance(course, int)):
        raise BucketKeyError(f"course must be int|None, got {course!r}")
    if place_tag is not None:
        _safe("place_tag", place_tag)
    tokens = set()
    for atom in (initiation.atoms if initiation is not None else []):
        truth = evaluate_atom(atom, fields)
        if truth != UNKNOWN:
            tokens.add(_atom_token(atom, truth))
    return (f"b{BUCKET_OF_VERSION}"
            f"|o={option_id}"
            f"|v={version_major(option_version)}"
            f"|s={screen}"
            f"|c={'-' if course is None else course}"
            f"|p={place_tag if place_tag is not None else '-'}"
            f"|q={'&'.join(sorted(tokens))}")


def parse_bucket_key(key: str) -> dict:
    """Structured inverse of bucket_of (same version only)."""

    parts = key.split("|")
    if len(parts) != 7 or parts[0] != f"b{BUCKET_OF_VERSION}":
        raise BucketKeyError(f"malformed bucket key {key!r}")
    vals = []
    for part, tag in zip(parts[1:], ("o", "v", "s", "c", "p", "q")):
        prefix = tag + "="
        if not part.startswith(prefix):
            raise BucketKeyError(f"expected {prefix}... in {key!r}")
        vals.append(part[len(prefix):])
    o, v, s, c, p, q = vals
    if not v.isdigit():
        raise BucketKeyError(f"bad version-major in {key!r}")
    atoms = []
    for token in (q.split("&") if q else []):
        fields4 = token.split(":")
        if len(fields4) != 4 or fields4[3] not in ("T", "F"):
            raise BucketKeyError(f"malformed atom token {token!r}")
        head, comparator, lit, truth = fields4
        if comparator not in COMPARATORS:
            raise BucketKeyError(f"bad comparator in token {token!r}")
        if head.endswith(")") and "(" in head:
            name, argstr = head[:-1].split("(", 1)
            args = [int(a) if _INT_LEXEME.match(a) else a
                    for a in argstr.split(",")]
        else:
            name, args = head, []
        atoms.append({"name": name, "args": args, "comparator": comparator,
                      "literal": _parse_literal(lit),
                      "truth": TRUE if truth == "T" else FALSE})
    return {"bucket_of_version": BUCKET_OF_VERSION, "option_id": o,
            "version_major": int(v), "screen": s,
            "course": None if c == "-" else int(c),
            "place_tag": None if p == "-" else p, "atoms": atoms}
