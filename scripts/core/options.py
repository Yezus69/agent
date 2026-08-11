"""CONTRACT — Option schema + options.jsonl rows + DURABLE journal
(spec §5, §17.2, §17.3, §18.1; build step 1d).

Inputs:  plain dicts (jsonl rows) or constructor args; journal rows are
         any ascii-JSON-serializable dicts.
Outputs: Option / FailureCode / OptionExecution dataclasses with
         lossless to_row()/from_row(); DurableJournal — the §18.1
         write path every durable ledger (decisions, options,
         operators, hypotheses, TaskState transitions, save lineage,
         provenance) MUST use from step 1d on; read_journal() with
         integrity verification.
Invariants touched:
  I10 — schema classes are pure; the journal touches ONLY its own file.
  I-R — execution rows carry ring: claim|practice; claim-run
        posteriors read claim rows only (read-side, later step).
Write-class law (§18.1): BEST_EFFORT try/skip (goals.append_jsonl)
remains ONLY for frames/debug/redundant telemetry. Durable rows go
through DurableJournal: per-process single-writer (enforced by an
in-process registry; one writer PROCESS per journal file is the
harness's §18.1 contract), atomic append (one write() per record,
newline-terminated, flush + fsync), crc32 checksum over (seq +
canonical row), bounded retry with pre-retry truncate-repair — and
FAIL LOUDLY (JournalWriteError) when persistence is impossible; a row
is never silently dropped. Append-only: the journal NEVER rewrites or
os.replace()s (the Windows reader-race lesson is solved by design).
Recovery: on open/read, every newline-terminated record must verify
(seq contiguous from 0 + crc) — a bad interior record raises
JournalIntegrityError; a torn TAIL (crash mid-append: bytes without a
terminating newline) is not a persisted record — it is reported,
dropped, and truncated away on reopen-for-append.
§3 semantics for writers (documented, enforced by consumers):
timeout is outcome=fail (code names it) unless the boot ended first —
then outcome=censored(boot_end); censored rows are excluded from
success posteriors and time quantiles.
Offline test: .venv/Scripts/python.exe scripts/core/tests/test_options.py

v2.1 failure-taxonomy ruling (phase-3 ledger D9): v2.0 §17.2's
per-code consequence_class is superseded by §5 v2.1 — failure codes
are OBSERVATIONS; each declares its pre-registered DISCRETE telemetry
feature set; diagnosis is INFERENCE (§5 diagnosis v0, later step).
escalation_k stays: k same-code failures schedule the discriminating
probe (the deterministic fallback rule).
"""

from __future__ import annotations

import json
import math
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from buckets import (BucketKeyError, Predicate, parse_bucket_key,
                     version_major)
from buckets import _SAFE as SAFE_ID  # the shared key-charset law (D3)

SCHEMA_VERSION = 1

OPTION_KINDS = ("SCRIPTED", "SERVO", "LEARNED", "UI", "EXPLORE")
OPTION_PROVENANCE = ("scripted", "distilled", "practice-trained")
RINGS = ("claim", "practice")
OUTCOMES = ("success", "fail", "censored")
CONTEXT_KEYS = ("screen", "course", "act", "node", "predicates_in_key")


class OptionValidationError(ValueError):
    pass


class JournalWriteError(OSError):
    pass


class JournalIntegrityError(ValueError):
    pass


def _safe(what: str, s) -> None:
    if not isinstance(s, str) or not SAFE_ID.match(s):
        raise OptionValidationError(f"unsafe {what} {s!r}")


def _check_json_value(what: str, value) -> None:
    """Reject values that JSON would silently coerce or serialize
    non-portably (notably NaN/Infinity and non-string mapping keys)."""

    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise OptionValidationError(f"non-finite {what} {value!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(f"{what}[{index}]", item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise OptionValidationError(
                    f"{what} keys must be non-empty strings")
            _check_json_value(f"{what}.{key}", item)
        return
    raise OptionValidationError(f"non-JSON {what} value {value!r}")


@dataclass
class FailureCode:
    """One pre-registered failure OBSERVATION (§5 v2.1, D9 ruling)."""

    code: str
    telemetry_features: list = field(default_factory=list)
    disambiguator: str | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _safe("failure code", self.code)
        if not isinstance(self.telemetry_features, list) or any(
                not isinstance(t, str) or not t
                for t in self.telemetry_features):
            raise OptionValidationError(
                f"telemetry_features must be a list of names "
                f"({self.code})")

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "FailureCode":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


@dataclass
class Option:
    """The §5 Option block, wire form (§17.2). policy is a REFERENCE
    (controller name / checkpoint path) — code never lives on rows.
    termination is a LIVE-TERMINAL-class Predicate (WHICH fields count
    as live-terminal is enforced by consumers/registries, as goals.py
    v2); EXPLORE-kind has no success bit and must carry None."""

    option_id: str
    version: object                     # int >= 0 | "MAJOR[.x]" (§3)
    kind: str
    initiation: Predicate               # may be empty: always runnable
    policy: str
    termination: Predicate | None
    timeout_ticks: int
    deadline_s: float | None = None
    failure_taxonomy: list = field(default_factory=list)
    escalation_k: int = 3
    provenance: str = "scripted"
    gates: list = field(default_factory=list)   # gate artifact refs
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _safe("option_id", self.option_id)
        try:
            version_major(self.version)
        except Exception:
            raise OptionValidationError(
                f"bad version {self.version!r}") from None
        if self.kind not in OPTION_KINDS:
            raise OptionValidationError(f"bad kind {self.kind!r}")
        if not isinstance(self.initiation, Predicate):
            raise OptionValidationError("initiation must be a Predicate")
        if not isinstance(self.policy, str) or not self.policy:
            raise OptionValidationError("policy ref must be a non-empty "
                                        "string")
        if self.kind == "EXPLORE":
            if self.termination is not None:
                raise OptionValidationError(
                    "EXPLORE options have no success bit (§5)")
        elif not isinstance(self.termination, Predicate) \
                or not self.termination.atoms:
            raise OptionValidationError(
                "non-EXPLORE options need a non-empty termination "
                "Predicate (LIVE-TERMINAL class)")
        if not isinstance(self.timeout_ticks, int) \
                or isinstance(self.timeout_ticks, bool) \
                or self.timeout_ticks <= 0:
            raise OptionValidationError(
                f"bad timeout_ticks {self.timeout_ticks!r}")
        if self.deadline_s is not None and (
                isinstance(self.deadline_s, bool)
                or not isinstance(self.deadline_s, (int, float))
                or self.deadline_s <= 0):
            raise OptionValidationError(f"bad deadline_s "
                                        f"{self.deadline_s!r}")
        codes = []
        for fc in self.failure_taxonomy:
            if not isinstance(fc, FailureCode):
                raise OptionValidationError(
                    "failure_taxonomy entries must be FailureCode")
            codes.append(fc.code)
        if len(set(codes)) != len(codes):
            raise OptionValidationError("duplicate failure codes")
        if not isinstance(self.escalation_k, int) \
                or isinstance(self.escalation_k, bool) \
                or self.escalation_k < 1:
            raise OptionValidationError(
                f"bad escalation_k {self.escalation_k!r}")
        if self.provenance not in OPTION_PROVENANCE:
            raise OptionValidationError(
                f"bad provenance {self.provenance!r}")
        if not isinstance(self.gates, list) or any(
                not isinstance(g, str) for g in self.gates):
            raise OptionValidationError("gates must be a list of refs")

    def to_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if v is not None}
        row["initiation"] = self.initiation.to_row()
        if self.termination is not None:
            row["termination"] = self.termination.to_row()
        row["failure_taxonomy"] = [fc.to_row()
                                   for fc in self.failure_taxonomy]
        return row

    @classmethod
    def from_row(cls, row: dict) -> "Option":
        kw = {k: row.get(k) for k in cls.__dataclass_fields__ if k in row}
        if isinstance(kw.get("initiation"), dict):
            kw["initiation"] = Predicate.from_row(kw["initiation"])
        # to_row drops None: EXPLORE rows carry no termination key
        kw.setdefault("termination", None)
        if isinstance(kw.get("termination"), dict):
            kw["termination"] = Predicate.from_row(kw["termination"])
        kw["failure_taxonomy"] = [
            FailureCode.from_row(r) if isinstance(r, dict) else r
            for r in row.get("failure_taxonomy", [])]
        return cls(**kw)


@dataclass
class OptionExecution:
    """One options.jsonl row (§17.3) + target identity (§17.12 join).
    pre_gate rows are excluded from gate-bearing posteriors (§5)."""

    ts: float
    boot_id: str
    slot: int
    option_id: str
    option_version: object
    ring: str
    context: dict
    bucket_key: str
    started_tick: int
    ended_tick: int
    outcome: str
    code: str | None = None
    censor_reason: str | None = None
    pre_gate: bool = False
    target_id: str | None = None
    target_class: str | None = None
    execution_ref: str | None = None
    provenance: dict = field(default_factory=dict)
    telemetry: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _safe("boot_id", self.boot_id)
        if not isinstance(self.slot, int) or isinstance(self.slot, bool) \
                or self.slot < 0:
            raise OptionValidationError(f"bad slot {self.slot!r}")
        if isinstance(self.ts, bool) or not isinstance(
                self.ts, (int, float)) or not math.isfinite(self.ts) \
                or self.ts < 0:
            raise OptionValidationError(f"bad ts {self.ts!r}")
        _safe("option_id", self.option_id)
        if self.ring not in RINGS:
            raise OptionValidationError(f"bad ring {self.ring!r}")
        if not isinstance(self.context, dict) or not set(
                self.context) <= set(CONTEXT_KEYS):
            raise OptionValidationError(
                f"context keys must be within {CONTEXT_KEYS}")
        if "screen" not in self.context:
            raise OptionValidationError("context needs screen")
        for t in (self.started_tick, self.ended_tick):
            if not isinstance(t, int) or isinstance(t, bool) or t < 0:
                raise OptionValidationError(f"bad tick {t!r}")
        if self.ended_tick < self.started_tick:
            raise OptionValidationError("ended_tick < started_tick")
        if self.outcome not in OUTCOMES:
            raise OptionValidationError(f"bad outcome {self.outcome!r}")
        if self.outcome == "fail" and not self.code:
            raise OptionValidationError("fail requires code (§3)")
        if self.outcome != "fail" and self.code is not None:
            raise OptionValidationError("code is fail-only")
        if self.outcome == "censored" and not self.censor_reason:
            raise OptionValidationError("censored requires censor_reason")
        if self.outcome != "censored" and self.censor_reason is not None:
            raise OptionValidationError("censor_reason is censored-only")
        if not isinstance(self.pre_gate, bool):
            raise OptionValidationError("pre_gate must be bool")
        if self.target_id is not None:
            _safe("target_id", self.target_id)
        if self.target_class is not None:
            _safe("target_class", self.target_class)
        if self.execution_ref is not None:
            _safe("execution_ref", self.execution_ref)
        if not isinstance(self.provenance, dict):
            raise OptionValidationError("provenance must be a dict")
        if not isinstance(self.telemetry, dict):
            raise OptionValidationError("telemetry must be a dict")
        _check_json_value("provenance", self.provenance)
        _check_json_value("telemetry", self.telemetry)
        for key in self.telemetry:
            _safe("telemetry feature", key)
        if not isinstance(self.schema_version, int) \
                or isinstance(self.schema_version, bool) \
                or self.schema_version < 1:
            raise OptionValidationError(
                f"bad schema_version {self.schema_version!r}")
        # bucket_key must parse AND agree with this row (bucket_of vN
        # is the single key mint — a divergent key is a schema bug)
        try:
            parsed = parse_bucket_key(self.bucket_key)
        except BucketKeyError as e:
            raise OptionValidationError(str(e)) from None
        if parsed["option_id"] != self.option_id:
            raise OptionValidationError("bucket_key option_id mismatch")
        if parsed["version_major"] != version_major(self.option_version):
            raise OptionValidationError("bucket_key version mismatch")
        if parsed["screen"] != self.context["screen"]:
            raise OptionValidationError("bucket_key screen mismatch")
        if parsed["course"] != self.context.get("course"):
            raise OptionValidationError("bucket_key course mismatch")
        if parsed["place_tag"] != self.context.get("node"):
            raise OptionValidationError(
                "bucket_key place_tag / context node mismatch (D9)")

    def to_row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_row(cls, row: dict) -> "OptionExecution":
        return cls(**{k: row.get(k) for k in cls.__dataclass_fields__
                      if k in row})


# ---------------------------------------------------------------------
# DURABLE journal (§18.1)
# ---------------------------------------------------------------------

_OPEN_JOURNALS: set = set()


def _canonical(row: dict) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"))


def _crc(seq: int, canonical: str) -> int:
    return zlib.crc32(f"{seq}:{canonical}".encode("ascii"))


@dataclass
class JournalReport:
    n_rows: int
    truncated_tail: bool
    good_bytes: int


def read_journal(path) -> tuple:
    """-> (rows, JournalReport). Every newline-terminated record must
    verify (contiguous seq + crc) — a bad interior/terminated record
    raises JournalIntegrityError. Trailing bytes with no newline are a
    torn tail: reported and excluded (never a persisted record)."""

    p = Path(path)
    if not p.exists():
        return [], JournalReport(0, False, 0)
    raw = p.read_bytes()
    body, sep, tail = raw.rpartition(b"\n")
    truncated = tail != b""
    rows, good = [], (len(body) + len(sep)) if sep else 0
    for i, line in enumerate(body.split(b"\n") if body else []):
        try:
            rec = json.loads(line)
            ok = (rec.get("seq") == i and isinstance(rec.get("row"), dict)
                  and rec.get("crc") == _crc(i, _canonical(rec["row"])))
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise JournalIntegrityError(
                f"{p.name}: record {i} failed verification")
        rows.append(rec["row"])
    return rows, JournalReport(len(rows), truncated, good)


class DurableJournal:
    """§18.1 single-writer append journal. See module contract."""

    def __init__(self, path, retries: int = 3, backoff_s: float = 0.05,
                 fsync: bool = True) -> None:
        self.path = str(Path(path).resolve())
        if self.path in _OPEN_JOURNALS:
            raise JournalWriteError(
                f"journal already open in this process: {self.path}")
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._fsync = fsync
        rows, report = read_journal(self.path)   # integrity or raise
        if report.truncated_tail:                # repair the torn tail
            with open(self.path, "r+b") as f:
                f.truncate(report.good_bytes)
                f.flush()
                if self._fsync:
                    os.fsync(f.fileno())
        self._seq = len(rows)
        self._retries = retries
        self._backoff_s = backoff_s
        self._halt_error: JournalWriteError | None = None
        self._fh = open(self.path, "ab")
        _OPEN_JOURNALS.add(self.path)

    @property
    def next_seq(self) -> int:
        return self._seq

    def append(self, row: dict) -> int:
        """Atomically append one durable row; returns its seq.
        Raises JournalWriteError after bounded retries — NEVER drops."""

        if self._fh is None:
            raise JournalWriteError("journal is closed")
        if self._halt_error is not None:
            raise self._halt_error
        line = (json.dumps(
            {"seq": self._seq, "crc": _crc(self._seq, _canonical(row)),
             "row": row}) + "\n").encode("ascii")
        last_err = None
        for attempt in range(self._retries + 1):
            offset = None
            try:
                offset = self._fh.tell()
                written = self._fh.write(line)
                if written != len(line):
                    raise OSError("short durable journal write")
                self._fh.flush()
                if self._fsync:
                    os.fsync(self._fh.fileno())
                self._seq += 1
                return self._seq - 1
            except OSError as e:
                last_err = e
                if offset is not None:
                    rollback_error = None
                    for _rollback_attempt in range(2):
                        try:
                            # seek() flushes any buffered partial write before
                            # the durable truncate boundary.
                            self._fh.seek(offset)
                            self._fh.truncate()
                            self._fh.flush()
                            if self._fsync:
                                os.fsync(self._fh.fileno())
                            self._fh.seek(0, os.SEEK_END)
                            if self._fh.tell() != offset:
                                raise OSError(
                                    "journal rollback size verification failed")
                        except OSError as rollback:
                            rollback_error = rollback
                            continue
                        rollback_error = None
                        break
                    if rollback_error is not None:
                        halt = JournalWriteError(
                            "durable append rollback failed; journal is "
                            f"poisoned: {self.path}; append error: "
                            f"{type(e).__name__}: {e}")
                        self._halt_error = halt
                        raise halt from rollback_error
                if attempt < self._retries and self._backoff_s > 0:
                    time.sleep(self._backoff_s)
        raise JournalWriteError(
            f"durable append failed after {self._retries + 1} attempts: "
            f"{self.path}") from last_err

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                if self._fsync:
                    os.fsync(self._fh.fileno())
            finally:
                self._fh.close()
                self._fh = None
                _OPEN_JOURNALS.discard(self.path)

    def __enter__(self) -> "DurableJournal":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def refuse_existing(path, what: str = "learned artifact") -> Path:
    """S18 item 4 (D22 R3a follow-through): learned artifacts and
    their sidecars are IMMUTABLE once written — a writer about to
    save must call this and version the path when it raises."""
    p = Path(path)
    if p.exists():
        raise JournalWriteError(
            f"{p} exists — {what} writes are immutable; bump the "
            f"artifact version, never overwrite")
    return p


def write_gate_report(base_path, report: dict) -> Path:
    """I12 versioned gate write (audit round 2 item 4, D22 R3b):
    gate artifacts are NEVER overwritten. The full report goes to
    <stem>-r<N><suffix> — N from the report's own "revision" field
    (refusing if that exact file exists), else the next free
    integer — and <base_path> is rewritten as a small LATEST-POINTER
    {latest, sha256, revision, date}. Returns the versioned path.
    Historical *-gates.json artifacts on disk are untouched until
    their writer next runs."""
    import hashlib
    import time as _time

    base = Path(base_path)
    stem, suffix = base.stem, base.suffix
    rev = report.get("revision")
    if rev is not None:
        vpath = base.with_name(f"{stem}-r{int(rev)}{suffix}")
        if vpath.exists():
            raise JournalWriteError(
                f"{vpath.name} exists — gate artifacts are "
                f"immutable; bump the revision")
    else:
        rev = 1
        if base.exists():
            # a base that is already a latest-pointer records the
            # highest minted revision — auto-numbering restarts
            # AFTER it (S18: the r1-collision hazard; archived
            # descriptive names never occupy <stem>-r<N> slots)
            try:
                prior = json.loads(base.read_text(encoding="utf-8"))
                if "latest" in prior and "revision" in prior:
                    rev = int(prior["revision"]) + 1
            except (ValueError, OSError):
                pass
        while base.with_name(f"{stem}-r{rev}{suffix}").exists():
            rev += 1
        vpath = base.with_name(f"{stem}-r{rev}{suffix}")
        report = dict(report, revision=rev)
    body = json.dumps(report, indent=1)
    # newline="" — the recorded sha256 is over these exact bytes;
    # Windows text-mode CRLF translation would silently break the
    # pointer hash (caught by i12stamp.resolve_gate, S18)
    with open(vpath, "w", newline="") as f:
        f.write(body)
    pointer = {
        "artifact": "latest-pointer (I12: gate reports are "
                    "versioned files, never overwritten)",
        "latest": vpath.name,
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "revision": int(report["revision"]),
        "date": _time.strftime("%Y-%m-%d"),
    }
    with open(base, "w", newline="") as f:
        json.dump(pointer, f, indent=1)
    return vpath
