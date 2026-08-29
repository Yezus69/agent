"""Durable, append-only court record for AUTODIDACT decisions and evidence.

The unkeyed hash chain detects accidental corruption, deletion in the middle,
and reordering.  It is not an authenticity mechanism against a malicious file
owner who can rewrite the database and recompute the whole chain.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable, Literal

from pydantic import BeforeValidator, Field, StringConstraints

from autodidact.contracts import Alarm, ContractModel, GoalSpec, Verdict

from ._sqlite import SQLiteStore

LedgerKind = Literal[
    "goal",
    "verdict",
    "alarm",
    "audit",
    "seed_session",
    "config_hash",
]
LEDGER_KINDS: tuple[LedgerKind, ...] = (
    "goal",
    "verdict",
    "alarm",
    "audit",
    "seed_session",
    "config_hash",
)
GENESIS_HASH = "0" * 64
SCHEMA_VERSION = "1"

NonBlankStr = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
OpaqueStr = Annotated[
    str,
    StringConstraints(min_length=1, pattern=r"^\S(?:.*\S)?$"),
]
Sha256 = Annotated[
    str,
    StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$"),
]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]


def _tuple_from_list(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


class EvidenceRef(ContractModel):
    """A content-addressed artifact supporting an audit or seed-session claim."""

    uri: OpaqueStr
    sha256: Sha256
    note: NonBlankStr
    t_ms: NonNegativeInt | None = None


class AuditRecord(ContractModel):
    """A human-readable audit finding tied to immutable evidence."""

    audit_id: OpaqueStr
    subject_id: OpaqueStr
    auditor: OpaqueStr
    finding: NonBlankStr
    evidence: Annotated[
        tuple[EvidenceRef, ...],
        Field(min_length=1),
        BeforeValidator(_tuple_from_list),
    ]


class SeedSessionRecord(ContractModel):
    """One internally generated teaching session and the clips proving it ran."""

    session_id: OpaqueStr
    episode_ids: Annotated[
        tuple[OpaqueStr, ...],
        Field(min_length=1),
        BeforeValidator(_tuple_from_list),
    ]
    goal_ids: Annotated[tuple[OpaqueStr, ...], BeforeValidator(_tuple_from_list)] = ()
    summary: NonBlankStr
    evidence: Annotated[
        tuple[EvidenceRef, ...],
        Field(min_length=1),
        BeforeValidator(_tuple_from_list),
    ]


class ConfigHashRecord(ContractModel):
    """The exact configuration identity used for a run or process."""

    config_id: OpaqueStr
    config_ref: OpaqueStr
    config_hash: Sha256


LedgerPayload = (
    GoalSpec | Verdict | Alarm | AuditRecord | SeedSessionRecord | ConfigHashRecord
)


@dataclass(frozen=True)
class LedgerRecord:
    """A validated ledger row, including its hash-chain envelope."""

    sequence: int
    event_id: str
    kind: LedgerKind
    recorded_at: str
    payload: LedgerPayload
    previous_hash: str
    record_hash: str


@dataclass(frozen=True)
class LedgerVerification:
    record_count: int
    head_hash: str


class LedgerError(RuntimeError):
    """Base class for ledger-specific failures."""


class LedgerConflictError(LedgerError):
    """An event id was reused with different content."""


class LedgerIntegrityError(LedgerError):
    """The SQLite file or cryptographic event chain is inconsistent."""


def _canonical_json(model: ContractModel) -> str:
    return json.dumps(
        model.model_dump(mode="json"),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _require_ledger_kind(kind: str) -> LedgerKind:
    if kind not in LEDGER_KINDS:
        raise ValueError(f"unsupported ledger kind: {kind!r}")
    return kind  # type: ignore[return-value]


def _require_opaque(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} must be a non-empty string without edge whitespace")
    return value


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("ledger clock must return a timezone-aware datetime")
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _record_hash(
    *,
    sequence: int,
    event_id: str,
    kind: LedgerKind,
    recorded_at: str,
    payload_json: str,
    previous_hash: str,
) -> str:
    envelope = json.dumps(
        {
            "event_id": event_id,
            "kind": kind,
            "payload_json": payload_json,
            "previous_hash": previous_hash,
            "recorded_at": recorded_at,
            "sequence": sequence,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(envelope.encode("utf-8")).hexdigest()


def _decode_payload(kind: LedgerKind, payload_json: str) -> LedgerPayload:
    if kind == "goal":
        return GoalSpec.model_validate_json(payload_json)
    if kind == "verdict":
        return Verdict.model_validate_json(payload_json)
    if kind == "alarm":
        return Alarm.model_validate_json(payload_json)
    if kind == "audit":
        return AuditRecord.model_validate_json(payload_json)
    if kind == "seed_session":
        return SeedSessionRecord.model_validate_json(payload_json)
    return ConfigHashRecord.model_validate_json(payload_json)


class Ledger(SQLiteStore):
    """Append and verify typed, immutable evidence records.

    Event ids are idempotency keys.  Repeating an append with the same id and
    payload returns the original row; reusing the id for different content is a
    hard conflict.  SQLite ``BEGIN IMMEDIATE`` serializes the hash-chain head
    across independent processes.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._clock = clock if clock is not None else lambda: datetime.now(timezone.utc)
        super().__init__(database_path, timeout_s=timeout_s)
        try:
            self._initialize_schema()
        except BaseException:
            self.close()
            raise

    def _initialize_schema(self) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS ledger_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS ledger_records (
                sequence INTEGER PRIMARY KEY,
                event_id TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL CHECK (
                    kind IN (
                        'goal', 'verdict', 'alarm', 'audit',
                        'seed_session', 'config_hash'
                    )
                ),
                recorded_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                previous_hash TEXT NOT NULL CHECK (length(previous_hash) = 64),
                record_hash TEXT NOT NULL UNIQUE CHECK (length(record_hash) = 64),
                CHECK (sequence > 0),
                CHECK (typeof(sequence) = 'integer')
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS ledger_records_kind_sequence
            ON ledger_records(kind, sequence)
            """,
            """
            CREATE TRIGGER IF NOT EXISTS ledger_records_no_update
            BEFORE UPDATE ON ledger_records
            BEGIN
                SELECT RAISE(ABORT, 'ledger_records is append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS ledger_records_no_delete
            BEFORE DELETE ON ledger_records
            BEGIN
                SELECT RAISE(ABORT, 'ledger_records is append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS ledger_records_identity_guard
            BEFORE INSERT ON ledger_records
            WHEN EXISTS (
                SELECT 1 FROM ledger_records
                WHERE sequence = NEW.sequence
                   OR event_id = NEW.event_id
                   OR record_hash = NEW.record_hash
            )
            BEGIN
                SELECT RAISE(ABORT, 'ledger record identity already exists');
            END
            """,
            f"""
            CREATE TRIGGER IF NOT EXISTS ledger_records_chain_guard
            BEFORE INSERT ON ledger_records
            WHEN NEW.sequence != coalesce(
                    (SELECT sequence + 1 FROM ledger_records
                     ORDER BY sequence DESC LIMIT 1),
                    1
                 )
              OR NEW.previous_hash != coalesce(
                    (SELECT record_hash FROM ledger_records
                     ORDER BY sequence DESC LIMIT 1),
                    '{GENESIS_HASH}'
                 )
            BEGIN
                SELECT RAISE(ABORT, 'ledger insert does not extend the current head');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS ledger_metadata_no_update
            BEFORE UPDATE ON ledger_metadata
            BEGIN
                SELECT RAISE(ABORT, 'ledger metadata is immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS ledger_metadata_no_delete
            BEFORE DELETE ON ledger_metadata
            BEGIN
                SELECT RAISE(ABORT, 'ledger metadata is immutable');
            END
            """,
        )
        with self._transaction() as connection:
            for statement in statements:
                connection.execute(statement)
            version_row = connection.execute(
                "SELECT value FROM ledger_metadata WHERE key = ?", ("schema_version",)
            ).fetchone()
            if version_row is None:
                connection.execute(
                    "INSERT INTO ledger_metadata(key, value) VALUES (?, ?)",
                    ("schema_version", SCHEMA_VERSION),
                )
                actual_version = SCHEMA_VERSION
            else:
                actual_version = version_row[0]
            if actual_version != SCHEMA_VERSION:
                raise LedgerIntegrityError(
                    f"unsupported ledger schema version {actual_version!r}"
                )

    def append_goal(
        self, goal: GoalSpec, *, event_id: str | None = None
    ) -> LedgerRecord:
        return self._append("goal", event_id or f"goal:{goal.goal_id}", goal)

    def append_verdict(
        self, verdict: Verdict, *, event_id: str | None = None
    ) -> LedgerRecord:
        # Hashing the canonical payload avoids delimiter ambiguities because
        # contract identifiers are intentionally opaque strings.
        stable_id = (
            "verdict:"
            + hashlib.sha256(_canonical_json(verdict).encode("utf-8")).hexdigest()
        )
        return self._append("verdict", event_id or stable_id, verdict)

    def append_alarm(
        self, alarm: Alarm, *, event_id: str | None = None
    ) -> LedgerRecord:
        return self._append("alarm", event_id or f"alarm:{alarm.alarm_id}", alarm)

    def append_audit(
        self, audit: AuditRecord, *, event_id: str | None = None
    ) -> LedgerRecord:
        return self._append("audit", event_id or f"audit:{audit.audit_id}", audit)

    def append_seed_session(
        self, session: SeedSessionRecord, *, event_id: str | None = None
    ) -> LedgerRecord:
        return self._append(
            "seed_session", event_id or f"seed_session:{session.session_id}", session
        )

    def append_config_hash(
        self, config: ConfigHashRecord, *, event_id: str | None = None
    ) -> LedgerRecord:
        stable_id = f"config_hash:{config.config_id}:{config.config_hash}"
        return self._append("config_hash", event_id or stable_id, config)

    def _append(
        self, kind: LedgerKind, event_id: str, payload: ContractModel
    ) -> LedgerRecord:
        _require_opaque(event_id, "event_id")
        payload_json = _canonical_json(payload)

        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM ledger_records WHERE event_id = ?", (event_id,)
            ).fetchone()
            if existing is not None:
                if (
                    existing["kind"] == kind
                    and existing["payload_json"] == payload_json
                ):
                    return self._row_to_record(existing)
                raise LedgerConflictError(
                    f"event id {event_id!r} already names different ledger content"
                )

            head = connection.execute(
                """
                SELECT sequence, record_hash
                FROM ledger_records
                ORDER BY sequence DESC
                LIMIT 1
                """
            ).fetchone()
            sequence = 1 if head is None else int(head["sequence"]) + 1
            previous_hash = GENESIS_HASH if head is None else str(head["record_hash"])
            recorded_at = _format_timestamp(self._clock())
            record_hash = _record_hash(
                sequence=sequence,
                event_id=event_id,
                kind=kind,
                recorded_at=recorded_at,
                payload_json=payload_json,
                previous_hash=previous_hash,
            )
            connection.execute(
                """
                INSERT INTO ledger_records(
                    sequence, event_id, kind, recorded_at, payload_json,
                    previous_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sequence,
                    event_id,
                    kind,
                    recorded_at,
                    payload_json,
                    previous_hash,
                    record_hash,
                ),
            )
            row = connection.execute(
                "SELECT * FROM ledger_records WHERE sequence = ?", (sequence,)
            ).fetchone()
            assert row is not None
            return self._row_to_record(row)

    def get(self, event_id: str) -> LedgerRecord | None:
        _require_opaque(event_id, "event_id")
        with self._lock:
            row = self._execute(
                "SELECT * FROM ledger_records WHERE event_id = ?", (event_id,)
            ).fetchone()
        return None if row is None else self._row_to_record(row)

    def records(
        self,
        *,
        kind: LedgerKind | None = None,
        after_sequence: int = 0,
        limit: int | None = None,
    ) -> tuple[LedgerRecord, ...]:
        if (
            isinstance(after_sequence, bool)
            or not isinstance(after_sequence, int)
            or after_sequence < 0
        ):
            raise ValueError("after_sequence must be a non-negative integer")
        if kind is not None:
            _require_ledger_kind(kind)
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise ValueError("limit must be a positive integer")

        clauses = ["sequence > ?"]
        parameters: list[object] = [after_sequence]
        if kind is not None:
            clauses.append("kind = ?")
            parameters.append(kind)
        statement = (
            "SELECT * FROM ledger_records WHERE "
            + " AND ".join(clauses)
            + " ORDER BY sequence"
        )
        if limit is not None:
            statement += " LIMIT ?"
            parameters.append(limit)
        with self._lock:
            rows = self._execute(statement, tuple(parameters)).fetchall()
        return tuple(self._row_to_record(row) for row in rows)

    def verify_integrity(self) -> LedgerVerification:
        try:
            with self._read_transaction() as connection:
                self._check_sqlite_integrity(connection)
                rows = connection.execute(
                    "SELECT * FROM ledger_records ORDER BY sequence"
                ).fetchall()

                previous_hash = GENESIS_HASH
                for expected_sequence, row in enumerate(rows, start=1):
                    if int(row["sequence"]) != expected_sequence:
                        raise LedgerIntegrityError(
                            f"ledger sequence gap at row {expected_sequence}"
                        )
                    if row["previous_hash"] != previous_hash:
                        raise LedgerIntegrityError(
                            f"broken previous hash at sequence {expected_sequence}"
                        )
                    record = self._row_to_record(row)
                    previous_hash = record.record_hash
        except RuntimeError as exc:
            if isinstance(exc, LedgerIntegrityError):
                raise
            raise LedgerIntegrityError(str(exc)) from exc
        return LedgerVerification(len(rows), previous_hash)

    @staticmethod
    def _row_to_record(row: object) -> LedgerRecord:
        # sqlite3.Row is intentionally accessed by key; keeping this converter
        # centralized means every read validates both contract and hash.
        kind = _require_ledger_kind(row["kind"])  # type: ignore[index]
        sequence = int(row["sequence"])  # type: ignore[index]
        event_id = str(row["event_id"])  # type: ignore[index]
        recorded_at = str(row["recorded_at"])  # type: ignore[index]
        payload_json = str(row["payload_json"])  # type: ignore[index]
        previous_hash = str(row["previous_hash"])  # type: ignore[index]
        stored_hash = str(row["record_hash"])  # type: ignore[index]
        try:
            datetime.fromisoformat(recorded_at.replace("Z", "+00:00"))
            payload = _decode_payload(kind, payload_json)
        except (ValueError, TypeError) as exc:
            raise LedgerIntegrityError(
                f"invalid ledger payload at sequence {sequence}"
            ) from exc
        if _canonical_json(payload) != payload_json:
            raise LedgerIntegrityError(f"non-canonical payload at sequence {sequence}")
        calculated_hash = _record_hash(
            sequence=sequence,
            event_id=event_id,
            kind=kind,
            recorded_at=recorded_at,
            payload_json=payload_json,
            previous_hash=previous_hash,
        )
        if calculated_hash != stored_hash:
            raise LedgerIntegrityError(f"record hash mismatch at sequence {sequence}")
        return LedgerRecord(
            sequence=sequence,
            event_id=event_id,
            kind=kind,
            recorded_at=recorded_at,
            payload=payload,
            previous_hash=previous_hash,
            record_hash=stored_hash,
        )


__all__ = [
    "AuditRecord",
    "ConfigHashRecord",
    "EvidenceRef",
    "Ledger",
    "LedgerConflictError",
    "LedgerError",
    "LedgerIntegrityError",
    "LedgerKind",
    "LedgerRecord",
    "LedgerVerification",
    "SeedSessionRecord",
]
