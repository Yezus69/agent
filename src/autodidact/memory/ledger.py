"""Durable, append-only court record for AUTODIDACT decisions and evidence.

The unkeyed hash chain detects accidental corruption, deletion in the middle,
and reordering.  It is not an authenticity mechanism against a malicious file
owner who can rewrite the database and recompute the whole chain.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable, Literal

from pydantic import BeforeValidator, Field, StringConstraints, model_validator

from autodidact.contracts import Alarm, ContractModel, EpisodeMeta, GoalSpec, Verdict

from ._sqlite import SQLiteStore

LedgerKind = Literal[
    "goal",
    "verdict",
    "alarm",
    "audit",
    "seed_session",
    "config_hash",
    "anchor",
]
LEDGER_KINDS: tuple[LedgerKind, ...] = (
    "goal",
    "verdict",
    "alarm",
    "audit",
    "seed_session",
    "config_hash",
    "anchor",
)
GENESIS_HASH = "0" * 64
SCHEMA_VERSION = "2"
LEGACY_SCHEMA_VERSION = "1"

_METADATA_TABLE_SQL = """
CREATE TABLE ledger_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID
"""


def _record_table_sql(*, include_anchor: bool) -> str:
    kinds = """'goal', 'verdict', 'alarm', 'audit',
                'seed_session', 'config_hash'"""
    if include_anchor:
        kinds += ", 'anchor'"
    return f"""
CREATE TABLE ledger_records (
    sequence INTEGER PRIMARY KEY,
    event_id TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (
        kind IN (
            {kinds}
        )
    ),
    recorded_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    previous_hash TEXT NOT NULL CHECK (length(previous_hash) = 64),
    record_hash TEXT NOT NULL UNIQUE CHECK (length(record_hash) = 64),
    CHECK (sequence > 0),
    CHECK (typeof(sequence) = 'integer')
)
"""


_SCHEMA_GUARD_SQL = (
    """
    CREATE INDEX ledger_records_kind_sequence
    ON ledger_records(kind, sequence)
    """,
    """
    CREATE TRIGGER ledger_records_no_update
    BEFORE UPDATE ON ledger_records
    BEGIN
        SELECT RAISE(ABORT, 'ledger_records is append-only');
    END
    """,
    """
    CREATE TRIGGER ledger_records_no_delete
    BEFORE DELETE ON ledger_records
    BEGIN
        SELECT RAISE(ABORT, 'ledger_records is append-only');
    END
    """,
    """
    CREATE TRIGGER ledger_records_identity_guard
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
    CREATE TRIGGER ledger_records_chain_guard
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
    CREATE TRIGGER ledger_metadata_no_update
    BEFORE UPDATE ON ledger_metadata
    BEGIN
        SELECT RAISE(ABORT, 'ledger metadata is immutable');
    END
    """,
    """
    CREATE TRIGGER ledger_metadata_no_delete
    BEFORE DELETE ON ledger_metadata
    BEGIN
        SELECT RAISE(ABORT, 'ledger metadata is immutable');
    END
    """,
)

_REQUIRED_SCHEMA_OBJECT_NAMES = frozenset(
    {
        "ledger_metadata",
        "ledger_records",
        "ledger_records_kind_sequence",
        "ledger_records_no_update",
        "ledger_records_no_delete",
        "ledger_records_identity_guard",
        "ledger_records_chain_guard",
        "ledger_metadata_no_update",
        "ledger_metadata_no_delete",
    }
)

NonBlankStr = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
OpaqueStr = Annotated[
    str,
    StringConstraints(min_length=1, pattern=r"^\S(?:.*\S)?$"),
]
Sha256 = Annotated[
    str,
    StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$"),
]
Sha256Hex = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{64}$"),
]
AnchorId = Annotated[
    str,
    StringConstraints(pattern=r"^anchor_[0-9a-f]{64}$"),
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


AnchorOrigin = Literal["power_on", "earned_anchor"]


class AnchorRecord(ContractModel):
    """One runtime-earned state admitted to the frontier archive.

    The opaque state itself stays behind the device boundary.  This record
    binds its content-addressed manifest to the exact internally generated
    episode that first reached the place.  A state resumed from another anchor
    must name that parent; an episode reached from power-on must not smuggle in
    a save-slot origin.
    """

    anchor_id: AnchorId
    lineage_id: OpaqueStr
    run_id: OpaqueStr
    place_node: OpaqueStr
    episode: EpisodeMeta
    origin: AnchorOrigin
    parent_anchor_id: AnchorId | None = None
    parent_manifest_sha256: Sha256Hex | None = None
    parent_state_sha256: Sha256Hex | None = None
    observed_t_game_ms: NonNegativeInt
    manifest_ref: OpaqueStr
    manifest_sha256: Sha256Hex
    state_sha256: Sha256Hex

    @model_validator(mode="after")
    def internally_reached_lineage(self) -> "AnchorRecord":
        if self.episode.adapter != "sm64":
            raise ValueError("anchor episodes must use the SM64 adapter")
        if self.episode.source not in {"actor", "director_seed", "hint_biased"}:
            raise ValueError("only runtime training episodes can mint anchors")
        parent_fields = (
            self.parent_anchor_id,
            self.parent_manifest_sha256,
            self.parent_state_sha256,
        )
        if self.origin == "power_on":
            if any(value is not None for value in parent_fields):
                raise ValueError("power-on anchors cannot name parent anchor evidence")
            if self.episode.save_slot_origin is not None:
                raise ValueError("power-on anchors cannot originate from a save slot")
        else:
            if any(value is None for value in parent_fields):
                raise ValueError(
                    "earned-anchor lineage requires complete parent anchor evidence"
                )
            if self.episode.save_slot_origin != self.parent_anchor_id:
                raise ValueError(
                    "earned-anchor lineage must match EpisodeMeta.save_slot_origin"
                )
            if self.anchor_id == self.parent_anchor_id:
                raise ValueError("an anchor cannot name itself as its parent")
        return self


LedgerPayload = (
    GoalSpec
    | Verdict
    | Alarm
    | AuditRecord
    | SeedSessionRecord
    | ConfigHashRecord
    | AnchorRecord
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


class LedgerAnchorLineageError(LedgerError, ValueError):
    """An anchor event does not descend from evidence already in the ledger."""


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
    if kind == "config_hash":
        return ConfigHashRecord.model_validate_json(payload_json)
    return AnchorRecord.model_validate_json(payload_json)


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
        # Records are immutable per sequence - the append-only SQL triggers
        # forbid UPDATE/DELETE - so parsed records cache permanently by
        # sequence. Re-decoding and re-hashing every record on every
        # records() call made boot reconciliation O(anchors x records).
        self._record_cache: dict[int, LedgerRecord] = {}
        super().__init__(database_path, timeout_s=timeout_s)
        try:
            self._initialize_schema()
        except BaseException:
            self.close()
            raise

    def _initialize_schema(self) -> None:
        with self._transaction() as connection:
            existing_names = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            if not existing_names:
                self._create_fresh_schema(connection)
                self._assert_schema(connection, version=SCHEMA_VERSION)
                return

            if "ledger_metadata" not in existing_names:
                raise LedgerIntegrityError(
                    "partial ledger schema is missing ledger_metadata"
                )
            self._assert_schema_object(
                connection,
                object_type="table",
                name="ledger_metadata",
                expected_sql=_METADATA_TABLE_SQL,
            )
            version_row = connection.execute(
                "SELECT value FROM ledger_metadata WHERE key = ?", ("schema_version",)
            ).fetchone()
            if version_row is None:
                raise LedgerIntegrityError(
                    "existing ledger metadata is missing schema_version"
                )
            actual_version = str(version_row[0])
            if actual_version == LEGACY_SCHEMA_VERSION:
                self._migrate_v1_to_v2(connection)
            elif actual_version == SCHEMA_VERSION:
                self._assert_schema(connection, version=SCHEMA_VERSION)
            else:
                raise LedgerIntegrityError(
                    f"unsupported ledger schema version {actual_version!r}"
                )

    @classmethod
    def _create_fresh_schema(cls, connection: sqlite3.Connection) -> None:
        connection.execute(_METADATA_TABLE_SQL)
        cls._create_record_table(connection)
        connection.execute(
            "INSERT INTO ledger_metadata(key, value) VALUES (?, ?)",
            ("schema_version", SCHEMA_VERSION),
        )
        cls._create_schema_guards(connection)

    @staticmethod
    def _create_record_table(connection: sqlite3.Connection) -> None:
        connection.execute(_record_table_sql(include_anchor=True))

    @classmethod
    def _assert_schema(
        cls,
        connection: sqlite3.Connection,
        *,
        version: str,
    ) -> None:
        if version not in {LEGACY_SCHEMA_VERSION, SCHEMA_VERSION}:
            raise ValueError(f"cannot validate unsupported schema version {version!r}")
        expected_objects = {
            "ledger_metadata": ("table", _METADATA_TABLE_SQL),
            "ledger_records": (
                "table",
                _record_table_sql(include_anchor=version == SCHEMA_VERSION),
            ),
        }
        for statement in _SCHEMA_GUARD_SQL:
            object_type, name = cls._schema_statement_identity(statement)
            expected_objects[name] = (object_type, statement)

        for name, (object_type, expected_sql) in expected_objects.items():
            cls._assert_schema_object(
                connection,
                object_type=object_type,
                name=name,
                expected_sql=expected_sql,
            )

        actual_names = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        if actual_names != _REQUIRED_SCHEMA_OBJECT_NAMES:
            missing = sorted(_REQUIRED_SCHEMA_OBJECT_NAMES - actual_names)
            unexpected = sorted(actual_names - _REQUIRED_SCHEMA_OBJECT_NAMES)
            detail = []
            if missing:
                detail.append(f"missing {missing!r}")
            if unexpected:
                detail.append(f"unexpected {unexpected!r}")
            raise LedgerIntegrityError(
                "ledger schema object set is invalid: " + ", ".join(detail)
            )

    @staticmethod
    def _schema_statement_identity(statement: str) -> tuple[str, str]:
        words = statement.split()
        object_type = words[1].lower()
        name = words[2]
        if object_type not in {"index", "trigger"}:
            raise AssertionError(f"unexpected schema guard type {object_type!r}")
        return object_type, name

    @classmethod
    def _assert_schema_object(
        cls,
        connection: sqlite3.Connection,
        *,
        object_type: str,
        name: str,
        expected_sql: str,
    ) -> None:
        row = connection.execute(
            "SELECT type, sql FROM sqlite_master WHERE name = ?", (name,)
        ).fetchone()
        if row is None:
            raise LedgerIntegrityError(
                f"ledger schema is missing required {object_type} {name!r}"
            )
        if str(row[0]) != object_type:
            raise LedgerIntegrityError(
                f"ledger schema object {name!r} has type {row[0]!r}, "
                f"expected {object_type!r}"
            )
        actual_sql = row[1]
        if not isinstance(actual_sql, str) or cls._normalized_schema_sql(
            actual_sql
        ) != cls._normalized_schema_sql(expected_sql):
            raise LedgerIntegrityError(
                f"ledger schema object {name!r} has an unexpected definition"
            )

    @staticmethod
    def _normalized_schema_sql(statement: str) -> str:
        normalized = " ".join(statement.split()).casefold()
        return normalized.replace(" if not exists ", " ")

    @staticmethod
    def _drop_schema_guards(connection: sqlite3.Connection) -> None:
        for name in (
            "ledger_records_no_update",
            "ledger_records_no_delete",
            "ledger_records_identity_guard",
            "ledger_records_chain_guard",
            "ledger_metadata_no_update",
            "ledger_metadata_no_delete",
        ):
            connection.execute(f"DROP TRIGGER IF EXISTS {name}")
        connection.execute("DROP INDEX IF EXISTS ledger_records_kind_sequence")

    @classmethod
    def _migrate_v1_to_v2(cls, connection: sqlite3.Connection) -> None:
        """Add the anchor kind without rewriting any hash-chain envelopes."""

        stale = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            ("ledger_records_v1",),
        ).fetchone()
        if stale is not None:
            raise LedgerIntegrityError("incomplete ledger v1 migration is present")
        cls._assert_schema(connection, version=LEGACY_SCHEMA_VERSION)
        legacy_rows = connection.execute(
            "SELECT * FROM ledger_records ORDER BY sequence"
        ).fetchall()
        cls._validate_chain(legacy_rows)
        cls._drop_schema_guards(connection)
        connection.execute("ALTER TABLE ledger_records RENAME TO ledger_records_v1")
        cls._create_record_table(connection)
        connection.execute(
            """
            INSERT INTO ledger_records(
                sequence, event_id, kind, recorded_at, payload_json,
                previous_hash, record_hash
            )
            SELECT sequence, event_id, kind, recorded_at, payload_json,
                   previous_hash, record_hash
            FROM ledger_records_v1
            ORDER BY sequence
            """
        )
        connection.execute("DROP TABLE ledger_records_v1")
        connection.execute(
            "UPDATE ledger_metadata SET value = ? WHERE key = ?",
            (SCHEMA_VERSION, "schema_version"),
        )
        cls._create_schema_guards(connection)
        cls._assert_schema(connection, version=SCHEMA_VERSION)

    @staticmethod
    def _create_schema_guards(connection: sqlite3.Connection) -> None:
        for statement in _SCHEMA_GUARD_SQL:
            connection.execute(statement)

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

    def append_anchor(
        self, anchor: AnchorRecord, *, event_id: str | None = None
    ) -> LedgerRecord:
        return self._append(
            "anchor",
            event_id or f"anchor:{anchor.anchor_id}",
            anchor,
            before_insert=lambda connection: self._validate_new_anchor(
                connection,
                anchor,
            ),
        )

    def _append(
        self,
        kind: LedgerKind,
        event_id: str,
        payload: ContractModel,
        *,
        before_insert: Callable[[sqlite3.Connection], None] | None = None,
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

            if before_insert is not None:
                before_insert(connection)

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
            return self._cached_record(row)

    @classmethod
    def _validate_new_anchor(
        cls,
        connection: sqlite3.Connection,
        anchor: AnchorRecord,
    ) -> None:
        rows = connection.execute(
            "SELECT * FROM ledger_records WHERE kind = 'anchor' ORDER BY sequence"
        ).fetchall()
        existing: dict[str, AnchorRecord] = {}
        for row in rows:
            record = cls._row_to_record(row)
            if not isinstance(record.payload, AnchorRecord):
                raise LedgerIntegrityError("anchor ledger row has the wrong payload")
            stored = record.payload
            if stored.anchor_id in existing:
                raise LedgerIntegrityError(
                    f"duplicate anchor identity {stored.anchor_id!r} in ledger"
                )
            existing[stored.anchor_id] = stored

        if anchor.anchor_id in existing:
            raise LedgerConflictError(
                f"anchor identity {anchor.anchor_id!r} already has a ledger event"
            )
        cls._validate_anchor_parent(
            anchor,
            existing,
            error_type=LedgerAnchorLineageError,
        )

    @staticmethod
    def _validate_anchor_parent(
        anchor: AnchorRecord,
        existing: dict[str, AnchorRecord],
        *,
        error_type: type[LedgerError],
    ) -> None:
        if anchor.origin == "power_on":
            return
        parent_id = anchor.parent_anchor_id
        assert parent_id is not None
        parent = existing.get(parent_id)
        if parent is None:
            raise error_type(
                f"parent anchor {parent_id!r} is not recorded before its child"
            )
        if (
            anchor.parent_manifest_sha256 != parent.manifest_sha256
            or anchor.parent_state_sha256 != parent.state_sha256
        ):
            raise error_type(
                f"parent anchor evidence for {parent_id!r} does not match the ledger"
            )

    def get(self, event_id: str) -> LedgerRecord | None:
        _require_opaque(event_id, "event_id")
        with self._lock:
            row = self._execute(
                "SELECT * FROM ledger_records WHERE event_id = ?", (event_id,)
            ).fetchone()
        return None if row is None else self._cached_record(row)

    def _cached_record(self, row: object) -> LedgerRecord:
        sequence = int(row["sequence"])  # type: ignore[index]
        cached = self._record_cache.get(sequence)
        if cached is not None:
            return cached
        record = self._row_to_record(row)
        self._record_cache[sequence] = record
        return record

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
        return tuple(self._cached_record(row) for row in rows)

    def verify_integrity(self) -> LedgerVerification:
        try:
            with self._read_transaction() as connection:
                self._check_sqlite_integrity(connection)
                rows = connection.execute(
                    "SELECT * FROM ledger_records ORDER BY sequence"
                ).fetchall()
                head_hash = self._validate_chain(rows)
        except RuntimeError as exc:
            if isinstance(exc, LedgerIntegrityError):
                raise
            raise LedgerIntegrityError(str(exc)) from exc
        return LedgerVerification(len(rows), head_hash)

    @classmethod
    def _validate_chain(cls, rows: Sequence[sqlite3.Row]) -> str:
        previous_hash = GENESIS_HASH
        anchors: dict[str, AnchorRecord] = {}
        for expected_sequence, row in enumerate(rows, start=1):
            if int(row["sequence"]) != expected_sequence:
                raise LedgerIntegrityError(
                    f"ledger sequence gap at row {expected_sequence}"
                )
            if row["previous_hash"] != previous_hash:
                raise LedgerIntegrityError(
                    f"broken previous hash at sequence {expected_sequence}"
                )
            record = cls._row_to_record(row)
            if isinstance(record.payload, AnchorRecord):
                anchor = record.payload
                if anchor.anchor_id in anchors:
                    raise LedgerIntegrityError(
                        f"duplicate anchor identity {anchor.anchor_id!r} in ledger"
                    )
                cls._validate_anchor_parent(
                    anchor,
                    anchors,
                    error_type=LedgerIntegrityError,
                )
                anchors[anchor.anchor_id] = anchor
            previous_hash = record.record_hash
        return previous_hash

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
    "AnchorOrigin",
    "AnchorRecord",
    "AuditRecord",
    "ConfigHashRecord",
    "EvidenceRef",
    "Ledger",
    "LedgerAnchorLineageError",
    "LedgerConflictError",
    "LedgerError",
    "LedgerIntegrityError",
    "LedgerKind",
    "LedgerRecord",
    "LedgerVerification",
    "SeedSessionRecord",
]
