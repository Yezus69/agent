"""Crash-durable storage for exact tripwire controller transitions."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import BinaryIO

from autodidact.contracts import Alarm
from autodidact.memory._sqlite import SQLiteStore

from .tripwires import (
    Tripwire,
    TripwireAction,
    TripwireCheckpoint,
    TripwireDecision,
    TripwireEvaluation,
    TripwireState,
)


SCHEMA_VERSION = "1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_METADATA_TABLE_SQL = """
CREATE TABLE tripwire_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID
"""

_CHECKPOINT_TABLE_SQL = """
CREATE TABLE tripwire_checkpoint (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    generation INTEGER NOT NULL CHECK (
        typeof(generation) = 'integer' AND generation >= 0
    ),
    state_json TEXT NOT NULL,
    state_sha256 TEXT NOT NULL CHECK (length(state_sha256) = 64),
    pending_json TEXT,
    pending_sha256 TEXT CHECK (
        pending_sha256 IS NULL OR length(pending_sha256) = 64
    ),
    CHECK ((pending_json IS NULL) = (pending_sha256 IS NULL))
)
"""

_SCHEMA_GUARD_SQL = (
    """
    CREATE TRIGGER tripwire_metadata_no_insert
    BEFORE INSERT ON tripwire_metadata
    BEGIN
        SELECT RAISE(ABORT, 'tripwire metadata is immutable');
    END
    """,
    """
    CREATE TRIGGER tripwire_metadata_no_update
    BEFORE UPDATE ON tripwire_metadata
    BEGIN
        SELECT RAISE(ABORT, 'tripwire metadata is immutable');
    END
    """,
    """
    CREATE TRIGGER tripwire_metadata_no_delete
    BEFORE DELETE ON tripwire_metadata
    BEGIN
        SELECT RAISE(ABORT, 'tripwire metadata is immutable');
    END
    """,
    """
    CREATE TRIGGER tripwire_checkpoint_no_insert
    BEFORE INSERT ON tripwire_checkpoint
    BEGIN
        SELECT RAISE(ABORT, 'tripwire checkpoint singleton already exists');
    END
    """,
    """
    CREATE TRIGGER tripwire_checkpoint_no_delete
    BEFORE DELETE ON tripwire_checkpoint
    BEGIN
        SELECT RAISE(ABORT, 'tripwire checkpoint cannot be deleted');
    END
    """,
)

_REQUIRED_SCHEMA_OBJECTS = frozenset(
    {
        "tripwire_metadata",
        "tripwire_checkpoint",
        "tripwire_metadata_no_insert",
        "tripwire_metadata_no_update",
        "tripwire_metadata_no_delete",
        "tripwire_checkpoint_no_insert",
        "tripwire_checkpoint_no_delete",
    }
)


class TripwireStateStoreError(RuntimeError):
    """Base class for persistent tripwire state failures."""


class TripwireStateStoreIntegrityError(TripwireStateStoreError):
    """The state database or its controller identity is inconsistent."""


class TripwireStateStoreConflictError(TripwireStateStoreError):
    """Another controller transition displaced the expected generation."""


class TripwireStateStoreBusyError(TripwireStateStoreError):
    """Another live controller owns this transition database."""


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise TripwireStateStoreIntegrityError(
            f"tripwire checkpoint is not canonical JSON: {error}"
        ) from error


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _state_payload(state: TripwireState) -> dict[str, object]:
    return {
        "active_keys": sorted(state.active_keys),
        "latency_breaches": state.latency_breaches,
        "occurrences": [list(item) for item in state.occurrences],
        "speed_x": state.speed_x,
    }


def _state_json(state: TripwireState) -> str:
    if not isinstance(state, TripwireState):
        raise TypeError("state must be TripwireState")
    return _canonical_json(_state_payload(state))


def _decode_state(payload: object) -> TripwireState:
    if not isinstance(payload, Mapping) or set(payload) != {
        "active_keys",
        "latency_breaches",
        "occurrences",
        "speed_x",
    }:
        raise TripwireStateStoreIntegrityError(
            "tripwire state has an invalid object shape"
        )
    active_keys = payload["active_keys"]
    occurrences = payload["occurrences"]
    if not isinstance(active_keys, list) or any(
        not isinstance(key, str) for key in active_keys
    ):
        raise TripwireStateStoreIntegrityError(
            "tripwire active_keys must be a string list"
        )
    if not isinstance(occurrences, list) or any(
        not isinstance(item, list) or len(item) != 2 for item in occurrences
    ):
        raise TripwireStateStoreIntegrityError(
            "tripwire occurrences must be key/count pairs"
        )
    try:
        return TripwireState(
            active_keys=frozenset(active_keys),
            occurrences=tuple((item[0], item[1]) for item in occurrences),
            latency_breaches=payload["latency_breaches"],
            speed_x=payload["speed_x"],
        )
    except (TypeError, ValueError) as error:
        raise TripwireStateStoreIntegrityError(
            f"invalid tripwire state: {error}"
        ) from error


def _load_state(raw: str) -> TripwireState:
    try:
        decoded = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as error:
        raise TripwireStateStoreIntegrityError(
            f"cannot decode tripwire state: {error}"
        ) from error
    state = _decode_state(decoded)
    if _state_json(state) != raw:
        raise TripwireStateStoreIntegrityError(
            "tripwire state is not in canonical form"
        )
    return state


def _decision_payload(decision: TripwireDecision) -> dict[str, object]:
    return {
        "action": decision.action.value,
        "alarm": (
            None if decision.alarm is None else decision.alarm.model_dump(mode="json")
        ),
        "new_speed_x": decision.new_speed_x,
        "subject": decision.subject,
        "tripwire": decision.tripwire.value,
    }


def _evaluation_payload(evaluation: TripwireEvaluation) -> dict[str, object]:
    return {
        "decisions": [_decision_payload(decision) for decision in evaluation.decisions],
        "state": _state_payload(evaluation.state),
    }


def _evaluation_json(evaluation: TripwireEvaluation) -> str:
    if not isinstance(evaluation, TripwireEvaluation):
        raise TypeError("evaluation must be TripwireEvaluation")
    return _canonical_json(_evaluation_payload(evaluation))


def _decode_decision(payload: object) -> TripwireDecision:
    if not isinstance(payload, Mapping) or set(payload) != {
        "action",
        "alarm",
        "new_speed_x",
        "subject",
        "tripwire",
    }:
        raise TripwireStateStoreIntegrityError(
            "tripwire decision has an invalid object shape"
        )
    try:
        alarm_payload = payload["alarm"]
        alarm = None if alarm_payload is None else Alarm.model_validate(alarm_payload)
        return TripwireDecision(
            tripwire=Tripwire(payload["tripwire"]),
            subject=payload["subject"],
            action=TripwireAction(payload["action"]),
            alarm=alarm,
            new_speed_x=payload["new_speed_x"],
        )
    except (TypeError, ValueError) as error:
        raise TripwireStateStoreIntegrityError(
            f"invalid tripwire decision: {error}"
        ) from error


def _load_evaluation(raw: str) -> TripwireEvaluation:
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as error:
        raise TripwireStateStoreIntegrityError(
            f"cannot decode pending tripwire evaluation: {error}"
        ) from error
    if not isinstance(payload, Mapping) or set(payload) != {"decisions", "state"}:
        raise TripwireStateStoreIntegrityError(
            "pending tripwire evaluation has an invalid object shape"
        )
    decisions = payload["decisions"]
    if not isinstance(decisions, list):
        raise TripwireStateStoreIntegrityError(
            "pending tripwire decisions must be a list"
        )
    evaluation = TripwireEvaluation(
        state=_decode_state(payload["state"]),
        decisions=tuple(_decode_decision(decision) for decision in decisions),
    )
    if _evaluation_json(evaluation) != raw:
        raise TripwireStateStoreIntegrityError(
            "pending tripwire evaluation is not in canonical form"
        )
    return evaluation


class SQLiteTripwireStateStore(SQLiteStore):
    """Persist one incident namespace's state and exact pending evaluation.

    Staging happens before any external alarm or action callback. Committing the
    resulting state and clearing the pending evaluation is one FULL-synchronous
    SQLite transaction, so a restarted controller either replays the exact old
    obligation or resumes from its committed state.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        timeout_s: float = 30.0,
    ) -> None:
        if str(database_path) == ":memory:":
            raise ValueError("tripwire state requires an on-disk database path")
        database = Path(database_path).resolve(strict=False)
        database.parent.mkdir(parents=True, exist_ok=True)
        lease_path = Path(f"{database}.lock")
        lease = lease_path.open("a+b")
        acquired = False
        try:
            lease.seek(0, os.SEEK_END)
            if lease.tell() == 0:
                lease.write(b"\0")
                lease.flush()
                os.fsync(lease.fileno())
            self._acquire_lease(lease)
            acquired = True
            super().__init__(database, timeout_s=timeout_s)
        except BaseException:
            if acquired:
                self._release_lease(lease)
            lease.close()
            raise
        self._lease: BinaryIO | None = lease
        self._loaded_identity: tuple[str, str, str] | None = None

    @staticmethod
    def _acquire_lease(lease: BinaryIO) -> None:
        lease.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise TripwireStateStoreBusyError(
                "another live controller owns the tripwire state store"
            ) from error

    @staticmethod
    def _release_lease(lease: BinaryIO) -> None:
        lease.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lease.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lease.fileno(), fcntl.LOCK_UN)

    def close(self) -> None:
        try:
            super().close()
        finally:
            lease = self._lease
            if lease is not None:
                try:
                    self._release_lease(lease)
                finally:
                    lease.close()
                    self._lease = None

    def load_or_initialize(
        self,
        *,
        incident_namespace: str,
        configuration_sha256: str,
        initial_state: TripwireState,
    ) -> TripwireCheckpoint:
        namespace = _identifier(incident_namespace, "incident_namespace")
        if (
            not isinstance(configuration_sha256, str)
            or _SHA256_RE.fullmatch(configuration_sha256) is None
        ):
            raise ValueError("configuration_sha256 must be lowercase SHA-256")
        initial_json = _state_json(initial_state)
        identity = (namespace, configuration_sha256, initial_json)

        with self._transaction() as connection:
            names = self._schema_object_names(connection)
            if not names:
                self._create_schema(
                    connection,
                    namespace=namespace,
                    configuration_sha256=configuration_sha256,
                    initial_state_json=initial_json,
                )
            self._assert_schema(connection)
            self._assert_identity(connection, identity)
            checkpoint = self._read_checkpoint(connection)
            if (
                checkpoint.generation == 0
                and _state_json(checkpoint.state) != initial_json
            ):
                raise TripwireStateStoreIntegrityError(
                    "generation-zero checkpoint differs from its initial state"
                )
        self._loaded_identity = identity
        return checkpoint

    def stage(
        self,
        evaluation: TripwireEvaluation,
        *,
        expected_generation: int,
    ) -> TripwireCheckpoint:
        self._require_loaded()
        self._require_generation(expected_generation)
        pending_json = _evaluation_json(evaluation)
        with self._transaction() as connection:
            checkpoint = self._read_checkpoint(connection)
            if checkpoint.generation != expected_generation:
                raise TripwireStateStoreConflictError(
                    "tripwire checkpoint generation changed before staging"
                )
            if checkpoint.pending is not None:
                raise TripwireStateStoreConflictError(
                    "a tripwire evaluation is already pending"
                )
            next_generation = checkpoint.generation + 1
            cursor = connection.execute(
                """
                UPDATE tripwire_checkpoint
                SET generation = ?, pending_json = ?, pending_sha256 = ?
                WHERE singleton = 1 AND generation = ? AND pending_json IS NULL
                """,
                (
                    next_generation,
                    pending_json,
                    _sha256_text(pending_json),
                    checkpoint.generation,
                ),
            )
            if cursor.rowcount != 1:
                raise TripwireStateStoreConflictError(
                    "tripwire checkpoint changed during staging"
                )
            return TripwireCheckpoint(
                generation=next_generation,
                state=checkpoint.state,
                pending=evaluation,
            )

    def commit(
        self,
        evaluation: TripwireEvaluation,
        *,
        expected_generation: int,
    ) -> TripwireCheckpoint:
        self._require_loaded()
        self._require_generation(expected_generation)
        state_json = _state_json(evaluation.state)
        pending_json = _evaluation_json(evaluation)
        with self._transaction() as connection:
            checkpoint = self._read_checkpoint(connection)
            if checkpoint.generation != expected_generation:
                raise TripwireStateStoreConflictError(
                    "tripwire checkpoint generation changed before commit"
                )
            if checkpoint.pending != evaluation:
                raise TripwireStateStoreConflictError(
                    "the durable pending tripwire evaluation does not match"
                )
            next_generation = checkpoint.generation + 1
            cursor = connection.execute(
                """
                UPDATE tripwire_checkpoint
                SET generation = ?, state_json = ?, state_sha256 = ?,
                    pending_json = NULL, pending_sha256 = NULL
                WHERE singleton = 1 AND generation = ? AND pending_json = ?
                """,
                (
                    next_generation,
                    state_json,
                    _sha256_text(state_json),
                    checkpoint.generation,
                    pending_json,
                ),
            )
            if cursor.rowcount != 1:
                raise TripwireStateStoreConflictError(
                    "tripwire checkpoint changed during commit"
                )
            return TripwireCheckpoint(
                generation=next_generation,
                state=evaluation.state,
                pending=None,
            )

    def verify_integrity(self) -> TripwireCheckpoint:
        self._require_loaded()
        with self._read_transaction() as connection:
            self._check_sqlite_integrity(connection)
            self._assert_schema(connection)
            assert self._loaded_identity is not None
            self._assert_identity(connection, self._loaded_identity)
            checkpoint = self._read_checkpoint(connection)
            if (
                checkpoint.generation == 0
                and _state_json(checkpoint.state) != self._loaded_identity[2]
            ):
                raise TripwireStateStoreIntegrityError(
                    "generation-zero checkpoint differs from its initial state"
                )
            return checkpoint

    @staticmethod
    def _require_generation(value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("expected_generation must be a nonnegative integer")

    def _require_loaded(self) -> None:
        if self._loaded_identity is None:
            raise TripwireStateStoreError(
                "load_or_initialize must bind the tripwire store before use"
            )

    @classmethod
    def _create_schema(
        cls,
        connection: sqlite3.Connection,
        *,
        namespace: str,
        configuration_sha256: str,
        initial_state_json: str,
    ) -> None:
        connection.execute(_METADATA_TABLE_SQL)
        connection.execute(_CHECKPOINT_TABLE_SQL)
        connection.executemany(
            "INSERT INTO tripwire_metadata(key, value) VALUES (?, ?)",
            (
                ("schema_version", SCHEMA_VERSION),
                ("incident_namespace", namespace),
                ("configuration_sha256", configuration_sha256),
                ("initial_state_json", initial_state_json),
            ),
        )
        connection.execute(
            """
            INSERT INTO tripwire_checkpoint(
                singleton, generation, state_json, state_sha256,
                pending_json, pending_sha256
            ) VALUES (1, 0, ?, ?, NULL, NULL)
            """,
            (initial_state_json, _sha256_text(initial_state_json)),
        )
        for statement in _SCHEMA_GUARD_SQL:
            connection.execute(statement)

    @classmethod
    def _assert_schema(cls, connection: sqlite3.Connection) -> None:
        expected: dict[str, tuple[str, str]] = {
            "tripwire_metadata": ("table", _METADATA_TABLE_SQL),
            "tripwire_checkpoint": ("table", _CHECKPOINT_TABLE_SQL),
        }
        for statement in _SCHEMA_GUARD_SQL:
            words = statement.split()
            expected[words[2]] = (words[1].lower(), statement)
        for name, (object_type, statement) in expected.items():
            row = connection.execute(
                "SELECT type, sql FROM sqlite_master WHERE name = ?",
                (name,),
            ).fetchone()
            if row is None or str(row["type"]) != object_type:
                raise TripwireStateStoreIntegrityError(
                    f"tripwire state schema is missing {object_type} {name!r}"
                )
            actual_sql = row["sql"]
            if not isinstance(actual_sql, str) or cls._normalize_sql(
                actual_sql
            ) != cls._normalize_sql(statement):
                raise TripwireStateStoreIntegrityError(
                    f"tripwire state schema object {name!r} has changed"
                )
        actual_names = cls._schema_object_names(connection)
        if actual_names != _REQUIRED_SCHEMA_OBJECTS:
            raise TripwireStateStoreIntegrityError(
                "tripwire state schema object set is invalid"
            )

    @staticmethod
    def _schema_object_names(connection: sqlite3.Connection) -> frozenset[str]:
        return frozenset(
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )

    @staticmethod
    def _normalize_sql(statement: str) -> str:
        return " ".join(statement.split()).casefold()

    @staticmethod
    def _assert_identity(
        connection: sqlite3.Connection,
        identity: tuple[str, str, str],
    ) -> None:
        rows = connection.execute(
            "SELECT key, value FROM tripwire_metadata ORDER BY key"
        ).fetchall()
        actual = {str(row["key"]): str(row["value"]) for row in rows}
        expected = {
            "configuration_sha256": identity[1],
            "incident_namespace": identity[0],
            "initial_state_json": identity[2],
            "schema_version": SCHEMA_VERSION,
        }
        if actual != expected:
            raise TripwireStateStoreIntegrityError(
                "tripwire state store identity does not match this controller"
            )

    @staticmethod
    def _read_checkpoint(connection: sqlite3.Connection) -> TripwireCheckpoint:
        rows = connection.execute(
            """
            SELECT generation, state_json, state_sha256,
                   pending_json, pending_sha256
            FROM tripwire_checkpoint
            WHERE singleton = 1
            """
        ).fetchall()
        if len(rows) != 1:
            raise TripwireStateStoreIntegrityError(
                "tripwire state store must contain one checkpoint"
            )
        row = rows[0]
        generation = row["generation"]
        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 0
        ):
            raise TripwireStateStoreIntegrityError(
                "tripwire checkpoint generation is invalid"
            )
        state_raw = row["state_json"]
        state_sha256 = row["state_sha256"]
        pending_raw = row["pending_json"]
        pending_sha256 = row["pending_sha256"]
        if not isinstance(state_raw, str) or (
            pending_raw is not None and not isinstance(pending_raw, str)
        ):
            raise TripwireStateStoreIntegrityError(
                "tripwire checkpoint JSON columns have invalid types"
            )
        if (
            not isinstance(state_sha256, str)
            or state_sha256 != _sha256_text(state_raw)
            or (pending_raw is None and pending_sha256 is not None)
            or (
                pending_raw is not None
                and (
                    not isinstance(pending_sha256, str)
                    or pending_sha256 != _sha256_text(pending_raw)
                )
            )
        ):
            raise TripwireStateStoreIntegrityError(
                "tripwire checkpoint content digest does not match"
            )
        if (pending_raw is None) != (generation % 2 == 0):
            raise TripwireStateStoreIntegrityError(
                "tripwire checkpoint generation has an invalid transition phase"
            )
        return TripwireCheckpoint(
            generation=generation,
            state=_load_state(state_raw),
            pending=(None if pending_raw is None else _load_evaluation(pending_raw)),
        )


__all__ = [
    "SQLiteTripwireStateStore",
    "TripwireStateStoreBusyError",
    "TripwireStateStoreConflictError",
    "TripwireStateStoreError",
    "TripwireStateStoreIntegrityError",
]
