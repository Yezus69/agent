"""SQLite-backed learned-skill definitions and empirical success statistics."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from autodidact.contracts import SkillRecord

from ._sqlite import SQLiteStore

SCHEMA_VERSION = "2"
LEGACY_SCHEMA_VERSION = "1"
_CURRENT_SKILL_COLUMNS = (
    "skill_id",
    "name",
    "goal_embedding",
    "embedding_sha256",
    "context_sig",
    "created_at",
)


@dataclass(frozen=True)
class SkillAttempt:
    attempt_id: str
    skill_id: str
    success: bool
    duration_ms: int
    recorded_at: str


@dataclass(frozen=True)
class SkillLibraryVerification:
    skill_count: int
    attempt_count: int


class SkillLibraryError(RuntimeError):
    """Base class for skill-library-specific failures."""


class SkillConflictError(SkillLibraryError):
    """An immutable skill or attempt id was reused inconsistently."""


class SkillLibraryIntegrityError(SkillLibraryError):
    """A stored embedding or statistic is corrupt."""


def _require_opaque(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} must be a non-empty string without edge whitespace")
    return value


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("skill library clock must return a timezone-aware datetime")
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _require_goal_embedding(value: np.ndarray) -> np.ndarray:
    # Contract instances are frozen, but NumPy buffers themselves are mutable;
    # validate again at the persistence boundary in case a caller mutated one.
    if not isinstance(value, np.ndarray):
        raise TypeError("goal_embedding must be a NumPy array")
    if value.dtype != np.dtype(np.float32):
        raise ValueError(
            f"goal_embedding dtype must be float32, got {value.dtype.name}"
        )
    if value.shape != (256,):
        raise ValueError(f"goal_embedding shape must be (256,), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("goal_embedding values must be finite")
    return value


def _serialize_embedding(embedding: np.ndarray) -> tuple[bytes, str]:
    output = io.BytesIO()
    np.save(output, np.ascontiguousarray(embedding), allow_pickle=False)
    content = output.getvalue()
    return content, hashlib.sha256(content).hexdigest()


def _deserialize_embedding(content: bytes, expected_hash: str) -> np.ndarray:
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise SkillLibraryIntegrityError("skill embedding digest mismatch")
    try:
        embedding = np.load(io.BytesIO(content), allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise SkillLibraryIntegrityError("invalid skill embedding payload") from exc
    if embedding.dtype != np.dtype(np.float32) or embedding.shape != (256,):
        raise SkillLibraryIntegrityError(
            f"invalid skill embedding contract: {embedding.dtype} {embedding.shape}"
        )
    if not np.isfinite(embedding).all():
        raise SkillLibraryIntegrityError("skill embedding contains non-finite values")
    return embedding


def _integer_median(sorted_values: list[int]) -> int:
    if not sorted_values:
        return 0
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[middle]
    return (sorted_values[middle - 1] + sorted_values[middle]) // 2


class SkillLibrary(SQLiteStore):
    """Persist immutable skill identities and idempotent attempt observations."""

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
            CREATE TABLE IF NOT EXISTS skill_library_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                goal_embedding BLOB NOT NULL,
                embedding_sha256 TEXT NOT NULL CHECK(length(embedding_sha256) = 64),
                context_sig TEXT NOT NULL,
                created_at TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE INDEX IF NOT EXISTS skills_context
            ON skills(context_sig, skill_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS skill_attempts (
                attempt_id TEXT PRIMARY KEY,
                skill_id TEXT NOT NULL REFERENCES skills(skill_id),
                success INTEGER NOT NULL CHECK(success IN (0, 1)),
                duration_ms INTEGER NOT NULL CHECK(duration_ms >= 0),
                recorded_at TEXT NOT NULL
            ) WITHOUT ROWID
            """,
            """
            CREATE INDEX IF NOT EXISTS skill_attempts_skill
            ON skill_attempts(skill_id, recorded_at, attempt_id)
            """,
            """
            CREATE TRIGGER IF NOT EXISTS skills_no_update
            BEFORE UPDATE ON skills
            BEGIN
                SELECT RAISE(ABORT, 'skill definitions are immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS skills_identity_guard
            BEFORE INSERT ON skills
            WHEN EXISTS (SELECT 1 FROM skills WHERE skill_id = NEW.skill_id)
            BEGIN
                SELECT RAISE(ABORT, 'skill identity already exists');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS skills_no_delete
            BEFORE DELETE ON skills
            BEGIN
                SELECT RAISE(ABORT, 'skill definitions are immutable');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS skill_attempts_no_update
            BEFORE UPDATE ON skill_attempts
            BEGIN
                SELECT RAISE(ABORT, 'skill attempts are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS skill_attempts_no_delete
            BEFORE DELETE ON skill_attempts
            BEGIN
                SELECT RAISE(ABORT, 'skill attempts are append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS skill_attempts_identity_guard
            BEFORE INSERT ON skill_attempts
            WHEN EXISTS (
                SELECT 1 FROM skill_attempts WHERE attempt_id = NEW.attempt_id
            )
            BEGIN
                SELECT RAISE(ABORT, 'skill attempt identity already exists');
            END
            """,
        )
        with self._transaction() as connection:
            existing_skill_columns = tuple(
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(skills)").fetchall()
            )
            if (
                existing_skill_columns
                and existing_skill_columns != _CURRENT_SKILL_COLUMNS
            ):
                if "baseline_n" in existing_skill_columns:
                    raise SkillLibraryIntegrityError(
                        "legacy skill schema v1 contains aggregate baseline "
                        "statistics that cannot be migrated exactly; create a new "
                        "skill library and replay exact attempt records"
                    )
                raise SkillLibraryIntegrityError(
                    f"incompatible skills table layout: {existing_skill_columns!r}"
                )

            for statement in statements:
                connection.execute(statement)
            version_row = connection.execute(
                "SELECT value FROM skill_library_metadata WHERE key = ?",
                ("schema_version",),
            ).fetchone()
            if version_row is None:
                connection.execute(
                    "INSERT INTO skill_library_metadata(key, value) VALUES (?, ?)",
                    ("schema_version", SCHEMA_VERSION),
                )
                actual = SCHEMA_VERSION
            else:
                actual = str(version_row[0])
                if actual == LEGACY_SCHEMA_VERSION:
                    # The short-lived exact-statistics v1 layout already has the
                    # v2 table shape; only its metadata needs advancing.  The
                    # older aggregate-baseline v1 shape was rejected above.
                    connection.execute(
                        """
                        UPDATE skill_library_metadata SET value = ?
                        WHERE key = ?
                        """,
                        (SCHEMA_VERSION, "schema_version"),
                    )
                    actual = SCHEMA_VERSION
            if actual != SCHEMA_VERSION:
                raise SkillLibraryIntegrityError(
                    f"unsupported skill library schema version {actual!r}"
                )

    def _record_from_row(self, connection: object, row: object) -> SkillRecord:
        attempts = connection.execute(  # type: ignore[attr-defined]
            """
            SELECT success, duration_ms FROM skill_attempts
            WHERE skill_id = ? ORDER BY duration_ms, attempt_id
            """,
            (row["skill_id"],),  # type: ignore[index]
        ).fetchall()
        successful_durations = [
            int(attempt["duration_ms"]) for attempt in attempts if attempt["success"]
        ]
        n = len(attempts)
        n_success = sum(int(attempt["success"]) for attempt in attempts)
        embedding = _deserialize_embedding(
            bytes(row["goal_embedding"]),  # type: ignore[index]
            str(row["embedding_sha256"]),  # type: ignore[index]
        )
        try:
            return SkillRecord(
                skill_id=str(row["skill_id"]),  # type: ignore[index]
                name=str(row["name"]),  # type: ignore[index]
                goal_embedding=embedding,
                context_sig=str(row["context_sig"]),  # type: ignore[index]
                n=n,
                n_success=n_success,
                dur_ms_p50=_integer_median(successful_durations),
            )
        except ValueError as exc:
            raise SkillLibraryIntegrityError(
                f"invalid stored skill {row['skill_id']!r}"  # type: ignore[index]
            ) from exc

    def register(self, skill: SkillRecord) -> SkillRecord:
        """Register a skill identity; identical retries are idempotent."""

        if not isinstance(skill, SkillRecord):
            raise TypeError("skill must be a SkillRecord contract")
        _require_goal_embedding(skill.goal_embedding)
        if (skill.n, skill.n_success, skill.dur_ms_p50) != (0, 0, 0):
            raise ValueError(
                "register accepts only fresh zero-stat SkillRecords; "
                "record attempts to build exact statistics"
            )
        content, digest = _serialize_embedding(skill.goal_embedding)
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM skills WHERE skill_id = ?", (skill.skill_id,)
            ).fetchone()
            if existing is not None:
                existing_record = self._record_from_row(connection, existing)
                same_definition = (
                    existing["name"] == skill.name
                    and existing["context_sig"] == skill.context_sig
                    and existing["embedding_sha256"] == digest
                )
                if same_definition:
                    return existing_record
                raise SkillConflictError(
                    f"skill id {skill.skill_id!r} already names a different definition"
                )
            connection.execute(
                """
                INSERT INTO skills(
                    skill_id, name, goal_embedding, embedding_sha256,
                    context_sig, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    skill.skill_id,
                    skill.name,
                    content,
                    digest,
                    skill.context_sig,
                    _format_timestamp(self._clock()),
                ),
            )
            row = connection.execute(
                "SELECT * FROM skills WHERE skill_id = ?", (skill.skill_id,)
            ).fetchone()
            assert row is not None
            return self._record_from_row(connection, row)

    def record_attempt(
        self,
        skill_id: str,
        *,
        success: bool,
        duration_ms: int,
        attempt_id: str,
    ) -> SkillRecord:
        skill_id = _require_opaque(skill_id, "skill_id")
        if type(success) is not bool:
            raise TypeError("success must be a bool")
        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, int)
            or duration_ms < 0
        ):
            raise ValueError("duration_ms must be a non-negative integer")
        attempt_id = _require_opaque(attempt_id, "attempt_id")

        with self._transaction() as connection:
            skill_row = connection.execute(
                "SELECT * FROM skills WHERE skill_id = ?", (skill_id,)
            ).fetchone()
            if skill_row is None:
                raise KeyError(skill_id)
            existing = connection.execute(
                "SELECT * FROM skill_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if existing is not None:
                if (
                    existing["skill_id"] == skill_id
                    and bool(existing["success"]) is success
                    and int(existing["duration_ms"]) == duration_ms
                ):
                    return self._record_from_row(connection, skill_row)
                raise SkillConflictError(
                    f"attempt id {attempt_id!r} already has different content"
                )
            connection.execute(
                """
                INSERT INTO skill_attempts(
                    attempt_id, skill_id, success, duration_ms, recorded_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    skill_id,
                    int(success),
                    duration_ms,
                    _format_timestamp(self._clock()),
                ),
            )
            return self._record_from_row(connection, skill_row)

    def get(self, skill_id: str) -> SkillRecord | None:
        skill_id = _require_opaque(skill_id, "skill_id")
        with self._lock:
            row = self._execute(
                "SELECT * FROM skills WHERE skill_id = ?", (skill_id,)
            ).fetchone()
            return None if row is None else self._record_from_row(self._connection, row)

    def skills(self, *, context_sig: str | None = None) -> tuple[SkillRecord, ...]:
        if context_sig is None:
            statement = "SELECT * FROM skills ORDER BY skill_id"
            parameters: tuple[object, ...] = ()
        else:
            context_sig = _require_opaque(context_sig, "context_sig")
            statement = "SELECT * FROM skills WHERE context_sig = ? ORDER BY skill_id"
            parameters = (context_sig,)
        with self._lock:
            rows = self._execute(statement, parameters).fetchall()
            return tuple(self._record_from_row(self._connection, row) for row in rows)

    def attempts(self, *, skill_id: str | None = None) -> tuple[SkillAttempt, ...]:
        if skill_id is None:
            statement = "SELECT * FROM skill_attempts ORDER BY recorded_at, attempt_id"
            parameters: tuple[object, ...] = ()
        else:
            skill_id = _require_opaque(skill_id, "skill_id")
            statement = (
                "SELECT * FROM skill_attempts WHERE skill_id = ? "
                "ORDER BY recorded_at, attempt_id"
            )
            parameters = (skill_id,)
        with self._lock:
            rows = self._execute(statement, parameters).fetchall()
        return tuple(
            SkillAttempt(
                attempt_id=str(row["attempt_id"]),
                skill_id=str(row["skill_id"]),
                success=bool(row["success"]),
                duration_ms=int(row["duration_ms"]),
                recorded_at=str(row["recorded_at"]),
            )
            for row in rows
        )

    def success_probability(
        self,
        skill_id: str,
        *,
        prior_successes: float = 1.0,
        prior_failures: float = 1.0,
    ) -> float:
        """Return a Beta-smoothed empirical estimate for goal difficulty."""

        for value, name in (
            (prior_successes, "prior_successes"),
            (prior_failures, "prior_failures"),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if prior_successes + prior_failures <= 0:
            raise ValueError("success-probability prior must have positive mass")
        record = self.get(skill_id)
        if record is None:
            raise KeyError(skill_id)
        return (record.n_success + prior_successes) / (
            record.n + prior_successes + prior_failures
        )

    def verify_integrity(self) -> SkillLibraryVerification:
        try:
            with self._read_transaction() as connection:
                self._check_sqlite_integrity(connection)
                foreign_key_errors = connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()
                rows = connection.execute(
                    "SELECT * FROM skills ORDER BY skill_id"
                ).fetchall()
                attempt_count = int(
                    connection.execute(
                        "SELECT count(*) FROM skill_attempts"
                    ).fetchone()[0]
                )
                if foreign_key_errors:
                    raise SkillLibraryIntegrityError(
                        "skill library foreign-key check failed"
                    )
                for row in rows:
                    self._record_from_row(connection, row)
        except RuntimeError as exc:
            if isinstance(exc, SkillLibraryIntegrityError):
                raise
            raise SkillLibraryIntegrityError(str(exc)) from exc
        return SkillLibraryVerification(len(rows), attempt_count)


__all__ = [
    "SkillAttempt",
    "SkillConflictError",
    "SkillLibrary",
    "SkillLibraryError",
    "SkillLibraryIntegrityError",
    "SkillLibraryVerification",
]
