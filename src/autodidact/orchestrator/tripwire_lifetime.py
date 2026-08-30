"""Crash-durable allocation of tripwire controller lifetimes.

The tripwire state store can replay an exact staged evaluation, but that only
helps when a replacement process can find the same store and incident
namespace.  This allocator keeps that binding outside an ephemeral runtime
session directory.  An unclosed allocation is reused after process death; a
new namespace is admitted only after the previous controller explicitly marks
its allocation clean.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import sqlite3
from typing import BinaryIO

from autodidact.memory._sqlite import SQLiteStore


SCHEMA_VERSION = "1"
_STORE_NAME_RE = re.compile(r"^tripwire-[0-9]{8}-[0-9a-f]{16}\.sqlite$")
_UTC_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"\.[0-9]{6}Z$"
)

_METADATA_TABLE_SQL = """
CREATE TABLE tripwire_lifetime_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID
"""

_LIFETIME_TABLE_SQL = """
CREATE TABLE tripwire_lifetimes (
    generation INTEGER PRIMARY KEY CHECK (
        typeof(generation) = 'integer' AND generation >= 1
    ),
    incident_namespace TEXT NOT NULL UNIQUE CHECK (
        length(incident_namespace) > 0
    ),
    state_store_name TEXT NOT NULL UNIQUE CHECK (
        length(state_store_name) > 0
    ),
    allocated_at_utc TEXT NOT NULL
)
"""

_CLOSURE_TABLE_SQL = """
CREATE TABLE tripwire_lifetime_clean_closures (
    generation INTEGER PRIMARY KEY REFERENCES tripwire_lifetimes(generation),
    closed_at_utc TEXT NOT NULL
)
"""

_SCHEMA_GUARD_SQL = (
    """
    CREATE TRIGGER tripwire_lifetime_metadata_no_insert
    BEFORE INSERT ON tripwire_lifetime_metadata
    BEGIN
        SELECT RAISE(ABORT, 'tripwire lifetime metadata is immutable');
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_metadata_no_update
    BEFORE UPDATE ON tripwire_lifetime_metadata
    BEGIN
        SELECT RAISE(ABORT, 'tripwire lifetime metadata is immutable');
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_metadata_no_delete
    BEFORE DELETE ON tripwire_lifetime_metadata
    BEGIN
        SELECT RAISE(ABORT, 'tripwire lifetime metadata is immutable');
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_no_update
    BEFORE UPDATE ON tripwire_lifetimes
    BEGIN
        SELECT RAISE(ABORT, 'tripwire lifetime allocations are append-only');
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_no_delete
    BEFORE DELETE ON tripwire_lifetimes
    BEGIN
        SELECT RAISE(ABORT, 'tripwire lifetime allocations are append-only');
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_ordered_insert
    BEFORE INSERT ON tripwire_lifetimes
    BEGIN
        SELECT CASE WHEN NEW.generation != COALESCE(
            (SELECT MAX(generation) + 1 FROM tripwire_lifetimes), 1
        ) THEN RAISE(ABORT, 'tripwire lifetime generation is not consecutive') END;
        SELECT CASE WHEN EXISTS (
            SELECT 1
            FROM tripwire_lifetimes AS lifetime
            LEFT JOIN tripwire_lifetime_clean_closures AS closure
                ON closure.generation = lifetime.generation
            WHERE closure.generation IS NULL
        ) THEN RAISE(ABORT, 'unclean tripwire lifetime must be recovered') END;
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_closure_no_update
    BEFORE UPDATE ON tripwire_lifetime_clean_closures
    BEGIN
        SELECT RAISE(ABORT, 'tripwire lifetime closures are append-only');
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_closure_no_delete
    BEFORE DELETE ON tripwire_lifetime_clean_closures
    BEGIN
        SELECT RAISE(ABORT, 'tripwire lifetime closures are append-only');
    END
    """,
    """
    CREATE TRIGGER tripwire_lifetime_closure_latest_only
    BEFORE INSERT ON tripwire_lifetime_clean_closures
    BEGIN
        SELECT CASE WHEN NEW.generation != (
            SELECT MAX(generation) FROM tripwire_lifetimes
        ) THEN RAISE(ABORT, 'only the latest tripwire lifetime may close') END;
    END
    """,
)

_REQUIRED_SCHEMA_OBJECTS = frozenset(
    {
        "tripwire_lifetime_metadata",
        "tripwire_lifetimes",
        "tripwire_lifetime_clean_closures",
        "tripwire_lifetime_metadata_no_insert",
        "tripwire_lifetime_metadata_no_update",
        "tripwire_lifetime_metadata_no_delete",
        "tripwire_lifetime_no_update",
        "tripwire_lifetime_no_delete",
        "tripwire_lifetime_ordered_insert",
        "tripwire_lifetime_closure_no_update",
        "tripwire_lifetime_closure_no_delete",
        "tripwire_lifetime_closure_latest_only",
    }
)


class TripwireLifetimeError(RuntimeError):
    """Base class for a durable tripwire lifetime allocation failure."""


class TripwireLifetimeBusyError(TripwireLifetimeError):
    """Another live runtime owns the lifetime allocator."""


class TripwireLifetimeIntegrityError(TripwireLifetimeError):
    """The lifetime allocation history is corrupt or inconsistent."""


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _store_name(generation: int, incident_namespace: str) -> str:
    digest = hashlib.sha256(incident_namespace.encode("utf-8")).hexdigest()[:16]
    return f"tripwire-{generation:08d}-{digest}.sqlite"


class DurableTripwireLifetime(SQLiteStore):
    """Own one live allocator lease and its current controller binding.

    Calling :meth:`close` alone intentionally records an unclean exit.  The
    replacement process will receive the same namespace and state-store path.
    Call :meth:`mark_clean` only after the controller thread has stopped, its
    durable checkpoint has no pending evaluation, and its state store closed.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        proposed_incident_namespace: str,
        timeout_s: float = 30.0,
    ) -> None:
        proposed = _identifier(
            proposed_incident_namespace, "proposed_incident_namespace"
        )
        if str(database_path) == ":memory:":
            raise ValueError("tripwire lifetime allocation requires an on-disk path")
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
        try:
            generation, namespace, state_name, recovered = self._load_or_allocate(
                proposed
            )
            state_root = database.parent / "tripwire-state"
            state_root.mkdir(parents=True, exist_ok=True)
        except BaseException:
            self.close()
            raise
        self._generation = generation
        self._incident_namespace = namespace
        self._state_store_path = state_root / state_name
        self._recovered_unclean = recovered
        self._marked_clean = False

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
            raise TripwireLifetimeBusyError(
                "another live runtime owns the tripwire lifetime allocator"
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

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def incident_namespace(self) -> str:
        return self._incident_namespace

    @property
    def state_store_path(self) -> Path:
        return self._state_store_path

    @property
    def recovered_unclean(self) -> bool:
        return self._recovered_unclean

    @property
    def marked_clean(self) -> bool:
        return self._marked_clean

    def mark_clean(self) -> None:
        """Durably close this allocation without deleting its evidence."""

        try:
            with self._transaction() as connection:
                rows = self._audit_history(connection)
                if not rows:
                    raise TripwireLifetimeIntegrityError(
                        "tripwire lifetime history is unexpectedly empty"
                    )
                latest = rows[-1]
                self._assert_current(latest)
                if bool(latest[4]):
                    self._marked_clean = True
                    return
                connection.execute(
                    """
                    INSERT INTO tripwire_lifetime_clean_closures(
                        generation, closed_at_utc
                    ) VALUES (?, ?)
                    """,
                    (self._generation, _utc_now()),
                )
        except TripwireLifetimeError:
            raise
        except (RuntimeError, sqlite3.DatabaseError) as error:
            raise TripwireLifetimeIntegrityError(
                f"cannot mark tripwire lifetime clean: {error}"
            ) from error
        self._marked_clean = True

    def verify_integrity(self) -> None:
        try:
            with self._read_transaction() as connection:
                self._check_sqlite_integrity(connection)
                self._assert_schema(connection)
                rows = self._audit_history(connection)
                if not rows:
                    raise TripwireLifetimeIntegrityError(
                        "tripwire lifetime history is unexpectedly empty"
                    )
                self._assert_current(rows[-1])
        except TripwireLifetimeError:
            raise
        except (RuntimeError, sqlite3.DatabaseError) as error:
            raise TripwireLifetimeIntegrityError(
                f"tripwire lifetime integrity check failed: {error}"
            ) from error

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

    def _load_or_allocate(self, proposed_namespace: str) -> tuple[int, str, str, bool]:
        try:
            with self._transaction() as connection:
                names = self._schema_object_names(connection)
                if not names:
                    self._create_schema(connection)
                self._assert_schema(connection)
                rows = self._audit_history(connection)
                if rows and not bool(rows[-1][4]):
                    latest = rows[-1]
                    return (
                        int(latest[0]),
                        str(latest[1]),
                        str(latest[2]),
                        True,
                    )
                if any(str(row[1]) == proposed_namespace for row in rows):
                    raise TripwireLifetimeIntegrityError(
                        "a clean tripwire namespace cannot be allocated twice"
                    )
                generation = len(rows) + 1
                state_name = _store_name(generation, proposed_namespace)
                connection.execute(
                    """
                    INSERT INTO tripwire_lifetimes(
                        generation, incident_namespace, state_store_name,
                        allocated_at_utc
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        generation,
                        proposed_namespace,
                        state_name,
                        _utc_now(),
                    ),
                )
                return generation, proposed_namespace, state_name, False
        except TripwireLifetimeError:
            raise
        except (RuntimeError, sqlite3.DatabaseError) as error:
            raise TripwireLifetimeIntegrityError(
                f"cannot allocate tripwire lifetime: {error}"
            ) from error

    def _assert_current(self, latest: sqlite3.Row) -> None:
        if (
            int(latest[0]) != self._generation
            or str(latest[1]) != self._incident_namespace
            or str(latest[2]) != self._state_store_path.name
        ):
            raise TripwireLifetimeIntegrityError(
                "live tripwire lifetime differs from durable allocation"
            )

    @classmethod
    def _create_schema(cls, connection: sqlite3.Connection) -> None:
        connection.execute(_METADATA_TABLE_SQL)
        connection.execute(_LIFETIME_TABLE_SQL)
        connection.execute(_CLOSURE_TABLE_SQL)
        connection.execute(
            "INSERT INTO tripwire_lifetime_metadata(key, value) VALUES (?, ?)",
            ("schema_version", SCHEMA_VERSION),
        )
        for statement in _SCHEMA_GUARD_SQL:
            connection.execute(statement)

    @classmethod
    def _assert_schema(cls, connection: sqlite3.Connection) -> None:
        expected: dict[str, tuple[str, str]] = {
            "tripwire_lifetime_metadata": ("table", _METADATA_TABLE_SQL),
            "tripwire_lifetimes": ("table", _LIFETIME_TABLE_SQL),
            "tripwire_lifetime_clean_closures": ("table", _CLOSURE_TABLE_SQL),
        }
        for statement in _SCHEMA_GUARD_SQL:
            words = statement.split()
            expected[words[2]] = (words[1].lower(), statement)
        for name, (object_type, statement) in expected.items():
            row = connection.execute(
                "SELECT type, sql FROM sqlite_master WHERE name = ?", (name,)
            ).fetchone()
            if row is None or str(row["type"]) != object_type:
                raise TripwireLifetimeIntegrityError(
                    f"tripwire lifetime schema is missing {object_type} {name!r}"
                )
            actual_sql = row["sql"]
            if not isinstance(actual_sql, str) or cls._normalize_sql(
                actual_sql
            ) != cls._normalize_sql(statement):
                raise TripwireLifetimeIntegrityError(
                    f"tripwire lifetime schema object {name!r} has changed"
                )
        if cls._schema_object_names(connection) != _REQUIRED_SCHEMA_OBJECTS:
            raise TripwireLifetimeIntegrityError(
                "tripwire lifetime schema object set is invalid"
            )
        metadata = connection.execute(
            "SELECT key, value FROM tripwire_lifetime_metadata"
        ).fetchall()
        actual = {str(row["key"]): str(row["value"]) for row in metadata}
        if actual != {"schema_version": SCHEMA_VERSION}:
            raise TripwireLifetimeIntegrityError(
                "tripwire lifetime metadata is invalid"
            )

    @classmethod
    def _audit_history(cls, connection: sqlite3.Connection) -> list[sqlite3.Row]:
        rows = connection.execute(
            """
            SELECT lifetime.generation, lifetime.incident_namespace,
                   lifetime.state_store_name, lifetime.allocated_at_utc,
                   closure.generation IS NOT NULL AS clean,
                   closure.closed_at_utc
            FROM tripwire_lifetimes AS lifetime
            LEFT JOIN tripwire_lifetime_clean_closures AS closure
                ON closure.generation = lifetime.generation
            ORDER BY lifetime.generation
            """
        ).fetchall()
        for index, row in enumerate(rows, start=1):
            generation = row[0]
            namespace = row[1]
            state_name = row[2]
            allocated_at = row[3]
            clean = row[4]
            closed_at = row[5]
            if (
                isinstance(generation, bool)
                or not isinstance(generation, int)
                or generation != index
                or not isinstance(namespace, str)
                or not namespace
                or namespace.strip() != namespace
                or not isinstance(state_name, str)
                or _STORE_NAME_RE.fullmatch(state_name) is None
                or state_name != _store_name(generation, namespace)
                or not isinstance(allocated_at, str)
                or _UTC_RE.fullmatch(allocated_at) is None
                or clean not in (0, 1)
                or (
                    bool(clean)
                    and (
                        not isinstance(closed_at, str)
                        or _UTC_RE.fullmatch(closed_at) is None
                    )
                )
                or (not bool(clean) and closed_at is not None)
            ):
                raise TripwireLifetimeIntegrityError(
                    "tripwire lifetime history contains an invalid allocation"
                )
            if index < len(rows) and not bool(clean):
                raise TripwireLifetimeIntegrityError(
                    "an older tripwire lifetime lacks a clean closure"
                )
        return rows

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


__all__ = [
    "DurableTripwireLifetime",
    "TripwireLifetimeBusyError",
    "TripwireLifetimeError",
    "TripwireLifetimeIntegrityError",
]
