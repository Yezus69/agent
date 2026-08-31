"""Crash-durable, wall-clock scheduling for the orchestrator day cycle.

The original :class:`~autodidact.orchestrator.day_cycle.DayCycleScheduler`
is intentionally retained as the small monotonic scheduler used by existing
control-plane callers.  This module supplies the production scheduler: due
cycles are selected from aware wall-clock time, every callback boundary is
journaled in FULL-synchronous SQLite, and a restarted nightly cycle restores
the Director before doing anything else.

SQLite cannot atomically commit an arbitrary external callback.  A process
death after a callback returns but before its completion record commits is
therefore replayed.  ``current_day_cycle_invocation()`` gives callbacks a
stable idempotency key.  Once a completion is committed, that job is never
called again for the same cadence instance.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
from threading import RLock
from typing import BinaryIO, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from autodidact.memory._sqlite import SQLiteStore

from .day_cycle import (
    DayCycleBusyError,
    DayCycleError,
    DayCycleJobs,
    DayCycleResult,
    DayCycleSchedule,
    DirectorControl,
)
from .lifecycle import CancellationToken


_SCHEMA_VERSION = "2"
_LEGACY_RUN_GENERATION_ID = "legacy-v1"
_DEFAULT_RUN_GENERATION_ID = "default"
UTC = timezone.utc
_HOURLY_JOB_NAMES = (
    "consolidate_skill_stats",
    "consolidate_place_graph",
)
_NIGHTLY_JOB_NAMES = (
    "run_auditor",
    "refresh_rm_labels",
    "update_curriculum",
    "run_evaluation",
    "render_dashboard",
)
_DISCOVERY_COLUMNS_V1 = (
    "singleton",
    "milestone",
    "origin_utc",
    "armed",
    "reached_at_utc",
)
_DISCOVERY_COLUMNS = (
    *_DISCOVERY_COLUMNS_V1,
    "run_generation_id",
    "generation_state",
    "generation_opened_at_utc",
    "generation_closed_at_utc",
)


class DurableDayCycleError(RuntimeError):
    """Base class for durable day-cycle storage failures."""


class DurableDayCycleIntegrityError(DurableDayCycleError):
    """The durable state is inconsistent with this scheduler."""


class DurableDayCycleBusyError(DurableDayCycleError):
    """Another live process owns the durable day-cycle database."""


def _aware(value: object, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise TypeError(f"{name} must be an aware datetime")
    try:
        offset = value.utcoffset()
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} has an invalid UTC offset") from error
    if offset is None:
        raise TypeError(f"{name} must be an aware datetime")
    return value.astimezone(UTC)


def _run_generation_id(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or "\x00" in value
    ):
        raise ValueError("run_generation_id must be a non-empty trimmed string")
    return value


def _normalized_sql(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DurableDayCycleIntegrityError("schema SQL must be non-empty text")
    return "".join(value.casefold().split())


def _utc_text(value: datetime) -> str:
    return _aware(value, "datetime").isoformat(timespec="microseconds")


def _load_utc(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise DurableDayCycleIntegrityError(f"{name} must be an ISO datetime")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise DurableDayCycleIntegrityError(
            f"{name} is not a valid ISO datetime"
        ) from error
    selected = _aware(parsed, name)
    if selected.tzinfo is not UTC:
        selected = selected.astimezone(UTC)
    if _utc_text(selected) != value:
        raise DurableDayCycleIntegrityError(f"{name} must be canonical UTC ISO text")
    return selected


def _local_time(value: object) -> time:
    if isinstance(value, str):
        try:
            selected = time.fromisoformat(value)
        except ValueError as error:
            raise ValueError("nightly_local_time must be HH:MM[:SS]") from error
    elif isinstance(value, time):
        selected = value
    else:
        raise TypeError("nightly_local_time must be a time or ISO time string")
    if selected.tzinfo is not None:
        raise ValueError("nightly_local_time must not carry its own timezone")
    return selected.replace(microsecond=0)


def _zone(value: object) -> ZoneInfo:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("timezone_name must be a non-empty IANA timezone name")
    try:
        return ZoneInfo(value)
    except ZoneInfoNotFoundError as error:
        raise ValueError(f"unknown IANA timezone {value!r}") from error


def _valid_local_candidates(naive: datetime, zone: ZoneInfo) -> tuple[datetime, ...]:
    candidates: list[datetime] = []
    seen: set[datetime] = set()
    for fold in (0, 1):
        local = naive.replace(tzinfo=zone, fold=fold)
        utc = local.astimezone(UTC)
        round_trip = utc.astimezone(zone)
        if round_trip.replace(tzinfo=None) != naive or round_trip.fold != fold:
            continue
        if utc not in seen:
            candidates.append(utc)
            seen.add(utc)
    return tuple(sorted(candidates))


def nightly_occurrence_utc(
    local_date: date,
    nightly_local_time: time | str,
    timezone_name: str,
) -> datetime:
    """Resolve one local night's due instant with explicit DST behavior.

    An ambiguous time uses the first occurrence (``fold=0``).  A nonexistent
    spring-forward time advances to the first representable local minute.  A
    local date remains the durable cadence key, so a repeated hour can never
    create two nightly cycles.
    """

    if not isinstance(local_date, date) or isinstance(local_date, datetime):
        raise TypeError("local_date must be a date")
    selected_time = _local_time(nightly_local_time)
    selected_zone = _zone(timezone_name)
    naive = datetime.combine(local_date, selected_time)
    # Timezone gaps are normally one hour.  Four hours is a deliberately
    # conservative bound covering historical offset jumps without silently
    # rolling into a different local day.
    for minutes in range(0, 4 * 60 + 1):
        candidate = naive + timedelta(minutes=minutes)
        if candidate.date() != local_date:
            break
        valid = _valid_local_candidates(candidate, selected_zone)
        if valid:
            return valid[0]
    raise ValueError(
        f"no valid local nightly instant on {local_date.isoformat()} in "
        f"{timezone_name!r}"
    )


def _next_nightly_after(
    after_utc: datetime,
    *,
    local_time: time,
    zone: ZoneInfo,
) -> tuple[str, datetime]:
    selected = _aware(after_utc, "after_utc")
    local_date = selected.astimezone(zone).date()
    for day_offset in range(0, 370):
        candidate_date = local_date + timedelta(days=day_offset)
        candidate = nightly_occurrence_utc(candidate_date, local_time, zone.key)
        if candidate > selected:
            return candidate_date.isoformat(), candidate
    raise RuntimeError("could not select a nightly occurrence within one year")


def _next_hourly_after(after_utc: datetime, interval_seconds: float) -> datetime:
    selected = _aware(after_utc, "after_utc")
    quotient = math.floor(selected.timestamp() / interval_seconds)
    timestamp = (quotient + 1) * interval_seconds
    due = datetime.fromtimestamp(timestamp, UTC)
    if due <= selected:
        due = datetime.fromtimestamp(timestamp + interval_seconds, UTC)
    return due


def _nightly_stride_days(schedule: DayCycleSchedule) -> int:
    days = schedule.nightly_interval_seconds / 86400.0
    rounded = round(days)
    if rounded < 1 or not math.isclose(days, rounded, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "durable nightly_interval_seconds must be a whole number of days"
        )
    return int(rounded)


@dataclass(frozen=True, slots=True)
class DayCycleInvocation:
    """Stable identity exposed while one external callback is running."""

    cadence: Literal["hourly", "nightly"]
    cycle_key: str
    due_at_utc: datetime
    callback: str
    attempt: int

    @property
    def idempotency_key(self) -> str:
        return f"day-cycle:{self.cadence}:{self.cycle_key}:{self.callback}"


_INVOCATION: ContextVar[DayCycleInvocation | None] = ContextVar(
    "autodidact_day_cycle_invocation",
    default=None,
)


def current_day_cycle_invocation() -> DayCycleInvocation | None:
    """Return the durable callback identity in the current execution context."""

    return _INVOCATION.get()


@dataclass(frozen=True, slots=True)
class DiscoveryStallClock:
    milestone: str | None
    origin_utc: datetime | None
    armed: bool
    reached_at_utc: datetime | None
    run_generation_id: str | None = None

    def elapsed_seconds(self, now: datetime) -> float | None:
        selected = _aware(now, "now")
        if not self.armed or self.origin_utc is None:
            return None
        return max(0.0, (selected - self.origin_utc).total_seconds())


@dataclass(frozen=True, slots=True)
class _Cycle:
    cadence: Literal["hourly", "nightly"]
    key: str
    due_at_utc: datetime
    phase: str
    retry_at_utc: datetime


@dataclass(frozen=True, slots=True)
class _ClaimedJob:
    cycle: _Cycle
    index: int
    name: str
    attempt: int


_METADATA_SQL = """
CREATE TABLE day_cycle_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID
"""

_CLOCK_SQL = """
CREATE TABLE day_cycle_clock (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    next_hourly_due_utc TEXT NOT NULL,
    next_nightly_key TEXT NOT NULL,
    next_nightly_due_utc TEXT NOT NULL
)
"""

_CYCLES_SQL = """
CREATE TABLE day_cycle_cycles (
    cadence TEXT NOT NULL CHECK (cadence IN ('hourly', 'nightly')),
    cycle_key TEXT NOT NULL,
    due_at_utc TEXT NOT NULL,
    phase TEXT NOT NULL CHECK (
        phase IN (
            'waiting', 'pause_running', 'paused',
            'resume_running', 'resume_pending', 'completed'
        )
    ),
    retry_at_utc TEXT NOT NULL,
    last_error TEXT,
    completed_at_utc TEXT,
    PRIMARY KEY (cadence, cycle_key),
    CHECK ((phase = 'completed') = (completed_at_utc IS NOT NULL))
) WITHOUT ROWID
"""

_JOBS_SQL = """
CREATE TABLE day_cycle_jobs (
    cadence TEXT NOT NULL,
    cycle_key TEXT NOT NULL,
    job_index INTEGER NOT NULL CHECK (job_index >= 0),
    job_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed')),
    attempts INTEGER NOT NULL CHECK (attempts >= 0),
    retry_at_utc TEXT NOT NULL,
    started_at_utc TEXT,
    completed_at_utc TEXT,
    last_error TEXT,
    PRIMARY KEY (cadence, cycle_key, job_index),
    UNIQUE (cadence, cycle_key, job_name),
    FOREIGN KEY (cadence, cycle_key)
        REFERENCES day_cycle_cycles(cadence, cycle_key),
    CHECK ((status = 'completed') = (completed_at_utc IS NOT NULL))
) WITHOUT ROWID
"""

_DISCOVERY_SQL = """
CREATE TABLE discovery_stall_clock (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    milestone TEXT,
    origin_utc TEXT,
    armed INTEGER NOT NULL CHECK (armed IN (0, 1)),
    reached_at_utc TEXT,
    run_generation_id TEXT,
    generation_state TEXT CHECK (generation_state IN ('active', 'closed')),
    generation_opened_at_utc TEXT,
    generation_closed_at_utc TEXT,
    CHECK (
        (
            run_generation_id IS NULL
            AND generation_state IS NULL
            AND generation_opened_at_utc IS NULL
            AND generation_closed_at_utc IS NULL
        ) OR (
            run_generation_id IS NOT NULL
            AND generation_state = 'active'
            AND generation_opened_at_utc IS NOT NULL
            AND generation_closed_at_utc IS NULL
        ) OR (
            run_generation_id IS NOT NULL
            AND generation_state = 'closed'
            AND generation_opened_at_utc IS NOT NULL
            AND generation_closed_at_utc IS NOT NULL
        )
    ),
    CHECK (
        (
            milestone IS NULL
            AND origin_utc IS NULL
            AND armed = 0
            AND reached_at_utc IS NULL
        ) OR (
            milestone IS NOT NULL
            AND origin_utc IS NOT NULL
            AND armed = 1
            AND reached_at_utc IS NULL
        ) OR (
            milestone IS NOT NULL
            AND origin_utc IS NULL
            AND armed = 0
            AND reached_at_utc IS NOT NULL
        )
    ),
    CHECK (milestone IS NULL OR run_generation_id IS NOT NULL),
    CHECK (
        generation_state != 'closed'
        OR generation_closed_at_utc >= generation_opened_at_utc
    )
)
"""


class SQLiteDayCycleStateStore(SQLiteStore):
    """One-process leased state for wall-clock cadence and stall origin."""

    def __init__(self, database_path: str | Path, *, timeout_s: float = 30.0) -> None:
        if str(database_path) == ":memory:":
            raise ValueError("durable day-cycle state requires an on-disk path")
        database = Path(database_path).resolve(strict=False)
        database.parent.mkdir(parents=True, exist_ok=True)
        lease = Path(f"{database}.lock").open("a+b")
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
            raise DurableDayCycleBusyError(
                "another live process owns the durable day-cycle state"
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

    def initialize(
        self,
        *,
        schedule: DayCycleSchedule,
        timezone_name: str,
        nightly_local_time: time,
        now_utc: datetime,
    ) -> None:
        now = _aware(now_utc, "now_utc")
        zone = _zone(timezone_name)
        identity = {
            "schema_version": _SCHEMA_VERSION,
            "hourly_interval_seconds": repr(schedule.hourly_interval_seconds),
            "nightly_interval_seconds": repr(schedule.nightly_interval_seconds),
            "retry_interval_seconds": repr(schedule.retry_interval_seconds),
            "timezone_name": timezone_name,
            "nightly_local_time": nightly_local_time.isoformat(),
            "hourly_job_names": json.dumps(_HOURLY_JOB_NAMES),
            "nightly_job_names": json.dumps(_NIGHTLY_JOB_NAMES),
        }
        with self._transaction() as connection:
            names = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            if not names:
                connection.execute(_METADATA_SQL)
                connection.execute(_CLOCK_SQL)
                connection.execute(_CYCLES_SQL)
                connection.execute(_JOBS_SQL)
                connection.execute(_DISCOVERY_SQL)
                connection.executemany(
                    "INSERT INTO day_cycle_metadata(key, value) VALUES (?, ?)",
                    tuple(sorted(identity.items())),
                )
                next_nightly_key, next_nightly_due = _next_nightly_after(
                    now,
                    local_time=nightly_local_time,
                    zone=zone,
                )
                connection.execute(
                    """
                    INSERT INTO day_cycle_clock(
                        singleton, next_hourly_due_utc,
                        next_nightly_key, next_nightly_due_utc
                    ) VALUES (1, ?, ?, ?)
                    """,
                    (
                        _utc_text(
                            _next_hourly_after(
                                now,
                                schedule.hourly_interval_seconds,
                            )
                        ),
                        next_nightly_key,
                        _utc_text(next_nightly_due),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO discovery_stall_clock(
                        singleton, milestone, origin_utc, armed, reached_at_utc,
                        run_generation_id, generation_state,
                        generation_opened_at_utc, generation_closed_at_utc
                    ) VALUES (1, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL)
                    """
                )
            expected_names = {
                "day_cycle_metadata",
                "day_cycle_clock",
                "day_cycle_cycles",
                "day_cycle_jobs",
                "discovery_stall_clock",
            }
            actual_names = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            if actual_names != expected_names:
                raise DurableDayCycleIntegrityError(
                    "durable day-cycle schema object set is invalid"
                )
            actual_identity = {
                str(row["key"]): str(row["value"])
                for row in connection.execute(
                    "SELECT key, value FROM day_cycle_metadata"
                ).fetchall()
            }
            legacy_identity = {**identity, "schema_version": "1"}
            if actual_identity == legacy_identity:
                columns = tuple(
                    str(row["name"])
                    for row in connection.execute(
                        "PRAGMA table_info(discovery_stall_clock)"
                    ).fetchall()
                )
                if columns != _DISCOVERY_COLUMNS_V1:
                    raise DurableDayCycleIntegrityError(
                        "legacy discovery-stall schema is invalid"
                    )
                legacy_rows = connection.execute(
                    "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
                ).fetchall()
                if len(legacy_rows) != 1:
                    raise DurableDayCycleIntegrityError(
                        "legacy discovery-stall singleton is missing"
                    )
                legacy = legacy_rows[0]
                migrated_at = _utc_text(now)
                opened_at = (
                    legacy["origin_utc"]
                    or legacy["reached_at_utc"]
                    or migrated_at
                )
                opened = _load_utc(opened_at, "legacy run generation opened time")
                unfinished = bool(legacy["armed"])
                generation_state = "active" if unfinished else "closed"
                closed_at = None if unfinished else _utc_text(max(opened, now))
                connection.execute(
                    "ALTER TABLE discovery_stall_clock "
                    "RENAME TO discovery_stall_clock_v1"
                )
                connection.execute(_DISCOVERY_SQL)
                connection.execute(
                    """
                    INSERT INTO discovery_stall_clock(
                        singleton, milestone, origin_utc, armed, reached_at_utc,
                        run_generation_id, generation_state,
                        generation_opened_at_utc, generation_closed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        legacy["singleton"],
                        legacy["milestone"],
                        legacy["origin_utc"],
                        legacy["armed"],
                        legacy["reached_at_utc"],
                        _LEGACY_RUN_GENERATION_ID,
                        generation_state,
                        _utc_text(opened),
                        closed_at,
                    ),
                )
                # An armed V1 clock is unambiguously unfinished and retains its
                # origin. A reached row has no V1 clean-close marker, so it is
                # historical/ambiguous and cannot satisfy a fresh V2 power-on.
                connection.execute("DROP TABLE discovery_stall_clock_v1")
                cursor = connection.execute(
                    """
                    UPDATE day_cycle_metadata
                    SET value = ?
                    WHERE key = 'schema_version' AND value = '1'
                    """,
                    (_SCHEMA_VERSION,),
                )
                if cursor.rowcount != 1:
                    raise DurableDayCycleIntegrityError(
                        "legacy day-cycle schema migration lost its identity"
                    )
                actual_identity = identity
            if actual_identity != identity:
                raise DurableDayCycleIntegrityError(
                    "durable day-cycle identity does not match this scheduler"
                )
            columns = tuple(
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(discovery_stall_clock)"
                ).fetchall()
            )
            if columns != _DISCOVERY_COLUMNS:
                raise DurableDayCycleIntegrityError(
                    "discovery-stall schema is invalid"
                )
            discovery_schema = connection.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type = 'table' AND name = 'discovery_stall_clock'"
            ).fetchone()
            if (
                discovery_schema is None
                or _normalized_sql(discovery_schema[0])
                != _normalized_sql(_DISCOVERY_SQL)
            ):
                raise DurableDayCycleIntegrityError(
                    "discovery-stall constraints do not match this scheduler"
                )
            clock_rows = connection.execute(
                "SELECT * FROM day_cycle_clock WHERE singleton = 1"
            ).fetchall()
            discovery_rows = connection.execute(
                "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
            ).fetchall()
            if len(clock_rows) != 1 or len(discovery_rows) != 1:
                raise DurableDayCycleIntegrityError(
                    "durable day-cycle singleton state is missing"
                )
            _load_utc(clock_rows[0]["next_hourly_due_utc"], "next hourly due")
            _load_utc(clock_rows[0]["next_nightly_due_utc"], "next nightly due")
            self._recover_interrupted(connection, now)

    @staticmethod
    def _recover_interrupted(
        connection: sqlite3.Connection,
        now: datetime,
    ) -> None:
        now_text = _utc_text(now)
        connection.execute(
            """
            UPDATE day_cycle_jobs
            SET status = 'pending', retry_at_utc = ?, last_error = ?
            WHERE cadence = 'hourly' AND status = 'running'
            """,
            (now_text, "process exited while callback outcome was ambiguous"),
        )
        interrupted_nightly = connection.execute(
            """
            SELECT COUNT(*)
            FROM day_cycle_cycles AS cycle
            WHERE cycle.cadence = 'nightly'
              AND cycle.phase IN (
                  'pause_running', 'paused', 'resume_running', 'resume_pending'
              )
            """
        ).fetchone()[0]
        running_nightly = connection.execute(
            """
            SELECT COUNT(*) FROM day_cycle_jobs
            WHERE cadence = 'nightly' AND status = 'running'
            """
        ).fetchone()[0]
        if interrupted_nightly or running_nightly:
            connection.execute(
                """
                UPDATE day_cycle_jobs
                SET status = 'pending', retry_at_utc = ?, last_error = ?
                WHERE cadence = 'nightly' AND status = 'running'
                """,
                (now_text, "process exited while callback outcome was ambiguous"),
            )
            connection.execute(
                """
                UPDATE day_cycle_cycles
                SET phase = 'resume_pending', retry_at_utc = ?, last_error = ?
                WHERE cadence = 'nightly'
                  AND phase IN (
                      'pause_running', 'paused',
                      'resume_running', 'resume_pending'
                  )
                """,
                (now_text, "restart requires Director resume before recovery"),
            )

    def reserve_due(
        self,
        now_utc: datetime,
        *,
        schedule: DayCycleSchedule,
        timezone_name: str,
        nightly_local_time: time,
    ) -> None:
        now = _aware(now_utc, "now_utc")
        now_text = _utc_text(now)
        zone = _zone(timezone_name)
        with self._transaction() as connection:
            clock = connection.execute(
                "SELECT * FROM day_cycle_clock WHERE singleton = 1"
            ).fetchone()
            if clock is None:
                raise DurableDayCycleIntegrityError("day-cycle clock is missing")
            incomplete_hourly = connection.execute(
                """
                SELECT COUNT(*) FROM day_cycle_cycles
                WHERE cadence = 'hourly' AND phase != 'completed'
                """
            ).fetchone()[0]
            next_hourly = _load_utc(
                clock["next_hourly_due_utc"],
                "next hourly due",
            )
            if not incomplete_hourly and next_hourly <= now:
                key = _utc_text(next_hourly)
                self._insert_cycle(
                    connection,
                    cadence="hourly",
                    key=key,
                    due=next_hourly,
                    job_names=_HOURLY_JOB_NAMES,
                )
                connection.execute(
                    """
                    UPDATE day_cycle_clock SET next_hourly_due_utc = ?
                    WHERE singleton = 1
                    """,
                    (
                        _utc_text(
                            next_hourly
                            + timedelta(seconds=schedule.hourly_interval_seconds)
                        ),
                    ),
                )

            incomplete_nightly = connection.execute(
                """
                SELECT COUNT(*) FROM day_cycle_cycles
                WHERE cadence = 'nightly' AND phase != 'completed'
                """
            ).fetchone()[0]
            next_nightly = _load_utc(
                clock["next_nightly_due_utc"],
                "next nightly due",
            )
            if not incomplete_nightly and next_nightly <= now:
                key = str(clock["next_nightly_key"])
                self._insert_cycle(
                    connection,
                    cadence="nightly",
                    key=key,
                    due=next_nightly,
                    job_names=_NIGHTLY_JOB_NAMES,
                )
                following_date = date.fromisoformat(key) + timedelta(
                    days=_nightly_stride_days(schedule)
                )
                next_key = following_date.isoformat()
                following_due = nightly_occurrence_utc(
                    following_date,
                    nightly_local_time,
                    zone.key,
                )
                connection.execute(
                    """
                    UPDATE day_cycle_clock
                    SET next_nightly_key = ?, next_nightly_due_utc = ?
                    WHERE singleton = 1
                    """,
                    (next_key, _utc_text(following_due)),
                )

            # Validate a caller cannot smuggle a non-canonical current time
            # into retry comparisons through a datetime subclass.
            assert now_text == _utc_text(now)

    @staticmethod
    def _insert_cycle(
        connection: sqlite3.Connection,
        *,
        cadence: Literal["hourly", "nightly"],
        key: str,
        due: datetime,
        job_names: tuple[str, ...],
    ) -> None:
        due_text = _utc_text(due)
        connection.execute(
            """
            INSERT INTO day_cycle_cycles(
                cadence, cycle_key, due_at_utc, phase,
                retry_at_utc, last_error, completed_at_utc
            ) VALUES (?, ?, ?, 'waiting', ?, NULL, NULL)
            """,
            (cadence, key, due_text, due_text),
        )
        connection.executemany(
            """
            INSERT INTO day_cycle_jobs(
                cadence, cycle_key, job_index, job_name, status,
                attempts, retry_at_utc, started_at_utc,
                completed_at_utc, last_error
            ) VALUES (?, ?, ?, ?, 'pending', 0, ?, NULL, NULL, NULL)
            """,
            tuple(
                (cadence, key, index, name, due_text)
                for index, name in enumerate(job_names)
            ),
        )

    @staticmethod
    def _decode_cycle(row: sqlite3.Row) -> _Cycle:
        cadence = row["cadence"]
        if cadence not in {"hourly", "nightly"}:
            raise DurableDayCycleIntegrityError("invalid durable cadence")
        return _Cycle(
            cadence=cadence,
            key=str(row["cycle_key"]),
            due_at_utc=_load_utc(row["due_at_utc"], "cycle due"),
            phase=str(row["phase"]),
            retry_at_utc=_load_utc(row["retry_at_utc"], "cycle retry"),
        )

    def pending_resume(self) -> _Cycle | None:
        with self._read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT * FROM day_cycle_cycles
                WHERE cadence = 'nightly' AND phase = 'resume_pending'
                ORDER BY due_at_utc
                """
            ).fetchall()
            if len(rows) > 1:
                raise DurableDayCycleIntegrityError(
                    "more than one nightly Director resume is pending"
                )
            return None if not rows else self._decode_cycle(rows[0])

    def ready_cycle(
        self,
        cadence: Literal["hourly", "nightly"],
        now_utc: datetime,
    ) -> _Cycle | None:
        now_text = _utc_text(_aware(now_utc, "now_utc"))
        with self._read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT * FROM day_cycle_cycles
                WHERE cadence = ? AND phase = 'waiting' AND retry_at_utc <= ?
                ORDER BY due_at_utc
                """,
                (cadence, now_text),
            ).fetchall()
            if len(rows) > 1:
                raise DurableDayCycleIntegrityError(
                    f"more than one incomplete {cadence} cycle exists"
                )
            return None if not rows else self._decode_cycle(rows[0])

    def ready_hourly_jobs(
        self,
        cycle: _Cycle,
        now_utc: datetime,
    ) -> tuple[tuple[int, str], ...]:
        now_text = _utc_text(_aware(now_utc, "now_utc"))
        with self._read_transaction() as connection:
            rows = connection.execute(
                """
                SELECT job_index, job_name FROM day_cycle_jobs
                WHERE cadence = 'hourly' AND cycle_key = ?
                  AND status = 'pending' AND retry_at_utc <= ?
                ORDER BY job_index
                """,
                (cycle.key, now_text),
            ).fetchall()
            return tuple((int(row[0]), str(row[1])) for row in rows)

    def claim_job(
        self,
        cycle: _Cycle,
        index: int,
        now_utc: datetime,
    ) -> _ClaimedJob:
        now_text = _utc_text(_aware(now_utc, "now_utc"))
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE day_cycle_jobs
                SET status = 'running', attempts = attempts + 1,
                    started_at_utc = ?, last_error = NULL
                WHERE cadence = ? AND cycle_key = ? AND job_index = ?
                  AND status = 'pending' AND retry_at_utc <= ?
                """,
                (now_text, cycle.cadence, cycle.key, index, now_text),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError("day-cycle job was not claimable")
            row = connection.execute(
                """
                SELECT job_name, attempts FROM day_cycle_jobs
                WHERE cadence = ? AND cycle_key = ? AND job_index = ?
                """,
                (cycle.cadence, cycle.key, index),
            ).fetchone()
            assert row is not None
            return _ClaimedJob(cycle, index, str(row[0]), int(row[1]))

    def complete_job(self, job: _ClaimedJob, now_utc: datetime) -> None:
        now_text = _utc_text(_aware(now_utc, "now_utc"))
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE day_cycle_jobs
                SET status = 'completed', completed_at_utc = ?, last_error = NULL
                WHERE cadence = ? AND cycle_key = ? AND job_index = ?
                  AND status = 'running' AND attempts = ?
                """,
                (
                    now_text,
                    job.cycle.cadence,
                    job.cycle.key,
                    job.index,
                    job.attempt,
                ),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError(
                    "day-cycle job completion displaced its claim"
                )

    def fail_job(
        self,
        job: _ClaimedJob,
        now_utc: datetime,
        error: BaseException,
        retry_seconds: float,
    ) -> None:
        retry = _aware(now_utc, "now_utc") + timedelta(seconds=retry_seconds)
        detail = f"{type(error).__name__}: {error}"[:2048]
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE day_cycle_jobs
                SET status = 'pending', retry_at_utc = ?, last_error = ?
                WHERE cadence = ? AND cycle_key = ? AND job_index = ?
                  AND status = 'running' AND attempts = ?
                """,
                (
                    _utc_text(retry),
                    detail,
                    job.cycle.cadence,
                    job.cycle.key,
                    job.index,
                    job.attempt,
                ),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError(
                    "day-cycle job failure displaced its claim"
                )

    def finish_hourly_cycle(self, cycle: _Cycle, now_utc: datetime) -> None:
        now = _aware(now_utc, "now_utc")
        with self._transaction() as connection:
            remaining = connection.execute(
                """
                SELECT COUNT(*) FROM day_cycle_jobs
                WHERE cadence = 'hourly' AND cycle_key = ?
                  AND status != 'completed'
                """,
                (cycle.key,),
            ).fetchone()[0]
            if remaining:
                earliest = connection.execute(
                    """
                    SELECT MIN(retry_at_utc) FROM day_cycle_jobs
                    WHERE cadence = 'hourly' AND cycle_key = ?
                      AND status != 'completed'
                    """,
                    (cycle.key,),
                ).fetchone()[0]
                retry = _load_utc(earliest, "hourly job retry")
                connection.execute(
                    """
                    UPDATE day_cycle_cycles SET retry_at_utc = ?
                    WHERE cadence = 'hourly' AND cycle_key = ?
                    """,
                    (_utc_text(retry), cycle.key),
                )
            else:
                connection.execute(
                    """
                    UPDATE day_cycle_cycles
                    SET phase = 'completed', completed_at_utc = ?, last_error = NULL
                    WHERE cadence = 'hourly' AND cycle_key = ?
                    """,
                    (_utc_text(now), cycle.key),
                )

    def claim_pause(self, cycle: _Cycle, now_utc: datetime) -> None:
        now_text = _utc_text(_aware(now_utc, "now_utc"))
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE day_cycle_cycles
                SET phase = 'pause_running', last_error = NULL
                WHERE cadence = 'nightly' AND cycle_key = ?
                  AND phase = 'waiting' AND retry_at_utc <= ?
                """,
                (cycle.key, now_text),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError("nightly pause was not claimable")

    def mark_paused(
        self,
        cycle: _Cycle,
        error: BaseException | None = None,
    ) -> None:
        detail = None if error is None else f"{type(error).__name__}: {error}"[:2048]
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE day_cycle_cycles SET phase = 'paused', last_error = ?
                WHERE cadence = 'nightly' AND cycle_key = ?
                  AND phase = 'pause_running'
                """,
                (detail, cycle.key),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError(
                    "nightly pause completion displaced its claim"
                )

    def next_nightly_job(
        self, cycle: _Cycle, now_utc: datetime
    ) -> tuple[int, str] | None:
        now_text = _utc_text(_aware(now_utc, "now_utc"))
        with self._read_transaction() as connection:
            row = connection.execute(
                """
                SELECT job_index, job_name, status, retry_at_utc
                FROM day_cycle_jobs
                WHERE cadence = 'nightly' AND cycle_key = ?
                  AND status != 'completed'
                ORDER BY job_index LIMIT 1
                """,
                (cycle.key,),
            ).fetchone()
            if row is None:
                return None
            if row["status"] != "pending" or str(row["retry_at_utc"]) > now_text:
                return None
            return int(row["job_index"]), str(row["job_name"])

    def claim_resume(self, cycle: _Cycle, now_utc: datetime) -> None:
        now_text = _utc_text(_aware(now_utc, "now_utc"))
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE day_cycle_cycles SET phase = 'resume_running'
                WHERE cadence = 'nightly' AND cycle_key = ?
                  AND phase IN ('paused', 'resume_pending')
                  AND retry_at_utc <= ?
                """,
                (cycle.key, now_text),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError(
                    "nightly Director resume was not claimable"
                )

    def fail_resume(
        self,
        cycle: _Cycle,
        now_utc: datetime,
        error: BaseException,
        retry_seconds: float,
    ) -> None:
        retry = _aware(now_utc, "now_utc") + timedelta(seconds=retry_seconds)
        detail = f"{type(error).__name__}: {error}"[:2048]
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE day_cycle_cycles
                SET phase = 'resume_pending', retry_at_utc = ?, last_error = ?
                WHERE cadence = 'nightly' AND cycle_key = ?
                  AND phase = 'resume_running'
                """,
                (_utc_text(retry), detail, cycle.key),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError(
                    "nightly resume failure displaced its claim"
                )

    def finish_resume(
        self,
        cycle: _Cycle,
        now_utc: datetime,
        retry_seconds: float,
    ) -> None:
        now = _aware(now_utc, "now_utc")
        with self._transaction() as connection:
            remaining = connection.execute(
                """
                SELECT COUNT(*) FROM day_cycle_jobs
                WHERE cadence = 'nightly' AND cycle_key = ?
                  AND status != 'completed'
                """,
                (cycle.key,),
            ).fetchone()[0]
            if remaining:
                retry = now + timedelta(seconds=retry_seconds)
                connection.execute(
                    """
                    UPDATE day_cycle_cycles
                    SET phase = 'waiting', retry_at_utc = ?
                    WHERE cadence = 'nightly' AND cycle_key = ?
                      AND phase = 'resume_running'
                    """,
                    (_utc_text(retry), cycle.key),
                )
            else:
                connection.execute(
                    """
                    UPDATE day_cycle_cycles
                    SET phase = 'completed', completed_at_utc = ?, last_error = NULL
                    WHERE cadence = 'nightly' AND cycle_key = ?
                      AND phase = 'resume_running'
                    """,
                    (_utc_text(now), cycle.key),
                )

    @staticmethod
    def _decode_run_generation(
        row: sqlite3.Row,
    ) -> tuple[str | None, str | None, datetime | None, datetime | None]:
        generation = row["run_generation_id"]
        state = row["generation_state"]
        opened_raw = row["generation_opened_at_utc"]
        closed_raw = row["generation_closed_at_utc"]
        if generation is None:
            if state is not None or opened_raw is not None or closed_raw is not None:
                raise DurableDayCycleIntegrityError(
                    "empty run generation has durable lifecycle fields"
                )
            return None, None, None, None
        try:
            selected_generation = _run_generation_id(generation)
        except ValueError as error:
            raise DurableDayCycleIntegrityError(
                "discovery run generation is invalid"
            ) from error
        if state not in {"active", "closed"} or opened_raw is None:
            raise DurableDayCycleIntegrityError(
                "discovery run generation lifecycle is invalid"
            )
        opened = _load_utc(opened_raw, "run generation opened time")
        closed = (
            None
            if closed_raw is None
            else _load_utc(closed_raw, "run generation closed time")
        )
        if state == "active" and closed is not None:
            raise DurableDayCycleIntegrityError(
                "active run generation has a closed timestamp"
            )
        if state == "closed" and (closed is None or closed < opened):
            raise DurableDayCycleIntegrityError(
                "closed run generation has an invalid closed timestamp"
            )
        return selected_generation, state, opened, closed

    def begin_run_generation(
        self,
        proposed_generation_id: str,
        now_utc: datetime,
    ) -> tuple[str, datetime]:
        """Resume an active crash-recovery generation or begin a fresh one."""

        proposed = _run_generation_id(proposed_generation_id)
        now = _aware(now_utc, "now_utc")
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
            ).fetchone()
            assert row is not None
            generation, state, opened, _closed = self._decode_run_generation(row)
            if state == "active":
                assert generation is not None and opened is not None
                return generation, opened
            connection.execute(
                """
                UPDATE discovery_stall_clock
                SET milestone = NULL, origin_utc = NULL, armed = 0,
                    reached_at_utc = NULL, run_generation_id = ?,
                    generation_state = 'active', generation_opened_at_utc = ?,
                    generation_closed_at_utc = NULL
                WHERE singleton = 1
                """,
                (proposed, _utc_text(now)),
            )
            return proposed, now

    def finish_run_generation(
        self,
        run_generation_id: str,
        now_utc: datetime,
    ) -> None:
        """Close one generation only after its whole runtime stopped cleanly."""

        expected = _run_generation_id(run_generation_id)
        now = _aware(now_utc, "now_utc")
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
            ).fetchone()
            assert row is not None
            generation, state, opened, _closed = self._decode_run_generation(row)
            if generation != expected:
                raise DurableDayCycleError(
                    "cannot finish a different run generation"
                )
            if state == "closed":
                return
            if state != "active" or opened is None:
                raise DurableDayCycleIntegrityError(
                    "run generation is not active or closed"
                )
            if now < opened:
                raise ValueError("run generation cannot close before it opened")
            cursor = connection.execute(
                """
                UPDATE discovery_stall_clock
                SET generation_state = 'closed', generation_closed_at_utc = ?
                WHERE singleton = 1 AND run_generation_id = ?
                  AND generation_state = 'active'
                """,
                (_utc_text(now), expected),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError(
                    "run generation completion displaced its active owner"
                )

    def arm_discovery(
        self,
        milestone: str,
        origin_utc: datetime,
        run_generation_id: str,
    ) -> DiscoveryStallClock:
        if (
            not isinstance(milestone, str)
            or not milestone
            or milestone.strip() != milestone
        ):
            raise ValueError("milestone must be a non-empty trimmed string")
        origin = _aware(origin_utc, "origin_utc")
        generation = _run_generation_id(run_generation_id)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
            ).fetchone()
            assert row is not None
            active_generation, generation_state, _opened, _closed = (
                self._decode_run_generation(row)
            )
            if generation_state != "active" or active_generation != generation:
                raise DurableDayCycleError(
                    "discovery clock does not belong to the active run generation"
                )
            state = self._decode_discovery(row)
            if state.armed:
                if state.milestone != milestone or state.origin_utc != origin:
                    raise DurableDayCycleError(
                        "a different discovery-stall clock is already armed"
                    )
                return state
            if state.reached_at_utc is not None:
                if state.milestone != milestone:
                    raise DurableDayCycleError(
                        "a different discovery-stall milestone is already reached"
                    )
                # Completion is a durable fact, not an invitation to start a
                # fresh four-hour clock.  Runtime restarts intentionally call
                # arm during reconciliation; returning the original receipt
                # preserves both idempotency and the one-shot tripwire.
                return state
            connection.execute(
                """
                UPDATE discovery_stall_clock
                SET milestone = ?, origin_utc = ?, armed = 1,
                    reached_at_utc = NULL, run_generation_id = ?
                WHERE singleton = 1
                """,
                (milestone, _utc_text(origin), generation),
            )
            return DiscoveryStallClock(
                milestone,
                origin,
                True,
                None,
                generation,
            )

    def mark_discovery_reached(
        self,
        milestone: str,
        reached_at_utc: datetime,
        run_generation_id: str,
    ) -> DiscoveryStallClock:
        if (
            not isinstance(milestone, str)
            or not milestone
            or milestone.strip() != milestone
        ):
            raise ValueError("milestone must be a non-empty trimmed string")
        reached = _aware(reached_at_utc, "reached_at_utc")
        generation = _run_generation_id(run_generation_id)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
            ).fetchone()
            assert row is not None
            active_generation, generation_state, _opened, _closed = (
                self._decode_run_generation(row)
            )
            if generation_state != "active" or active_generation != generation:
                raise DurableDayCycleError(
                    "discovery clock does not belong to the active run generation"
                )
            state = self._decode_discovery(row)
            if state.run_generation_id != generation:
                raise DurableDayCycleError(
                    "the discovery milestone belongs to a different run generation"
                )
            if not state.armed:
                if (
                    state.milestone == milestone
                    and state.reached_at_utc is not None
                ):
                    # A scene-gate reconciliation may repeat after the archive
                    # and clock were both durably committed.  Never replace the
                    # first reached timestamp with restart wall time.
                    return state
                raise DurableDayCycleError(
                    "the requested discovery milestone is not armed"
                )
            if state.milestone != milestone:
                raise DurableDayCycleError(
                    "the requested discovery milestone is not armed"
                )
            assert state.origin_utc is not None
            if reached < state.origin_utc:
                raise ValueError("reached_at_utc cannot precede the stall origin")
            connection.execute(
                """
                UPDATE discovery_stall_clock
                SET origin_utc = NULL, armed = 0, reached_at_utc = ?
                WHERE singleton = 1
                """,
                (_utc_text(reached),),
            )
            return DiscoveryStallClock(
                milestone,
                None,
                False,
                reached,
                generation,
            )

    def rearm_discovery(
        self,
        milestone: str,
        run_generation_id: str,
    ) -> DiscoveryStallClock:
        """Re-arm one reached milestone at its active generation's origin.

        Receipt validation belongs to the runtime authority layer.  This
        operation supplies its fail-closed durable transition: it can only
        retract the same milestone for the same active run generation, and it
        always restores the generation's original opening instant rather than
        granting a fresh stall window after process restart.
        """

        if (
            not isinstance(milestone, str)
            or not milestone
            or milestone.strip() != milestone
        ):
            raise ValueError("milestone must be a non-empty trimmed string")
        generation = _run_generation_id(run_generation_id)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
            ).fetchone()
            assert row is not None
            active_generation, generation_state, opened, _closed = (
                self._decode_run_generation(row)
            )
            if generation_state != "active" or active_generation != generation:
                raise DurableDayCycleError(
                    "discovery clock does not belong to the active run generation"
                )
            assert opened is not None
            state = self._decode_discovery(row)
            if state.run_generation_id != generation:
                raise DurableDayCycleError(
                    "the discovery milestone belongs to a different run generation"
                )
            if state.milestone != milestone:
                raise DurableDayCycleError(
                    "a different discovery-stall milestone is stored"
                )
            if state.armed:
                if state.origin_utc != opened:
                    raise DurableDayCycleIntegrityError(
                        "armed discovery clock does not start at its run generation"
                    )
                return state
            if state.reached_at_utc is None:
                raise DurableDayCycleError(
                    "the requested discovery milestone is neither reached nor armed"
                )
            cursor = connection.execute(
                """
                UPDATE discovery_stall_clock
                SET origin_utc = ?, armed = 1, reached_at_utc = NULL
                WHERE singleton = 1 AND run_generation_id = ?
                  AND generation_state = 'active' AND milestone = ?
                  AND armed = 0 AND reached_at_utc IS NOT NULL
                """,
                (_utc_text(opened), generation, milestone),
            )
            if cursor.rowcount != 1:
                raise DurableDayCycleIntegrityError(
                    "discovery re-arm displaced its active reached milestone"
                )
            return DiscoveryStallClock(
                milestone,
                opened,
                True,
                None,
                generation,
            )

    def discovery(self) -> DiscoveryStallClock:
        with self._read_transaction() as connection:
            row = connection.execute(
                "SELECT * FROM discovery_stall_clock WHERE singleton = 1"
            ).fetchone()
            if row is None:
                raise DurableDayCycleIntegrityError("discovery-stall clock is missing")
            return self._decode_discovery(row)

    @staticmethod
    def _decode_discovery(row: sqlite3.Row) -> DiscoveryStallClock:
        origin = (
            None
            if row["origin_utc"] is None
            else _load_utc(row["origin_utc"], "discovery origin")
        )
        reached = (
            None
            if row["reached_at_utc"] is None
            else _load_utc(row["reached_at_utc"], "discovery reached time")
        )
        milestone = row["milestone"]
        if milestone is not None and (
            not isinstance(milestone, str)
            or not milestone
            or milestone.strip() != milestone
        ):
            raise DurableDayCycleIntegrityError(
                "discovery milestone is invalid"
            )
        armed = bool(row["armed"])
        generation, _state, _opened, _closed = (
            SQLiteDayCycleStateStore._decode_run_generation(row)
        )
        if armed and milestone is None:
            raise DurableDayCycleIntegrityError(
                "armed discovery clock has no milestone"
            )
        if not armed and reached is None and milestone is not None:
            raise DurableDayCycleIntegrityError(
                "disarmed discovery clock has an unresolved milestone"
            )
        if reached is not None and milestone is None:
            raise DurableDayCycleIntegrityError(
                "reached discovery clock has no milestone"
            )
        if milestone is not None and generation is None:
            raise DurableDayCycleIntegrityError(
                "discovery milestone has no run generation"
            )
        return DiscoveryStallClock(milestone, origin, armed, reached, generation)

    def next_wake_at(self) -> datetime:
        with self._read_transaction() as connection:
            values: list[datetime] = []
            clock = connection.execute(
                "SELECT * FROM day_cycle_clock WHERE singleton = 1"
            ).fetchone()
            if clock is None:
                raise DurableDayCycleIntegrityError("day-cycle clock is missing")
            values.extend(
                (
                    _load_utc(clock["next_hourly_due_utc"], "next hourly due"),
                    _load_utc(clock["next_nightly_due_utc"], "next nightly due"),
                )
            )
            for row in connection.execute(
                """
                SELECT retry_at_utc FROM day_cycle_cycles
                WHERE phase != 'completed'
                """
            ).fetchall():
                values.append(_load_utc(row[0], "cycle retry"))
            for row in connection.execute(
                """
                SELECT retry_at_utc FROM day_cycle_jobs
                WHERE status = 'pending'
                """
            ).fetchall():
                values.append(_load_utc(row[0], "job retry"))
            return min(values)

    def verify_integrity(self) -> None:
        with self._read_transaction() as connection:
            self._check_sqlite_integrity(connection)
            duplicate = connection.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT cadence, cycle_key, job_name, COUNT(*) AS n
                    FROM day_cycle_jobs
                    GROUP BY cadence, cycle_key, job_name
                    HAVING n != 1
                )
                """
            ).fetchone()[0]
            if duplicate:
                raise DurableDayCycleIntegrityError(
                    "durable day-cycle job identities are duplicated"
                )


class DurableDayCycleScheduler:
    """Wall-clock scheduler whose progress survives process restarts."""

    def __init__(
        self,
        schedule: DayCycleSchedule,
        jobs: DayCycleJobs,
        director: DirectorControl,
        *,
        state_path: str | Path,
        process_session_id: str = _DEFAULT_RUN_GENERATION_ID,
        run_opened_at: datetime | None = None,
        timezone_name: str = "UTC",
        nightly_local_time: time | str = time(0, 0),
        cancellation: CancellationToken | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not isinstance(schedule, DayCycleSchedule):
            raise TypeError("schedule must be DayCycleSchedule")
        if not isinstance(jobs, DayCycleJobs):
            raise TypeError("jobs must be DayCycleJobs")
        if not callable(getattr(director, "pause", None)) or not callable(
            getattr(director, "resume", None)
        ):
            raise TypeError("director must expose pause() and resume()")
        if not callable(clock):
            raise TypeError("clock must be callable")
        proposed_generation = _run_generation_id(process_session_id)
        selected_time = _local_time(nightly_local_time)
        selected_zone = _zone(timezone_name)
        _nightly_stride_days(schedule)
        started = _aware(clock(), "day-cycle clock")
        proposed_opened_at = (
            started
            if run_opened_at is None
            else _aware(run_opened_at, "run_opened_at")
        )
        if proposed_opened_at > started:
            raise ValueError("run_opened_at cannot follow scheduler construction")
        self.schedule = schedule
        self.jobs = jobs
        self.director = director
        self.cancellation = cancellation or CancellationToken()
        self.timezone_name = selected_zone.key
        self.nightly_local_time = selected_time
        self._clock = clock
        self._lock = RLock()
        self._tick_in_progress = False
        self._last_observed_utc = started
        self._store = SQLiteDayCycleStateStore(state_path)
        try:
            self._store.initialize(
                schedule=schedule,
                timezone_name=self.timezone_name,
                nightly_local_time=self.nightly_local_time,
                now_utc=started,
            )
            (
                self._run_generation_id,
                self._run_generation_opened_at,
            ) = self._store.begin_run_generation(
                proposed_generation,
                proposed_opened_at,
            )
        except BaseException:
            self._store.close()
            raise

    @property
    def state_path(self) -> Path:
        return self._store.database_path

    @property
    def run_generation_id(self) -> str:
        return self._run_generation_id

    @property
    def run_generation_opened_at(self) -> datetime:
        return self._run_generation_opened_at

    def finish_run_generation(self, at: datetime | None = None) -> None:
        selected = self._now(None) if at is None else self._now(at)
        self._store.finish_run_generation(self._run_generation_id, selected)

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "DurableDayCycleScheduler":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _now(self, value: datetime | None) -> datetime:
        selected = self._clock() if value is None else value
        current = _aware(selected, "day-cycle time")
        with self._lock:
            if current < self._last_observed_utc:
                raise RuntimeError("day-cycle wall clock moved backwards")
            self._last_observed_utc = current
        return current

    def _callback_finished_at(
        self,
        current: datetime,
        *,
        refresh_clock: bool,
    ) -> datetime:
        if refresh_clock:
            return self._now(None)
        return current

    def tick(self, now: datetime | None = None) -> DayCycleResult:
        """Run one due cycle.

        Live callers omit ``now`` so every external callback boundary is
        committed against a fresh wall-clock sample.  An explicit ``now`` is
        authoritative for the whole tick, retaining deterministic replay and
        test control without consulting a second time source.
        """

        refresh_clock = now is None
        current = self._now(now)
        with self._lock:
            if self._tick_in_progress:
                raise DayCycleBusyError(
                    "a durable day-cycle tick is already in progress"
                )
            self._tick_in_progress = True
        try:
            pending_resume = self._store.pending_resume()
            if pending_resume is not None:
                if current < pending_resume.retry_at_utc:
                    return DayCycleResult(
                        False,
                        False,
                        cancelled=self.cancellation.cancelled,
                    )
                return self._retry_resume(
                    pending_resume,
                    current,
                    refresh_clock=refresh_clock,
                )

            if self.cancellation.cancelled:
                return DayCycleResult(False, False, cancelled=True)

            self._store.reserve_due(
                current,
                schedule=self.schedule,
                timezone_name=self.timezone_name,
                nightly_local_time=self.nightly_local_time,
            )
            hourly = self._store.ready_cycle("hourly", current)
            nightly = self._store.ready_cycle("nightly", current)
            failures: list[tuple[str, BaseException]] = []
            hourly_attempted = False
            nightly_attempted = False
            cancelled = False
            if hourly is not None:
                hourly_attempted, cancelled = self._run_hourly(
                    hourly,
                    current,
                    failures,
                    refresh_clock=refresh_clock,
                )
            if nightly is not None and not self.cancellation.cancelled:
                nightly_attempted = True
                cancelled = (
                    self._run_nightly(
                        nightly,
                        current,
                        failures,
                        refresh_clock=refresh_clock,
                    )
                    or cancelled
                )
            elif nightly is not None and self.cancellation.cancelled:
                cancelled = True
            result = DayCycleResult(
                hourly_attempted,
                nightly_attempted,
                cancelled=cancelled,
            )
            if failures:
                raise DayCycleError(tuple(failures), result)
            return result
        finally:
            with self._lock:
                self._tick_in_progress = False

    def _callback(
        self,
        claimed: _ClaimedJob,
        callback: Callable[[], object],
    ) -> None:
        invocation = DayCycleInvocation(
            cadence=claimed.cycle.cadence,
            cycle_key=claimed.cycle.key,
            due_at_utc=claimed.cycle.due_at_utc,
            callback=claimed.name,
            attempt=claimed.attempt,
        )
        token: Token[DayCycleInvocation | None] = _INVOCATION.set(invocation)
        try:
            callback()
        finally:
            _INVOCATION.reset(token)

    def _run_hourly(
        self,
        cycle: _Cycle,
        current: datetime,
        failures: list[tuple[str, BaseException]],
        *,
        refresh_clock: bool,
    ) -> tuple[bool, bool]:
        callbacks = dict(
            zip(
                _HOURLY_JOB_NAMES,
                (self.jobs.consolidate_skill_stats, self.jobs.consolidate_place_graph),
            )
        )
        ready = self._store.ready_hourly_jobs(cycle, current)
        attempted = False
        cancelled = False
        for index, expected_name in ready:
            if self.cancellation.cancelled:
                cancelled = True
                break
            claimed = self._store.claim_job(cycle, index, current)
            if claimed.name != expected_name or claimed.name not in callbacks:
                raise DurableDayCycleIntegrityError(
                    "hourly job name does not match scheduler callbacks"
                )
            attempted = True
            try:
                self._callback(claimed, callbacks[claimed.name])
            except Exception as error:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                self._store.fail_job(
                    claimed,
                    current,
                    error,
                    self._retry_seconds,
                )
                failures.append((claimed.name, error))
            except BaseException as error:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                self._store.fail_job(
                    claimed,
                    current,
                    error,
                    self._retry_seconds,
                )
                self._store.finish_hourly_cycle(cycle, current)
                raise
            else:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                self._store.complete_job(claimed, current)
        self._store.finish_hourly_cycle(cycle, current)
        return attempted, cancelled

    @property
    def _retry_seconds(self) -> float:
        selected = self.schedule.retry_interval_seconds
        assert selected is not None
        return selected

    def _run_nightly(
        self,
        cycle: _Cycle,
        current: datetime,
        failures: list[tuple[str, BaseException]],
        *,
        refresh_clock: bool,
    ) -> bool:
        callbacks = dict(
            zip(
                _NIGHTLY_JOB_NAMES,
                (
                    self.jobs.run_auditor,
                    self.jobs.refresh_rm_labels,
                    self.jobs.update_curriculum,
                    self.jobs.run_evaluation,
                    self.jobs.render_dashboard,
                ),
            )
        )
        cancelled = False
        interrupt: BaseException | None = None
        pause_failed = False
        self._store.claim_pause(cycle, current)
        try:
            try:
                self.director.pause()
            except Exception as error:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                pause_failed = True
                failures.append(("pause_director", error))
                self._store.mark_paused(cycle, error)
            except BaseException as error:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                pause_failed = True
                interrupt = error
                self._store.mark_paused(cycle, error)
            else:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                self._store.mark_paused(cycle)

            while not pause_failed and interrupt is None:
                if self.cancellation.cancelled:
                    cancelled = True
                    break
                selected = self._store.next_nightly_job(cycle, current)
                if selected is None:
                    break
                index, expected_name = selected
                claimed = self._store.claim_job(cycle, index, current)
                if claimed.name != expected_name or claimed.name not in callbacks:
                    raise DurableDayCycleIntegrityError(
                        "nightly job name does not match scheduler callbacks"
                    )
                try:
                    self._callback(claimed, callbacks[claimed.name])
                except Exception as error:
                    current = self._callback_finished_at(
                        current,
                        refresh_clock=refresh_clock,
                    )
                    self._store.fail_job(
                        claimed,
                        current,
                        error,
                        self._retry_seconds,
                    )
                    failures.append((claimed.name, error))
                    break
                except BaseException as error:
                    current = self._callback_finished_at(
                        current,
                        refresh_clock=refresh_clock,
                    )
                    self._store.fail_job(
                        claimed,
                        current,
                        error,
                        self._retry_seconds,
                    )
                    interrupt = error
                    break
                else:
                    current = self._callback_finished_at(
                        current,
                        refresh_clock=refresh_clock,
                    )
                    self._store.complete_job(claimed, current)
        finally:
            try:
                self._store.claim_resume(cycle, current)
                self.director.resume()
            except Exception as error:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                self._store.fail_resume(
                    cycle,
                    current,
                    error,
                    self._retry_seconds,
                )
                failures.append(("resume_director", error))
            except BaseException as error:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                self._store.fail_resume(
                    cycle,
                    current,
                    error,
                    self._retry_seconds,
                )
                if interrupt is None:
                    interrupt = error
            else:
                current = self._callback_finished_at(
                    current,
                    refresh_clock=refresh_clock,
                )
                self._store.finish_resume(cycle, current, self._retry_seconds)
        if interrupt is not None:
            raise interrupt
        return cancelled

    def _retry_resume(
        self,
        cycle: _Cycle,
        current: datetime,
        *,
        refresh_clock: bool,
    ) -> DayCycleResult:
        failures: list[tuple[str, BaseException]] = []
        try:
            self._store.claim_resume(cycle, current)
            self.director.resume()
        except Exception as error:
            current = self._callback_finished_at(
                current,
                refresh_clock=refresh_clock,
            )
            self._store.fail_resume(
                cycle,
                current,
                error,
                self._retry_seconds,
            )
            failures.append(("resume_director", error))
        except BaseException as error:
            current = self._callback_finished_at(
                current,
                refresh_clock=refresh_clock,
            )
            self._store.fail_resume(
                cycle,
                current,
                error,
                self._retry_seconds,
            )
            raise
        else:
            current = self._callback_finished_at(
                current,
                refresh_clock=refresh_clock,
            )
            self._store.finish_resume(cycle, current, self._retry_seconds)
        result = DayCycleResult(
            False,
            True,
            cancelled=self.cancellation.cancelled,
        )
        if failures:
            raise DayCycleError(tuple(failures), result)
        return result

    def next_wake_at(self) -> datetime:
        """Return the earliest durable due/retry instant in UTC."""

        return self._store.next_wake_at()

    def seconds_until_next_tick(
        self,
        now: datetime | None = None,
        *,
        maximum: float = 60.0,
    ) -> float:
        if isinstance(maximum, bool) or not isinstance(maximum, (int, float)):
            raise TypeError("maximum must be a real number")
        selected_maximum = float(maximum)
        if not math.isfinite(selected_maximum) or selected_maximum <= 0.0:
            raise ValueError("maximum must be finite and positive")
        current = self._now(now)
        return min(
            selected_maximum,
            max(0.0, (self.next_wake_at() - current).total_seconds()),
        )

    def arm_discovery_stall(
        self,
        milestone: str,
        *,
        origin: datetime | None = None,
    ) -> DiscoveryStallClock:
        selected = self._now(None) if origin is None else _aware(origin, "origin")
        return self._store.arm_discovery(
            milestone,
            selected,
            self._run_generation_id,
        )

    def mark_discovery_reached(
        self,
        milestone: str,
        *,
        reached_at: datetime | None = None,
    ) -> DiscoveryStallClock:
        selected = (
            self._now(None) if reached_at is None else _aware(reached_at, "reached_at")
        )
        return self._store.mark_discovery_reached(
            milestone,
            selected,
            self._run_generation_id,
        )

    def rearm_discovery_stall(self, milestone: str) -> DiscoveryStallClock:
        """Retract an unauthoritative reach without resetting elapsed time."""

        return self._store.rearm_discovery(
            milestone,
            self._run_generation_id,
        )

    @property
    def discovery_stall(self) -> DiscoveryStallClock:
        return self._store.discovery()

    def verify_integrity(self) -> None:
        self._store.verify_integrity()


__all__ = [
    "DayCycleInvocation",
    "DiscoveryStallClock",
    "DurableDayCycleBusyError",
    "DurableDayCycleError",
    "DurableDayCycleIntegrityError",
    "DurableDayCycleScheduler",
    "SQLiteDayCycleStateStore",
    "current_day_cycle_invocation",
    "nightly_occurrence_utc",
]
