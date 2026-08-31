"""Crash-durable flow evidence and honest M0.5 admission.

The runtime records what actually happened; this module never manufactures
progress.  A six-hour receipt can only be written from one uninterrupted
wall-clock session whose durable samples show collection, replay publication,
and learner updates advancing concurrently.  Replay publication and completed
learner updates may span more than one evidence cadence, but both progress gaps
are bounded.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
from threading import RLock

from autodidact.memory import AnchorRecord, Ledger

from .config import M05Thresholds
from .lifecycle import FLOW_COUNTER_NAMES


_SCHEMA_VERSION = 1
_AGENT_ANCHOR_SOURCES = frozenset({"actor", "director_seed", "hint_biased"})


def _concurrent_flow_interval(
    before: "RuntimeFlowSample",
    after: "RuntimeFlowSample",
) -> bool:
    return (
        after.observations > before.observations
        and after.actions > before.actions
        and after.replay_steps > before.replay_steps
        and after.learner_updates > before.learner_updates
    )


def _collection_interval(
    before: "RuntimeFlowSample",
    after: "RuntimeFlowSample",
) -> bool:
    return after.observations > before.observations and after.actions > before.actions


def _trusted_elapsed(
    before: "RuntimeFlowSample",
    after: "RuntimeFlowSample",
) -> float:
    monotonic_elapsed = after.elapsed_seconds - before.elapsed_seconds
    before_wall_time = datetime.fromisoformat(
        before.recorded_at_utc.replace("Z", "+00:00")
    )
    after_wall_time = datetime.fromisoformat(
        after.recorded_at_utc.replace("Z", "+00:00")
    )
    wall_elapsed = (after_wall_time - before_wall_time).total_seconds()
    # Both clocks must independently cover the claimed span.  Taking the
    # lower value prevents either clock from manufacturing soak duration.
    return min(monotonic_elapsed, wall_elapsed)


def _conservative_gap_elapsed(
    before: "RuntimeFlowSample",
    after: "RuntimeFlowSample",
) -> float:
    monotonic_elapsed = after.elapsed_seconds - before.elapsed_seconds
    before_wall_time = datetime.fromisoformat(
        before.recorded_at_utc.replace("Z", "+00:00")
    )
    after_wall_time = datetime.fromisoformat(
        after.recorded_at_utc.replace("Z", "+00:00")
    )
    wall_elapsed = (after_wall_time - before_wall_time).total_seconds()
    # A maximum-gap claim must pass both independent clocks.  Taking the
    # larger value prevents a stalled or slow clock from hiding a data-plane
    # outage; this is deliberately the inverse of the minimum-soak proof.
    return max(monotonic_elapsed, wall_elapsed)


def _progress_gap_summary(
    intervals: tuple[tuple["RuntimeFlowSample", "RuntimeFlowSample"], ...],
    *,
    initial: "RuntimeFlowSample",
    final: "RuntimeFlowSample",
    counter_name: str,
) -> tuple[float, float]:
    progress_sample = initial
    gaps: list[float] = []
    for before, after in intervals:
        if after.counters[counter_name] > before.counters[counter_name]:
            gaps.append(_conservative_gap_elapsed(progress_sample, after))
            progress_sample = after
    final_gap = _conservative_gap_elapsed(progress_sample, final)
    gaps.append(final_gap)
    return max(gaps), final_gap


@dataclass(frozen=True, slots=True)
class RuntimeFlowSample:
    session_id: str
    sequence: int
    recorded_at_utc: str
    elapsed_seconds: float
    observations: int
    actions: int
    replay_steps: int
    learner_updates: int
    ledger_events: int
    device_crashes: int
    pact_latency_p99_ms: float | None
    actor_entropy: float | None

    @property
    def counters(self) -> Mapping[str, int]:
        return {
            "observations": self.observations,
            "actions": self.actions,
            "replay_steps": self.replay_steps,
            "learner_updates": self.learner_updates,
            "ledger_events": self.ledger_events,
        }


@dataclass(frozen=True, slots=True)
class M05Evidence:
    session_id: str
    elapsed_seconds: float
    collection_steps: int
    gradient_steps: int
    ledger_event_delta: int
    overlap_intervals: int
    observed_max_replay_progress_gap_seconds: float
    final_replay_progress_gap_seconds: float
    observed_max_learner_progress_gap_seconds: float
    final_learner_progress_gap_seconds: float
    anchor_count: int
    non_agent_anchor_count: int
    max_device_crashes: int
    accepted: bool
    reasons: tuple[str, ...]


def _identifier(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
    ):
        raise ValueError(f"{name} must be a nonblank trimmed string")
    return value


def _finite_nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return selected


def _nonnegative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _utc_text(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("runtime evidence timestamps must be timezone-aware")
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    """Atomically replace one evidence artifact and fsync its contents."""

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".partial",
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


class RuntimeEvidenceStore:
    """SQLite WAL record of one or more real runtime lifetimes."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.database_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._initialize()
        except BaseException:
            self._connection.close()
            raise

    def _initialize(self) -> None:
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_evidence_metadata(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                ) WITHOUT ROWID
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_sessions(
                    session_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    config_sha256 TEXT NOT NULL,
                    boot_executable_sha256 TEXT NOT NULL
                ) WITHOUT ROWID
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_flow_samples(
                    session_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    elapsed_seconds REAL NOT NULL,
                    observations INTEGER NOT NULL,
                    actions INTEGER NOT NULL,
                    replay_steps INTEGER NOT NULL,
                    learner_updates INTEGER NOT NULL,
                    ledger_events INTEGER NOT NULL,
                    device_crashes INTEGER NOT NULL,
                    pact_latency_p99_ms REAL,
                    actor_entropy REAL,
                    PRIMARY KEY(session_id, sequence),
                    FOREIGN KEY(session_id) REFERENCES runtime_sessions(session_id)
                ) WITHOUT ROWID
                """
            )
            self._connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS runtime_sessions_no_update
                BEFORE UPDATE ON runtime_sessions BEGIN SELECT RAISE(ABORT, 'immutable'); END
                """
            )
            self._connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS runtime_sessions_no_delete
                BEFORE DELETE ON runtime_sessions BEGIN SELECT RAISE(ABORT, 'immutable'); END
                """
            )
            self._connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS runtime_samples_no_update
                BEFORE UPDATE ON runtime_flow_samples BEGIN SELECT RAISE(ABORT, 'immutable'); END
                """
            )
            self._connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS runtime_samples_no_delete
                BEFORE DELETE ON runtime_flow_samples BEGIN SELECT RAISE(ABORT, 'immutable'); END
                """
            )
            version = self._connection.execute(
                "SELECT value FROM runtime_evidence_metadata WHERE key='schema_version'"
            ).fetchone()
            if version is None:
                self._connection.execute(
                    "INSERT INTO runtime_evidence_metadata(key,value) VALUES('schema_version',?)",
                    (str(_SCHEMA_VERSION),),
                )
            elif version[0] != str(_SCHEMA_VERSION):
                raise RuntimeError("unsupported runtime evidence schema version")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "RuntimeEvidenceStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def start_session(
        self,
        *,
        session_id: str,
        run_id: str,
        started_at: datetime,
        config_sha256: str,
        boot_executable_sha256: str,
    ) -> None:
        selected_session = _identifier(session_id, "session_id")
        selected_run = _identifier(run_id, "run_id")
        for name, digest in (
            ("config_sha256", config_sha256),
            ("boot_executable_sha256", boot_executable_sha256),
        ):
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(f"{name} must be lowercase SHA-256")
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO runtime_sessions(
                    session_id,run_id,started_at_utc,config_sha256,
                    boot_executable_sha256
                ) VALUES(?,?,?,?,?)
                """,
                (
                    selected_session,
                    selected_run,
                    _utc_text(started_at),
                    config_sha256,
                    boot_executable_sha256,
                ),
            )

    def append_sample(
        self,
        *,
        session_id: str,
        recorded_at: datetime,
        elapsed_seconds: float,
        counters: Mapping[str, int],
        device_crashes: int,
        pact_latency_p99_ms: float | None,
        actor_entropy: float | None,
    ) -> RuntimeFlowSample:
        selected_session = _identifier(session_id, "session_id")
        if set(counters) != set(FLOW_COUNTER_NAMES):
            raise ValueError("runtime sample must contain exactly the flow counters")
        values = {
            name: _nonnegative_integer(counters[name], name)
            for name in FLOW_COUNTER_NAMES
        }
        elapsed = _finite_nonnegative(elapsed_seconds, "elapsed_seconds")
        crashes = _nonnegative_integer(device_crashes, "device_crashes")
        latency = (
            None
            if pact_latency_p99_ms is None
            else _finite_nonnegative(pact_latency_p99_ms, "pact_latency_p99_ms")
        )
        entropy = (
            None
            if actor_entropy is None
            else _finite_nonnegative(actor_entropy, "actor_entropy")
        )
        timestamp = _utc_text(recorded_at)
        recorded_at_utc = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        # RLock protects this connection; BEGIN IMMEDIATE additionally makes the
        # read-then-append sequence atomic across independent runtime processes
        # or a reopened store pointing at the same WAL database.
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                session = self._connection.execute(
                    """
                    SELECT started_at_utc FROM runtime_sessions WHERE session_id=?
                    """,
                    (selected_session,),
                ).fetchone()
                if session is None:
                    raise KeyError(f"unknown runtime session {selected_session!r}")
                started_at = datetime.fromisoformat(
                    str(session["started_at_utc"]).replace("Z", "+00:00")
                )
                if recorded_at_utc < started_at:
                    raise ValueError("runtime sample predates its session")

                previous = self._connection.execute(
                    """
                    SELECT * FROM runtime_flow_samples
                    WHERE session_id=? ORDER BY sequence DESC LIMIT 1
                    """,
                    (selected_session,),
                ).fetchone()
                sequence = 1 if previous is None else int(previous["sequence"]) + 1
                if previous is not None:
                    previous_recorded_at = datetime.fromisoformat(
                        str(previous["recorded_at_utc"]).replace("Z", "+00:00")
                    )
                    if recorded_at_utc < previous_recorded_at:
                        raise ValueError("runtime sample wall-clock time regressed")
                    if elapsed < float(previous["elapsed_seconds"]):
                        raise ValueError("runtime sample elapsed time regressed")
                    for name in FLOW_COUNTER_NAMES:
                        if values[name] < int(previous[name]):
                            raise ValueError(f"runtime counter {name!r} regressed")
                    if crashes < int(previous["device_crashes"]):
                        raise ValueError("device crash count regressed")
                self._connection.execute(
                    """
                    INSERT INTO runtime_flow_samples(
                        session_id,sequence,recorded_at_utc,elapsed_seconds,
                        observations,actions,replay_steps,learner_updates,ledger_events,
                        device_crashes,pact_latency_p99_ms,actor_entropy
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        selected_session,
                        sequence,
                        timestamp,
                        elapsed,
                        values["observations"],
                        values["actions"],
                        values["replay_steps"],
                        values["learner_updates"],
                        values["ledger_events"],
                        crashes,
                        latency,
                        entropy,
                    ),
                )
            except BaseException:
                self._connection.rollback()
                raise
            else:
                self._connection.commit()
        return RuntimeFlowSample(
            session_id=selected_session,
            sequence=sequence,
            recorded_at_utc=timestamp,
            elapsed_seconds=elapsed,
            observations=values["observations"],
            actions=values["actions"],
            replay_steps=values["replay_steps"],
            learner_updates=values["learner_updates"],
            ledger_events=values["ledger_events"],
            device_crashes=crashes,
            pact_latency_p99_ms=latency,
            actor_entropy=entropy,
        )

    def samples(self, session_id: str) -> tuple[RuntimeFlowSample, ...]:
        selected = _identifier(session_id, "session_id")
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM runtime_flow_samples
                WHERE session_id=? ORDER BY sequence
                """,
                (selected,),
            ).fetchall()
        return tuple(_sample_from_row(row) for row in rows)

    def evaluate_m0_5(
        self,
        session_id: str,
        thresholds: M05Thresholds,
        ledger: Ledger,
    ) -> M05Evidence:
        if not isinstance(thresholds, M05Thresholds):
            raise TypeError("thresholds must be M05Thresholds")
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be Ledger")
        samples = self.samples(session_id)
        reasons: list[str] = []
        if len(samples) < 2:
            reasons.append("at least two durable flow samples are required")
            first = last = samples[0] if samples else None
        else:
            first, last = samples[0], samples[-1]

        if first is None or last is None:
            elapsed = flow_elapsed = 0.0
            collection = gradient = ledger_delta = overlap = max_crashes = 0
            observed_max_replay_gap = final_replay_gap = 0.0
            observed_max_learner_gap = final_learner_gap = 0.0
            continuous_collection = False
            continuing_collection = continuing_gradient = 0
        else:
            elapsed = _trusted_elapsed(first, last)
            deltas = {
                name: last.counters[name] - first.counters[name]
                for name in FLOW_COUNTER_NAMES
            }
            collection = min(
                deltas["observations"],
                deltas["actions"],
                deltas["replay_steps"],
            )
            gradient = deltas["learner_updates"]
            ledger_delta = deltas["ledger_events"]
            intervals = tuple(zip(samples, samples[1:]))
            concurrent = tuple(
                _concurrent_flow_interval(before, after) for before, after in intervals
            )
            overlap = sum(concurrent)
            first_flow_index = next(
                (index for index, active in enumerate(concurrent) if active),
                None,
            )
            if first_flow_index is None:
                flow_elapsed = 0.0
                observed_max_replay_gap = final_replay_gap = 0.0
                observed_max_learner_gap = final_learner_gap = 0.0
                continuous_collection = False
                continuing_collection = continuing_gradient = 0
            else:
                # The first concurrent interval establishes that the complete
                # data plane is live.  Do not count its unobserved beginning as
                # soak time; require the full duration after its ending sample.
                flow_start = samples[first_flow_index + 1]
                flow_elapsed = _trusted_elapsed(flow_start, last)
                continuing_collection = min(
                    last.observations - flow_start.observations,
                    last.actions - flow_start.actions,
                    last.replay_steps - flow_start.replay_steps,
                )
                continuing_gradient = last.learner_updates - flow_start.learner_updates
                continuous_collection = all(
                    _collection_interval(before, after)
                    for before, after in intervals[first_flow_index + 1 :]
                )
                # Replay publication is shard-batched and learner updates count
                # completed optimizer steps.  Either can legitimately remain
                # in flight across several ~10 s samples, so requiring every
                # adjacent interval (or a lucky final interval) to advance is
                # structurally stronger than continuous work.  Retain every
                # sample and bound independent progress-observation gaps,
                # including each terminal tail so historical work cannot hide
                # a halted stamper or learner.
                progress_intervals = intervals[first_flow_index + 1 :]
                observed_max_replay_gap, final_replay_gap = _progress_gap_summary(
                    progress_intervals,
                    initial=flow_start,
                    final=last,
                    counter_name="replay_steps",
                )
                observed_max_learner_gap, final_learner_gap = _progress_gap_summary(
                    progress_intervals,
                    initial=flow_start,
                    final=last,
                    counter_name="learner_updates",
                )
            max_crashes = max(sample.device_crashes for sample in samples)

        anchors: list[AnchorRecord] = []
        non_agent = 0
        ledger.verify_integrity()
        for record in ledger.records(kind="anchor"):
            if not isinstance(record.payload, AnchorRecord):
                raise RuntimeError("ledger anchor row has the wrong payload type")
            anchors.append(record.payload)
            if record.payload.episode.source not in _AGENT_ANCHOR_SOURCES:
                non_agent += 1

        if elapsed < thresholds.soak_seconds:
            reasons.append(
                f"elapsed {elapsed:.3f}s is below required {thresholds.soak_seconds}s"
            )
        if collection < thresholds.min_collection_steps:
            reasons.append(
                f"collection progress {collection} is below required "
                f"{thresholds.min_collection_steps}"
            )
        if gradient < thresholds.min_gradient_steps:
            reasons.append(
                f"gradient progress {gradient} is below required "
                f"{thresholds.min_gradient_steps}"
            )
        if overlap <= 0:
            reasons.append(
                "no durable interval contains concurrent collection, replay, and "
                "learner progress"
            )
        if flow_elapsed < thresholds.soak_seconds:
            reasons.append(
                f"concurrent flow span {flow_elapsed:.3f}s is below required "
                f"{thresholds.soak_seconds}s after flow began"
            )
        if continuing_collection < thresholds.min_collection_steps:
            reasons.append(
                f"collection progress after flow began {continuing_collection} is "
                f"below required {thresholds.min_collection_steps}"
            )
        if continuing_gradient < thresholds.min_gradient_steps:
            reasons.append(
                f"gradient progress after flow began {continuing_gradient} is below "
                f"required {thresholds.min_gradient_steps}"
            )
        if observed_max_replay_gap > thresholds.max_replay_progress_gap_seconds:
            reasons.append(
                "replay progress gap "
                f"{observed_max_replay_gap:.3f}s exceeds allowed "
                f"{thresholds.max_replay_progress_gap_seconds}s"
            )
        if observed_max_learner_gap > thresholds.max_learner_progress_gap_seconds:
            reasons.append(
                "learner progress gap "
                f"{observed_max_learner_gap:.3f}s exceeds allowed "
                f"{thresholds.max_learner_progress_gap_seconds}s"
            )
        if not continuous_collection:
            reasons.append(
                "observation and action progress did not continue through every "
                "durable interval after flow began"
            )
        if max_crashes > thresholds.max_device_crashes:
            reasons.append(
                f"device crashes {max_crashes} exceed allowed "
                f"{thresholds.max_device_crashes}"
            )
        if non_agent > thresholds.max_non_agent_anchors:
            reasons.append(
                f"non-agent anchors {non_agent} exceed allowed "
                f"{thresholds.max_non_agent_anchors}"
            )
        return M05Evidence(
            session_id=_identifier(session_id, "session_id"),
            elapsed_seconds=elapsed,
            collection_steps=collection,
            gradient_steps=gradient,
            ledger_event_delta=ledger_delta,
            overlap_intervals=overlap,
            observed_max_replay_progress_gap_seconds=observed_max_replay_gap,
            final_replay_progress_gap_seconds=final_replay_gap,
            observed_max_learner_progress_gap_seconds=(observed_max_learner_gap),
            final_learner_progress_gap_seconds=final_learner_gap,
            anchor_count=len(anchors),
            non_agent_anchor_count=non_agent,
            max_device_crashes=max_crashes,
            accepted=not reasons,
            reasons=tuple(reasons),
        )

    def write_m0_5_receipt(
        self,
        path: str | Path,
        *,
        session_id: str,
        thresholds: M05Thresholds,
        ledger: Ledger,
    ) -> str:
        """Evaluate the durable sources and atomically publish only acceptance.

        Publication deliberately does not accept a precomputed ``M05Evidence``
        object: doing so would let a caller construct ``accepted=True`` without
        consulting the WAL samples or verified ledger.
        """

        evidence = self.evaluate_m0_5(session_id, thresholds, ledger)
        if not evidence.accepted:
            raise ValueError("refusing to publish a failed M0.5 receipt")
        envelope = {
            "schema_version": 1,
            "milestone": "M0.5",
            "evidence": asdict(evidence),
        }
        payload = _canonical_json_bytes(envelope)
        atomic_write_bytes(path, payload)
        return hashlib.sha256(payload).hexdigest()


def _sample_from_row(row: sqlite3.Row) -> RuntimeFlowSample:
    return RuntimeFlowSample(
        session_id=str(row["session_id"]),
        sequence=int(row["sequence"]),
        recorded_at_utc=str(row["recorded_at_utc"]),
        elapsed_seconds=float(row["elapsed_seconds"]),
        observations=int(row["observations"]),
        actions=int(row["actions"]),
        replay_steps=int(row["replay_steps"]),
        learner_updates=int(row["learner_updates"]),
        ledger_events=int(row["ledger_events"]),
        device_crashes=int(row["device_crashes"]),
        pact_latency_p99_ms=(
            None
            if row["pact_latency_p99_ms"] is None
            else float(row["pact_latency_p99_ms"])
        ),
        actor_entropy=(
            None if row["actor_entropy"] is None else float(row["actor_entropy"])
        ),
    )


__all__ = [
    "M05Evidence",
    "RuntimeEvidenceStore",
    "RuntimeFlowSample",
    "atomic_write_bytes",
]
