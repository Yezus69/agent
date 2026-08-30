"""Durable runtime flow evidence, audit publication, and live reporting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from threading import Condition, Event, RLock, Thread, current_thread
import time
from typing import Protocol, runtime_checkable

from autodidact.contracts import Alarm
from autodidact.evalx.history import EvaluationStore
from autodidact.evalx.report import (
    LedgerDigestEntry,
    SpeedTransitionStatus,
    render_dashboard,
    write_dashboard,
)
from autodidact.memory import AuditRecord, EvidenceRef, Ledger, LedgerRecord

from .config import M05Thresholds
from .lifecycle import RuntimeCounters
from .runtime_evidence import (
    M05Evidence,
    RuntimeEvidenceStore,
    RuntimeFlowSample,
    atomic_write_bytes,
)
from .speed_transitions import SpeedTransitionSnapshot


MetricProvider = Callable[[], float | None]
ElapsedProvider = Callable[[], float]
Clock = Callable[[], datetime]
LedgerEventSync = Callable[[], object]
SpeedTransitionProvider = Callable[[], SpeedTransitionSnapshot]


@runtime_checkable
class FleetCrashSource(Protocol):
    """The narrow portion of ``Sm64Fleet`` needed by observability."""

    @property
    def crash_count(self) -> int: ...


class RuntimeObservabilityState(str, Enum):
    NEW = "new"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class RuntimeObservabilityError(RuntimeError):
    """Base error for invalid state or durable observability failures."""


class RuntimeObservabilityTerminalError(RuntimeObservabilityError):
    def __init__(self, failure: BaseException) -> None:
        super().__init__(f"runtime observability failed: {failure}")
        self.failure = failure


class RuntimeObservabilityShutdownError(RuntimeObservabilityError):
    """The worker did not stop within its bounded shutdown interval."""


def _none_metric() -> None:
    return None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _nonblank(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
    ):
        raise ValueError(f"{name} must be a nonblank trimmed string")
    return value


def _positive_finite(value: object, name: str, *, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0 or selected > maximum:
        raise ValueError(f"{name} must be in (0, {maximum}]")
    return selected


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _recorded_at_ms(record: LedgerRecord) -> int:
    instant = datetime.fromisoformat(record.recorded_at.replace("Z", "+00:00"))
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise RuntimeObservabilityError("ledger record timestamp is not timezone-aware")
    return int(instant.timestamp() * 1_000)


class RuntimeObservabilityService:
    """Continuously publish evidence derived only from live durable sources.

    ``RuntimeEvidenceStore.start_session`` must have already committed
    ``session_id``.  The elapsed provider must use the runtime's monotonic
    power-on origin; it is deliberately required rather than inferred here.
    """

    def __init__(
        self,
        *,
        session_id: str,
        counters: RuntimeCounters,
        fleet: FleetCrashSource,
        evidence_store: RuntimeEvidenceStore,
        ledger: Ledger,
        evaluation_store: EvaluationStore,
        thresholds: M05Thresholds,
        evidence_root: str | Path,
        dashboard_path: str | Path,
        receipt_path: str | Path,
        elapsed_seconds: ElapsedProvider,
        pact_latency_p99_ms: MetricProvider = _none_metric,
        actor_entropy: MetricProvider = _none_metric,
        actor_speed_transitions: SpeedTransitionProvider | None = None,
        seed_speed_transitions: SpeedTransitionProvider | None = None,
        ledger_event_sync: LedgerEventSync | None = None,
        cadence_seconds: float = 10.0,
        clock: Clock = _utc_now,
        dashboard_title: str = "AUTODIDACT evaluation",
        digest_limit: int = 100,
        alarm_limit: int = 100,
        thread_name: str = "runtime-observability",
    ) -> None:
        self.session_id = _nonblank(session_id, "session_id")
        if not isinstance(counters, RuntimeCounters):
            raise TypeError("counters must be RuntimeCounters")
        if not isinstance(fleet, FleetCrashSource):
            raise TypeError("fleet must expose an integer crash_count property")
        if not isinstance(evidence_store, RuntimeEvidenceStore):
            raise TypeError("evidence_store must be RuntimeEvidenceStore")
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be Ledger")
        if not isinstance(evaluation_store, EvaluationStore):
            raise TypeError("evaluation_store must be EvaluationStore")
        if not isinstance(thresholds, M05Thresholds):
            raise TypeError("thresholds must be M05Thresholds")
        for name, provider in (
            ("elapsed_seconds", elapsed_seconds),
            ("pact_latency_p99_ms", pact_latency_p99_ms),
            ("actor_entropy", actor_entropy),
            ("clock", clock),
        ):
            if not callable(provider):
                raise TypeError(f"{name} must be callable")
        if ledger_event_sync is not None and not callable(ledger_event_sync):
            raise TypeError("ledger_event_sync must be callable or None")
        for name, provider in (
            ("actor_speed_transitions", actor_speed_transitions),
            ("seed_speed_transitions", seed_speed_transitions),
        ):
            if provider is not None and not callable(provider):
                raise TypeError(f"{name} must be callable or None")

        self.counters = counters
        self.fleet = fleet
        self.evidence_store = evidence_store
        self.ledger = ledger
        self.evaluation_store = evaluation_store
        self.thresholds = thresholds
        self.evidence_root = Path(evidence_root).expanduser().resolve()
        self.dashboard_path = Path(dashboard_path).expanduser().resolve()
        self.receipt_path = Path(receipt_path).expanduser().resolve()
        if len({self.dashboard_path, self.receipt_path}) != 2:
            raise ValueError("dashboard_path and receipt_path must be distinct")
        self.elapsed_seconds = elapsed_seconds
        self.pact_latency_p99_ms = pact_latency_p99_ms
        self.actor_entropy = actor_entropy
        self.actor_speed_transitions = actor_speed_transitions
        self.seed_speed_transitions = seed_speed_transitions
        self.ledger_event_sync = ledger_event_sync
        self.cadence_seconds = _positive_finite(
            cadence_seconds,
            "cadence_seconds",
            maximum=3_600.0,
        )
        if self.cadence_seconds < 0.01:
            raise ValueError("cadence_seconds must be at least 0.01")
        self.clock = clock
        self.dashboard_title = _nonblank(dashboard_title, "dashboard_title")
        self.digest_limit = _positive_integer(digest_limit, "digest_limit")
        self.alarm_limit = _positive_integer(alarm_limit, "alarm_limit")
        self.thread_name = _nonblank(thread_name, "thread_name")

        self._condition = Condition(RLock())
        self._transition_lock = RLock()
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._state = RuntimeObservabilityState.NEW
        self._failure: BaseException | None = None
        self._last_sample: RuntimeFlowSample | None = None
        self._last_m0_5: M05Evidence | None = None
        self._receipt_digest: str | None = None

    @property
    def state(self) -> RuntimeObservabilityState:
        with self._condition:
            return self._state

    @property
    def terminal_failure(self) -> BaseException | None:
        with self._condition:
            return self._failure

    @property
    def last_sample(self) -> RuntimeFlowSample | None:
        with self._condition:
            return self._last_sample

    @property
    def last_m0_5(self) -> M05Evidence | None:
        with self._condition:
            return self._last_m0_5

    @property
    def receipt_digest(self) -> str | None:
        with self._condition:
            return self._receipt_digest

    def start(self) -> "RuntimeObservabilityService":
        """Commit one complete observation synchronously, then start cadence."""

        with self._transition_lock:
            with self._condition:
                if self._state is RuntimeObservabilityState.RUNNING:
                    return self
                if self._state is not RuntimeObservabilityState.NEW:
                    raise RuntimeObservabilityError(
                        f"cannot start runtime observability from {self._state.value}"
                    )
                self._state = RuntimeObservabilityState.STARTING
                self._condition.notify_all()
            try:
                self._tick(reconcile=True)
                thread = Thread(
                    target=self._run,
                    name=self.thread_name,
                    daemon=False,
                )
                with self._condition:
                    self._thread = thread
                    self._state = RuntimeObservabilityState.RUNNING
                    thread.start()
                    self._condition.notify_all()
            except BaseException as error:
                self._set_failure(error)
                raise RuntimeObservabilityTerminalError(error) from error
        return self

    def stop(self, timeout: float = 30.0) -> None:
        selected_timeout = _positive_finite(
            timeout,
            "timeout",
            maximum=3_600.0,
        )
        with self._transition_lock:
            with self._condition:
                if self._state is RuntimeObservabilityState.NEW:
                    self._state = RuntimeObservabilityState.STOPPED
                    self._condition.notify_all()
                    return
                if self._state is RuntimeObservabilityState.STOPPED:
                    return
                if self._state is RuntimeObservabilityState.RUNNING:
                    self._state = RuntimeObservabilityState.STOPPING
                self._stop_event.set()
                thread = self._thread
                self._condition.notify_all()
            if thread is not None and thread is not current_thread():
                thread.join(selected_timeout)
                if thread.is_alive():
                    raise RuntimeObservabilityShutdownError(
                        "runtime observability did not stop within timeout"
                    )
            with self._condition:
                failure = self._failure
                self._state = (
                    RuntimeObservabilityState.FAILED
                    if failure is not None
                    else RuntimeObservabilityState.STOPPED
                )
                self._condition.notify_all()
            if failure is not None:
                raise RuntimeObservabilityTerminalError(failure) from failure

    def wait(self, timeout: float | None = None) -> bool:
        if timeout is not None:
            timeout = _positive_finite(timeout, "timeout", maximum=3_600.0)
        with self._condition:
            if self._state is RuntimeObservabilityState.NEW:
                raise RuntimeObservabilityError("runtime observability has not started")
            thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join(timeout)
            if thread.is_alive():
                return False
        self.raise_if_failed()
        return True

    def await_samples(self, minimum_sequence: int, timeout: float) -> bool:
        minimum = _positive_integer(minimum_sequence, "minimum_sequence")
        selected_timeout = _positive_finite(
            timeout,
            "timeout",
            maximum=3_600.0,
        )
        deadline = time.monotonic() + selected_timeout
        with self._condition:
            while (
                self._last_sample is None or self._last_sample.sequence < minimum
            ) and self._failure is None:
                if self._state in {
                    RuntimeObservabilityState.STOPPED,
                    RuntimeObservabilityState.FAILED,
                }:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._condition.wait(remaining)
            failure = self._failure
            reached = (
                self._last_sample is not None and self._last_sample.sequence >= minimum
            )
        if failure is not None:
            raise RuntimeObservabilityTerminalError(failure) from failure
        return reached

    def raise_if_failed(self) -> None:
        failure = self.terminal_failure
        if failure is not None:
            raise RuntimeObservabilityTerminalError(failure) from failure

    def render_dashboard_now(self) -> Path:
        """Render a fresh view without creating evaluation or ledger records."""

        self.ledger.verify_integrity()
        self._render_dashboard(self._speed_transition_statuses())
        return self.dashboard_path

    def _run(self) -> None:
        try:
            while not self._stop_event.wait(self.cadence_seconds):
                self._tick(reconcile=False)
        except BaseException as error:
            self._set_failure(error)
            return
        with self._condition:
            if self._state is not RuntimeObservabilityState.FAILED:
                self._state = RuntimeObservabilityState.STOPPED
            self._condition.notify_all()

    def _set_failure(self, error: BaseException) -> None:
        self._stop_event.set()
        with self._condition:
            if self._failure is None:
                self._failure = error
            self._state = RuntimeObservabilityState.FAILED
            self._condition.notify_all()

    def _tick(self, *, reconcile: bool) -> None:
        self.ledger.verify_integrity()
        speed_transitions = self._speed_transition_statuses()
        if reconcile:
            for existing in self.evidence_store.samples(self.session_id):
                self._publish_sample_audit(existing)

        if self.ledger_event_sync is not None:
            # Reconcile seed, anchor, tripwire, and day-cycle writers before the
            # immutable counter snapshot.  One shared callback owns de-duplication
            # across every ledger producer in the integrated runtime.
            self.ledger_event_sync()

        sample = self.evidence_store.append_sample(
            session_id=self.session_id,
            recorded_at=self.clock(),
            elapsed_seconds=self.elapsed_seconds(),
            counters=self.counters.snapshot(),
            device_crashes=self.fleet.crash_count,
            pact_latency_p99_ms=self.pact_latency_p99_ms(),
            actor_entropy=self.actor_entropy(),
        )
        self._publish_sample_audit(sample)
        self.ledger.verify_integrity()
        milestone = self.evidence_store.evaluate_m0_5(
            self.session_id,
            self.thresholds,
            self.ledger,
        )
        if self.receipt_path.exists() and not milestone.accepted:
            raise RuntimeObservabilityError(
                "M0.5 receipt exists before this session satisfies acceptance"
            )
        receipt_digest: str | None = None
        if milestone.accepted:
            receipt_digest = self.evidence_store.write_m0_5_receipt(
                self.receipt_path,
                session_id=self.session_id,
                thresholds=self.thresholds,
                ledger=self.ledger,
            )
        self._render_dashboard(speed_transitions)
        with self._condition:
            self._last_sample = sample
            self._last_m0_5 = milestone
            if receipt_digest is not None:
                self._receipt_digest = receipt_digest
            self._condition.notify_all()

    def _publish_sample_audit(self, sample: RuntimeFlowSample) -> None:
        payload = _canonical_json_bytes(
            {
                "kind": "runtime_flow_sample",
                "sample": asdict(sample),
                "schema_version": 1,
            }
        )
        digest = hashlib.sha256(payload).hexdigest()
        artifact = self.evidence_root / "runtime-flow" / f"sha256-{digest}.json"
        self._publish_immutable_artifact(artifact, payload)
        audit = AuditRecord(
            audit_id=f"runtime_flow_{digest}",
            subject_id=f"runtime-flow:{sample.session_id}:{sample.sequence}",
            auditor="runtime_observability",
            finding=(
                "Recorded live runtime counters, fleet crash count, and available "
                "policy-service metrics."
            ),
            evidence=(
                EvidenceRef(
                    uri=artifact.as_uri(),
                    sha256=f"sha256:{digest}",
                    note="Canonical durable runtime flow sample",
                    t_ms=int(sample.elapsed_seconds * 1_000),
                ),
            ),
        )
        event_id = f"audit:{audit.audit_id}"
        existing = self.ledger.get(event_id)
        self.ledger.append_audit(audit, event_id=event_id)
        if existing is None:
            if self.ledger_event_sync is None:
                self.counters.increment("ledger_events")
            else:
                self.ledger_event_sync()

    @staticmethod
    def _publish_immutable_artifact(path: Path, payload: bytes) -> None:
        if path.exists():
            if path.read_bytes() != payload:
                raise RuntimeObservabilityError(
                    f"content-addressed evidence is corrupt: {path}"
                )
            return
        atomic_write_bytes(path, payload)
        if path.read_bytes() != payload:
            raise RuntimeObservabilityError(
                f"content-addressed evidence verification failed: {path}"
            )

    def _speed_transition_statuses(self) -> tuple[SpeedTransitionStatus, ...]:
        statuses: list[SpeedTransitionStatus] = []
        for role, provider in (
            ("Actor fleet", self.actor_speed_transitions),
            ("Seed fleet", self.seed_speed_transitions),
        ):
            if provider is None:
                continue
            snapshot = provider()
            if type(snapshot) is not SpeedTransitionSnapshot:
                raise RuntimeObservabilityError(
                    f"{role} speed provider returned a noncanonical snapshot"
                )
            latest = snapshot.latest_request
            statuses.append(
                SpeedTransitionStatus(
                    role=role,
                    device_count=snapshot.device_count,
                    active_boundaries=snapshot.active_boundaries,
                    pending_devices=snapshot.pending_devices,
                    transitioning_devices=snapshot.transitioning_devices,
                    requests=snapshot.requests,
                    applications=snapshot.applications,
                    certified_reboots=snapshot.certified_reboots,
                    failures=snapshot.failures,
                    latest_target_speed_x=(None if latest is None else latest.speed_x),
                    pending_age_seconds=snapshot.pending_age_seconds,
                )
            )
        return tuple(statuses)

    def _render_dashboard(
        self,
        speed_transitions: tuple[SpeedTransitionStatus, ...],
    ) -> None:
        records = self.ledger.records()
        digest_records = records[-self.digest_limit :]
        alarm_records = tuple(record for record in records if record.kind == "alarm")[
            -self.alarm_limit :
        ]
        alarms: tuple[Alarm, ...] = tuple(
            record.payload
            for record in alarm_records
            if isinstance(record.payload, Alarm)
        )
        if len(alarms) != len(alarm_records):
            raise RuntimeObservabilityError("ledger alarm row has wrong payload type")
        ledger_digest = tuple(
            LedgerDigestEntry(
                at_ms=_recorded_at_ms(record),
                kind=record.kind,
                summary=record.event_id,
            )
            for record in digest_records
        )
        content = render_dashboard(
            self.evaluation_store.results(),
            alarms=alarms,
            ledger_digest=ledger_digest,
            speed_transitions=speed_transitions,
            title=self.dashboard_title,
        )
        write_dashboard(self.dashboard_path, content)


__all__ = [
    "Clock",
    "ElapsedProvider",
    "FleetCrashSource",
    "LedgerEventSync",
    "MetricProvider",
    "RuntimeObservabilityError",
    "RuntimeObservabilityService",
    "RuntimeObservabilityShutdownError",
    "RuntimeObservabilityState",
    "RuntimeObservabilityTerminalError",
    "SpeedTransitionProvider",
]
