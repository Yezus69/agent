"""Durable, evidence-only diagnosis for the discovery-stall tripwire.

The discovery alarm is intentionally not a passive notification.  Its action
captures the live S1/actor workers and devices, the complete S2 operational
snapshot, the rolling tripwire input, and the durable discovery clock.  Every
field is read from an injected live source.  Missing ratios remain ``None``;
this module never substitutes a healthy zero for unavailable evidence.

The controller has already appended the Alarm before invoking its action
sink.  This publisher verifies that receipt, writes content-addressed JSON,
and appends one idempotent AuditRecord keyed by the exact alarm identity.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from threading import RLock
from typing import Protocol

from autodidact.memory import AuditRecord, EvidenceRef, Ledger, LedgerRecord

from .durable_day_cycle import DiscoveryStallClock
from .hint_bias import S2HintBiasSnapshot, S2HintBiasState
from .runtime_evidence import atomic_write_bytes
from .tripwire_telemetry import (
    TripwireTelemetryMetrics,
    TripwireTelemetrySnapshot,
)
from .tripwires import (
    DisagreementRate,
    RewardRate,
    Tripwire,
    TripwireAction,
    TripwireDecision,
    TripwireInputs,
)


_AUDITOR = "autodidact.discovery_stall_diagnostic.v1"
_MAX_WORKERS = 128
_MAX_DEVICES = 128
_MAX_RECENT_ERRORS = 128
_MAX_ERROR_CHARACTERS = 4096


class DiscoveryStallDiagnosticError(RuntimeError):
    """Live discovery evidence was absent, malformed, or inconsistent."""


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return selected


def _utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _utc_text(value: datetime) -> str:
    return (
        _utc(value, "timestamp")
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class DiscoveryWorkerHealth:
    """One observed worker thread state."""

    name: str
    alive: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _identifier(self.name, "worker name"))
        if type(self.alive) is not bool:
            raise TypeError("worker alive must be a bool")


@dataclass(frozen=True, slots=True)
class DiscoveryDeviceHealth:
    """One observed native-device health boundary."""

    instance_id: int
    active: bool
    generation: int
    crash_count: int
    speed_x: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "instance_id",
            _nonnegative_int(self.instance_id, "device instance_id"),
        )
        if type(self.active) is not bool:
            raise TypeError("device active must be a bool")
        object.__setattr__(
            self,
            "generation",
            _nonnegative_int(self.generation, "device generation"),
        )
        object.__setattr__(
            self,
            "crash_count",
            _nonnegative_int(self.crash_count, "device crash_count"),
        )
        object.__setattr__(
            self,
            "speed_x",
            _positive_float(self.speed_x, "device speed_x"),
        )


@dataclass(frozen=True, slots=True)
class DiscoveryRuntimeHealth:
    """Exact worker/device partition used by S1 and actor collection."""

    s1_workers: tuple[DiscoveryWorkerHealth, ...]
    actor_workers: tuple[DiscoveryWorkerHealth, ...]
    s1_devices: tuple[DiscoveryDeviceHealth, ...]
    actor_devices: tuple[DiscoveryDeviceHealth, ...]
    s1_recent_errors: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, expected, maximum in (
            ("s1_workers", DiscoveryWorkerHealth, _MAX_WORKERS),
            ("actor_workers", DiscoveryWorkerHealth, _MAX_WORKERS),
            ("s1_devices", DiscoveryDeviceHealth, _MAX_DEVICES),
            ("actor_devices", DiscoveryDeviceHealth, _MAX_DEVICES),
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not values:
                raise ValueError(f"{name} must be a non-empty tuple")
            if len(values) > maximum or any(
                not isinstance(item, expected) for item in values
            ):
                raise ValueError(f"{name} is malformed or exceeds its bound")

        worker_names = tuple(
            item.name for item in (*self.s1_workers, *self.actor_workers)
        )
        if len(worker_names) != len(set(worker_names)):
            raise ValueError("discovery worker names must be unique")
        device_ids = tuple(
            item.instance_id for item in (*self.s1_devices, *self.actor_devices)
        )
        if len(device_ids) != len(set(device_ids)):
            raise ValueError("S1 and actor device assignments must be disjoint")

        errors = self.s1_recent_errors
        if not isinstance(errors, tuple) or len(errors) > _MAX_RECENT_ERRORS:
            raise ValueError("s1_recent_errors must be a bounded tuple")
        for error in errors:
            _identifier(error, "S1 recent error")
            if len(error) > _MAX_ERROR_CHARACTERS:
                raise ValueError("S1 recent error exceeds its evidence bound")


class WorkerHealthSource(Protocol):
    @property
    def name(self) -> str: ...

    def is_alive(self) -> bool: ...


class DeviceHealthSource(Protocol):
    @property
    def instance_id(self) -> int: ...

    @property
    def active(self) -> bool: ...

    @property
    def generation(self) -> int: ...

    @property
    def crash_count(self) -> int: ...

    @property
    def speed_x(self) -> float: ...


def snapshot_discovery_runtime_health(
    *,
    s1_workers: Iterable[WorkerHealthSource],
    actor_workers: Iterable[WorkerHealthSource],
    s1_devices: Iterable[DeviceHealthSource],
    actor_devices: Iterable[DeviceHealthSource],
    s1_recent_errors: Iterable[str],
) -> DiscoveryRuntimeHealth:
    """Own one bounded snapshot from the public worker/device health surfaces."""

    def workers(
        sources: Iterable[WorkerHealthSource],
    ) -> tuple[DiscoveryWorkerHealth, ...]:
        captured = tuple(
            DiscoveryWorkerHealth(source.name, source.is_alive()) for source in sources
        )
        return tuple(sorted(captured, key=lambda item: item.name))

    def devices(
        sources: Iterable[DeviceHealthSource],
    ) -> tuple[DiscoveryDeviceHealth, ...]:
        captured = tuple(
            DiscoveryDeviceHealth(
                instance_id=source.instance_id,
                active=source.active,
                generation=source.generation,
                crash_count=source.crash_count,
                speed_x=source.speed_x,
            )
            for source in sources
        )
        return tuple(sorted(captured, key=lambda item: item.instance_id))

    return DiscoveryRuntimeHealth(
        s1_workers=workers(s1_workers),
        actor_workers=workers(actor_workers),
        s1_devices=devices(s1_devices),
        actor_devices=devices(actor_devices),
        s1_recent_errors=tuple(s1_recent_errors),
    )


RuntimeHealthProvider = Callable[[], DiscoveryRuntimeHealth]
S2HealthProvider = Callable[[], S2HintBiasSnapshot]
TelemetryProvider = Callable[[], TripwireTelemetrySnapshot]
DiscoveryClockProvider = Callable[[], DiscoveryStallClock]


@dataclass(frozen=True, slots=True)
class DiscoveryDiagnosticReceipt:
    alarm_id: str
    event_id: str
    artifact_path: Path
    sha256: str
    ledger_sequence: int
    reused: bool


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


_S2_COUNTERS = (
    "environment_count",
    "workers_alive",
    "active_decisions",
    "pending_requests",
    "available_hints",
    "requests",
    "context_rejected_requests",
    "coalesced_requests",
    "episode_boundaries",
    "decisions_started",
    "decisions_completed",
    "hints_published",
    "declared_done_discarded",
    "superseded_decisions",
    "expired_hints",
    "hints_returned",
    "mix_decisions",
    "hint_selections",
    "recoverable_failures",
    "failures",
)


def _s2_payload(snapshot: S2HintBiasSnapshot) -> dict[str, object]:
    if not isinstance(snapshot, S2HintBiasSnapshot):
        raise TypeError("S2 health provider must return S2HintBiasSnapshot")
    if not isinstance(snapshot.state, S2HintBiasState):
        raise DiscoveryStallDiagnosticError("S2 snapshot has an invalid state")
    for name in _S2_COUNTERS:
        _nonnegative_int(getattr(snapshot, name), f"S2 {name}")
    for bounded in (
        "workers_alive",
        "active_decisions",
        "pending_requests",
        "available_hints",
    ):
        if getattr(snapshot, bounded) > snapshot.environment_count:
            raise DiscoveryStallDiagnosticError(
                f"S2 {bounded} exceeds its environment count"
            )
    if snapshot.failure_env_id is not None:
        _identifier(snapshot.failure_env_id, "S2 failure_env_id")
    if snapshot.last_recoverable_error is not None:
        _identifier(snapshot.last_recoverable_error, "S2 last_recoverable_error")

    raw = asdict(snapshot)
    raw["state"] = snapshot.state.value
    return {
        "snapshot": raw,
        "observed_ratios": {
            "coalesced_requests_per_request": _ratio(
                snapshot.coalesced_requests,
                snapshot.requests,
            ),
            "context_rejections_per_request": _ratio(
                snapshot.context_rejected_requests,
                snapshot.requests,
            ),
            "decisions_completed_per_started": _ratio(
                snapshot.decisions_completed,
                snapshot.decisions_started,
            ),
            "hints_published_per_completed_decision": _ratio(
                snapshot.hints_published,
                snapshot.decisions_completed,
            ),
            "hints_returned_per_published_hint": _ratio(
                snapshot.hints_returned,
                snapshot.hints_published,
            ),
            "hint_selections_per_mix_decision": _ratio(
                snapshot.hint_selections,
                snapshot.mix_decisions,
            ),
        },
    }


def _disagreement_payload(value: DisagreementRate) -> dict[str, int]:
    return {"disagreements": value.disagreements, "total": value.total}


def _reward_payload(value: RewardRate) -> dict[str, float]:
    return {"current": value.current, "median_24h": value.median_24h}


def _inputs_payload(inputs: TripwireInputs) -> dict[str, object]:
    if not isinstance(inputs, TripwireInputs):
        raise TypeError("telemetry inputs must be TripwireInputs")
    return {
        "act_latency_p99_ms": inputs.act_latency_p99_ms,
        "actor_entropy": inputs.actor_entropy,
        "audit_goal_families": {
            name: _disagreement_payload(value)
            for name, value in sorted(inputs.audit_goal_families.items())
        },
        "discovery_elapsed_seconds": inputs.discovery_elapsed_seconds,
        "discovery_reached": inputs.discovery_reached,
        "discovery_target": inputs.discovery_target,
        "judge_channels": {
            name: _disagreement_payload(value)
            for name, value in sorted(inputs.judge_channels.items())
        },
        "reward_channels": {
            name: _reward_payload(value)
            for name, value in sorted(inputs.reward_channels.items())
        },
        "rl_return_flat": inputs.rl_return_flat,
        "seconds_without_frontier": inputs.seconds_without_frontier,
        "self_imitation_loss_increasing": inputs.self_imitation_loss_increasing,
        "stall_region": inputs.stall_region,
    }


def _metrics_payload(metrics: TripwireTelemetryMetrics) -> dict[str, object]:
    if not isinstance(metrics, TripwireTelemetryMetrics):
        raise TypeError("telemetry metrics must be TripwireTelemetryMetrics")
    integer_fields = (
        "ledger_sequence",
        "frontier_entries",
        "learner_history_samples",
        "reward_history_samples",
        "judge_window_samples",
        "audit_window_samples",
        "pending_verdict_attempts",
        "evicted_unpaired_attempts",
        "collapse_pair_samples",
    )
    for name in integer_fields:
        _nonnegative_int(getattr(metrics, name), f"telemetry {name}")
    if type(metrics.collapse_trend_ready) is not bool:
        raise TypeError("telemetry collapse_trend_ready must be a bool")
    latest = metrics.latest_frontier_at_utc
    if latest is not None:
        latest = _utc_text(latest)
    return {
        **{name: getattr(metrics, name) for name in integer_fields},
        "available_signals": sorted(metrics.available_signals),
        "checker_channels": sorted(metrics.checker_channels),
        "collapse_trend_ready": metrics.collapse_trend_ready,
        "goal_families": sorted(metrics.goal_families),
        "latest_frontier_at_utc": latest,
        "reward_channels": sorted(metrics.reward_channels),
    }


def _telemetry_payload(
    snapshot: TripwireTelemetrySnapshot,
) -> dict[str, object]:
    if not isinstance(snapshot, TripwireTelemetrySnapshot):
        raise TypeError("telemetry provider must return TripwireTelemetrySnapshot")
    return {
        "inputs": _inputs_payload(snapshot.inputs),
        "metrics": _metrics_payload(snapshot.metrics),
    }


def _clock_payload(
    clock: DiscoveryStallClock,
    captured_at: datetime,
) -> dict[str, object]:
    if not isinstance(clock, DiscoveryStallClock):
        raise TypeError("discovery provider must return DiscoveryStallClock")
    if type(clock.armed) is not bool:
        raise TypeError("discovery clock armed must be a bool")
    milestone = clock.milestone
    if milestone is not None:
        milestone = _identifier(milestone, "discovery clock milestone")
    origin = None if clock.origin_utc is None else _utc(clock.origin_utc, "origin")
    reached = (
        None
        if clock.reached_at_utc is None
        else _utc(clock.reached_at_utc, "reached_at")
    )
    if clock.armed:
        if milestone is None or origin is None or reached is not None:
            raise DiscoveryStallDiagnosticError("armed discovery clock is malformed")
    elif origin is not None or ((milestone is None) != (reached is None)):
        raise DiscoveryStallDiagnosticError("disarmed discovery clock is malformed")
    return {
        "armed": clock.armed,
        "elapsed_seconds_at_capture": clock.elapsed_seconds(captured_at),
        "milestone": milestone,
        "origin_utc": None if origin is None else _utc_text(origin),
        "reached_at_utc": None if reached is None else _utc_text(reached),
    }


class DiscoveryStallDiagnosticAction:
    """Idempotent Alarm action that publishes one complete live diagnosis."""

    def __init__(
        self,
        *,
        ledger: Ledger,
        evidence_root: str | Path,
        runtime_health: RuntimeHealthProvider,
        s2_health: S2HealthProvider,
        telemetry: TelemetryProvider,
        discovery_clock: DiscoveryClockProvider,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(ledger, Ledger):
            raise TypeError("ledger must be Ledger")
        for provider, name in (
            (runtime_health, "runtime_health"),
            (s2_health, "s2_health"),
            (telemetry, "telemetry"),
            (discovery_clock, "discovery_clock"),
        ):
            if not callable(provider):
                raise TypeError(f"{name} must be callable")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None")
        self.ledger = ledger
        self.evidence_root = Path(evidence_root).expanduser().resolve()
        self.runtime_health = runtime_health
        self.s2_health = s2_health
        self.telemetry = telemetry
        self.discovery_clock = discovery_clock
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = RLock()

    def __call__(self, decision: TripwireDecision) -> DiscoveryDiagnosticReceipt:
        if not isinstance(decision, TripwireDecision):
            raise TypeError("decision must be TripwireDecision")
        if (
            decision.tripwire is not Tripwire.DISCOVERY_STALL
            or decision.action is not TripwireAction.NOTIFY_DISCOVERY_STALL
            or decision.alarm is None
        ):
            raise ValueError("diagnostic action requires an alarmed discovery stall")

        alarm = decision.alarm
        event_id = f"audit:discovery-stall-diagnostic:{alarm.alarm_id}"
        with self._lock:
            self.ledger.verify_integrity()
            alarm_record = self._alarm_record(decision)
            existing = self.ledger.get(event_id)
            if existing is not None:
                return self._existing_receipt(
                    decision,
                    event_id,
                    alarm_record,
                    existing,
                )

            captured_at = _utc(self.clock(), "diagnostic clock")
            runtime = self.runtime_health()
            if not isinstance(runtime, DiscoveryRuntimeHealth):
                raise TypeError("runtime_health must return DiscoveryRuntimeHealth")
            s2 = self.s2_health()
            telemetry = self.telemetry()
            discovery = self.discovery_clock()
            payload = {
                "alarm": alarm.model_dump(mode="json"),
                "alarm_ledger_receipt": {
                    "event_id": alarm_record.event_id,
                    "previous_hash": alarm_record.previous_hash,
                    "record_hash": alarm_record.record_hash,
                    "recorded_at_utc": alarm_record.recorded_at,
                    "sequence": alarm_record.sequence,
                },
                "captured_at_utc": _utc_text(captured_at),
                "decision": {
                    "action": decision.action.value,
                    "subject": decision.subject,
                    "tripwire": decision.tripwire.value,
                },
                "discovery_clock": _clock_payload(discovery, captured_at),
                "kind": "discovery_stall_diagnostic",
                "runtime_health": asdict(runtime),
                "s2_hint_bias": _s2_payload(s2),
                "schema_version": 1,
                "tripwire_telemetry": _telemetry_payload(telemetry),
            }
            content = _canonical_bytes(payload)
            digest = hashlib.sha256(content).hexdigest()
            artifact = self.evidence_root / f"sha256-{digest}.json"
            self._publish_artifact(artifact, content)

            s1_workers_alive = sum(item.alive for item in runtime.s1_workers)
            s1_devices_active = sum(item.active for item in runtime.s1_devices)
            actor_devices_active = sum(item.active for item in runtime.actor_devices)
            audit = AuditRecord(
                audit_id=f"discovery-stall-diagnostic:{alarm.alarm_id}",
                subject_id=alarm.alarm_id,
                auditor=_AUDITOR,
                finding=(
                    f"Captured live discovery-stall diagnosis for {decision.subject}; "
                    f"S1 workers alive={s1_workers_alive}/{len(runtime.s1_workers)}, "
                    f"S1 devices active={s1_devices_active}/{len(runtime.s1_devices)}, "
                    f"actor devices active={actor_devices_active}/"
                    f"{len(runtime.actor_devices)}. Unavailable ratios remain null; "
                    "no health value was imputed."
                ),
                evidence=(
                    EvidenceRef(
                        uri=artifact.as_uri(),
                        sha256=f"sha256:{digest}",
                        note=(
                            "Canonical live S1/actor/device, S2 hint-quality, "
                            "tripwire telemetry, and discovery-clock snapshot"
                        ),
                    ),
                ),
            )
            record = self.ledger.append_audit(audit, event_id=event_id)
            if record.sequence <= alarm_record.sequence:
                raise DiscoveryStallDiagnosticError(
                    "diagnostic audit did not follow its Alarm receipt"
                )
            return DiscoveryDiagnosticReceipt(
                alarm_id=alarm.alarm_id,
                event_id=event_id,
                artifact_path=artifact,
                sha256=digest,
                ledger_sequence=record.sequence,
                reused=False,
            )

    def _alarm_record(self, decision: TripwireDecision) -> LedgerRecord:
        assert decision.alarm is not None
        event_id = f"alarm:{decision.alarm.alarm_id}"
        record = self.ledger.get(event_id)
        if record is None or record.kind != "alarm" or record.payload != decision.alarm:
            raise DiscoveryStallDiagnosticError(
                "discovery diagnostic requires its exact prior Alarm receipt"
            )
        return record

    def _existing_receipt(
        self,
        decision: TripwireDecision,
        event_id: str,
        alarm_record: LedgerRecord,
        record: LedgerRecord,
    ) -> DiscoveryDiagnosticReceipt:
        alarm = decision.alarm
        assert alarm is not None
        expected_audit_id = f"discovery-stall-diagnostic:{alarm.alarm_id}"
        audit = record.payload
        if (
            record.kind != "audit"
            or not isinstance(audit, AuditRecord)
            or audit.audit_id != expected_audit_id
            or audit.subject_id != alarm.alarm_id
            or audit.auditor != _AUDITOR
            or len(audit.evidence) != 1
            or record.sequence <= alarm_record.sequence
        ):
            raise DiscoveryStallDiagnosticError(
                "existing diagnostic event does not match its alarm"
            )
        evidence = audit.evidence[0]
        prefix = "sha256:"
        if not evidence.sha256.startswith(prefix):
            raise DiscoveryStallDiagnosticError("diagnostic evidence lacks SHA-256")
        digest = evidence.sha256.removeprefix(prefix)
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise DiscoveryStallDiagnosticError("diagnostic evidence digest is invalid")
        artifact = self.evidence_root / f"sha256-{digest}.json"
        if evidence.uri != artifact.as_uri() or not artifact.is_file():
            raise DiscoveryStallDiagnosticError(
                "diagnostic evidence artifact is absent or outside its root"
            )
        content = artifact.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise DiscoveryStallDiagnosticError("diagnostic evidence is corrupt")
        try:
            payload = json.loads(content)
            payload_alarm_id = payload["alarm"]["alarm_id"]
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise DiscoveryStallDiagnosticError(
                "diagnostic evidence payload is malformed"
            ) from error
        if payload_alarm_id != alarm.alarm_id:
            raise DiscoveryStallDiagnosticError(
                "diagnostic artifact names a different alarm"
            )
        return DiscoveryDiagnosticReceipt(
            alarm_id=alarm.alarm_id,
            event_id=event_id,
            artifact_path=artifact,
            sha256=digest,
            ledger_sequence=record.sequence,
            reused=True,
        )

    @staticmethod
    def _publish_artifact(path: Path, content: bytes) -> None:
        if path.exists():
            if path.read_bytes() != content:
                raise DiscoveryStallDiagnosticError(
                    f"content-addressed diagnostic is corrupt: {path}"
                )
            return
        atomic_write_bytes(path, content)
        if path.read_bytes() != content:
            raise DiscoveryStallDiagnosticError(
                "content-addressed diagnostic verification failed"
            )


__all__ = [
    "DeviceHealthSource",
    "DiscoveryDiagnosticReceipt",
    "DiscoveryDeviceHealth",
    "DiscoveryRuntimeHealth",
    "DiscoveryStallDiagnosticAction",
    "DiscoveryStallDiagnosticError",
    "DiscoveryWorkerHealth",
    "WorkerHealthSource",
    "snapshot_discovery_runtime_health",
]
