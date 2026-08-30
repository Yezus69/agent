from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import pytest

from autodidact.contracts import Alarm
from autodidact.memory import AuditRecord, Ledger
from autodidact.orchestrator.discovery_diagnostic import (
    DiscoveryDeviceHealth,
    DiscoveryRuntimeHealth,
    DiscoveryStallDiagnosticAction,
    DiscoveryStallDiagnosticError,
    DiscoveryWorkerHealth,
    snapshot_discovery_runtime_health,
)
from autodidact.orchestrator.durable_day_cycle import DiscoveryStallClock
from autodidact.orchestrator.hint_bias import (
    S2HintBiasSnapshot,
    S2HintBiasState,
)
from autodidact.orchestrator.tripwire_telemetry import (
    TripwireTelemetryMetrics,
    TripwireTelemetrySnapshot,
)
from autodidact.orchestrator.tripwires import (
    Tripwire,
    TripwireAction,
    TripwireDecision,
    TripwireInputs,
)


NOW = datetime(2026, 8, 30, 18, 0, tzinfo=timezone.utc)


def _decision(subject: str = "first_course") -> TripwireDecision:
    digest = hashlib.sha256(f"discovery:{subject}".encode()).hexdigest()
    alarm = Alarm(
        alarm_id=f"tripwire:discovery_stall:{digest}",
        tripwire="discovery_stall",
        severity="critical",
        detail=f"{subject} has not been discovered within its wall-clock budget",
        action_taken="notify",
    )
    return TripwireDecision(
        tripwire=Tripwire.DISCOVERY_STALL,
        subject=subject,
        action=TripwireAction.NOTIFY_DISCOVERY_STALL,
        alarm=alarm,
    )


def _runtime_health() -> DiscoveryRuntimeHealth:
    return DiscoveryRuntimeHealth(
        s1_workers=(
            DiscoveryWorkerHealth("autodidact-s1-10", True),
            DiscoveryWorkerHealth("autodidact-s1-11", False),
        ),
        actor_workers=(DiscoveryWorkerHealth("autodidact-actor-collection", True),),
        s1_devices=(
            DiscoveryDeviceHealth(10, True, 1, 1, 4.0),
            DiscoveryDeviceHealth(11, False, 2, 2, 4.0),
        ),
        actor_devices=(DiscoveryDeviceHealth(0, True, 0, 0, 4.0),),
        s1_recent_errors=("CultureTransportError: request timed out",),
    )


def _s2_snapshot(*, populated: bool = True) -> S2HintBiasSnapshot:
    scale = int(populated)
    return S2HintBiasSnapshot(
        state=S2HintBiasState.RUNNING,
        environment_count=10,
        max_concurrent_decisions=2,
        workers_alive=10,
        active_decisions=2 * scale,
        pending_requests=3 * scale,
        available_hints=1 * scale,
        requests=100 * scale,
        context_rejected_requests=5 * scale,
        coalesced_requests=25 * scale,
        episode_boundaries=10,
        decisions_started=50 * scale,
        decisions_completed=40 * scale,
        hints_published=30 * scale,
        declared_done_discarded=2 * scale,
        superseded_decisions=4 * scale,
        expired_hints=3 * scale,
        hints_returned=15 * scale,
        mix_decisions=10 * scale,
        hint_selections=2 * scale,
        recoverable_failures=1 * scale,
        failures=0,
        failure_env_id=None,
        last_recoverable_error=(
            "CultureTransportError: retry exhausted" if populated else None
        ),
    )


def _telemetry() -> TripwireTelemetrySnapshot:
    return TripwireTelemetrySnapshot(
        inputs=TripwireInputs(
            judge_channels={},
            audit_goal_families={},
            reward_channels={},
            seconds_without_frontier=14_500.0,
            stall_region="sm64.castle_grounds",
            discovery_target="first_course",
            discovery_elapsed_seconds=14_500.0,
            discovery_reached=False,
            act_latency_p99_ms=None,
            actor_entropy=None,
        ),
        metrics=TripwireTelemetryMetrics(
            ledger_sequence=7,
            frontier_entries=0,
            latest_frontier_at_utc=None,
            learner_history_samples=0,
            reward_history_samples=0,
            judge_window_samples=0,
            audit_window_samples=0,
            pending_verdict_attempts=0,
            evicted_unpaired_attempts=0,
            collapse_pair_samples=0,
            collapse_trend_ready=False,
            available_signals=frozenset({"discovery_stall", "frontier"}),
            checker_channels=frozenset(),
            goal_families=frozenset(),
            reward_channels=frozenset(),
        ),
    )


def _discovery_clock() -> DiscoveryStallClock:
    return DiscoveryStallClock(
        milestone="first_course",
        origin_utc=NOW - timedelta(seconds=14_500),
        armed=True,
        reached_at_utc=None,
    )


def _action(
    ledger: Ledger,
    root: Path,
    *,
    s2: S2HintBiasSnapshot | None = None,
) -> DiscoveryStallDiagnosticAction:
    return DiscoveryStallDiagnosticAction(
        ledger=ledger,
        evidence_root=root,
        runtime_health=_runtime_health,
        s2_health=lambda: s2 or _s2_snapshot(),
        telemetry=_telemetry,
        discovery_clock=_discovery_clock,
        clock=lambda: NOW,
    )


def test_discovery_diagnostic_publishes_live_content_addressed_evidence(
    tmp_path: Path,
) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        decision = _decision()
        assert decision.alarm is not None
        alarm_record = ledger.append_alarm(decision.alarm)
        action = _action(ledger, tmp_path / "evidence")

        receipt = action(decision)

        assert not receipt.reused
        assert receipt.ledger_sequence > alarm_record.sequence
        assert receipt.artifact_path.name == f"sha256-{receipt.sha256}.json"
        payload = json.loads(receipt.artifact_path.read_bytes())
        assert payload["alarm"]["alarm_id"] == decision.alarm.alarm_id
        assert payload["alarm_ledger_receipt"]["sequence"] == alarm_record.sequence
        assert payload["runtime_health"]["s1_workers"] == [
            {"alive": True, "name": "autodidact-s1-10"},
            {"alive": False, "name": "autodidact-s1-11"},
        ]
        assert payload["runtime_health"]["s1_devices"][1] == {
            "active": False,
            "crash_count": 2,
            "generation": 2,
            "instance_id": 11,
            "speed_x": 4.0,
        }
        assert payload["runtime_health"]["s1_recent_errors"] == [
            "CultureTransportError: request timed out"
        ]
        ratios = payload["s2_hint_bias"]["observed_ratios"]
        assert payload["s2_hint_bias"]["snapshot"]["max_concurrent_decisions"] == 2
        assert ratios["coalesced_requests_per_request"] == 0.25
        assert ratios["decisions_completed_per_started"] == 0.8
        assert ratios["hint_selections_per_mix_decision"] == 0.2
        assert payload["discovery_clock"]["elapsed_seconds_at_capture"] == 14_500.0
        assert payload["tripwire_telemetry"]["inputs"]["actor_entropy"] is None

        record = ledger.get(receipt.event_id)
        assert record is not None and record.kind == "audit"
        assert isinstance(record.payload, AuditRecord)
        assert record.payload.subject_id == decision.alarm.alarm_id
        assert record.payload.evidence[0].sha256 == f"sha256:{receipt.sha256}"


def test_discovery_diagnostic_is_idempotent_without_resampling(
    tmp_path: Path,
) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        decision = _decision()
        assert decision.alarm is not None
        ledger.append_alarm(decision.alarm)
        calls = 0

        def runtime_health() -> DiscoveryRuntimeHealth:
            nonlocal calls
            calls += 1
            return _runtime_health()

        action = DiscoveryStallDiagnosticAction(
            ledger=ledger,
            evidence_root=tmp_path / "evidence",
            runtime_health=runtime_health,
            s2_health=_s2_snapshot,
            telemetry=_telemetry,
            discovery_clock=_discovery_clock,
            clock=lambda: NOW,
        )
        first = action(decision)
        second = action(decision)

        assert calls == 1
        assert second.reused
        assert second.sha256 == first.sha256
        assert second.ledger_sequence == first.ledger_sequence
        records = ledger.records(kind="audit")
        assert len(records) == 1


def test_discovery_diagnostic_requires_alarm_before_action(tmp_path: Path) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        action = _action(ledger, tmp_path / "evidence")

        with pytest.raises(
            DiscoveryStallDiagnosticError,
            match="prior Alarm receipt",
        ):
            action(_decision())

        assert not (tmp_path / "evidence").exists()
        assert ledger.records(kind="audit") == ()


def test_discovery_diagnostic_keeps_unavailable_s2_ratios_null(
    tmp_path: Path,
) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        decision = _decision()
        assert decision.alarm is not None
        ledger.append_alarm(decision.alarm)
        receipt = _action(
            ledger,
            tmp_path / "evidence",
            s2=_s2_snapshot(populated=False),
        )(decision)

        payload = json.loads(receipt.artifact_path.read_bytes())
        ratios = payload["s2_hint_bias"]["observed_ratios"]
        assert ratios
        assert all(value is None for value in ratios.values())
        assert payload["s2_hint_bias"]["snapshot"]["requests"] == 0
        assert payload["tripwire_telemetry"]["inputs"]["act_latency_p99_ms"] is None


def test_discovery_diagnostic_rejects_corrupt_existing_artifact(
    tmp_path: Path,
) -> None:
    with Ledger(tmp_path / "ledger.sqlite") as ledger:
        decision = _decision()
        assert decision.alarm is not None
        ledger.append_alarm(decision.alarm)
        action = _action(ledger, tmp_path / "evidence")
        receipt = action(decision)
        receipt.artifact_path.write_bytes(b"corrupt")

        with pytest.raises(DiscoveryStallDiagnosticError, match="corrupt"):
            action(decision)


@dataclass
class _Worker:
    name: str
    alive: bool

    def is_alive(self) -> bool:
        return self.alive


@dataclass
class _Device:
    instance_id: int
    active: bool
    generation: int
    crash_count: int
    speed_x: float


def test_runtime_health_snapshot_reads_and_sorts_live_sources() -> None:
    snapshot = snapshot_discovery_runtime_health(
        s1_workers=(_Worker("s1-b", False), _Worker("s1-a", True)),
        actor_workers=(_Worker("actor", True),),
        s1_devices=(
            _Device(11, False, 2, 3, 3.2),
            _Device(10, True, 0, 0, 3.2),
        ),
        actor_devices=(_Device(0, True, 1, 1, 3.2),),
        s1_recent_errors=("RuntimeError: failed seed attempt",),
    )

    assert tuple(item.name for item in snapshot.s1_workers) == ("s1-a", "s1-b")
    assert tuple(item.instance_id for item in snapshot.s1_devices) == (10, 11)
    assert snapshot.s1_devices[1].crash_count == 3
    assert snapshot.s1_recent_errors == ("RuntimeError: failed seed attempt",)


def test_runtime_health_snapshot_rejects_overlapping_device_assignments() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        snapshot_discovery_runtime_health(
            s1_workers=(_Worker("s1", True),),
            actor_workers=(_Worker("actor", True),),
            s1_devices=(_Device(0, True, 0, 0, 4.0),),
            actor_devices=(_Device(0, True, 0, 0, 4.0),),
            s1_recent_errors=(),
        )
