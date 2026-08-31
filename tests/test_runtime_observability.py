from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import time

import pytest

from autodidact.contracts import Alarm
from autodidact.evalx.history import (
    EvaluationResult,
    EvaluationStore,
    GoalFamilyScore,
)
from autodidact.memory import AuditRecord, Ledger
from autodidact.orchestrator.config import M05Thresholds
from autodidact.orchestrator.lifecycle import FLOW_COUNTER_NAMES, RuntimeCounters
from autodidact.orchestrator.runtime_evidence import RuntimeEvidenceStore
from autodidact.orchestrator.runtime_observability import (
    RuntimeObservabilityError,
    RuntimeObservabilityService,
    RuntimeObservabilityState,
    RuntimeObservabilityTerminalError,
)
from autodidact.orchestrator.speed_transitions import (
    SpeedChangeRequest,
    SpeedTransitionSnapshot,
)


STARTED_AT = datetime(2026, 8, 30, 12, 0, tzinfo=timezone.utc)
SESSION_ID = "session_observability"


class _ManualRuntime:
    def __init__(self) -> None:
        self.elapsed = 0.0

    def advance(self, seconds: float) -> None:
        self.elapsed += seconds

    def clock(self) -> datetime:
        return STARTED_AT + timedelta(seconds=self.elapsed)

    def elapsed_seconds(self) -> float:
        return self.elapsed


class _Fleet:
    def __init__(self, crashes: int = 0) -> None:
        self.crashes = crashes
        self.failure: BaseException | None = None

    @property
    def crash_count(self) -> int:
        if self.failure is not None:
            raise self.failure
        return self.crashes


def _thresholds(
    *,
    soak_seconds: int = 21_600,
    max_replay_progress_gap_seconds: int = 300,
    max_learner_progress_gap_seconds: int = 300,
) -> M05Thresholds:
    return M05Thresholds(
        soak_seconds=soak_seconds,
        min_collection_steps=1,
        min_gradient_steps=1,
        max_replay_progress_gap_seconds=max_replay_progress_gap_seconds,
        max_learner_progress_gap_seconds=max_learner_progress_gap_seconds,
        max_non_agent_anchors=0,
    )


def _start_evidence(path: Path) -> RuntimeEvidenceStore:
    store = RuntimeEvidenceStore(path)
    store.start_session(
        session_id=SESSION_ID,
        run_id="sm64_m1",
        started_at=STARTED_AT,
        config_sha256="a" * 64,
        boot_executable_sha256="b" * 64,
    )
    return store


def _service(
    tmp_path: Path,
    *,
    counters: RuntimeCounters,
    fleet: _Fleet,
    evidence_store: RuntimeEvidenceStore,
    ledger: Ledger,
    evaluations: EvaluationStore,
    runtime: _ManualRuntime,
    thresholds: M05Thresholds | None = None,
    cadence_seconds: float = 3_600,
    actor_speed_transitions: Callable[[], SpeedTransitionSnapshot] | None = None,
    seed_speed_transitions: Callable[[], SpeedTransitionSnapshot] | None = None,
) -> RuntimeObservabilityService:
    return RuntimeObservabilityService(
        session_id=SESSION_ID,
        counters=counters,
        fleet=fleet,
        evidence_store=evidence_store,
        ledger=ledger,
        evaluation_store=evaluations,
        thresholds=thresholds or _thresholds(),
        evidence_root=tmp_path / "audit-evidence",
        dashboard_path=tmp_path / "dashboard.html",
        receipt_path=tmp_path / "m0.5.json",
        elapsed_seconds=runtime.elapsed_seconds,
        pact_latency_p99_ms=lambda: 2.75,
        actor_entropy=lambda: 4.25,
        actor_speed_transitions=actor_speed_transitions,
        seed_speed_transitions=seed_speed_transitions,
        cadence_seconds=cadence_seconds,
        clock=runtime.clock,
    )


def _evaluation() -> EvaluationResult:
    return EvaluationResult(
        evaluation_id="eval_actual_1",
        policy_id="policy_frozen_1",
        config_hash="sha256:config",
        seed=7,
        started_at_ms=int(STARTED_AT.timestamp() * 1_000),
        duration_ms=60_000,
        boot_to_star_ms=None,
        stars_reached=0,
        goal_families=(GoalFamilyScore(family="navigation", successes=1, attempts=2),),
        place_graph_coverage=0.25,
        verdict_agreement=1.0,
        act_latency_p99_ms=12.0,
        actor_entropy=4.0,
    )


def _speed_snapshot(
    *,
    devices: int,
    active: int,
    pending: int = 0,
    transitioning: int = 0,
    requests: int = 0,
    applications: int = 0,
    certified_reboots: int = 0,
    failures: int = 0,
    target: float | None = None,
    pending_age_seconds: float | None = None,
) -> SpeedTransitionSnapshot:
    return SpeedTransitionSnapshot(
        device_count=devices,
        active_boundaries=active,
        pending_devices=pending,
        transitioning_devices=transitioning,
        requests=requests,
        applications=applications,
        certified_reboots=certified_reboots,
        failures=failures,
        latest_request=(
            None if target is None else SpeedChangeRequest(requests, target)
        ),
        pending_age_seconds=pending_age_seconds,
    )


def _append_persisted_sample(
    store: RuntimeEvidenceStore,
    *,
    elapsed: float,
    progress: int,
    ledger_events: int = 0,
) -> None:
    store.append_sample(
        session_id=SESSION_ID,
        recorded_at=STARTED_AT + timedelta(seconds=elapsed),
        elapsed_seconds=elapsed,
        counters={
            "observations": progress,
            "actions": progress,
            "replay_steps": progress,
            "learner_updates": progress,
            "ledger_events": ledger_events,
        },
        device_crashes=0,
        pact_latency_p99_ms=2.0,
        actor_entropy=4.0,
    )


def test_immediate_tick_uses_actual_sources_and_renders_persisted_data(
    tmp_path: Path,
) -> None:
    counters = RuntimeCounters()
    counters.increment("observations", 3)
    counters.increment("actions", 2)
    counters.increment("replay_steps", 1)
    counters.increment("learner_updates", 1)
    fleet = _Fleet(crashes=2)
    runtime = _ManualRuntime()
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    evaluations.append(_evaluation())
    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        ledger.append_alarm(
            Alarm(
                alarm_id="actual_latency_alarm",
                tripwire="latency",
                severity="warning",
                detail="actual P-ACT latency crossed its threshold",
                action_taken="notify",
            )
        )
        counters.increment("ledger_events")
        service = _service(
            tmp_path,
            counters=counters,
            fleet=fleet,
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
            actor_speed_transitions=lambda: _speed_snapshot(
                devices=10,
                active=9,
                pending=1,
                requests=1,
                applications=9,
                certified_reboots=9,
                target=2.0,
                pending_age_seconds=7.5,
            ),
            seed_speed_transitions=lambda: _speed_snapshot(
                devices=2,
                active=2,
                requests=1,
                applications=2,
                failures=1,
                target=2.0,
            ),
        )
        assert service.start() is service
        assert service.start() is service
        sample = service.last_sample
        assert sample is not None
        assert sample.counters == {
            "observations": 3,
            "actions": 2,
            "replay_steps": 1,
            "learner_updates": 1,
            "ledger_events": 1,
        }
        assert sample.device_crashes == 2
        assert sample.pact_latency_p99_ms == 2.75
        assert sample.actor_entropy == 4.25
        assert counters.value("ledger_events") == 2

        audits = ledger.records(kind="audit")
        assert len(audits) == 1
        assert isinstance(audits[0].payload, AuditRecord)
        artifact = next((tmp_path / "audit-evidence").rglob("*.json"))
        payload = artifact.read_bytes()
        reference = audits[0].payload.evidence[0]
        assert reference.uri == artifact.resolve().as_uri()
        assert reference.sha256 == f"sha256:{hashlib.sha256(payload).hexdigest()}"
        decoded = json.loads(payload)
        assert decoded["sample"]["observations"] == 3
        assert decoded["sample"]["device_crashes"] == 2

        dashboard = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
        assert "eval_actual_1" in dashboard
        assert "actual P-ACT latency crossed its threshold" in dashboard
        assert "alarm:actual_latency_alarm" in dashboard
        assert "Emulator speed transitions" in dashboard
        assert "Actor fleet" in dashboard and "Seed fleet" in dashboard
        assert "2x" in dashboard
        assert "9/10" in dashboard
        assert "7.5 s" in dashboard
        assert "UNHEALTHY &mdash; 1 transition failure" in dashboard
        assert ledger.records(kind="anchor") == ()
        assert [item.evaluation_id for item in evaluations.results()] == [
            "eval_actual_1"
        ]
        service.stop()
        service.stop()
        assert service.state is RuntimeObservabilityState.STOPPED
        assert service.terminal_failure is None
    evidence.close()


def test_periodic_worker_runs_on_bounded_cadence_and_exposes_failure(
    tmp_path: Path,
) -> None:
    counters = RuntimeCounters()
    fleet = _Fleet()
    runtime = _ManualRuntime()
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        service = _service(
            tmp_path,
            counters=counters,
            fleet=fleet,
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
            cadence_seconds=0.02,
        )
        started = time.monotonic()
        service.start()
        counters.increment("observations")
        counters.increment("actions")
        counters.increment("replay_steps")
        counters.increment("learner_updates")
        assert service.await_samples(3, timeout=2.0)
        elapsed = time.monotonic() - started
        assert 0.02 <= elapsed < 2.0
        assert len(evidence.samples(SESSION_ID)) >= 3

        fleet.failure = RuntimeError("injected crash-counter failure")
        with pytest.raises(
            RuntimeObservabilityTerminalError,
            match="injected crash-counter failure",
        ):
            service.wait(timeout=2.0)
        assert service.state is RuntimeObservabilityState.FAILED
        assert isinstance(service.terminal_failure, RuntimeError)
        with pytest.raises(RuntimeObservabilityTerminalError):
            service.stop()
    evidence.close()


def test_speed_transition_provider_is_revalidated_on_every_tick(
    tmp_path: Path,
) -> None:
    counters = RuntimeCounters()
    runtime = _ManualRuntime()
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    selected: list[object] = [_speed_snapshot(devices=10, active=10)]

    def actor_speed_transitions() -> SpeedTransitionSnapshot:
        return selected[0]  # type: ignore[return-value]

    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        service = _service(
            tmp_path,
            counters=counters,
            fleet=_Fleet(),
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
            cadence_seconds=0.02,
            actor_speed_transitions=actor_speed_transitions,
        )
        service.start()
        selected[0] = object()
        with pytest.raises(
            RuntimeObservabilityTerminalError,
            match="Actor fleet speed provider returned a noncanonical snapshot",
        ):
            service.wait(timeout=2.0)
        assert isinstance(service.terminal_failure, RuntimeObservabilityError)
        with pytest.raises(RuntimeObservabilityTerminalError):
            service.stop()
    evidence.close()


def test_observability_rejects_unbounded_busy_cadence(tmp_path: Path) -> None:
    counters = RuntimeCounters()
    runtime = _ManualRuntime()
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        with pytest.raises(ValueError, match="at least 0.01"):
            _service(
                tmp_path,
                counters=counters,
                fleet=_Fleet(),
                evidence_store=evidence,
                ledger=ledger,
                evaluations=evaluations,
                runtime=runtime,
                cadence_seconds=0.001,
            )
    evidence.close()


def test_restart_reconciles_interrupted_audits_without_duplicates(
    tmp_path: Path,
) -> None:
    counters = RuntimeCounters()
    fleet = _Fleet()
    runtime = _ManualRuntime()
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    _append_persisted_sample(evidence, elapsed=0, progress=0)
    runtime.advance(1)
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        first = _service(
            tmp_path,
            counters=counters,
            fleet=fleet,
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
        )
        first.start()
        first.stop()
        assert len(ledger.records(kind="audit")) == 2
        assert counters.value("ledger_events") == 2

        runtime.advance(1)
        second = _service(
            tmp_path,
            counters=counters,
            fleet=fleet,
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
        )
        second.start()
        second.stop()
        assert len(ledger.records(kind="audit")) == 3
        assert counters.value("ledger_events") == 3
        assert len(list((tmp_path / "audit-evidence").rglob("*.json"))) == 3
        assert len(evidence.samples(SESSION_ID)) == 3
    evidence.close()


def test_m0_5_receipt_is_published_only_by_hardened_store_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counters = RuntimeCounters()
    for name in FLOW_COUNTER_NAMES:
        if name != "ledger_events":
            counters.increment(name, 20)
    fleet = _Fleet()
    runtime = _ManualRuntime()
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    _append_persisted_sample(evidence, elapsed=0, progress=0)
    _append_persisted_sample(evidence, elapsed=1, progress=1)
    for progress, elapsed in enumerate(range(21, 82, 20), start=2):
        _append_persisted_sample(evidence, elapsed=elapsed, progress=progress)
    runtime.advance(101)
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    calls: list[dict[str, object]] = []
    write_receipt = evidence.write_m0_5_receipt

    def observed_write(path: str | Path, **kwargs: object) -> str:
        calls.append(dict(kwargs))
        return write_receipt(path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(evidence, "write_m0_5_receipt", observed_write)
    receipt_thresholds = _thresholds(
        soak_seconds=100,
        max_replay_progress_gap_seconds=30,
        max_learner_progress_gap_seconds=30,
    )
    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        service = _service(
            tmp_path,
            counters=counters,
            fleet=fleet,
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
            thresholds=receipt_thresholds,
        )
        service.start()
        assert service.last_m0_5 is not None
        assert service.last_m0_5.accepted
        assert service.receipt_digest is not None
        assert len(calls) == 1
        assert calls[0] == {
            "session_id": SESSION_ID,
            "thresholds": receipt_thresholds,
            "ledger": ledger,
        }
        receipt = json.loads((tmp_path / "m0.5.json").read_text(encoding="utf-8"))
        assert receipt["evidence"]["accepted"] is True
        assert receipt["evidence"]["session_id"] == SESSION_ID
        assert ledger.records(kind="anchor") == ()
        service.stop()
    evidence.close()


def test_later_progress_stall_invalidates_a_published_m0_5_receipt(
    tmp_path: Path,
) -> None:
    counters = RuntimeCounters()
    for name in FLOW_COUNTER_NAMES:
        if name != "ledger_events":
            counters.increment(name, 20)
    runtime = _ManualRuntime()
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    _append_persisted_sample(evidence, elapsed=0, progress=0)
    _append_persisted_sample(evidence, elapsed=1, progress=1)
    for progress, elapsed in enumerate(range(21, 82, 20), start=2):
        _append_persisted_sample(evidence, elapsed=elapsed, progress=progress)
    runtime.advance(101)
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    thresholds = _thresholds(
        soak_seconds=100,
        max_replay_progress_gap_seconds=30,
        max_learner_progress_gap_seconds=30,
    )
    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        service = _service(
            tmp_path,
            counters=counters,
            fleet=_Fleet(),
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
            thresholds=thresholds,
            cadence_seconds=0.1,
        )
        service.start()
        assert service.receipt_digest is not None

        runtime.advance(31)
        counters.increment("observations")
        counters.increment("actions")
        with pytest.raises(
            RuntimeObservabilityTerminalError,
            match="receipt exists before this session satisfies acceptance",
        ):
            service.wait(timeout=1.0)
        assert service.state is RuntimeObservabilityState.FAILED
        with pytest.raises(RuntimeObservabilityTerminalError):
            service.stop()
    evidence.close()


def test_premature_receipt_and_corrupt_content_addressed_artifact_fail_closed(
    tmp_path: Path,
) -> None:
    counters = RuntimeCounters()
    fleet = _Fleet()
    runtime = _ManualRuntime()
    evaluations = EvaluationStore(tmp_path / "evaluations.sqlite")
    evidence = _start_evidence(tmp_path / "runtime-evidence.sqlite")
    (tmp_path / "m0.5.json").write_bytes(b"premature")
    with Ledger(tmp_path / "ledger.sqlite", clock=runtime.clock) as ledger:
        premature = _service(
            tmp_path,
            counters=counters,
            fleet=fleet,
            evidence_store=evidence,
            ledger=ledger,
            evaluations=evaluations,
            runtime=runtime,
        )
        with pytest.raises(
            RuntimeObservabilityTerminalError,
            match="receipt exists before",
        ):
            premature.start()
        assert premature.state is RuntimeObservabilityState.FAILED
        assert isinstance(premature.terminal_failure, RuntimeObservabilityError)
        assert (tmp_path / "m0.5.json").read_bytes() == b"premature"
    evidence.close()

    clean_root = tmp_path / "corrupt-case"
    clean_runtime = _ManualRuntime()
    clean_counters = RuntimeCounters()
    clean_evidence = _start_evidence(clean_root / "runtime-evidence.sqlite")
    clean_evaluations = EvaluationStore(clean_root / "evaluations.sqlite")
    with Ledger(clean_root / "ledger.sqlite", clock=clean_runtime.clock) as ledger:
        first = _service(
            clean_root,
            counters=clean_counters,
            fleet=_Fleet(),
            evidence_store=clean_evidence,
            ledger=ledger,
            evaluations=clean_evaluations,
            runtime=clean_runtime,
        )
        first.start()
        first.stop()
        artifact = next((clean_root / "audit-evidence").rglob("*.json"))
        artifact.write_bytes(b"corrupt")
        clean_runtime.advance(1)
        restarted = _service(
            clean_root,
            counters=clean_counters,
            fleet=_Fleet(),
            evidence_store=clean_evidence,
            ledger=ledger,
            evaluations=clean_evaluations,
            runtime=clean_runtime,
        )
        with pytest.raises(
            RuntimeObservabilityTerminalError,
            match="content-addressed evidence is corrupt",
        ):
            restarted.start()
        assert restarted.state is RuntimeObservabilityState.FAILED
        assert len(ledger.records(kind="audit")) == 1
    clean_evidence.close()
