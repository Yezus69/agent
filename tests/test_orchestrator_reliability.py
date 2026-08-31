"""Failure-path and concurrency regression tests for the WP-12 control plane."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from autodidact.memory import Ledger
from autodidact.orchestrator.day_cycle import (
    DayCycleBusyError,
    DayCycleError,
    DayCycleJobs,
    DayCycleSchedule,
    DayCycleScheduler,
)
from autodidact.orchestrator.lifecycle import (
    CancellationToken,
    LifecycleCancelled,
    LifecycleStartError,
    LifecycleState,
    LifecycleStopError,
    ServiceBinding,
    ServiceLifecycle,
)
from autodidact.orchestrator.supervision import (
    RestartAttemptInProgressError,
    RestartPolicy,
    RestartSupervisor,
)
from autodidact.orchestrator.tripwires import (
    DisagreementRate,
    LatencySpeedPolicy,
    TripwireController,
    TripwireInputs,
    TripwireObservationInProgressError,
    TripwireState,
    TripwireThresholds,
)
from autodidact.orchestrator.tripwire_store import SQLiteTripwireStateStore


class RecordingService:
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        on_start: Callable[[], None] | None = None,
        on_stop: Callable[[], None] | None = None,
    ) -> None:
        self.name = name
        self.events = events
        self.on_start = on_start
        self.on_stop = on_stop

    def start(self) -> None:
        self.events.append(f"start:{self.name}")
        if self.on_start is not None:
            self.on_start()

    def stop(self) -> None:
        self.events.append(f"stop:{self.name}")
        if self.on_stop is not None:
            self.on_stop()


def test_start_failure_cleans_failing_service_before_prior_services() -> None:
    events: list[str] = []

    def fail_after_partial_start() -> None:
        raise RuntimeError("partially started")

    lifecycle = ServiceLifecycle(
        (
            ServiceBinding("store", RecordingService("store", events)),
            ServiceBinding(
                "device",
                RecordingService(
                    "device",
                    events,
                    on_start=fail_after_partial_start,
                ),
            ),
        )
    )

    with pytest.raises(LifecycleStartError, match="device"):
        lifecycle.start()

    assert events == [
        "start:store",
        "start:device",
        "stop:device",
        "stop:store",
    ]
    assert lifecycle.state is LifecycleState.FAILED


def test_concurrent_stop_can_cancel_a_cooperative_start_callback() -> None:
    events: list[str] = []
    entered = Event()
    token = CancellationToken()

    def wait_for_cancellation() -> None:
        entered.set()
        if not token.wait(2.0):
            raise AssertionError("stop could not signal cancellation during start")

    lifecycle = ServiceLifecycle(
        (
            ServiceBinding(
                "device",
                RecordingService(
                    "device",
                    events,
                    on_start=wait_for_cancellation,
                ),
            ),
        ),
        cancellation=token,
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        startup = pool.submit(lifecycle.start)
        assert entered.wait(1.0)
        lifecycle.stop()
        with pytest.raises(LifecycleCancelled):
            startup.result()

    assert events == ["start:device", "stop:device"]
    assert lifecycle.state is LifecycleState.STOPPED


def test_lifecycle_preserves_interrupt_after_cleaning_touched_service() -> None:
    events: list[str] = []

    def interrupt_start() -> None:
        raise KeyboardInterrupt

    lifecycle = ServiceLifecycle(
        (
            ServiceBinding(
                "device",
                RecordingService("device", events, on_start=interrupt_start),
            ),
        )
    )

    with pytest.raises(KeyboardInterrupt):
        lifecycle.start()

    assert events == ["start:device", "stop:device"]
    assert lifecycle.state is LifecycleState.FAILED


def test_stop_retains_failed_binding_and_retries_it() -> None:
    events: list[str] = []
    stop_attempts = 0

    def fail_first_stop() -> None:
        nonlocal stop_attempts
        stop_attempts += 1
        if stop_attempts == 1:
            raise RuntimeError("device is still live")

    lifecycle = ServiceLifecycle(
        (
            ServiceBinding("store", RecordingService("store", events)),
            ServiceBinding(
                "device",
                RecordingService("device", events, on_stop=fail_first_stop),
            ),
        )
    ).start()

    with pytest.raises(LifecycleStopError) as failure:
        lifecycle.stop()

    assert [name for name, _error in failure.value.errors] == ["device"]
    assert lifecycle.state is LifecycleState.FAILED
    assert lifecycle.started_services == ("device",)

    lifecycle.stop()
    assert lifecycle.state is LifecycleState.STOPPED
    assert lifecycle.started_services == ()
    assert events == [
        "start:store",
        "start:device",
        "stop:device",
        "stop:store",
        "stop:device",
    ]


def test_startup_rollback_retains_every_binding_that_failed_to_stop() -> None:
    events: list[str] = []
    remaining_failures = {"store", "device"}

    def fail_start() -> None:
        raise RuntimeError("device only partially started")

    def fail_first_stop(name: str) -> Callable[[], None]:
        def stop() -> None:
            if name in remaining_failures:
                remaining_failures.remove(name)
                raise RuntimeError(f"{name} is still live")

        return stop

    lifecycle = ServiceLifecycle(
        (
            ServiceBinding(
                "store",
                RecordingService(
                    "store",
                    events,
                    on_stop=fail_first_stop("store"),
                ),
            ),
            ServiceBinding(
                "device",
                RecordingService(
                    "device",
                    events,
                    on_start=fail_start,
                    on_stop=fail_first_stop("device"),
                ),
            ),
        )
    )

    with pytest.raises(LifecycleStartError) as failure:
        lifecycle.start()

    assert len(failure.value.cleanup_errors) == 2
    assert lifecycle.state is LifecycleState.FAILED
    assert lifecycle.started_services == ("store", "device")

    lifecycle.stop()
    assert lifecycle.state is LifecycleState.STOPPED
    assert lifecycle.started_services == ()
    assert events == [
        "start:store",
        "start:device",
        "stop:device",
        "stop:store",
        "stop:device",
        "stop:store",
    ]


def test_stop_retains_binding_when_callback_raises_base_exception() -> None:
    events: list[str] = []
    interrupted = False

    def interrupt_first_stop() -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt

    lifecycle = ServiceLifecycle(
        (
            ServiceBinding("store", RecordingService("store", events)),
            ServiceBinding(
                "device",
                RecordingService("device", events, on_stop=interrupt_first_stop),
            ),
        )
    ).start()

    with pytest.raises(KeyboardInterrupt):
        lifecycle.stop()

    assert lifecycle.state is LifecycleState.FAILED
    assert lifecycle.started_services == ("device",)
    lifecycle.stop()
    assert lifecycle.state is LifecycleState.STOPPED


class RecordingDirector:
    def __init__(
        self,
        events: list[str],
        *,
        on_resume: Callable[[], None] | None = None,
    ) -> None:
        self.events = events
        self.on_resume = on_resume

    def pause(self) -> None:
        self.events.append("pause")

    def resume(self) -> None:
        self.events.append("resume")
        if self.on_resume is not None:
            self.on_resume()


def _jobs(
    events: list[str],
    *,
    hourly: Callable[[], None] | None = None,
    auditor: Callable[[], None] | None = None,
    curriculum: Callable[[], None] | None = None,
) -> DayCycleJobs:
    def named(name: str, callback: Callable[[], None] | None = None):
        def run() -> None:
            events.append(name)
            if callback is not None:
                callback()

        return run

    return DayCycleJobs(
        consolidate_skill_stats=named("hourly_skill", hourly),
        consolidate_place_graph=named("hourly_place"),
        run_auditor=named("auditor", auditor),
        refresh_rm_labels=named("refresh"),
        update_curriculum=named("curriculum", curriculum),
        run_evaluation=named("evaluation"),
        render_dashboard=named("dashboard"),
    )


def test_day_cycle_resumes_director_and_preserves_keyboard_interrupt() -> None:
    events: list[str] = []

    def interrupt_auditor() -> None:
        raise KeyboardInterrupt

    scheduler = DayCycleScheduler(
        DayCycleSchedule(1.0, 2.0),
        _jobs(events, auditor=interrupt_auditor),
        RecordingDirector(events),
        clock=lambda: 0.0,
    )

    with pytest.raises(KeyboardInterrupt):
        scheduler.tick(2.0)

    assert events[-3:] == ["pause", "auditor", "resume"]
    result = scheduler.tick(2.0)
    assert not result.hourly_attempted
    assert not result.nightly_attempted


def test_day_cycle_rejects_concurrent_tick_without_locking_behind_job() -> None:
    events: list[str] = []
    entered = Event()
    release = Event()

    def blocking_hourly_job() -> None:
        entered.set()
        if not release.wait(2.0):
            raise AssertionError("test did not release hourly job")

    scheduler = DayCycleScheduler(
        DayCycleSchedule(1.0, 10.0),
        _jobs(events, hourly=blocking_hourly_job),
        RecordingDirector(events),
        clock=lambda: 0.0,
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(scheduler.tick, 1.0)
        assert entered.wait(1.0)
        with pytest.raises(DayCycleBusyError):
            scheduler.tick(1.0)
        release.set()
        assert running.result().hourly_attempted

    assert events.count("hourly_skill") == 1


def test_day_cycle_retries_only_failed_hourly_job_before_next_cadence() -> None:
    events: list[str] = []
    attempts = 0

    def fail_once() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("stats store unavailable")

    scheduler = DayCycleScheduler(
        DayCycleSchedule(10.0, 100.0, retry_interval_seconds=2.0),
        _jobs(events, hourly=fail_once),
        RecordingDirector(events),
        clock=lambda: 0.0,
    )

    with pytest.raises(DayCycleError) as failure:
        scheduler.tick(10.0)
    assert [name for name, _error in failure.value.failures] == [
        "consolidate_skill_stats"
    ]
    assert events == ["hourly_skill", "hourly_place"]

    assert not scheduler.tick(11.999).hourly_attempted
    assert events == ["hourly_skill", "hourly_place"]

    retried = scheduler.tick(12.0)
    assert retried.hourly_attempted
    assert not retried.nightly_attempted
    assert events == ["hourly_skill", "hourly_place", "hourly_skill"]


def test_day_cycle_nightly_retry_continues_at_failed_job() -> None:
    events: list[str] = []
    attempts = 0

    def fail_curriculum_once() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("curriculum store unavailable")

    scheduler = DayCycleScheduler(
        DayCycleSchedule(10.0, 20.0, retry_interval_seconds=2.0),
        _jobs(events, curriculum=fail_curriculum_once),
        RecordingDirector(events),
        clock=lambda: 0.0,
    )

    with pytest.raises(DayCycleError, match="update_curriculum"):
        scheduler.tick(20.0)
    assert events == [
        "hourly_skill",
        "hourly_place",
        "pause",
        "auditor",
        "refresh",
        "curriculum",
        "resume",
    ]

    assert not scheduler.tick(21.999).nightly_attempted
    retried = scheduler.tick(22.0)
    assert not retried.hourly_attempted
    assert retried.nightly_attempted
    assert events[-5:] == [
        "pause",
        "curriculum",
        "evaluation",
        "dashboard",
        "resume",
    ]
    assert events.count("auditor") == 1
    assert events.count("refresh") == 1


def test_failed_director_resume_is_rate_limited_and_preempts_due_work() -> None:
    events: list[str] = []
    resume_attempts = 0

    def fail_two_resumes() -> None:
        nonlocal resume_attempts
        resume_attempts += 1
        if resume_attempts <= 2:
            raise RuntimeError("director control unavailable")

    scheduler = DayCycleScheduler(
        DayCycleSchedule(1.0, 2.0, retry_interval_seconds=0.5),
        _jobs(events),
        RecordingDirector(events, on_resume=fail_two_resumes),
        clock=lambda: 0.0,
    )

    with pytest.raises(DayCycleError, match="resume_director"):
        scheduler.tick(2.0)
    before = list(events)
    assert not scheduler.tick(2.499).nightly_attempted
    assert events == before

    with pytest.raises(DayCycleError, match="resume_director"):
        scheduler.tick(2.5)
    assert events[-1:] == ["resume"]
    before = list(events)
    assert not scheduler.tick(2.999).nightly_attempted
    assert events == before

    # Hourly work is due at 3.0, but the resume latch owns this tick.
    recovered = scheduler.tick(3.0)
    assert not recovered.hourly_attempted
    assert recovered.nightly_attempted
    assert events[-1:] == ["resume"]

    scheduler.tick(3.0)
    assert events[-2:] == ["hourly_skill", "hourly_place"]


def test_day_cycle_cancellation_stops_at_next_job_boundary() -> None:
    events: list[str] = []
    cancellation = CancellationToken()

    scheduler = DayCycleScheduler(
        DayCycleSchedule(1.0, 10.0),
        _jobs(events, hourly=cancellation.cancel),
        RecordingDirector(events),
        cancellation=cancellation,
        clock=lambda: 0.0,
    )

    result = scheduler.tick(1.0)
    assert result.hourly_attempted
    assert result.cancelled
    assert events == ["hourly_skill"]


class AlarmCollector:
    def __init__(self) -> None:
        self.alarms = []

    def append_alarm(self, alarm, *, event_id=None):
        del event_id
        self.alarms.append(alarm)
        return alarm


def _tripwire_thresholds() -> TripwireThresholds:
    return TripwireThresholds(
        judge_drift_max_disagreement=0.05,
        audit_drift_max_disagreement=0.10,
        reward_spike_max_median_multiple=5.0,
        stuck_max_seconds_without_frontier=60.0,
        discovery_stall_max_seconds=60.0,
        latency_p99_max_ms=35.0,
        latency_persistence_samples=3,
        collapse_actor_entropy_floor=3.0,
        collapse_min_learner_updates=5000,
        audit_drift_pause_seconds=3600.0,
    )


def _judge_drift() -> TripwireInputs:
    return TripwireInputs(
        judge_channels={"checker": DisagreementRate(total=1, disagreements=1)},
        audit_goal_families={},
        reward_channels={},
    )


def test_tripwire_controller_rejects_reentrant_observation(tmp_path: Path) -> None:
    ledger = AlarmCollector()
    nested_errors: list[TripwireObservationInProgressError] = []
    controller: TripwireController

    def reenter(_decision) -> None:
        try:
            controller.observe(_judge_drift())
        except TripwireObservationInProgressError as error:
            nested_errors.append(error)

    with SQLiteTripwireStateStore(tmp_path / "tripwire.sqlite") as state_store:
        controller = TripwireController(
            state=TripwireState.initial(8.0),
            thresholds=_tripwire_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:reentrant",
            state_store=state_store,
            ledger=ledger,
            action_sink=reenter,
        )

        assert len(controller.observe(_judge_drift())) == 1
        assert len(nested_errors) == 1
        assert len(ledger.alarms) == 1
        assert controller.state.active_keys


def test_tripwire_controller_rejects_concurrent_observation_during_ledger_io(
    tmp_path: Path,
) -> None:
    entered = Event()
    release = Event()

    class BlockingLedger(AlarmCollector):
        def append_alarm(self, alarm, *, event_id=None):
            entered.set()
            if not release.wait(2.0):
                raise AssertionError("test did not release alarm persistence")
            return super().append_alarm(alarm, event_id=event_id)

    with SQLiteTripwireStateStore(tmp_path / "tripwire.sqlite") as state_store:
        controller = TripwireController(
            state=TripwireState.initial(8.0),
            thresholds=_tripwire_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:concurrent",
            state_store=state_store,
            ledger=BlockingLedger(),
            action_sink=lambda _decision: None,
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(controller.observe, _judge_drift())
            assert entered.wait(1.0)
            contender = pool.submit(controller.observe, _judge_drift())
            try:
                with pytest.raises(TripwireObservationInProgressError):
                    contender.result(timeout=1.0)
            finally:
                release.set()
            assert len(running.result()) == 1


def test_tripwire_action_failure_retries_the_exact_pending_evaluation(
    tmp_path: Path,
) -> None:
    actions = []

    def fail_first_action(decision) -> None:
        actions.append(decision)
        if len(actions) == 1:
            raise RuntimeError("action sink unavailable")

    initial = TripwireState.initial(8.0)
    with (
        Ledger(tmp_path / "ledger.sqlite") as ledger,
        SQLiteTripwireStateStore(tmp_path / "tripwire.sqlite") as state_store,
    ):
        controller = TripwireController(
            state=initial,
            thresholds=_tripwire_thresholds(),
            speed_policy=LatencySpeedPolicy(1.0, 0.5),
            incident_namespace="test_run:retry",
            state_store=state_store,
            ledger=ledger,
            action_sink=fail_first_action,
        )

        with pytest.raises(RuntimeError, match="action sink unavailable"):
            controller.observe(_judge_drift())

        assert controller.state == initial
        assert len(ledger.records(kind="alarm")) == 1
        assert len(actions) == 1

        changed_metrics = TripwireInputs(
            judge_channels={
                "checker": DisagreementRate(total=2, disagreements=1),
            },
            audit_goal_families={},
            reward_channels={},
        )
        retried = controller.observe(changed_metrics)
        alarms = ledger.records(kind="alarm")

        assert len(retried) == 1
        assert controller.state != initial
        assert len(alarms) == 1
        assert len(actions) == 2
        assert actions[0] == actions[1]
        assert actions[0].alarm == alarms[0].payload

        assert controller.observe(_judge_drift()) == ()
        assert len(ledger.records(kind="alarm")) == 1
        assert len(actions) == 2


def test_restart_supervisor_rejects_overlapping_attempts() -> None:
    entered = Event()
    release = Event()
    restarts: list[str] = []

    def blocking_wait(_seconds: float) -> bool:
        entered.set()
        if not release.wait(2.0):
            raise AssertionError("test did not release restart wait")
        return False

    supervisor = RestartSupervisor(
        "learner",
        incident_namespace="run_1:learner_process_1",
        ledger=AlarmCollector(),
        policy=RestartPolicy(1.0, 4.0),
        wait=blocking_wait,
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(
            supervisor.handle_failure,
            RuntimeError("first"),
            lambda: restarts.append("first"),
        )
        assert entered.wait(1.0)
        with pytest.raises(RestartAttemptInProgressError):
            supervisor.handle_failure(RuntimeError("second"), lambda: None)
        with pytest.raises(RestartAttemptInProgressError):
            supervisor.record_success()
        release.set()
        assert running.result().restart_attempted

    assert restarts == ["first"]
    assert supervisor.state.consecutive_failures == 1


def test_restart_supervisor_namespace_prevents_cross_process_alarm_collision(
    tmp_path: Path,
) -> None:
    database = tmp_path / "ledger.sqlite"

    with Ledger(database) as ledger:
        first_process = RestartSupervisor(
            "learner",
            incident_namespace="run_1:learner_process_1",
            ledger=ledger,
            policy=RestartPolicy(1.0, 4.0),
            wait=lambda _seconds: False,
        )
        for _ in range(first_process.policy.alarm_after_failures):
            first_process.handle_failure(RuntimeError("first process"), lambda: None)

        # A process restart begins a caller-issued durable incident namespace.
        # The fresh in-memory generation may safely start at zero because the
        # namespace prevents it from naming the prior process's alarm row.
        restarted_process = RestartSupervisor(
            "learner",
            incident_namespace="run_1:learner_process_2",
            ledger=ledger,
            policy=RestartPolicy(1.0, 4.0),
            wait=lambda _seconds: False,
        )
        for _ in range(restarted_process.policy.alarm_after_failures):
            restarted_process.handle_failure(
                RuntimeError("restarted process"),
                lambda: None,
            )

        alarms = tuple(record.payload for record in ledger.records(kind="alarm"))

    assert len(alarms) == 2
    assert alarms[0].alarm_id != alarms[1].alarm_id
    assert "learner_process_1" in alarms[0].detail
    assert "learner_process_2" in alarms[1].detail


def test_persistent_latency_reduces_repeatedly_but_records_one_alarm(
    tmp_path: Path,
) -> None:
    persistence = 3
    ledger = AlarmCollector()
    actions = []
    with SQLiteTripwireStateStore(tmp_path / "tripwire.sqlite") as state_store:
        controller = TripwireController(
            state=TripwireState.initial(8.0),
            thresholds=_tripwire_thresholds(),
            speed_policy=LatencySpeedPolicy(
                minimum_speed_x=1.0,
                reduction_factor=0.5,
            ),
            incident_namespace="test_run:persistent_latency",
            state_store=state_store,
            ledger=ledger,
            action_sink=actions.append,
        )
        high_latency = TripwireInputs(
            judge_channels={},
            audit_goal_families={},
            reward_channels={},
            act_latency_p99_ms=36.0,
        )

        for _ in range(persistence * 3):
            controller.observe(high_latency)

        assert [decision.new_speed_x for decision in actions] == [4.0, 2.0, 1.0]
        assert [decision.alarm is not None for decision in actions] == [
            False,
            True,
            False,
        ]
        assert len(ledger.alarms) == 1
        assert actions[1].alarm == ledger.alarms[0]
        assert controller.state.speed_x == 1.0
