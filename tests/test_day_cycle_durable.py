from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from autodidact.orchestrator.day_cycle import (
    DayCycleError,
    DayCycleJobs,
    DayCycleSchedule,
)
from autodidact.orchestrator.durable_day_cycle import (
    DurableDayCycleBusyError,
    DurableDayCycleError,
    DurableDayCycleScheduler,
    SQLiteDayCycleStateStore,
    current_day_cycle_invocation,
    nightly_occurrence_utc,
)


class Director:
    def __init__(
        self,
        events: list[str],
        *,
        resume: Callable[[], None] | None = None,
    ) -> None:
        self.events = events
        self._resume = resume

    def pause(self) -> None:
        self.events.append("pause")

    def resume(self) -> None:
        self.events.append("resume")
        if self._resume is not None:
            self._resume()


def jobs(
    events: list[str],
    *,
    hourly_skill: Callable[[], None] | None = None,
) -> DayCycleJobs:
    def named(name: str, callback: Callable[[], None] | None = None):
        def run() -> None:
            events.append(name)
            if callback is not None:
                callback()

        return run

    return DayCycleJobs(
        consolidate_skill_stats=named("hourly_skill", hourly_skill),
        consolidate_place_graph=named("hourly_place"),
        run_auditor=named("auditor"),
        refresh_rm_labels=named("refresh"),
        update_curriculum=named("curriculum"),
        run_evaluation=named("evaluation"),
        render_dashboard=named("dashboard"),
    )


SCHEDULE = DayCycleSchedule(
    hourly_interval_seconds=3600.0,
    nightly_interval_seconds=86400.0,
    retry_interval_seconds=60.0,
)
UTC = timezone.utc
START = datetime(2026, 8, 30, 0, 30, tzinfo=UTC)
DUE = datetime(2026, 8, 30, 1, 0, tzinfo=UTC)


def test_durable_scheduler_commits_wall_clock_cycles_once_and_catches_up(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    events: list[str] = []
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events),
        Director(events),
        state_path=state,
        timezone_name="UTC",
        nightly_local_time="01:00",
        clock=lambda: START,
    ) as scheduler:
        first = scheduler.tick(DUE)
        assert first.hourly_attempted and first.nightly_attempted
        assert scheduler.tick(DUE).hourly_attempted is False
        scheduler.verify_integrity()

    assert events == [
        "hourly_skill",
        "hourly_place",
        "pause",
        "auditor",
        "refresh",
        "curriculum",
        "evaluation",
        "dashboard",
        "resume",
    ]

    # Restarting at the same instant cannot duplicate either committed cycle.
    same_instant_events: list[str] = []
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(same_instant_events),
        Director(same_instant_events),
        state_path=state,
        timezone_name="UTC",
        nightly_local_time="01:00",
        clock=lambda: DUE,
    ) as scheduler:
        assert not scheduler.tick(DUE).hourly_attempted
        assert same_instant_events == []

    restarted_events: list[str] = []
    restart = DUE + timedelta(hours=2, minutes=5)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(restarted_events),
        Director(restarted_events),
        state_path=state,
        timezone_name="UTC",
        nightly_local_time="01:00",
        clock=lambda: restart,
    ) as scheduler:
        # One overdue cadence instance is drained per tick, keeping callbacks
        # bounded for a background control-plane loop.
        assert scheduler.tick(restart).hourly_attempted
        assert scheduler.tick(restart).hourly_attempted
        assert not scheduler.tick(restart).hourly_attempted

    assert restarted_events == [
        "hourly_skill",
        "hourly_place",
        "hourly_skill",
        "hourly_place",
    ]


def test_restart_retries_only_failed_hourly_job_with_same_idempotency_key(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    events: list[str] = []
    invocations: list[tuple[str, int]] = []
    attempts = 0

    def fail_once() -> None:
        nonlocal attempts
        attempts += 1
        invocation = current_day_cycle_invocation()
        assert invocation is not None
        invocations.append((invocation.idempotency_key, invocation.attempt))
        if attempts == 1:
            raise RuntimeError("stats database unavailable")

    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events, hourly_skill=fail_once),
        Director(events),
        state_path=state,
        clock=lambda: START,
    ) as scheduler:
        with pytest.raises(DayCycleError, match="consolidate_skill_stats"):
            scheduler.tick(DUE)

    retry = DUE + timedelta(seconds=60)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events, hourly_skill=fail_once),
        Director(events),
        state_path=state,
        clock=lambda: retry,
    ) as scheduler:
        result = scheduler.tick(retry)
        assert result.hourly_attempted

    assert events == ["hourly_skill", "hourly_place", "hourly_skill"]
    assert invocations[0][0] == invocations[1][0]
    assert invocations[0][1] == 1
    assert invocations[1][1] == 2


def test_failed_resume_is_a_restart_safe_global_safety_latch(tmp_path: Path) -> None:
    state = tmp_path / "day-cycle.sqlite"
    events: list[str] = []

    def fail_resume() -> None:
        raise RuntimeError("Director control unavailable")

    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events),
        Director(events, resume=fail_resume),
        state_path=state,
        nightly_local_time="01:00",
        clock=lambda: START,
    ) as scheduler:
        with pytest.raises(DayCycleError, match="resume_director"):
            scheduler.tick(DUE)

    assert events[-2:] == ["dashboard", "resume"]
    before = list(events)
    retry = DUE + timedelta(seconds=60)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events),
        Director(events),
        state_path=state,
        nightly_local_time="01:00",
        clock=lambda: retry,
    ) as scheduler:
        recovered = scheduler.tick(retry)
        assert not recovered.hourly_attempted
        assert recovered.nightly_attempted
        # The committed nightly jobs do not replay; only the safety resume does.
        assert events == before + ["resume"]


def test_restart_from_ambiguous_pause_resumes_before_any_scheduled_job(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    store = SQLiteDayCycleStateStore(state)
    store.initialize(
        schedule=SCHEDULE,
        timezone_name="UTC",
        nightly_local_time=datetime.strptime("01:00", "%H:%M").time(),
        now_utc=START,
    )
    store.reserve_due(
        DUE,
        schedule=SCHEDULE,
        timezone_name="UTC",
        nightly_local_time=datetime.strptime("01:00", "%H:%M").time(),
    )
    nightly = store.ready_cycle("nightly", DUE)
    assert nightly is not None
    # This is the exact durable boundary before the external pause callback.
    # Closing here models a process death whose Director state is ambiguous.
    store.claim_pause(nightly, DUE)
    store.close()

    events: list[str] = []
    restart = DUE + timedelta(seconds=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events),
        Director(events),
        state_path=state,
        nightly_local_time="01:00",
        clock=lambda: restart,
    ) as scheduler:
        recovered = scheduler.tick(restart)
        assert recovered.nightly_attempted
        assert not recovered.hourly_attempted
        assert events == ["resume"]


def test_named_timezone_handles_spring_gap_and_fall_fold_once() -> None:
    spring = nightly_occurrence_utc(
        date(2026, 3, 8),
        "02:30",
        "America/Chicago",
    )
    # 02:30 does not exist. The explicit policy chooses the first valid local
    # minute (03:00 CDT, 08:00 UTC), rather than silently changing date.
    assert spring == datetime(2026, 3, 8, 8, 0, tzinfo=UTC)

    fall = nightly_occurrence_utc(
        date(2026, 11, 1),
        "01:30",
        "America/Chicago",
    )
    # The repeated local time is keyed by date and chooses fold=0 (CDT).
    assert fall == datetime(2026, 11, 1, 6, 30, tzinfo=UTC)


def test_discovery_stall_origin_and_armed_state_survive_restart(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        clock=lambda: START,
    ) as scheduler:
        armed = scheduler.arm_discovery_stall("castle", origin=START)
        assert armed.armed
        assert armed.elapsed_seconds(START + timedelta(hours=4)) == 14400.0
        with pytest.raises(DurableDayCycleError, match="different"):
            scheduler.arm_discovery_stall("first_course", origin=START)

    reached = START + timedelta(hours=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        clock=lambda: reached,
    ) as scheduler:
        assert scheduler.discovery_stall.milestone == "castle"
        assert scheduler.discovery_stall.origin_utc == START
        completed = scheduler.mark_discovery_reached(
            "castle",
            reached_at=reached,
        )
        assert not completed.armed
        assert completed.reached_at_utc == reached


def test_durable_scheduler_requires_aware_time_and_holds_process_lease(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    scheduler = DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        clock=lambda: START,
    )
    try:
        with pytest.raises(TypeError, match="aware datetime"):
            scheduler.tick(datetime(2026, 8, 30, 1, 0))
        with pytest.raises(DurableDayCycleBusyError):
            DurableDayCycleScheduler(
                SCHEDULE,
                jobs([]),
                Director([]),
                state_path=state,
                clock=lambda: START,
            )
    finally:
        scheduler.close()
