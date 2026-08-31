from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sqlite3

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
    evaluation: Callable[[], None] | None = None,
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
        run_evaluation=named("evaluation", evaluation),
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


def _downgrade_discovery_schema_to_v1(state: Path) -> None:
    with sqlite3.connect(state) as connection:
        row = connection.execute(
            """
            SELECT singleton, milestone, origin_utc, armed, reached_at_utc
            FROM discovery_stall_clock
            """
        ).fetchone()
        assert row is not None
        connection.executescript(
            """
            ALTER TABLE discovery_stall_clock RENAME TO discovery_stall_clock_v2;
            CREATE TABLE discovery_stall_clock (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                milestone TEXT,
                origin_utc TEXT,
                armed INTEGER NOT NULL CHECK (armed IN (0, 1)),
                reached_at_utc TEXT,
                CHECK ((armed = 1) = (origin_utc IS NOT NULL)),
                CHECK (armed = 0 OR reached_at_utc IS NULL)
            );
            DROP TABLE discovery_stall_clock_v2;
            """
        )
        connection.execute(
            """
            INSERT INTO discovery_stall_clock(
                singleton, milestone, origin_utc, armed, reached_at_utc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            row,
        )
        connection.execute(
            "UPDATE day_cycle_metadata SET value = '1' "
            "WHERE key = 'schema_version'"
        )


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


def test_slow_nightly_failure_schedules_retry_from_callback_finish(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    events: list[str] = []
    wall = [START]

    def fail_slow_evaluation() -> None:
        wall[0] += timedelta(seconds=120)
        raise RuntimeError("evaluation transport timed out")

    def resume_slowly() -> None:
        wall[0] += timedelta(seconds=15)

    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events, evaluation=fail_slow_evaluation),
        Director(events, resume=resume_slowly),
        state_path=state,
        nightly_local_time="01:00",
        clock=lambda: wall[0],
    ) as scheduler:
        wall[0] = DUE
        with pytest.raises(DayCycleError, match="run_evaluation"):
            scheduler.tick()

        with sqlite3.connect(state) as connection:
            job_retry = connection.execute(
                "SELECT retry_at_utc FROM day_cycle_jobs "
                "WHERE cadence = 'nightly' AND job_name = 'run_evaluation'"
            ).fetchone()
            cycle = connection.execute(
                "SELECT phase, retry_at_utc FROM day_cycle_cycles "
                "WHERE cadence = 'nightly'"
            ).fetchone()
        assert job_retry == (
            (DUE + timedelta(seconds=180)).isoformat(timespec="microseconds"),
        )
        assert cycle == (
            "waiting",
            (DUE + timedelta(seconds=195)).isoformat(timespec="microseconds"),
        )


def test_slow_nightly_resume_finishes_cycle_at_fresh_wall_time(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    events: list[str] = []
    wall = [START]

    def evaluate_slowly() -> None:
        wall[0] += timedelta(seconds=120)

    def resume_slowly() -> None:
        wall[0] += timedelta(seconds=15)

    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events, evaluation=evaluate_slowly),
        Director(events, resume=resume_slowly),
        state_path=state,
        nightly_local_time="01:00",
        clock=lambda: wall[0],
    ) as scheduler:
        wall[0] = DUE
        result = scheduler.tick()
        assert result.nightly_attempted

        with sqlite3.connect(state) as connection:
            completed = connection.execute(
                "SELECT completed_at_utc FROM day_cycle_cycles "
                "WHERE cadence = 'nightly'"
            ).fetchone()
        assert completed == (
            (DUE + timedelta(seconds=135)).isoformat(timespec="microseconds"),
        )


def test_explicit_tick_time_is_authoritative_across_slow_callbacks(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    events: list[str] = []
    wall = [START]

    def evaluate_slowly() -> None:
        wall[0] += timedelta(seconds=120)

    def resume_slowly() -> None:
        wall[0] += timedelta(seconds=15)

    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs(events, evaluation=evaluate_slowly),
        Director(events, resume=resume_slowly),
        state_path=state,
        nightly_local_time="01:00",
        clock=lambda: wall[0],
    ) as scheduler:
        result = scheduler.tick(DUE)
        assert result.nightly_attempted

        with sqlite3.connect(state) as connection:
            completed = connection.execute(
                "SELECT completed_at_utc FROM day_cycle_cycles "
                "WHERE cadence = 'nightly'"
            ).fetchone()
        assert completed == (DUE.isoformat(timespec="microseconds"),)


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
        process_session_id="process-a",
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
        process_session_id="process-b",
        clock=lambda: reached,
    ) as scheduler:
        assert scheduler.run_generation_id == "process-a"
        assert scheduler.discovery_stall.milestone == "castle"
        assert scheduler.discovery_stall.origin_utc == START
        completed = scheduler.mark_discovery_reached(
            "castle",
            reached_at=reached,
        )
        assert not completed.armed
        assert completed.reached_at_utc == reached


def test_crash_before_arm_preserves_generation_start_as_stall_origin(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-a",
        clock=lambda: START,
    ) as scheduler:
        assert scheduler.discovery_stall.milestone is None
        assert scheduler.run_generation_opened_at == START

    restart = START + timedelta(hours=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-b",
        clock=lambda: restart,
    ) as scheduler:
        assert scheduler.run_generation_id == "process-a"
        assert scheduler.run_generation_opened_at == START
        armed = scheduler.arm_discovery_stall(
            "first_course",
            origin=scheduler.run_generation_opened_at,
        )
        assert armed.origin_utc == START


def test_reached_discovery_milestone_is_restart_idempotent_and_foreign_safe(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    reached = START + timedelta(hours=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-a",
        clock=lambda: START,
    ) as scheduler:
        scheduler.arm_discovery_stall("first_course", origin=START)
        original = scheduler.mark_discovery_reached(
            "first_course",
            reached_at=reached,
        )

    restart = START + timedelta(hours=6)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-b",
        clock=lambda: restart,
    ) as scheduler:
        assert scheduler.run_generation_id == "process-a"
        restored = scheduler.discovery_stall
        assert restored == original
        assert not restored.armed
        assert restored.origin_utc is None
        assert restored.reached_at_utc == reached

        # These are the two reconciliation calls made by runtime startup and
        # the scene-gate service when the Tier-A first-course anchor exists.
        assert (
            scheduler.arm_discovery_stall("first_course", origin=restart)
            == original
        )
        assert (
            scheduler.mark_discovery_reached(
                "first_course",
                reached_at=restart,
            )
            == original
        )
        assert scheduler.discovery_stall == original

        with pytest.raises(DurableDayCycleError, match="different.*reached"):
            scheduler.arm_discovery_stall("foreign_course", origin=restart)
        with pytest.raises(DurableDayCycleError, match="not armed"):
            scheduler.mark_discovery_reached(
                "foreign_course",
                reached_at=restart,
            )

    # A second process restart observes the original completion unchanged;
    # reconciliation did not silently re-arm a fresh four-hour clock.
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-c",
        clock=lambda: restart + timedelta(hours=1),
    ) as scheduler:
        assert scheduler.run_generation_id == "process-a"
        assert scheduler.discovery_stall == original


def test_reached_discovery_can_rearm_at_original_generation_open_across_restart(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    initially_armed = START + timedelta(minutes=10)
    reached = START + timedelta(hours=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-a",
        clock=lambda: START,
    ) as scheduler:
        scheduler.arm_discovery_stall(
            "first_course",
            origin=initially_armed,
        )
        scheduler.mark_discovery_reached(
            "first_course",
            reached_at=reached,
        )

    restart = START + timedelta(hours=6)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-b",
        clock=lambda: restart,
    ) as scheduler:
        assert scheduler.run_generation_id == "process-a"
        assert scheduler.run_generation_opened_at == START
        assert scheduler.discovery_stall.reached_at_utc == reached

        rearmed = scheduler.rearm_discovery_stall("first_course")

        assert rearmed.armed
        assert rearmed.origin_utc == START
        assert rearmed.reached_at_utc is None
        assert rearmed.run_generation_id == "process-a"
        assert scheduler.rearm_discovery_stall("first_course") == rearmed

    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-c",
        clock=lambda: restart + timedelta(hours=1),
    ) as scheduler:
        assert scheduler.run_generation_id == "process-a"
        assert scheduler.run_generation_opened_at == START
        assert scheduler.discovery_stall == rearmed


def test_clean_run_generation_allows_fresh_run_to_rearm_discovery(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    reached = START + timedelta(hours=1)
    closed = reached + timedelta(minutes=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-a",
        clock=lambda: START,
    ) as scheduler:
        scheduler.arm_discovery_stall("first_course", origin=START)
        scheduler.mark_discovery_reached("first_course", reached_at=reached)
        scheduler.finish_run_generation(closed)

    fresh = START + timedelta(hours=6)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-b",
        clock=lambda: fresh,
    ) as scheduler:
        assert scheduler.run_generation_id == "process-b"
        assert scheduler.discovery_stall.milestone is None
        assert scheduler.discovery_stall.reached_at_utc is None
        armed = scheduler.arm_discovery_stall("first_course", origin=fresh)
        assert armed.run_generation_id == "process-b"
        assert armed.armed
        assert armed.origin_utc == fresh


def test_run_generation_uses_power_on_time_before_scheduler_construction(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    scheduler_construction = START + timedelta(minutes=25)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-a",
        run_opened_at=START,
        clock=lambda: scheduler_construction,
    ) as scheduler:
        assert scheduler.run_generation_opened_at == START
        armed = scheduler.arm_discovery_stall(
            "first_course",
            origin=scheduler.run_generation_opened_at,
        )
        assert armed.origin_utc == START

    # Closing the store without finishing models a crash. A later constructor
    # must retain the durable power-on instant, not either construction time.
    restart_construction = START + timedelta(hours=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-b",
        run_opened_at=START + timedelta(minutes=55),
        clock=lambda: restart_construction,
    ) as scheduler:
        assert scheduler.run_generation_id == "process-a"
        assert scheduler.run_generation_opened_at == START
        assert scheduler.discovery_stall.origin_utc == START


def test_stale_run_generation_cannot_mutate_fresh_discovery_clock(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle.sqlite"
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-a",
        clock=lambda: START,
    ) as scheduler:
        scheduler.arm_discovery_stall("first_course", origin=START)
        scheduler.finish_run_generation(START + timedelta(minutes=1))

    fresh = START + timedelta(hours=1)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="process-b",
        clock=lambda: fresh,
    ) as scheduler:
        expected = scheduler.arm_discovery_stall("first_course", origin=fresh)
        with pytest.raises(DurableDayCycleError, match="active run generation"):
            scheduler._store.arm_discovery(
                "first_course",
                fresh,
                "process-a",
            )
        with pytest.raises(DurableDayCycleError, match="active run generation"):
            scheduler._store.mark_discovery_reached(
                "first_course",
                fresh + timedelta(minutes=1),
                "process-a",
            )
        assert scheduler.discovery_stall == expected


def test_v1_armed_discovery_migrates_active_without_losing_origin(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle-v1-armed.sqlite"
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="legacy-process",
        clock=lambda: START,
    ) as scheduler:
        scheduler.arm_discovery_stall("first_course", origin=START)

    _downgrade_discovery_schema_to_v1(state)
    fresh = START + timedelta(hours=2)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="version-two-process",
        clock=lambda: fresh,
    ) as scheduler:
        assert scheduler.run_generation_id == "legacy-v1"
        assert scheduler.run_generation_opened_at == START
        receipt = scheduler.discovery_stall
        assert receipt.milestone == "first_course"
        assert receipt.run_generation_id == "legacy-v1"
        assert receipt.armed
        assert receipt.origin_utc == START
        assert receipt.reached_at_utc is None

    # Migration must rebuild the table with the V2 lifecycle CHECKs; adding
    # columns to the V1 table would allow this impossible active+closed state.
    with sqlite3.connect(state) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE discovery_stall_clock "
                "SET generation_closed_at_utc = ? WHERE singleton = 1",
                (
                    (fresh + timedelta(minutes=1)).isoformat(
                        timespec="microseconds"
                    ),
                ),
            )


def test_v1_reached_discovery_is_historical_and_starts_fresh_v2(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle-v1-reached.sqlite"
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="legacy-process",
        clock=lambda: START,
    ) as scheduler:
        scheduler.arm_discovery_stall("first_course", origin=START)
        scheduler.mark_discovery_reached(
            "first_course",
            reached_at=START + timedelta(minutes=30),
        )

    _downgrade_discovery_schema_to_v1(state)
    fresh = START + timedelta(hours=2)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="version-two-process",
        clock=lambda: fresh,
    ) as scheduler:
        assert scheduler.run_generation_id == "version-two-process"
        assert scheduler.run_generation_opened_at == fresh
        assert scheduler.discovery_stall.milestone is None
        assert scheduler.discovery_stall.reached_at_utc is None


def test_empty_v1_discovery_singleton_starts_fresh_v2_generation(
    tmp_path: Path,
) -> None:
    state = tmp_path / "day-cycle-v1-empty.sqlite"
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="legacy-process",
        clock=lambda: START,
    ):
        pass

    _downgrade_discovery_schema_to_v1(state)
    fresh = START + timedelta(hours=2)
    with DurableDayCycleScheduler(
        SCHEDULE,
        jobs([]),
        Director([]),
        state_path=state,
        process_session_id="version-two-process",
        clock=lambda: fresh,
    ) as scheduler:
        assert scheduler.run_generation_id == "version-two-process"
        assert scheduler.run_generation_opened_at == fresh
        assert scheduler.discovery_stall.milestone is None

    with sqlite3.connect(state) as connection:
        closed = (fresh + timedelta(minutes=1)).isoformat(
            timespec="microseconds"
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE discovery_stall_clock SET run_generation_id = NULL, "
                "generation_state = NULL, generation_opened_at_utc = NULL, "
                "generation_closed_at_utc = ? WHERE singleton = 1",
                (closed,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE discovery_stall_clock SET milestone = NULL, armed = 0, "
                "origin_utc = NULL, reached_at_utc = ? WHERE singleton = 1",
                (closed,),
            )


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
