from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from autodidact.actor.policy import GoalToken
from autodidact.culture.director import DirectorModulation, DirectorStatus
from autodidact.orchestrator.director_cadence import (
    DIRECTOR_TARGET_MAX_REVISIONS_PER_SECOND,
    DIRECTOR_TARGET_MIN_REVISIONS_PER_SECOND,
    DirectorCadenceError,
    DirectorCadenceMonitor,
    DirectorCadenceState,
)
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.runtime_factory import (
    RuntimeIntegrationError,
    _await_first_director_publication,
)


@dataclass
class _Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


class _DirectorView:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.running = True
        self.revision = 0
        self.reported_revision: int | None = None
        self.failed_revisions = 0
        self.last_error: str | None = None
        self.published = clock.now
        self._goal_token = GoalToken(
            skill_embedding=torch.zeros(64, dtype=torch.float32),
            egocentric_params=torch.zeros(16, dtype=torch.float32),
            style=torch.zeros(8, dtype=torch.float32),
            text_embedding=torch.zeros(256, dtype=torch.float32),
        )

    def status(self) -> DirectorStatus:
        return DirectorStatus(
            running=self.running,
            successful_revisions=(
                self.revision
                if self.reported_revision is None
                else self.reported_revision
            ),
            failed_revisions=self.failed_revisions,
            last_error=self.last_error,
        )

    def latest(self) -> DirectorModulation:
        return DirectorModulation(
            revision=self.revision,
            goal_text="Explore the visible scene.",
            goal_token=self._goal_token,
            salience=1.0,
            intrinsic_gate=True,
            frame_sequence=None if self.revision == 0 else self.revision,
            published_monotonic=self.published,
        )

    def publish(self, at: float, *, count: int = 1) -> None:
        self.clock.now = at
        self.revision += count
        self.published = at


def _monitor(
    clock: _Clock,
    director: _DirectorView,
) -> DirectorCadenceMonitor:
    return DirectorCadenceMonitor(
        director,
        startup_grace_seconds=10.0,
        rolling_window_seconds=30.0,
        stall_timeout_seconds=10.0,
        clock=clock,
    )


def test_startup_grace_does_not_synthesise_progress() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    for now in (0.0, 2.0, 9.999):
        clock.now = now
        snapshot = monitor.raise_if_failed()
        assert snapshot.state is DirectorCadenceState.STARTUP_GRACE
        assert snapshot.successful_revisions == 0
        assert snapshot.last_success_monotonic is None
        assert snapshot.rolling_rate_hz is None

    clock.now = 10.0
    with pytest.raises(DirectorCadenceError, match="no successful Director revision"):
        monitor.raise_if_failed()


def test_startup_failure_reports_latest_director_transport_error() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    director.failed_revisions = 6
    director.last_error = (
        "CultureUnavailableError: culture model call exhausted its time budget"
    )
    monitor = _monitor(clock, director)

    clock.now = 10.0
    with pytest.raises(DirectorCadenceError) as caught:
        monitor.raise_if_failed()

    message = str(caught.value)
    assert "no successful Director revision" in message
    assert "latest Director error" in message
    assert "exhausted its time budget" in message
    assert caught.value.snapshot.last_error == director.last_error


def test_startup_gate_accepts_only_a_real_post_monitor_publication() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)
    cancellation = CancellationToken()

    def publish_during_wait(timeout: float) -> bool:
        clock.now += timeout
        if director.revision == 0 and clock.now >= 0.1:
            director.publish(clock.now)
        return False

    snapshot = _await_first_director_publication(
        monitor,
        cancellation,
        waiter=publish_during_wait,
    )

    assert snapshot.successful_revisions == 1
    assert snapshot.last_success_monotonic == pytest.approx(0.1)
    assert snapshot.failure_reason is None


def test_startup_gate_does_not_credit_a_pre_monitor_publication() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    director.publish(0.5)
    clock.now = 1.0
    monitor = _monitor(clock, director)
    waits = 0

    def publish_fresh_revision(timeout: float) -> bool:
        nonlocal waits
        waits += 1
        clock.now += timeout
        if waits == 2:
            director.publish(clock.now)
        return False

    snapshot = _await_first_director_publication(
        monitor,
        CancellationToken(),
        waiter=publish_fresh_revision,
    )

    assert waits == 2
    assert snapshot.successful_revisions == 2
    assert snapshot.last_success_monotonic == pytest.approx(1.1)


def test_startup_gate_expires_on_existing_cadence_grace_with_real_error() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    director.failed_revisions = 1
    director.last_error = "CultureUnavailableError: saturated"
    monitor = _monitor(clock, director)

    def advance_without_publication(timeout: float) -> bool:
        clock.now += timeout
        return False

    with pytest.raises(DirectorCadenceError) as caught:
        _await_first_director_publication(
            monitor,
            CancellationToken(),
            waiter=advance_without_publication,
        )

    assert caught.value.snapshot.observed_seconds == pytest.approx(10.0)
    assert "saturated" in str(caught.value)


def test_startup_gate_honors_runtime_cancellation() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)
    cancellation = CancellationToken()
    cancellation.cancel()

    with pytest.raises(RuntimeIntegrationError, match="cancelled"):
        _await_first_director_publication(monitor, cancellation)


def test_dead_worker_fails_even_during_revision_grace_and_latches() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    director.running = False
    monitor = _monitor(clock, director)

    with pytest.raises(DirectorCadenceError, match="worker is not running") as caught:
        monitor.raise_if_failed()
    assert caught.value.snapshot.state is DirectorCadenceState.FAILED
    assert caught.value.snapshot.startup_grace_remaining_seconds == 10.0

    director.running = True
    director.publish(1.0)
    snapshot = monitor.snapshot()
    assert snapshot.state is DirectorCadenceState.FAILED
    assert snapshot.failure_reason == "Director worker is not running"
    assert isinstance(monitor.terminal_failure, DirectorCadenceError)


def test_declared_pause_freezes_health_and_resume_starts_fresh_epoch() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    director.publish(2.0)
    before_pause = monitor.raise_if_failed()
    assert before_pause.cadence_epoch == 1

    clock.now = 5.0
    monitor.set_expected_running(False)
    director.running = False
    clock.now = 100.0
    paused = monitor.raise_if_failed()

    assert paused.state is DirectorCadenceState.PAUSED
    assert not paused.expected_running
    assert not paused.worker_running
    assert paused.observed_seconds == 5.0
    assert paused.seconds_since_success == 3.0
    assert paused.failure_reason is None

    director.running = True
    monitor.set_expected_running(True)
    resumed = monitor.raise_if_failed()
    assert resumed.state is DirectorCadenceState.STARTUP_GRACE
    assert resumed.expected_running
    assert resumed.cadence_epoch == 2
    assert resumed.observed_seconds == 0.0
    assert resumed.last_success_monotonic is None
    assert resumed.successful_revisions == 1

    # The pre-pause publication cannot satisfy the fresh grace. A new real
    # publication can, and the 95-second planned gap is absent from its age.
    director.publish(110.0)
    after_resume = monitor.raise_if_failed()
    assert after_resume.state is DirectorCadenceState.WARMING_WINDOW
    assert after_resume.last_success_monotonic == 110.0
    assert after_resume.seconds_since_success == 0.0
    assert after_resume.failure_reason is None


def test_publication_completed_while_paused_does_not_seed_resumed_window() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    clock.now = 1.0
    monitor.set_expected_running(False)
    # Model a bounded request that completed just after the pause declaration.
    director.publish(2.0)
    clock.now = 50.0
    director.running = True
    monitor.set_expected_running(True)

    snapshot = monitor.raise_if_failed()
    assert snapshot.successful_revisions == 1
    assert snapshot.last_success_monotonic is None
    assert snapshot.rolling_rate_hz is None

    clock.now = 60.0
    with pytest.raises(DirectorCadenceError, match="no successful Director revision"):
        monitor.raise_if_failed()


def test_pause_resume_preserves_preexisting_latched_failure() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    director.running = False
    monitor = _monitor(clock, director)
    with pytest.raises(DirectorCadenceError, match="worker is not running"):
        monitor.raise_if_failed()

    monitor.set_expected_running(False)
    clock.now = 100.0
    director.running = True
    monitor.set_expected_running(True)
    director.publish(101.0)

    with pytest.raises(DirectorCadenceError, match="worker is not running"):
        monitor.raise_if_failed()


def test_repeated_running_declaration_cannot_extend_startup_grace() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    clock.now = 9.0
    monitor.set_expected_running(True)
    clock.now = 10.0
    with pytest.raises(DirectorCadenceError, match="no successful Director revision"):
        monitor.raise_if_failed()

    with pytest.raises(TypeError, match="expected_running must be bool"):
        monitor.set_expected_running(1)  # type: ignore[arg-type]


def test_success_timestamp_and_stall_are_reported_from_live_publication() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    director.publish(1.0)
    first = monitor.raise_if_failed()
    assert first.last_success_monotonic == 1.0
    assert first.seconds_since_success == 0.0

    clock.now = 10.999
    before_stall = monitor.raise_if_failed()
    assert before_stall.seconds_since_success == pytest.approx(9.999)

    clock.now = 11.0
    with pytest.raises(DirectorCadenceError, match="for 10.000s") as caught:
        monitor.raise_if_failed()
    assert caught.value.snapshot.successful_revisions == 1


def test_exact_half_hertz_is_healthy_after_full_published_window() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    snapshot = monitor.snapshot()
    for revision in range(1, 17):
        director.publish(2.0 * revision)
        snapshot = monitor.raise_if_failed()

    assert snapshot.state is DirectorCadenceState.HEALTHY
    assert snapshot.window_ready
    assert snapshot.rolling_span_seconds == 30.0
    assert snapshot.rolling_revisions == 15
    assert snapshot.rolling_rate_hz == 0.5
    assert snapshot.target_min_rate_hz == (
        DIRECTOR_TARGET_MIN_REVISIONS_PER_SECOND
    )
    assert snapshot.target_max_rate_hz == (
        DIRECTOR_TARGET_MAX_REVISIONS_PER_SECOND
    )


def test_sustained_sub_half_hertz_publications_fail_after_rolling_window() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    for revision in range(1, 6):
        director.publish(6.0 * revision)
        monitor.raise_if_failed()

    director.publish(36.0)
    with pytest.raises(DirectorCadenceError, match="0.166667 Hz") as caught:
        monitor.raise_if_failed()
    snapshot = caught.value.snapshot
    assert snapshot.rolling_span_seconds == 30.0
    assert snapshot.rolling_revisions == 5
    assert snapshot.rolling_rate_hz == pytest.approx(1.0 / 6.0)
    assert snapshot.state is DirectorCadenceState.FAILED


def test_degraded_but_alive_rate_between_floor_and_target_stays_healthy() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    for revision in range(1, 17):
        director.publish(2.5 * revision)
        snapshot = monitor.raise_if_failed()

    assert snapshot.window_ready
    assert snapshot.rolling_rate_hz == pytest.approx(0.4)
    assert snapshot.failure_reason is None


def test_status_read_may_lag_latest_read_without_false_failure() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)

    director.publish(1.0)
    director.reported_revision = 0
    snapshot = monitor.raise_if_failed()

    assert snapshot.successful_revisions == 1
    assert snapshot.failure_reason is None


def test_incoherent_or_regressing_publication_fails_closed() -> None:
    clock = _Clock()
    director = _DirectorView(clock)
    monitor = _monitor(clock, director)
    director.publish(1.0)
    monitor.raise_if_failed()

    clock.now = 2.0
    director.revision = 2
    director.reported_revision = 2
    director.published = 1.0
    with pytest.raises(
        DirectorCadenceError,
        match="timestamp did not advance",
    ):
        monitor.raise_if_failed()

    other_clock = _Clock()
    other = _DirectorView(other_clock)
    other.reported_revision = 1
    other_monitor = _monitor(other_clock, other)
    with pytest.raises(DirectorCadenceError, match="status revision is newer"):
        other_monitor.raise_if_failed()


@pytest.mark.parametrize(
    ("keyword", "value"),
    (
        ("startup_grace_seconds", 30.001),
        ("rolling_window_seconds", 9.999),
        ("rolling_window_seconds", 120.001),
        ("stall_timeout_seconds", 1.999),
        ("stall_timeout_seconds", 10.001),
    ),
)
def test_configuration_cannot_hide_cadence_failure_indefinitely(
    keyword: str,
    value: float,
) -> None:
    clock = _Clock()
    director = _DirectorView(clock)

    with pytest.raises(ValueError):
        DirectorCadenceMonitor(director, clock=clock, **{keyword: value})
