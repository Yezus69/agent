"""Fail-closed health accounting for the asynchronous Culture Director.

The Director remains the sole publisher of modulation revisions.  This module
only observes its atomic status/latest views; it never calls ``revise_once``
and therefore cannot make an unhealthy Director appear productive.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import math
from threading import RLock
import time
from typing import Protocol, runtime_checkable

from autodidact.culture.director import DirectorModulation, DirectorStatus


DIRECTOR_TARGET_MIN_REVISIONS_PER_SECOND = 0.5
DIRECTOR_TARGET_MAX_REVISIONS_PER_SECOND = 2.0
# The target band is aspirational and rendered on dashboards; the failure
# floor is what kills a run. A Director jittering at 0.49 Hz under transient
# GPU load is degraded, not dead - the 0.3% miss that terminated the first
# post-C3 run must never be fatal again. Dead is caught by the stall timeout.
DIRECTOR_FAILURE_FLOOR_REVISIONS_PER_SECOND = 0.2
DEFAULT_STARTUP_GRACE_SECONDS = 10.0
DEFAULT_ROLLING_WINDOW_SECONDS = 30.0
DEFAULT_STALL_TIMEOUT_SECONDS = 10.0

_MAX_STARTUP_GRACE_SECONDS = 30.0
_MIN_ROLLING_WINDOW_SECONDS = 10.0
_MAX_ROLLING_WINDOW_SECONDS = 120.0
_MIN_STALL_TIMEOUT_SECONDS = 2.0
_MAX_STALL_TIMEOUT_SECONDS = 10.0


@runtime_checkable
class DirectorCadenceSource(Protocol):
    """The two non-blocking views exposed by ``ContinuousDirector``."""

    def status(self) -> DirectorStatus: ...

    def latest(self) -> DirectorModulation: ...


class DirectorCadenceState(str, Enum):
    STARTUP_GRACE = "startup_grace"
    WARMING_WINDOW = "warming_window"
    HEALTHY = "healthy"
    PAUSED = "paused"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class DirectorCadenceSnapshot:
    """One dashboard-ready view derived from real Director publications."""

    state: DirectorCadenceState
    expected_running: bool
    cadence_epoch: int
    worker_running: bool
    observed_monotonic: float
    observed_seconds: float
    startup_grace_remaining_seconds: float
    successful_revisions: int
    failed_revisions: int
    last_error: str | None
    last_success_monotonic: float | None
    seconds_since_success: float | None
    rolling_window_seconds: float
    rolling_span_seconds: float
    rolling_revisions: int
    rolling_rate_hz: float | None
    target_min_rate_hz: float
    target_max_rate_hz: float
    failure_reason: str | None

    @property
    def window_ready(self) -> bool:
        return self.rolling_span_seconds >= self.rolling_window_seconds


class DirectorCadenceError(RuntimeError):
    """The live Director violated its worker or publication cadence contract."""

    def __init__(self, snapshot: DirectorCadenceSnapshot) -> None:
        reason = snapshot.failure_reason or "unknown Director cadence failure"
        if snapshot.last_error is not None:
            reason = f"{reason}; latest Director error: {snapshot.last_error}"
        super().__init__(f"Director cadence failed: {reason}")
        self.snapshot = snapshot


@dataclass(frozen=True, slots=True)
class _RevisionMark:
    revision: int
    published_monotonic: float


class DirectorCadenceMonitor:
    """Observe the Director's real worker and successful revision cadence.

    ``clock`` must share the Director's monotonic time domain.  A health poll
    records a mark only when ``latest().revision`` advances.  Consequently a
    failed request, a repeated status read, or a dashboard refresh cannot
    synthesise progress.  Failures latch so a later burst cannot erase an
    already observed contract violation.

    The configurable bounds exist for deterministic tests and deployment
    tuning, but validation prevents callers from weakening the 0.2 Hz failure
    floor, hiding startup for more than 30 seconds, or waiting more than 10
    seconds to call a publication stall sustained. The 0.5-2 Hz band is the
    rendered target, not the kill condition.
    """

    def __init__(
        self,
        source: DirectorCadenceSource,
        *,
        startup_grace_seconds: float = DEFAULT_STARTUP_GRACE_SECONDS,
        rolling_window_seconds: float = DEFAULT_ROLLING_WINDOW_SECONDS,
        stall_timeout_seconds: float = DEFAULT_STALL_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(source, DirectorCadenceSource):
            raise TypeError("source must expose Director status() and latest()")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.startup_grace_seconds = _bounded_seconds(
            startup_grace_seconds,
            "startup_grace_seconds",
            minimum=0.0,
            maximum=_MAX_STARTUP_GRACE_SECONDS,
        )
        self.rolling_window_seconds = _bounded_seconds(
            rolling_window_seconds,
            "rolling_window_seconds",
            minimum=_MIN_ROLLING_WINDOW_SECONDS,
            maximum=_MAX_ROLLING_WINDOW_SECONDS,
        )
        self.stall_timeout_seconds = _bounded_seconds(
            stall_timeout_seconds,
            "stall_timeout_seconds",
            minimum=_MIN_STALL_TIMEOUT_SECONDS,
            maximum=_MAX_STALL_TIMEOUT_SECONDS,
        )
        self._source = source
        self._clock = clock
        self._lock = RLock()
        self._started_monotonic = _clock_read(clock)
        self._last_observed_monotonic = self._started_monotonic
        self._expected_running = True
        self._paused_monotonic: float | None = None
        self._cadence_epoch = 1
        self._last_revision = 0
        self._last_published_monotonic: float | None = None
        self._epoch_last_success_monotonic: float | None = None
        self._last_failed_revisions = 0
        self._marks: deque[_RevisionMark] = deque()
        self._failure_reason: str | None = None
        self._last_snapshot: DirectorCadenceSnapshot | None = None

    @property
    def terminal_failure(self) -> DirectorCadenceError | None:
        with self._lock:
            snapshot = self._last_snapshot
            if snapshot is None or snapshot.failure_reason is None:
                return None
            return DirectorCadenceError(snapshot)

    @property
    def last_snapshot(self) -> DirectorCadenceSnapshot | None:
        with self._lock:
            return self._last_snapshot

    def set_expected_running(self, expected_running: bool) -> None:
        """Declare a planned pause or begin a fresh running cadence epoch.

        The owner must call ``set_expected_running(False)`` *before* stopping
        the Director.  After it has restarted the same Director object, call
        ``set_expected_running(True)``.  Polls remain safe throughout the
        pause.  Resume clears only the rolling evidence for the new epoch; it
        never increments a revision counter and never clears a latched failure.
        Repeating the current declaration is a no-op, so it cannot extend a
        startup grace accidentally.
        """

        if type(expected_running) is not bool:
            raise TypeError("expected_running must be bool")
        with self._lock:
            if expected_running is self._expected_running:
                return
            now = self._read_now()
            self._expected_running = expected_running
            self._marks.clear()
            if expected_running:
                self._cadence_epoch += 1
                self._started_monotonic = now
                self._paused_monotonic = None
                self._epoch_last_success_monotonic = None
            else:
                self._paused_monotonic = now

    def snapshot(self) -> DirectorCadenceSnapshot:
        """Sample status and the latest real publication, then assess health."""

        with self._lock:
            status, latest = self._read_source()
            # Read the monitor clock after both Director views. A publication
            # can race the status read; reading time first would falsely label
            # that legitimate new publication as future-dated.
            now = self._read_now()
            if status is None or latest is None:
                return self._publish_snapshot(
                    now=now,
                    worker_running=False,
                    failed_revisions=self._last_failed_revisions,
                    last_error=self._failure_reason,
                )

            self._validate_and_record(now, status, latest)
            effective_now = self._effective_now(now)
            elapsed = max(0.0, effective_now - self._started_monotonic)
            grace_remaining = (
                max(0.0, self.startup_grace_seconds - elapsed)
                if self._expected_running
                else 0.0
            )
            last_success = self._epoch_last_success_monotonic
            since_success = (
                None
                if last_success is None
                else max(0.0, effective_now - last_success)
            )
            rolling_span, rolling_revisions, rolling_rate = self._rolling_values()

            if self._expected_running and not status.running:
                self._latch("Director worker is not running")
            elif self._expected_running and grace_remaining == 0.0:
                if last_success is None:
                    self._latch(
                        "no successful Director revision was published during "
                        f"the {self.startup_grace_seconds:.3f}s startup grace"
                    )
                elif (
                    since_success is not None
                    and since_success >= self.stall_timeout_seconds
                ):
                    self._latch(
                        "no successful Director revision was published for "
                        f"{since_success:.3f}s"
                    )
                elif (
                    rolling_span >= self.rolling_window_seconds
                    and rolling_rate is not None
                    and rolling_rate
                    < DIRECTOR_FAILURE_FLOOR_REVISIONS_PER_SECOND
                ):
                    self._latch(
                        "successful Director revision rate "
                        f"{rolling_rate:.6f} Hz is below the failure floor "
                        f"{DIRECTOR_FAILURE_FLOOR_REVISIONS_PER_SECOND:.3f} Hz "
                        f"over {rolling_span:.3f}s"
                    )

            state = self._state(
                expected_running=self._expected_running,
                grace_remaining=grace_remaining,
                rolling_span=rolling_span,
            )
            snapshot = DirectorCadenceSnapshot(
                state=state,
                expected_running=self._expected_running,
                cadence_epoch=self._cadence_epoch,
                worker_running=status.running,
                observed_monotonic=now,
                observed_seconds=elapsed,
                startup_grace_remaining_seconds=grace_remaining,
                successful_revisions=self._last_revision,
                failed_revisions=status.failed_revisions,
                last_error=status.last_error,
                last_success_monotonic=last_success,
                seconds_since_success=since_success,
                rolling_window_seconds=self.rolling_window_seconds,
                rolling_span_seconds=rolling_span,
                rolling_revisions=rolling_revisions,
                rolling_rate_hz=rolling_rate,
                target_min_rate_hz=DIRECTOR_TARGET_MIN_REVISIONS_PER_SECOND,
                target_max_rate_hz=DIRECTOR_TARGET_MAX_REVISIONS_PER_SECOND,
                failure_reason=self._failure_reason,
            )
            self._last_snapshot = snapshot
            return snapshot

    def raise_if_failed(self) -> DirectorCadenceSnapshot:
        """Sample once and raise with the same snapshot a dashboard can render."""

        snapshot = self.snapshot()
        if snapshot.failure_reason is not None:
            raise DirectorCadenceError(snapshot)
        return snapshot

    def _read_now(self) -> float:
        try:
            now = _clock_read(self._clock)
        except Exception as error:
            self._latch(f"Director cadence clock failed: {type(error).__name__}: {error}")
            return self._last_observed_monotonic
        if now < self._last_observed_monotonic:
            self._latch("Director cadence clock moved backwards")
            return self._last_observed_monotonic
        self._last_observed_monotonic = now
        return now

    def _read_source(
        self,
    ) -> tuple[DirectorStatus | None, DirectorModulation | None]:
        try:
            status = self._source.status()
            latest = self._source.latest()
            if type(status) is not DirectorStatus:
                raise TypeError("Director status() returned a noncanonical value")
            if type(latest) is not DirectorModulation:
                raise TypeError("Director latest() returned a noncanonical value")
            _validate_status(status)
            return status, latest
        except Exception as error:
            self._latch(
                "Director health views failed: "
                f"{type(error).__name__}: {error}"
            )
            return None, None

    def _validate_and_record(
        self,
        now: float,
        status: DirectorStatus,
        latest: DirectorModulation,
    ) -> None:
        revision = latest.revision
        published = float(latest.published_monotonic)
        if status.successful_revisions > revision:
            self._latch(
                "Director status revision is newer than the subsequently read "
                "latest publication"
            )
        if revision < self._last_revision:
            self._latch("Director successful revision counter moved backwards")
        if status.failed_revisions < self._last_failed_revisions:
            self._latch("Director failed revision counter moved backwards")
        if published > now:
            self._latch("Director published a revision timestamp in the future")

        if revision == self._last_revision:
            if (
                self._last_published_monotonic is not None
                and published != self._last_published_monotonic
            ):
                self._latch(
                    "Director publication timestamp changed without a revision"
                )
        elif revision > self._last_revision:
            if (
                self._last_published_monotonic is not None
                and published <= self._last_published_monotonic
            ):
                self._latch(
                    "Director successful publication timestamp did not advance"
                )
            self._last_revision = revision
            self._last_published_monotonic = published
            if (
                self._expected_running
                and published >= self._started_monotonic
            ):
                self._marks.append(_RevisionMark(revision, published))
                self._epoch_last_success_monotonic = published
                self._prune_marks()

        self._last_failed_revisions = max(
            self._last_failed_revisions,
            status.failed_revisions,
        )

    def _prune_marks(self) -> None:
        if len(self._marks) < 3:
            return
        cutoff = self._marks[-1].published_monotonic - self.rolling_window_seconds
        # Keep the last mark on or before the cutoff.  It is the honest
        # interval anchor; interpolating a synthetic boundary count would make
        # a slow Director look faster than its publications prove.
        while len(self._marks) >= 3 and self._marks[1].published_monotonic <= cutoff:
            self._marks.popleft()

    def _rolling_values(self) -> tuple[float, int, float | None]:
        if len(self._marks) < 2:
            return 0.0, 0, None
        first = self._marks[0]
        last = self._marks[-1]
        span = last.published_monotonic - first.published_monotonic
        revisions = last.revision - first.revision
        rate = None if span <= 0.0 else revisions / span
        return span, revisions, rate

    def _state(
        self,
        *,
        expected_running: bool,
        grace_remaining: float,
        rolling_span: float,
    ) -> DirectorCadenceState:
        if self._failure_reason is not None:
            return DirectorCadenceState.FAILED
        if not expected_running:
            return DirectorCadenceState.PAUSED
        if grace_remaining > 0.0:
            return DirectorCadenceState.STARTUP_GRACE
        if rolling_span < self.rolling_window_seconds:
            return DirectorCadenceState.WARMING_WINDOW
        return DirectorCadenceState.HEALTHY

    def _publish_snapshot(
        self,
        *,
        now: float,
        worker_running: bool,
        failed_revisions: int,
        last_error: str | None,
    ) -> DirectorCadenceSnapshot:
        effective_now = self._effective_now(now)
        elapsed = max(0.0, effective_now - self._started_monotonic)
        last_success = self._epoch_last_success_monotonic
        rolling_span, rolling_revisions, rolling_rate = self._rolling_values()
        snapshot = DirectorCadenceSnapshot(
            state=DirectorCadenceState.FAILED,
            expected_running=self._expected_running,
            cadence_epoch=self._cadence_epoch,
            worker_running=worker_running,
            observed_monotonic=now,
            observed_seconds=elapsed,
            startup_grace_remaining_seconds=max(
                0.0,
                self.startup_grace_seconds - elapsed,
            )
            if self._expected_running
            else 0.0,
            successful_revisions=self._last_revision,
            failed_revisions=failed_revisions,
            last_error=last_error,
            last_success_monotonic=last_success,
            seconds_since_success=(
                None
                if last_success is None
                else max(0.0, effective_now - last_success)
            ),
            rolling_window_seconds=self.rolling_window_seconds,
            rolling_span_seconds=rolling_span,
            rolling_revisions=rolling_revisions,
            rolling_rate_hz=rolling_rate,
            target_min_rate_hz=DIRECTOR_TARGET_MIN_REVISIONS_PER_SECOND,
            target_max_rate_hz=DIRECTOR_TARGET_MAX_REVISIONS_PER_SECOND,
            failure_reason=self._failure_reason,
        )
        self._last_snapshot = snapshot
        return snapshot

    def _effective_now(self, now: float) -> float:
        if self._expected_running:
            return now
        paused = self._paused_monotonic
        return now if paused is None else paused

    def _latch(self, reason: str) -> None:
        if self._failure_reason is None:
            self._failure_reason = reason


def _validate_status(status: DirectorStatus) -> None:
    if type(status.running) is not bool:
        raise TypeError("Director running status must be bool")
    for name, value in (
        ("successful_revisions", status.successful_revisions),
        ("failed_revisions", status.failed_revisions),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Director {name} must be a nonnegative integer")
    if status.last_error is not None and (
        not isinstance(status.last_error, str)
        or not status.last_error
        or status.last_error != status.last_error.strip()
    ):
        raise ValueError("Director last_error must be None or a nonblank string")


def _clock_read(clock: Callable[[], float]) -> float:
    value = clock()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("clock must return a real number")
    selected = float(value)
    if not math.isfinite(selected):
        raise ValueError("clock must return a finite number")
    return selected


def _bounded_seconds(
    value: object,
    name: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or not minimum <= selected <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum} seconds")
    return selected


__all__ = [
    "DEFAULT_ROLLING_WINDOW_SECONDS",
    "DEFAULT_STALL_TIMEOUT_SECONDS",
    "DEFAULT_STARTUP_GRACE_SECONDS",
    "DIRECTOR_TARGET_MAX_REVISIONS_PER_SECOND",
    "DIRECTOR_TARGET_MIN_REVISIONS_PER_SECOND",
    "DirectorCadenceError",
    "DirectorCadenceMonitor",
    "DirectorCadenceSnapshot",
    "DirectorCadenceSource",
    "DirectorCadenceState",
]
