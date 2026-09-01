"""Hourly and nightly control-plane scheduling.

The scheduler never owns collection or training and therefore never pauses
them.  Its only pause boundary is the Director around the ordered nightly
jobs, with an unconditional resume attempt.  "Nightly" remains a monotonic
cadence here; selecting a local wall-clock window belongs to runtime wiring.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from threading import RLock
import time
from typing import Protocol

from .lifecycle import CancellationToken


def _positive_seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return selected


@dataclass(frozen=True, slots=True)
class DayCycleSchedule:
    hourly_interval_seconds: float
    nightly_interval_seconds: float
    retry_interval_seconds: float | None = None

    def __post_init__(self) -> None:
        hourly = _positive_seconds(
            self.hourly_interval_seconds,
            "hourly_interval_seconds",
        )
        nightly = _positive_seconds(
            self.nightly_interval_seconds,
            "nightly_interval_seconds",
        )
        if nightly < hourly:
            raise ValueError("nightly interval cannot be shorter than hourly interval")
        retry = self.retry_interval_seconds
        if retry is None:
            # This remains useful for both production cadences and compact
            # deterministic tests while staying strictly below the cadence.
            retry = min(60.0, hourly / 4.0)
        retry = _positive_seconds(retry, "retry_interval_seconds")
        if retry >= hourly:
            raise ValueError("retry interval must be shorter than hourly interval")
        object.__setattr__(self, "hourly_interval_seconds", hourly)
        object.__setattr__(self, "nightly_interval_seconds", nightly)
        object.__setattr__(self, "retry_interval_seconds", retry)


class DirectorControl(Protocol):
    def pause(self) -> object: ...

    def resume(self) -> object: ...


def _job(value: object, name: str) -> Callable[[], object]:
    if not callable(value):
        raise TypeError(f"{name} must be callable")
    return value  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class DayCycleJobs:
    consolidate_skill_stats: Callable[[], object]
    consolidate_place_graph: Callable[[], object]
    run_auditor: Callable[[], object]
    refresh_rm_labels: Callable[[], object]
    update_curriculum: Callable[[], object]
    run_evaluation: Callable[[], object]
    render_dashboard: Callable[[], object]

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _job(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class DayCycleResult:
    hourly_attempted: bool
    nightly_attempted: bool
    cancelled: bool = False


class DayCycleError(RuntimeError):
    def __init__(
        self,
        failures: tuple[tuple[str, BaseException], ...],
        result: DayCycleResult,
    ) -> None:
        names = ", ".join(
            f"{name} ({type(error).__name__}: {error})" for name, error in failures
        )
        super().__init__(f"day-cycle jobs failed: {names}")
        self.failures = failures
        self.result = result


class DayCycleBusyError(RuntimeError):
    """A second tick was rejected while scheduled callbacks were running."""


@dataclass(frozen=True, slots=True)
class _PendingHourly:
    job_indexes: tuple[int, ...]
    retry_at: float


@dataclass(frozen=True, slots=True)
class _PendingNightly:
    job_index: int
    retry_at: float


@dataclass(frozen=True, slots=True)
class _PendingResume:
    next_nightly_job: int | None
    retry_at: float


class DayCycleScheduler:
    """Run at most one hourly and one nightly cycle or recovery per call."""

    def __init__(
        self,
        schedule: DayCycleSchedule,
        jobs: DayCycleJobs,
        director: DirectorControl,
        *,
        cancellation: CancellationToken | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(schedule, DayCycleSchedule):
            raise TypeError("schedule must be DayCycleSchedule")
        if not isinstance(jobs, DayCycleJobs):
            raise TypeError("jobs must be DayCycleJobs")
        if not callable(getattr(director, "pause", None)) or not callable(
            getattr(director, "resume", None)
        ):
            raise TypeError("director must expose pause() and resume()")
        if not callable(clock):
            raise TypeError("clock must be callable")
        started = float(clock())
        if not math.isfinite(started):
            raise ValueError("day-cycle clock must be finite")
        self.schedule = schedule
        self.jobs = jobs
        self.director = director
        self.cancellation = cancellation or CancellationToken()
        self._clock = clock
        self._lock = RLock()
        self._tick_in_progress = False
        self._last_observed = started
        self._last_hourly_attempt = started
        self._last_nightly_attempt = started
        self._pending_hourly: _PendingHourly | None = None
        self._pending_nightly: _PendingNightly | None = None
        self._pending_resume: _PendingResume | None = None

    def tick(self, now: float | None = None) -> DayCycleResult:
        selected = self._clock() if now is None else now
        if isinstance(selected, bool) or not isinstance(selected, (int, float)):
            raise TypeError("day-cycle time must be a real number")
        current = float(selected)
        if not math.isfinite(current):
            raise ValueError("day-cycle time must be finite")

        # Reserve due work under the state lock, then release it before every
        # external callback.  Concurrent ticks fail explicitly instead of
        # waiting behind a callback that may itself be blocked.
        with self._lock:
            if self._tick_in_progress:
                raise DayCycleBusyError("a day-cycle tick is already in progress")
            if current < self._last_observed:
                raise RuntimeError("day-cycle monotonic clock moved backwards")
            self._last_observed = current

            # A failed resume is a safety latch. Its retry is the only
            # callback a tick may run until the Director has resumed.
            pending_resume = self._pending_resume
            if pending_resume is not None:
                if current < pending_resume.retry_at:
                    return DayCycleResult(
                        False,
                        False,
                        cancelled=self.cancellation.cancelled,
                    )
                self._tick_in_progress = True
                hourly_jobs: tuple[int, ...] = ()
                nightly_job: int | None = None
            else:
                if self.cancellation.cancelled:
                    return DayCycleResult(False, False, cancelled=True)
                hourly_jobs = self._reserve_hourly(current)
                nightly_job = self._reserve_nightly(current)
                if not hourly_jobs and nightly_job is None:
                    return DayCycleResult(False, False)
                self._tick_in_progress = True

        if pending_resume is not None:
            return self._retry_resume(current, pending_resume)

        hourly_attempted = bool(hourly_jobs)
        nightly_attempted = nightly_job is not None
        try:
            failures: list[tuple[str, BaseException]] = []
            cancelled = False
            if hourly_attempted:
                cancelled = self._run_hourly(hourly_jobs, current, failures)

            if nightly_job is not None and not self.cancellation.cancelled:
                cancelled = (
                    self._run_nightly(nightly_job, current, failures) or cancelled
                )
            elif nightly_job is not None:
                self._set_pending_nightly(nightly_job, current)
                cancelled = True

            result = DayCycleResult(
                hourly_attempted,
                nightly_attempted,
                cancelled=cancelled,
            )
            if failures:
                raise DayCycleError(tuple(failures), result)
            return result
        finally:
            with self._lock:
                self._tick_in_progress = False

    def _reserve_hourly(self, current: float) -> tuple[int, ...]:
        pending = self._pending_hourly
        if pending is not None:
            return pending.job_indexes if current >= pending.retry_at else ()

        if current - self._last_hourly_attempt < self.schedule.hourly_interval_seconds:
            return ()
        self._last_hourly_attempt = current
        job_indexes = tuple(range(len(self._hourly_jobs())))
        self._pending_hourly = _PendingHourly(job_indexes, current)
        return job_indexes

    def _reserve_nightly(self, current: float) -> int | None:
        pending = self._pending_nightly
        if pending is not None:
            return pending.job_index if current >= pending.retry_at else None

        if (
            current - self._last_nightly_attempt
            < self.schedule.nightly_interval_seconds
        ):
            return None
        self._last_nightly_attempt = current
        self._pending_nightly = _PendingNightly(0, current)
        return 0

    def _hourly_jobs(self) -> tuple[tuple[str, Callable[[], object]], ...]:
        return (
            ("consolidate_skill_stats", self.jobs.consolidate_skill_stats),
            ("consolidate_place_graph", self.jobs.consolidate_place_graph),
        )

    def _nightly_jobs(self) -> tuple[tuple[str, Callable[[], object]], ...]:
        return (
            ("run_auditor", self.jobs.run_auditor),
            ("refresh_rm_labels", self.jobs.refresh_rm_labels),
            ("update_curriculum", self.jobs.update_curriculum),
            ("run_evaluation", self.jobs.run_evaluation),
            ("render_dashboard", self.jobs.render_dashboard),
        )

    def _run_hourly(
        self,
        job_indexes: tuple[int, ...],
        current: float,
        failures: list[tuple[str, BaseException]],
    ) -> bool:
        jobs = self._hourly_jobs()
        failed: list[int] = []
        for offset, job_index in enumerate(job_indexes):
            if self.cancellation.cancelled:
                failed.extend(job_indexes[offset:])
                self._set_pending_hourly(tuple(failed), current)
                return True
            name, job = jobs[job_index]
            try:
                job()
            except Exception as error:
                failures.append((name, error))
                failed.append(job_index)
            except BaseException:
                failed.extend(job_indexes[offset:])
                self._set_pending_hourly(tuple(failed), current)
                raise
        self._set_pending_hourly(tuple(failed), current)
        return False

    def _set_pending_hourly(
        self,
        job_indexes: tuple[int, ...],
        current: float,
    ) -> None:
        with self._lock:
            self._pending_hourly = (
                _PendingHourly(job_indexes, self._retry_at(current))
                if job_indexes
                else None
            )

    def _set_pending_nightly(self, job_index: int | None, current: float) -> None:
        with self._lock:
            self._pending_nightly = (
                _PendingNightly(job_index, self._retry_at(current))
                if job_index is not None
                else None
            )

    def _retry_resume(
        self,
        current: float,
        pending: _PendingResume,
    ) -> DayCycleResult:
        failures: list[tuple[str, BaseException]] = []
        try:
            try:
                self.director.resume()
            except Exception as error:
                failures.append(("resume_director", error))
                with self._lock:
                    self._pending_resume = _PendingResume(
                        pending.next_nightly_job,
                        self._retry_at(current),
                    )
            except BaseException:
                with self._lock:
                    self._pending_resume = _PendingResume(
                        pending.next_nightly_job,
                        self._retry_at(current),
                    )
                raise
            else:
                with self._lock:
                    self._pending_resume = None
                self._set_pending_nightly(pending.next_nightly_job, current)

            result = DayCycleResult(
                False,
                True,
                cancelled=self.cancellation.cancelled,
            )
            if failures:
                raise DayCycleError(tuple(failures), result)
            return result
        finally:
            with self._lock:
                self._tick_in_progress = False

    def _retry_at(self, current: float) -> float:
        retry_interval = self.schedule.retry_interval_seconds
        assert retry_interval is not None
        return current + retry_interval

    def _run_nightly(
        self,
        first_job: int,
        current: float,
        failures: list[tuple[str, BaseException]],
    ) -> bool:
        cancelled = False
        interrupt: BaseException | None = None
        next_job: int | None = first_job
        nightly_jobs = self._nightly_jobs()
        try:
            try:
                self.director.pause()
            except Exception as error:
                failures.append(("pause_director", error))
            except BaseException as error:
                interrupt = error
            else:
                for job_index in range(first_job, len(nightly_jobs)):
                    if self.cancellation.cancelled:
                        cancelled = True
                        break
                    name, job = nightly_jobs[job_index]
                    try:
                        job()
                    except Exception as error:
                        failures.append((name, error))
                        break
                    except BaseException as error:
                        interrupt = error
                        break
                    next_job = job_index + 1
                if next_job == len(nightly_jobs):
                    next_job = None
        finally:
            # Resume is attempted even if pause returned after partially
            # changing external state or a later nightly job failed.
            try:
                self.director.resume()
            except Exception as error:
                failures.append(("resume_director", error))
                with self._lock:
                    self._pending_nightly = None
                    self._pending_resume = _PendingResume(
                        next_job,
                        self._retry_at(current),
                    )
            except BaseException as error:
                with self._lock:
                    self._pending_nightly = None
                    self._pending_resume = _PendingResume(
                        next_job,
                        self._retry_at(current),
                    )
                if interrupt is None:
                    interrupt = error
            else:
                self._set_pending_nightly(next_job, current)
        if interrupt is not None:
            raise interrupt
        return cancelled


__all__ = [
    "DayCycleBusyError",
    "DayCycleError",
    "DayCycleJobs",
    "DayCycleResult",
    "DayCycleSchedule",
    "DayCycleScheduler",
    "DirectorControl",
]
