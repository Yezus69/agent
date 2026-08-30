"""Live replay-capacity enforcement with observable byte accounting.

The replay store owns all selection and tombstone safety rules.  This module
only gives those rules a real managed cadence, reports the post-enforcement
catalog truth, and forwards terminal worker failures to the runtime owner.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import math
import os
from pathlib import Path
from threading import Condition, Event, RLock, Thread, current_thread
import time

from autodidact.worldmodel.replay import ReplayStore, RetentionPolicy

from .lifecycle import CancellationToken

_MAX_CADENCE_SECONDS = 3_600.0
_MIN_CADENCE_SECONDS = 0.01
_CANCELLATION_POLL_SECONDS = 0.1


class ReplayRetentionState(str, Enum):
    NEW = "new"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class ReplayRetentionError(RuntimeError):
    """Base error for retention-service lifecycle failures."""


class ReplayRetentionTerminalError(ReplayRetentionError):
    """The retention worker observed a terminal storage failure."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(f"replay retention failed: {cause}")
        self.cause = cause


class ReplayRetentionShutdownError(ReplayRetentionError):
    """The non-daemon retention worker did not terminate in time."""


@dataclass(frozen=True, slots=True)
class ReplayRetentionSnapshot:
    """One completed retention pass and its actual post-pass byte health.

    ``catalog_bytes_after`` is recomputed from the live catalog instead of
    trusting the plan.  This matters if a generation was skipped or a writer
    published concurrently.  Protected bytes are reported separately because
    replay safety permits them to exceed the configured rolling capacity.
    """

    sequence: int
    capacity_bytes: int
    shards_before: int
    shards_after: int
    catalog_bytes_before: int
    catalog_bytes_after: int
    protected_bytes_after: int
    ordinary_bytes_after: int
    capacity_excess_bytes: int
    ordinary_excess_bytes: int
    cleanup_pending: tuple[Path, ...]
    cleanup_pending_bytes: int
    evicted_shards: tuple[str, ...]
    skipped_shards: tuple[str, ...]
    downsample_every: int

    @property
    def within_capacity(self) -> bool:
        return self.capacity_excess_bytes == 0

    @property
    def ordinary_within_budget(self) -> bool:
        """Whether deletable data satisfies the capacity left by protection."""

        return self.ordinary_excess_bytes == 0

    @property
    def cleanup_complete(self) -> bool:
        return not self.cleanup_pending


FailureCallback = Callable[[BaseException], None]


class ReplayRetentionService:
    """Enforce one declarative replay capacity on a bounded live cadence.

    The worker is deliberately non-daemon.  A terminal exception is retained,
    sent once to ``on_failure``, and propagated through the shared cancellation
    token so the owning runtime can stop every process deterministically.
    """

    def __init__(
        self,
        *,
        replay: ReplayStore,
        capacity_bytes: int,
        cadence_seconds: float,
        on_failure: FailureCallback,
        cancellation: CancellationToken | None = None,
        thread_name: str = "replay-retention",
    ) -> None:
        if not isinstance(replay, ReplayStore):
            raise TypeError("replay must be ReplayStore")
        if (
            isinstance(capacity_bytes, bool)
            or not isinstance(capacity_bytes, int)
            or capacity_bytes < 0
        ):
            raise ValueError("capacity_bytes must be a nonnegative integer")
        if isinstance(cadence_seconds, bool) or not isinstance(
            cadence_seconds, (int, float)
        ):
            raise TypeError("cadence_seconds must be a real number")
        selected_cadence = float(cadence_seconds)
        if (
            not math.isfinite(selected_cadence)
            or selected_cadence < _MIN_CADENCE_SECONDS
            or selected_cadence > _MAX_CADENCE_SECONDS
        ):
            raise ValueError(
                "cadence_seconds must be finite and between "
                f"{_MIN_CADENCE_SECONDS} and {_MAX_CADENCE_SECONDS}"
            )
        if not callable(on_failure):
            raise TypeError("on_failure must be callable")
        if cancellation is not None and not isinstance(cancellation, CancellationToken):
            raise TypeError("cancellation must be CancellationToken or None")
        if (
            not isinstance(thread_name, str)
            or not thread_name
            or thread_name.strip() != thread_name
        ):
            raise ValueError("thread_name must be a non-empty trimmed string")

        self.replay = replay
        self.policy = RetentionPolicy(capacity_bytes=capacity_bytes)
        self.cadence_seconds = selected_cadence
        self.on_failure = on_failure
        self.cancellation = cancellation or CancellationToken()
        self.thread_name = thread_name

        self._condition = Condition(RLock())
        self._transition_lock = RLock()
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._state = ReplayRetentionState.NEW
        self._failure: BaseException | None = None
        self._last_snapshot: ReplayRetentionSnapshot | None = None

    @property
    def state(self) -> ReplayRetentionState:
        with self._condition:
            return self._state

    @property
    def terminal_failure(self) -> BaseException | None:
        with self._condition:
            return self._failure

    @property
    def last_snapshot(self) -> ReplayRetentionSnapshot | None:
        with self._condition:
            return self._last_snapshot

    @property
    def worker_alive(self) -> bool:
        with self._condition:
            thread = self._thread
            return thread is not None and thread.is_alive()

    def start(self) -> "ReplayRetentionService":
        """Complete one pass synchronously, then start the non-daemon cadence."""

        with self._transition_lock:
            with self._condition:
                if self._state is ReplayRetentionState.RUNNING:
                    return self
                if self._state is not ReplayRetentionState.NEW:
                    raise ReplayRetentionError(
                        f"cannot start replay retention from {self._state.value}"
                    )
                if self.cancellation.cancelled:
                    self._state = ReplayRetentionState.STOPPED
                    self._condition.notify_all()
                    return self
                self._state = ReplayRetentionState.STARTING
                self._condition.notify_all()
            try:
                self._tick()
                thread = Thread(
                    target=self._run,
                    name=self.thread_name,
                    daemon=False,
                )
                with self._condition:
                    self._thread = thread
                    self._state = ReplayRetentionState.RUNNING
                    thread.start()
                    self._condition.notify_all()
            except BaseException as error:
                self._record_failure(error)
                raise ReplayRetentionTerminalError(error) from error
        return self

    def stop(self, timeout: float = 30.0) -> None:
        selected_timeout = _positive_timeout(timeout)
        with self._transition_lock:
            with self._condition:
                if self._state is ReplayRetentionState.NEW:
                    self._state = ReplayRetentionState.STOPPED
                    self._condition.notify_all()
                    return
                if self._state is ReplayRetentionState.STOPPED:
                    return
                if self._state is ReplayRetentionState.RUNNING:
                    self._state = ReplayRetentionState.STOPPING
                self._stop_event.set()
                thread = self._thread
                self._condition.notify_all()
            if thread is not None and thread is not current_thread():
                thread.join(selected_timeout)
                if thread.is_alive():
                    raise ReplayRetentionShutdownError(
                        "replay retention did not stop within timeout"
                    )
            with self._condition:
                failure = self._failure
                self._state = (
                    ReplayRetentionState.FAILED
                    if failure is not None
                    else ReplayRetentionState.STOPPED
                )
                self._condition.notify_all()
            if failure is not None:
                raise ReplayRetentionTerminalError(failure) from failure

    def await_sequence(self, minimum_sequence: int, timeout: float) -> bool:
        if (
            isinstance(minimum_sequence, bool)
            or not isinstance(minimum_sequence, int)
            or minimum_sequence <= 0
        ):
            raise ValueError("minimum_sequence must be a positive integer")
        selected_timeout = _positive_timeout(timeout)
        deadline = time.monotonic() + selected_timeout
        with self._condition:
            while (
                self._last_snapshot is None
                or self._last_snapshot.sequence < minimum_sequence
            ) and self._failure is None:
                if self._state in {
                    ReplayRetentionState.STOPPED,
                    ReplayRetentionState.FAILED,
                }:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._condition.wait(remaining)
            failure = self._failure
            reached = (
                self._last_snapshot is not None
                and self._last_snapshot.sequence >= minimum_sequence
            )
        if failure is not None:
            raise ReplayRetentionTerminalError(failure) from failure
        return reached

    def raise_if_failed(self) -> None:
        failure = self.terminal_failure
        if failure is not None:
            raise ReplayRetentionTerminalError(failure) from failure

    def _run(self) -> None:
        try:
            while self._wait_for_cadence():
                self._tick()
        except BaseException as error:
            self._record_failure(error)
            return
        with self._condition:
            if self._state is not ReplayRetentionState.FAILED:
                self._state = ReplayRetentionState.STOPPED
            self._condition.notify_all()

    def _wait_for_cadence(self) -> bool:
        deadline = time.monotonic() + self.cadence_seconds
        while True:
            if self._stop_event.is_set() or self.cancellation.cancelled:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return True
            if self._stop_event.wait(min(remaining, _CANCELLATION_POLL_SECONDS)):
                return False

    def _record_failure(self, error: BaseException) -> None:
        should_notify = False
        with self._condition:
            if self._failure is None:
                self._failure = error
                should_notify = True
            self._state = ReplayRetentionState.FAILED
            self._stop_event.set()
            self._condition.notify_all()
        self.cancellation.cancel()
        if should_notify:
            try:
                self.on_failure(error)
            except BaseException:
                # The primary replay failure remains authoritative.  A runtime
                # failure sink must not be allowed to erase its evidence.
                pass

    def _tick(self) -> None:
        # First reclaim tombstones left by an earlier process.  Enforce then
        # retry again so ordinary deletions that are immediately reclaimable do
        # not remain reported as pending until the next cadence.
        self.replay.retry_deferred_cleanup()
        result = self.replay.enforce_retention(self.policy)
        retry_pending = self.replay.retry_deferred_cleanup()
        pending = tuple(
            sorted(
                {
                    path.resolve()
                    for path in (*result.cleanup_pending, *retry_pending)
                    if path.exists()
                }
            )
        )

        catalog = self.replay.list_shards()
        actual_plan = self.policy.plan(catalog)
        protected_ids = {shard_id for shard_id, _ in actual_plan.protected}
        catalog_bytes = sum(shard.size_bytes for shard in catalog)
        protected_bytes = sum(
            shard.size_bytes for shard in catalog if shard.shard_id in protected_ids
        )
        ordinary_bytes = catalog_bytes - protected_bytes
        ordinary_budget = max(0, self.policy.capacity_bytes - protected_bytes)
        pending_bytes = sum(_tree_bytes(path) for path in pending)
        with self._condition:
            sequence = (
                1 if self._last_snapshot is None else self._last_snapshot.sequence + 1
            )
            self._last_snapshot = ReplayRetentionSnapshot(
                sequence=sequence,
                capacity_bytes=self.policy.capacity_bytes,
                shards_before=len(result.plan.keep) + len(result.plan.delete),
                shards_after=len(catalog),
                catalog_bytes_before=result.plan.bytes_before,
                catalog_bytes_after=catalog_bytes,
                protected_bytes_after=protected_bytes,
                ordinary_bytes_after=ordinary_bytes,
                capacity_excess_bytes=max(
                    0, catalog_bytes - self.policy.capacity_bytes
                ),
                ordinary_excess_bytes=max(0, ordinary_bytes - ordinary_budget),
                cleanup_pending=pending,
                cleanup_pending_bytes=pending_bytes,
                evicted_shards=result.evicted,
                skipped_shards=result.skipped,
                downsample_every=result.plan.downsample_every,
            )
            self._condition.notify_all()


def _positive_timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("timeout must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError("timeout must be finite and positive")
    if selected > _MAX_CADENCE_SECONDS:
        raise ValueError(f"timeout cannot exceed {_MAX_CADENCE_SECONDS} seconds")
    return selected


def _tree_bytes(root: Path) -> int:
    """Return allocated replay-file lengths under one still-pending path."""

    try:
        if root.is_file():
            return root.stat().st_size
        if not root.exists():
            return 0
        total = 0
        for directory, _subdirectories, filenames in os.walk(root, followlinks=False):
            base = Path(directory)
            for filename in filenames:
                try:
                    total += (base / filename).stat().st_size
                except FileNotFoundError:
                    continue
        return total
    except OSError as error:
        raise ReplayRetentionError(
            f"cannot measure pending replay cleanup path {root}"
        ) from error


__all__ = [
    "FailureCallback",
    "ReplayRetentionError",
    "ReplayRetentionService",
    "ReplayRetentionShutdownError",
    "ReplayRetentionSnapshot",
    "ReplayRetentionState",
    "ReplayRetentionTerminalError",
]
