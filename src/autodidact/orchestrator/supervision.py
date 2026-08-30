"""One-attempt restart supervision with bounded backoff and audited escalation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import math
from threading import Lock, RLock
from typing import Protocol, TypeVar

from autodidact.contracts import Alarm

from .lifecycle import CancellationToken

ALARM_AFTER_CONSECUTIVE_FAILURES = 3
RestartResult = TypeVar("RestartResult")


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return selected


@dataclass(frozen=True, slots=True)
class RestartPolicy:
    initial_backoff_seconds: float
    max_backoff_seconds: float
    alarm_after_failures: int = ALARM_AFTER_CONSECUTIVE_FAILURES

    def __post_init__(self) -> None:
        initial = _positive_finite(
            self.initial_backoff_seconds,
            "initial_backoff_seconds",
        )
        maximum = _positive_finite(self.max_backoff_seconds, "max_backoff_seconds")
        if maximum < initial:
            raise ValueError("max_backoff_seconds cannot be below initial backoff")
        if self.alarm_after_failures != ALARM_AFTER_CONSECUTIVE_FAILURES:
            raise ValueError(
                "architecture requires escalation after exactly 3 failures"
            )
        object.__setattr__(self, "initial_backoff_seconds", initial)
        object.__setattr__(self, "max_backoff_seconds", maximum)

    def delay(self, consecutive_failures: int) -> float:
        if (
            isinstance(consecutive_failures, bool)
            or not isinstance(consecutive_failures, int)
            or consecutive_failures <= 0
        ):
            raise ValueError("consecutive_failures must be a positive integer")
        exponent = min(consecutive_failures - 1, 63)
        return min(
            self.max_backoff_seconds,
            self.initial_backoff_seconds * (2**exponent),
        )


@dataclass(frozen=True, slots=True)
class RestartState:
    generation: int = 0
    consecutive_failures: int = 0
    alarm_id: str | None = None


@dataclass(frozen=True, slots=True)
class RestartOutcome:
    state: RestartState
    backoff_seconds: float
    restart_attempted: bool
    cancelled: bool
    restart_error: Exception | None


class AlarmLedger(Protocol):
    def append_alarm(self, alarm: Alarm, *, event_id: str | None = None) -> object: ...


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty trimmed string")
    return value


class RestartAttemptInProgressError(RuntimeError):
    """A concurrent restart-state mutation was rejected."""


def _alarm_for(
    service_name: str,
    incident_namespace: str,
    generation: int,
    error: Exception,
) -> Alarm:
    identity = json.dumps(
        {
            "generation": generation,
            "incident_namespace": incident_namespace,
            "service": service_name,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    detail = f"{type(error).__name__}: {error}"
    if len(detail) > 1_000:
        detail = detail[:997] + "..."
    return Alarm(
        alarm_id=f"supervision:{digest}",
        tripwire="process_supervision",
        severity="critical",
        detail=(
            f"service {service_name!r} failed "
            f"{ALARM_AFTER_CONSECUTIVE_FAILURES} consecutive times in restart "
            f"generation {generation} of incident {incident_namespace!r}; "
            f"latest failure: {detail}"
        ),
        action_taken="notify",
    )


class RestartSupervisor:
    """Audit one failure, wait with cancellation, and attempt one restart.

    This method intentionally performs only one attempt.  A caller feeds a
    failed restart back as the next failure; no hidden unbounded retry loop can
    trap shutdown or starve user-visible progress.
    """

    def __init__(
        self,
        service_name: str,
        *,
        incident_namespace: str,
        ledger: AlarmLedger,
        policy: RestartPolicy,
        cancellation: CancellationToken | None = None,
        wait: Callable[[float], bool] | None = None,
    ) -> None:
        self.service_name = _identifier(service_name, "service_name")
        # This caller-issued durable identity must be unique for each newly
        # supervised process lifetime.  Reuse it only to recover that same
        # incident; never synthesize a hidden random value that the ledger
        # cannot explain after a crash.
        self.incident_namespace = _identifier(
            incident_namespace,
            "incident_namespace",
        )
        if not callable(getattr(ledger, "append_alarm", None)):
            raise TypeError("ledger must expose append_alarm")
        if not isinstance(policy, RestartPolicy):
            raise TypeError("policy must be RestartPolicy")
        self._ledger = ledger
        self.policy = policy
        self.cancellation = cancellation or CancellationToken()
        self._wait = self.cancellation.wait if wait is None else wait
        if not callable(self._wait):
            raise TypeError("wait must be callable")
        self._lock = RLock()
        self._attempt_lock = Lock()
        self._state = RestartState()

    @property
    def state(self) -> RestartState:
        with self._lock:
            return self._state

    def record_success(self) -> RestartState:
        if not self._attempt_lock.acquire(blocking=False):
            raise RestartAttemptInProgressError(
                "cannot record success while a restart attempt is in progress"
            )
        try:
            with self._lock:
                if self._state.consecutive_failures:
                    self._state = RestartState(generation=self._state.generation + 1)
                return self._state
        finally:
            self._attempt_lock.release()

    def handle_failure(
        self,
        error: Exception,
        restart: Callable[[], RestartResult],
    ) -> RestartOutcome:
        if not isinstance(error, Exception):
            raise TypeError("error must be an Exception")
        if not callable(restart):
            raise TypeError("restart must be callable")
        if not self._attempt_lock.acquire(blocking=False):
            raise RestartAttemptInProgressError(
                f"a restart attempt for {self.service_name!r} is already in progress"
            )
        try:
            with self._lock:
                current = self._state
                proposed_count = current.consecutive_failures + 1
                alarm_id = current.alarm_id
                alarm = None
                if (
                    proposed_count >= self.policy.alarm_after_failures
                    and alarm_id is None
                ):
                    alarm = _alarm_for(
                        self.service_name,
                        self.incident_namespace,
                        current.generation,
                        error,
                    )

            if alarm is not None:
                # The court record commits before another restart is attempted.
                self._ledger.append_alarm(alarm)
                alarm_id = alarm.alarm_id

            with self._lock:
                self._state = RestartState(
                    generation=current.generation,
                    consecutive_failures=proposed_count,
                    alarm_id=alarm_id,
                )
                state = self._state
                delay = self.policy.delay(proposed_count)

            cancelled = self._wait(delay)
            if type(cancelled) is not bool:
                raise TypeError("restart wait must return a bool")
            if cancelled or self.cancellation.cancelled:
                return RestartOutcome(state, delay, False, True, None)

            try:
                restart()
            except Exception as restart_error:
                return RestartOutcome(state, delay, True, False, restart_error)
            return RestartOutcome(state, delay, True, False, None)
        finally:
            self._attempt_lock.release()


__all__ = [
    "ALARM_AFTER_CONSECUTIVE_FAILURES",
    "RestartOutcome",
    "RestartPolicy",
    "RestartState",
    "RestartAttemptInProgressError",
    "RestartSupervisor",
]
