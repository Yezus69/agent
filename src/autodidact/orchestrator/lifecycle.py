"""Deterministic lifecycle, cancellation, and monotonic run counters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from threading import Event, RLock
from types import MappingProxyType
from typing import Protocol, runtime_checkable

FLOW_COUNTER_NAMES = (
    "observations",
    "actions",
    "replay_steps",
    "learner_updates",
    "ledger_events",
)


class CancellationToken:
    """One-way cooperative cancellation shared by control-plane workers."""

    def __init__(self) -> None:
        self._event = Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)


class RuntimeCounters:
    """Thread-safe nondecreasing counters consumed by the WP-07 smoke harness."""

    def __init__(self, names: tuple[str, ...] = FLOW_COUNTER_NAMES) -> None:
        if not names or len(names) != len(set(names)):
            raise ValueError("counter names must be nonempty and unique")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("counter names must be non-blank strings")
        self._lock = RLock()
        self._values = {name: 0 for name in names}

    def increment(self, name: str, amount: int = 1) -> int:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ValueError("counter increments must be positive integers")
        with self._lock:
            if name not in self._values:
                raise KeyError(f"unknown runtime counter {name!r}")
            self._values[name] += amount
            return self._values[name]

    def value(self, name: str) -> int:
        with self._lock:
            try:
                return self._values[name]
            except KeyError:
                raise KeyError(f"unknown runtime counter {name!r}") from None

    def snapshot(self) -> Mapping[str, int]:
        with self._lock:
            return MappingProxyType(dict(self._values))


@runtime_checkable
class ManagedService(Protocol):
    def start(self) -> object: ...

    def stop(self) -> object: ...


@dataclass(frozen=True, slots=True)
class ServiceBinding:
    name: str
    service: ManagedService

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("service name must be non-blank")
        if self.name != self.name.strip():
            raise ValueError("service name must be trimmed")
        if not isinstance(self.service, ManagedService):
            raise TypeError("service must implement start() and stop()")


class LifecycleState(str, Enum):
    NEW = "new"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class LifecycleError(RuntimeError):
    """Base class for deterministic lifecycle failures."""


class LifecycleStartError(LifecycleError):
    def __init__(
        self,
        service_name: str,
        start_error: BaseException,
        cleanup_errors: tuple[BaseException, ...],
    ) -> None:
        super().__init__(
            f"service {service_name!r} failed during startup: {start_error}"
        )
        self.service_name = service_name
        self.start_error = start_error
        self.cleanup_errors = cleanup_errors


class LifecycleStopError(LifecycleError):
    def __init__(self, errors: tuple[tuple[str, BaseException], ...]) -> None:
        names = ", ".join(name for name, _error in errors)
        super().__init__(f"service shutdown failed for: {names}")
        self.errors = errors


class LifecycleCancelled(LifecycleError):
    """Startup was cancelled at a service boundary."""


class ServiceLifecycle:
    """Start in declared order; rollback and stop in exact reverse order."""

    def __init__(
        self,
        services: tuple[ServiceBinding, ...],
        *,
        cancellation: CancellationToken | None = None,
    ) -> None:
        if not services:
            raise ValueError("at least one managed service is required")
        if len({binding.name for binding in services}) != len(services):
            raise ValueError("managed service names must be unique")
        self._services = services
        self.cancellation = cancellation or CancellationToken()
        self._lock = RLock()
        # Transition ownership is distinct from the state lock.  A service
        # callback may block, so readers and a concurrent stop request must
        # still be able to inspect state and signal cancellation.
        self._transition_lock = RLock()
        self._state = LifecycleState.NEW
        self._started: list[ServiceBinding] = []

    @property
    def state(self) -> LifecycleState:
        with self._lock:
            return self._state

    @property
    def startup_order(self) -> tuple[str, ...]:
        return tuple(binding.name for binding in self._services)

    @property
    def started_services(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(binding.name for binding in self._started)

    def start(self) -> "ServiceLifecycle":
        with self._transition_lock:
            with self._lock:
                if self._state is LifecycleState.RUNNING:
                    return self
                if self._state is not LifecycleState.NEW:
                    raise LifecycleError(
                        f"cannot start lifecycle from state {self._state.value!r}"
                    )
                if self.cancellation.cancelled:
                    self._state = LifecycleState.STOPPED
                    raise LifecycleCancelled("startup was cancelled")
                self._state = LifecycleState.STARTING

            for binding in self._services:
                if self.cancellation.cancelled:
                    self._finish_failed_start(
                        binding.name,
                        LifecycleCancelled("startup was cancelled"),
                    )
                try:
                    binding.service.start()
                except BaseException as error:
                    self._finish_failed_start(
                        binding.name,
                        error,
                        partially_started=binding,
                    )
                with self._lock:
                    self._started.append(binding)

            if self.cancellation.cancelled:
                self._finish_failed_start(
                    self._services[-1].name,
                    LifecycleCancelled("startup was cancelled"),
                )
            with self._lock:
                self._state = LifecycleState.RUNNING
            return self

    def _finish_failed_start(
        self,
        service_name: str,
        start_error: BaseException,
        *,
        partially_started: ServiceBinding | None = None,
    ) -> None:
        """Cancel startup, clean every touched service, then raise its cause."""

        self.cancellation.cancel()
        with self._lock:
            started = tuple(reversed(self._started))
        cleanup = (() if partially_started is None else (partially_started,)) + started
        cleanup_errors: list[BaseException] = []
        potentially_live: set[str] = set()
        for binding in cleanup:
            try:
                binding.service.stop()
            except BaseException as error:
                cleanup_errors.append(error)
                potentially_live.add(binding.name)
        with self._lock:
            # A failed stop leaves ownership with the lifecycle.  Keep the
            # bindings in declaration order so a later stop() retries them in
            # the same deterministic reverse order.
            self._started = [
                binding
                for binding in self._services
                if binding.name in potentially_live
            ]
            self._state = LifecycleState.FAILED

        cleanup_interrupt = next(
            (error for error in cleanup_errors if not isinstance(error, Exception)),
            None,
        )
        if not isinstance(start_error, Exception):
            raise start_error
        if cleanup_interrupt is not None:
            raise cleanup_interrupt
        if isinstance(start_error, LifecycleCancelled):
            raise start_error
        raise LifecycleStartError(
            service_name,
            start_error,
            tuple(cleanup_errors),
        ) from start_error

    def stop(self) -> None:
        # Signal first: a cooperative start callback can finish while this
        # thread waits to own the lifecycle transition.
        self.cancellation.cancel()
        with self._transition_lock:
            with self._lock:
                if self._state is LifecycleState.STOPPED:
                    return
                if self._state is LifecycleState.NEW:
                    self._state = LifecycleState.STOPPED
                    return
                if self._state is LifecycleState.STARTING:
                    raise LifecycleError("cannot stop reentrantly during startup")
                if self._state is LifecycleState.STOPPING:
                    raise LifecycleError("cannot stop reentrantly during shutdown")
                self._state = LifecycleState.STOPPING
                started = tuple(reversed(self._started))

            errors: list[tuple[str, BaseException]] = []
            potentially_live: set[str] = set()
            for binding in started:
                try:
                    binding.service.stop()
                except BaseException as error:
                    errors.append((binding.name, error))
                    potentially_live.add(binding.name)
            with self._lock:
                self._started = [
                    binding
                    for binding in self._started
                    if binding.name in potentially_live
                ]
                self._state = (
                    LifecycleState.STOPPED if not errors else LifecycleState.FAILED
                )

            interrupt = next(
                (error for _name, error in errors if not isinstance(error, Exception)),
                None,
            )
            if interrupt is not None:
                raise interrupt
            if errors:
                raise LifecycleStopError(tuple(errors))

    def __enter__(self) -> "ServiceLifecycle":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()


__all__ = [
    "FLOW_COUNTER_NAMES",
    "CancellationToken",
    "LifecycleCancelled",
    "LifecycleError",
    "LifecycleStartError",
    "LifecycleState",
    "LifecycleStopError",
    "ManagedService",
    "RuntimeCounters",
    "ServiceBinding",
    "ServiceLifecycle",
]
