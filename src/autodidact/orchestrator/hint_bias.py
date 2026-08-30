"""Asynchronous live S2 control hints for actor collection.

Culture inference is deliberately isolated from the actor/device data plane.
Each environment owns one reusable SM64 Seed Player and a one-item mailbox.
Actors enqueue owned observations without waiting for Culture and may consume
only a fresh hint for their exact episode, place node, and save-slot origin.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
import math
from threading import Condition, Event, RLock, Thread, current_thread
import time

import numpy as np

from autodidact.contracts import Action, GoalSpec, Observation
from autodidact.culture.macros import MacroCompiler, SM64_CONTROLLER
from autodidact.culture.pilot import SeedPlayer, StructuredCultureClient
from autodidact.culture.sm64 import build_sm64_seed_player
from autodidact.culture.transport import CultureTransportError
from autodidact.device.sm64 import SM64_NATIVE_HZ
from autodidact.selfplay import (
    ContextualControlHint,
    HintBiasMixer,
    HintMixDecision,
)


MonotonicClock = Callable[[], float]


class S2HintBiasState(str, Enum):
    NEW = "new"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class S2HintBiasError(RuntimeError):
    """Base class for S2 hint lifecycle and worker failures."""


class S2HintBiasLifecycleError(S2HintBiasError):
    """An operation was attempted from an incompatible lifecycle state."""


class S2HintBiasTerminalError(S2HintBiasError):
    """One environment's Culture decision worker failed closed."""

    def __init__(self, env_id: str, cause: BaseException) -> None:
        super().__init__(f"S2 hint worker {env_id!r} failed: {cause}")
        self.env_id = env_id
        self.cause = cause


class S2HintBiasShutdownError(S2HintBiasError):
    """One or more bounded Culture workers did not stop in time."""

    def __init__(self, env_ids: tuple[str, ...]) -> None:
        rendered = ", ".join(repr(env_id) for env_id in env_ids)
        super().__init__(f"S2 hint workers did not stop: {rendered}")
        self.env_ids = env_ids


@dataclass(frozen=True, slots=True)
class PublishedContextualHint:
    """One live hint tied to the observation and episode that produced it."""

    env_id: str
    episode_id: str
    request_sequence: int
    observed_at_game_ms: int
    published_at_monotonic: float
    expires_at_monotonic: float
    hint: ContextualControlHint


@dataclass(frozen=True, slots=True)
class S2HintBiasSnapshot:
    state: S2HintBiasState
    environment_count: int
    max_concurrent_decisions: int
    workers_alive: int
    active_decisions: int
    pending_requests: int
    available_hints: int
    requests: int
    context_rejected_requests: int
    coalesced_requests: int
    episode_boundaries: int
    decisions_started: int
    decisions_completed: int
    hints_published: int
    declared_done_discarded: int
    superseded_decisions: int
    expired_hints: int
    hints_returned: int
    mix_decisions: int
    hint_selections: int
    recoverable_failures: int
    failures: int
    failure_env_id: str | None
    last_recoverable_error: str | None


@dataclass(frozen=True, slots=True)
class _HintRequest:
    sequence: int
    epoch: int
    episode_id: str
    observation: Observation
    place_node: str
    save_slot: str | None


@dataclass(slots=True)
class _Environment:
    goal: GoalSpec
    pilot: SeedPlayer
    epoch: int = 0
    episode_id: str | None = None
    pending: _HintRequest | None = None
    active: bool = False
    latest: PublishedContextualHint | None = None
    thread: Thread | None = None


@dataclass(slots=True)
class _Counters:
    requests: int = 0
    context_rejected_requests: int = 0
    coalesced_requests: int = 0
    episode_boundaries: int = 0
    decisions_started: int = 0
    decisions_completed: int = 0
    hints_published: int = 0
    declared_done_discarded: int = 0
    superseded_decisions: int = 0
    expired_hints: int = 0
    hints_returned: int = 0
    mix_decisions: int = 0
    hint_selections: int = 0
    recoverable_failures: int = 0
    failures: int = 0


class S2HintBiasService:
    """Run one asynchronous, reusable SM64 Seed Player per actor environment.

    ``request`` performs validation and owns the observation arrays, but never
    waits for Culture inference or queue capacity. A busy environment retains
    only its newest pending observation. The global decision-capacity bound
    limits how many of the per-environment workers may cross into Culture at
    once; the remaining workers keep coalescing locally. ``latest`` and ``mix``
    are likewise local, bounded operations. Transport/output exhaustion drops
    that hint and leaves the standing actor path live; invariant and
    programming errors fail the worker closed.

    The caller must use :meth:`HintBiasMixer.prepare_episode_meta` before
    minting replay lineage. This service never creates or mutates episode
    provenance.
    """

    def __init__(
        self,
        client: StructuredCultureClient,
        environment_goals: Mapping[str, GoalSpec],
        *,
        hint_ttl_seconds: float = 5.0,
        max_hint_game_age_ms: int = 2_000,
        history_frames: int = 4,
        max_tokens: int = 192,
        max_concurrent_decisions: int = 1,
        monotonic_clock: MonotonicClock = time.monotonic,
        thread_name_prefix: str = "s2-hint",
    ) -> None:
        if not callable(getattr(client, "complete_model", None)):
            raise TypeError("client must provide complete_model()")
        if not isinstance(environment_goals, Mapping) or not environment_goals:
            raise ValueError("environment_goals must be a non-empty mapping")
        ttl = _positive_finite(hint_ttl_seconds, "hint_ttl_seconds")
        game_age = _positive_integer(max_hint_game_age_ms, "max_hint_game_age_ms")
        history = _positive_integer(history_frames, "history_frames")
        tokens = _positive_integer(max_tokens, "max_tokens")
        decision_capacity = _positive_integer(
            max_concurrent_decisions,
            "max_concurrent_decisions",
        )
        if not callable(monotonic_clock):
            raise TypeError("monotonic_clock must be callable")
        prefix = _nonblank(thread_name_prefix, "thread_name_prefix")

        environments: dict[str, _Environment] = {}
        for raw_env_id, goal in environment_goals.items():
            env_id = _nonblank(raw_env_id, "environment id")
            if env_id in environments:
                raise ValueError(f"duplicate environment id {env_id!r}")
            if type(goal) is not GoalSpec:
                raise TypeError("environment goals must be canonical GoalSpec values")
            environments[env_id] = _Environment(
                goal=goal,
                pilot=build_sm64_seed_player(
                    client,
                    goal.text,
                    history_frames=history,
                    max_tokens=tokens,
                ),
            )
        if decision_capacity > len(environments):
            raise ValueError(
                "max_concurrent_decisions cannot exceed the environment count"
            )

        self._environments = environments
        self._compiler = MacroCompiler(
            SM64_CONTROLLER,
            tick_hz=SM64_NATIVE_HZ,
        )
        self._hint_ttl_seconds = ttl
        self._max_hint_game_age_ms = game_age
        self._max_concurrent_decisions = decision_capacity
        self._clock = monotonic_clock
        self._thread_name_prefix = prefix
        self._condition = Condition(RLock())
        self._transition_lock = RLock()
        self._stop_event = Event()
        self._state = S2HintBiasState.NEW
        self._failure: S2HintBiasTerminalError | S2HintBiasShutdownError | None = None
        self._last_recoverable_error: str | None = None
        self._request_sequence = 0
        self._counters = _Counters()

    @property
    def state(self) -> S2HintBiasState:
        with self._condition:
            return self._state

    @property
    def terminal_failure(
        self,
    ) -> S2HintBiasTerminalError | S2HintBiasShutdownError | None:
        with self._condition:
            return self._failure

    @property
    def last_fatal_error(
        self,
    ) -> S2HintBiasTerminalError | S2HintBiasShutdownError | None:
        """Compatibility health surface used by the concrete orchestrator."""

        return self.terminal_failure

    def start(self) -> "S2HintBiasService":
        with self._transition_lock:
            with self._condition:
                if self._state is S2HintBiasState.RUNNING:
                    return self
                if self._state is not S2HintBiasState.NEW:
                    raise S2HintBiasLifecycleError(
                        f"cannot start S2 hint service from {self._state.value!r}"
                    )
                self._stop_event.clear()
                self._state = S2HintBiasState.RUNNING
                for index, (env_id, environment) in enumerate(
                    self._environments.items()
                ):
                    environment.thread = Thread(
                        target=self._run_environment,
                        args=(env_id,),
                        name=f"{self._thread_name_prefix}-{index:02d}",
                        daemon=False,
                    )
                threads = tuple(
                    environment.thread for environment in self._environments.values()
                )

            started: list[Thread] = []
            try:
                for thread in threads:
                    assert thread is not None
                    thread.start()
                    started.append(thread)
            except BaseException as error:
                self._stop_event.set()
                with self._condition:
                    self._condition.notify_all()
                for thread in started:
                    thread.join()
                failure = S2HintBiasTerminalError("service-start", error)
                with self._condition:
                    self._failure = failure
                    self._counters.failures += 1
                    self._state = S2HintBiasState.FAILED
                raise failure from error
            return self

    def begin_episode(self, env_id: str, episode_id: str) -> None:
        """Install an immutable episode boundary without waiting for a worker."""

        selected = _nonblank(env_id, "env_id")
        episode = _nonblank(episode_id, "episode_id")
        with self._condition:
            self._require_running_locked()
            environment = self._environment_locked(selected)
            environment.epoch += 1
            environment.episode_id = episode
            if environment.pending is not None:
                self._counters.superseded_decisions += 1
            environment.pending = None
            environment.latest = None
            self._counters.episode_boundaries += 1
            self._condition.notify_all()

    def end_episode(self, env_id: str, episode_id: str) -> None:
        """Clear pending and published material for an exact episode."""

        selected = _nonblank(env_id, "env_id")
        episode = _nonblank(episode_id, "episode_id")
        with self._condition:
            self._require_running_locked()
            environment = self._environment_locked(selected)
            if environment.episode_id != episode:
                raise ValueError(
                    f"environment {selected!r} is not bound to episode {episode!r}"
                )
            environment.epoch += 1
            environment.episode_id = None
            if environment.pending is not None:
                self._counters.superseded_decisions += 1
            environment.pending = None
            environment.latest = None
            self._counters.episode_boundaries += 1
            self._condition.notify_all()

    def request(
        self,
        env_id: str,
        episode_id: str,
        observation: Observation,
        *,
        current_place_node: str,
        current_save_slot: str | None,
    ) -> int | None:
        """Offer the newest pixels to Culture without waiting for inference.

        ``None`` means the observation is outside the configured goal context.
        A returned sequence identifies the accepted mailbox request; replacing
        an older pending request is intentional coalescing, not queue loss.
        """

        selected = _nonblank(env_id, "env_id")
        episode = _nonblank(episode_id, "episode_id")
        place_node = _nonblank(current_place_node, "current_place_node")
        save_slot = _optional_nonblank(current_save_slot, "current_save_slot")
        if type(observation) is not Observation:
            raise TypeError("observation must be the canonical Observation contract")

        with self._condition:
            self._require_running_locked()
            environment = self._environment_locked(selected)
            self._counters.requests += 1
            if environment.episode_id != episode:
                raise ValueError(
                    f"environment {selected!r} is not bound to episode {episode!r}"
                )
            if not _goal_matches(environment.goal, place_node, save_slot):
                self._counters.context_rejected_requests += 1
                return None

        owned = _owned_observation(observation)
        with self._condition:
            self._require_running_locked()
            environment = self._environment_locked(selected)
            if environment.episode_id != episode:
                raise ValueError("episode changed while the hint request was copied")
            if not _goal_matches(environment.goal, place_node, save_slot):
                raise RuntimeError("goal context changed after service construction")
            self._request_sequence += 1
            request = _HintRequest(
                sequence=self._request_sequence,
                epoch=environment.epoch,
                episode_id=episode,
                observation=owned,
                place_node=place_node,
                save_slot=save_slot,
            )
            if environment.pending is not None:
                self._counters.coalesced_requests += 1
            environment.pending = request
            self._condition.notify_all()
            return request.sequence

    def latest(
        self,
        env_id: str,
        episode_id: str,
        *,
        current_place_node: str,
        current_save_slot: str | None,
        current_t_game_ms: int,
    ) -> PublishedContextualHint | None:
        """Return only a fresh hint for the caller's exact live context."""

        selected = _nonblank(env_id, "env_id")
        episode = _nonblank(episode_id, "episode_id")
        place_node = _nonblank(current_place_node, "current_place_node")
        save_slot = _optional_nonblank(current_save_slot, "current_save_slot")
        game_ms = _nonnegative_integer(current_t_game_ms, "current_t_game_ms")
        with self._condition:
            self._require_running_locked()
            environment = self._environment_locked(selected)
            issued = environment.latest
            if environment.episode_id != episode or issued is None:
                return None
            if issued.episode_id != episode or not _goal_matches(
                issued.hint.goal,
                place_node,
                save_slot,
            ):
                return None
            game_age = game_ms - issued.observed_at_game_ms
            if (
                self._clock() > issued.expires_at_monotonic
                or game_age < 0
                or game_age > self._max_hint_game_age_ms
            ):
                environment.latest = None
                self._counters.expired_hints += 1
                return None
            self._counters.hints_returned += 1
            return issued

    def mix(
        self,
        env_id: str,
        episode_id: str,
        actor_action: Action,
        mixer: HintBiasMixer,
        *,
        current_place_node: str,
        current_save_slot: str | None,
        current_t_game_ms: int,
    ) -> HintMixDecision | None:
        """Mix a currently applicable hint, or return ``None`` immediately."""

        if type(actor_action) is not Action:
            raise TypeError("actor_action must be the canonical Action contract")
        if not isinstance(mixer, HintBiasMixer):
            raise TypeError("mixer must be HintBiasMixer")
        issued = self.latest(
            env_id,
            episode_id,
            current_place_node=current_place_node,
            current_save_slot=current_save_slot,
            current_t_game_ms=current_t_game_ms,
        )
        if issued is None:
            return None
        decision = mixer.mix(
            actor_action,
            issued.hint,
            current_place_node=current_place_node,
            current_save_slot=current_save_slot,
        )
        with self._condition:
            self._require_running_locked()
            self._counters.mix_decisions += 1
            self._counters.hint_selections += int(decision.used_hint)
        return decision

    def snapshot(self) -> S2HintBiasSnapshot:
        with self._condition:
            self._expire_wall_hints_locked(self._clock())
            workers_alive = sum(
                int(environment.thread is not None and environment.thread.is_alive())
                for environment in self._environments.values()
            )
            failure = self._failure
            counters = self._counters
            return S2HintBiasSnapshot(
                state=self._state,
                environment_count=len(self._environments),
                max_concurrent_decisions=self._max_concurrent_decisions,
                workers_alive=workers_alive,
                active_decisions=sum(
                    int(environment.active)
                    for environment in self._environments.values()
                ),
                pending_requests=sum(
                    int(environment.pending is not None)
                    for environment in self._environments.values()
                ),
                available_hints=sum(
                    int(environment.latest is not None)
                    for environment in self._environments.values()
                ),
                requests=counters.requests,
                context_rejected_requests=counters.context_rejected_requests,
                coalesced_requests=counters.coalesced_requests,
                episode_boundaries=counters.episode_boundaries,
                decisions_started=counters.decisions_started,
                decisions_completed=counters.decisions_completed,
                hints_published=counters.hints_published,
                declared_done_discarded=counters.declared_done_discarded,
                superseded_decisions=counters.superseded_decisions,
                expired_hints=counters.expired_hints,
                hints_returned=counters.hints_returned,
                mix_decisions=counters.mix_decisions,
                hint_selections=counters.hint_selections,
                recoverable_failures=counters.recoverable_failures,
                failures=counters.failures,
                failure_env_id=(
                    failure.env_id
                    if isinstance(failure, S2HintBiasTerminalError)
                    else None
                ),
                last_recoverable_error=self._last_recoverable_error,
            )

    def raise_if_failed(self) -> None:
        with self._condition:
            failure = self._failure
            if failure is None and self._state is S2HintBiasState.RUNNING:
                dead = next(
                    (
                        env_id
                        for env_id, environment in self._environments.items()
                        if environment.thread is None
                        or not environment.thread.is_alive()
                    ),
                    None,
                )
                if dead is not None:
                    failure = S2HintBiasTerminalError(
                        dead,
                        RuntimeError("worker exited without a recorded terminal error"),
                    )
                    self._record_failure_locked(failure)
            if failure is not None:
                raise failure from getattr(failure, "cause", None)

    def stop(self, timeout_seconds: float = 30.0) -> None:
        timeout = _nonnegative_finite(timeout_seconds, "timeout_seconds")
        with self._transition_lock:
            with self._condition:
                if self._state is S2HintBiasState.STOPPED:
                    return
                if self._state is S2HintBiasState.NEW:
                    self._state = S2HintBiasState.STOPPED
                    return
                if self._state is S2HintBiasState.STOPPING:
                    raise S2HintBiasLifecycleError("S2 hint shutdown is already active")
                if self._state is not S2HintBiasState.FAILED:
                    self._state = S2HintBiasState.STOPPING
                self._stop_event.set()
                for environment in self._environments.values():
                    environment.pending = None
                    environment.latest = None
                self._condition.notify_all()
                threads = tuple(
                    (env_id, environment.thread)
                    for env_id, environment in self._environments.items()
                )

            deadline = time.monotonic() + timeout
            alive: list[str] = []
            for env_id, thread in threads:
                if thread is None or thread is current_thread():
                    continue
                thread.join(max(0.0, deadline - time.monotonic()))
                if thread.is_alive():
                    alive.append(env_id)

            with self._condition:
                if alive:
                    failure = S2HintBiasShutdownError(tuple(alive))
                    if self._failure is None:
                        self._failure = failure
                        self._counters.failures += 1
                    self._state = S2HintBiasState.FAILED
                elif self._failure is None:
                    self._state = S2HintBiasState.STOPPED
                else:
                    self._state = S2HintBiasState.FAILED
            if alive:
                raise S2HintBiasShutdownError(tuple(alive))

    close = stop

    def _run_environment(self, env_id: str) -> None:
        environment = self._environments[env_id]
        pilot_epoch = -1
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop_event.is_set()
                    or (
                        environment.pending is not None
                        and self._active_decisions_locked()
                        < self._max_concurrent_decisions
                    )
                )
                if self._stop_event.is_set():
                    return
                request = environment.pending
                assert request is not None
                environment.pending = None
                environment.active = True
                self._counters.decisions_started += 1

            try:
                if pilot_epoch != request.epoch:
                    environment.pilot.reset()
                    pilot_epoch = request.epoch
                decision = environment.pilot.decide(request.observation)
                compiled = None
                if not decision.command.declared_done:
                    compiled = ContextualControlHint.compile(
                        environment.goal,
                        decision.command,
                        self._compiler,
                    )
                    if decision.actions != compiled.actions:
                        raise RuntimeError(
                            "Seed Player and S2 native macro compilation diverged"
                        )
            except BaseException as error:
                if isinstance(error, CultureTransportError):
                    with self._condition:
                        environment.active = False
                        environment.latest = None
                        self._counters.recoverable_failures += 1
                        self._last_recoverable_error = (
                            f"{type(error).__name__}: {error}"
                        )
                        self._condition.notify_all()
                    continue
                failure = S2HintBiasTerminalError(env_id, error)
                with self._condition:
                    environment.active = False
                    self._record_failure_locked(failure)
                return

            with self._condition:
                environment.active = False
                self._counters.decisions_completed += 1
                if self._stop_event.is_set():
                    self._condition.notify_all()
                    return
                if (
                    environment.epoch != request.epoch
                    or environment.episode_id != request.episode_id
                ):
                    self._counters.superseded_decisions += 1
                elif compiled is None:
                    environment.latest = None
                    self._counters.declared_done_discarded += 1
                else:
                    now = self._clock()
                    environment.latest = PublishedContextualHint(
                        env_id=env_id,
                        episode_id=request.episode_id,
                        request_sequence=request.sequence,
                        observed_at_game_ms=request.observation.t_game_ms,
                        published_at_monotonic=now,
                        expires_at_monotonic=now + self._hint_ttl_seconds,
                        hint=compiled,
                    )
                    self._counters.hints_published += 1
                self._condition.notify_all()

    def _require_running_locked(self) -> None:
        if self._failure is not None:
            raise self._failure from getattr(self._failure, "cause", None)
        if self._state is not S2HintBiasState.RUNNING:
            raise S2HintBiasLifecycleError(
                f"S2 hint service is {self._state.value!r}, not running"
            )

    def _environment_locked(self, env_id: str) -> _Environment:
        try:
            return self._environments[env_id]
        except KeyError:
            raise KeyError(f"unknown S2 hint environment {env_id!r}") from None

    def _active_decisions_locked(self) -> int:
        return sum(int(environment.active) for environment in self._environments.values())

    def _record_failure_locked(self, failure: S2HintBiasTerminalError) -> None:
        if self._failure is None:
            self._failure = failure
            self._counters.failures += 1
        self._state = S2HintBiasState.FAILED
        self._stop_event.set()
        self._condition.notify_all()

    def _expire_wall_hints_locked(self, now: float) -> None:
        for environment in self._environments.values():
            issued = environment.latest
            if issued is not None and now > issued.expires_at_monotonic:
                environment.latest = None
                self._counters.expired_hints += 1


def _owned_observation(observation: Observation) -> Observation:
    def owned(array: np.ndarray | None) -> np.ndarray | None:
        if array is None:
            return None
        result = np.array(array, copy=True, order="C")
        result.setflags(write=False)
        return result

    return Observation(
        frame_u8=owned(observation.frame_u8),
        frame_hi_u8=owned(observation.frame_hi_u8),
        audio_i16=owned(observation.audio_i16),
        t_game_ms=observation.t_game_ms,
    )


def _goal_matches(goal: GoalSpec, place_node: str, save_slot: str | None) -> bool:
    return goal.context.place_node == place_node and goal.context.save_slot == save_slot


def _nonblank(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
    ):
        raise ValueError(f"{name} must be a nonblank trimmed string")
    return value


def _optional_nonblank(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _nonblank(value, name)


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return selected


def _nonnegative_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return selected


__all__ = [
    "PublishedContextualHint",
    "S2HintBiasError",
    "S2HintBiasLifecycleError",
    "S2HintBiasService",
    "S2HintBiasShutdownError",
    "S2HintBiasSnapshot",
    "S2HintBiasState",
    "S2HintBiasTerminalError",
]
