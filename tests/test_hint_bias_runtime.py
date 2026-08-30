from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Event, RLock, enumerate as enumerate_threads
import time
from typing import TypeVar

import numpy as np
from pydantic import BaseModel
import pytest

from autodidact.contracts import (
    Action,
    GoalContext,
    GoalPredicate,
    GoalSpec,
    GoalVerification,
    Observation,
)
from autodidact.culture.macros import MacroCommand
from autodidact.culture.transport import CultureUnavailableError
from autodidact.orchestrator.hint_bias import (
    S2HintBiasService,
    S2HintBiasState,
    S2HintBiasTerminalError,
)
from autodidact.selfplay import HintBiasMixer


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class _BlockedReply:
    command: MacroCommand
    entered: Event
    release: Event


class _CultureClient:
    def __init__(
        self,
        replies: Sequence[MacroCommand | _BlockedReply | BaseException],
    ) -> None:
        self._replies = deque(replies)
        self._lock = RLock()
        self.calls: list[tuple[tuple[np.ndarray, ...], str]] = []

    def complete_model(
        self,
        images: Sequence[np.ndarray],
        prompt: str,
        response_model: type[ResponseModel],
        *,
        max_tokens: int | None = None,
    ) -> ResponseModel:
        del max_tokens
        with self._lock:
            reply = self._replies.popleft()
            self.calls.append((tuple(images), prompt))
        if isinstance(reply, _BlockedReply):
            reply.entered.set()
            if not reply.release.wait(5.0):
                raise TimeoutError("test did not release Culture response")
            reply = reply.command
        if isinstance(reply, BaseException):
            raise reply
        return response_model.model_validate(reply.model_dump())


def _goal(*, place_node: str = "sm64.castle", save_slot: str | None = None) -> GoalSpec:
    return GoalSpec(
        goal_id="goal.first_course",
        text="Enter the visible first playable course.",
        predicate=GoalPredicate(checker_id="scene-gate@v1", params={}),
        difficulty_est=0.4,
        proposer="director",
        context=GoalContext(place_node=place_node, save_slot=save_slot),
        verify=GoalVerification(
            clip_pre_s=1.0,
            clip_post_s=1.0,
            vlm_spotcheck_p=1.0,
        ),
    )


def _observation(value: int, t_game_ms: int) -> Observation:
    return Observation(
        frame_u8=np.full((90, 160, 3), value, dtype=np.uint8),
        frame_hi_u8=None,
        audio_i16=None,
        t_game_ms=t_game_ms,
    )


def _command(
    *,
    declared_done: bool = False,
    press: tuple[str, ...] = (),
) -> MacroCommand:
    return MacroCommand(
        stick=(0.0, 0.0) if declared_done else (0.0, 1.0),
        hold_ms=200,
        press=press,
        hold=(),
        target="visible doorway",
        declared_done=declared_done,
    )


def _wait_until(predicate, *, timeout_seconds: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


def _live_service(
    client: _CultureClient,
    *,
    clock=lambda: time.monotonic(),
    goal: GoalSpec | None = None,
) -> S2HintBiasService:
    service = S2HintBiasService(
        client,
        {"actor-env-00": goal or _goal()},
        monotonic_clock=clock,
        thread_name_prefix="test-s2-hint",
    )
    service.start()
    service.begin_episode("actor-env-00", "episode-00")
    return service


def test_request_never_waits_for_culture_and_publishes_native_bounded_hint() -> None:
    entered = Event()
    release = Event()
    clock = [10.0]
    client = _CultureClient([_BlockedReply(_command(press=("A",)), entered, release)])
    service = _live_service(client, clock=lambda: clock[0])
    source = _observation(7, 100)
    try:
        sequence = service.request(
            "actor-env-00",
            "episode-00",
            source,
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        assert sequence == 1
        assert entered.wait(2.0)
        source.frame_u8.fill(99)
        assert service.snapshot().active_decisions == 1

        release.set()
        _wait_until(lambda: service.snapshot().hints_published == 1)
        issued = service.latest(
            "actor-env-00",
            "episode-00",
            current_place_node="sm64.castle",
            current_save_slot=None,
            current_t_game_ms=200,
        )
        assert issued is not None
        assert issued.request_sequence == sequence
        assert issued.hint.actions == (
            Action(stick=(0.0, 1.0), buttons=0x8000, chunk_len=3),
            Action(stick=(0.0, 1.0), buttons=0, chunk_len=3),
        )
        assert int(client.calls[0][0][0][0, 0, 0]) == 7

        mixed = service.mix(
            "actor-env-00",
            "episode-00",
            Action(stick=(-1.0, 0.0), buttons=0, chunk_len=4),
            HintBiasMixer(1.0),
            current_place_node="sm64.castle",
            current_save_slot=None,
            current_t_game_ms=200,
        )
        assert mixed is not None
        assert mixed.used_hint is True
        assert mixed.actions == issued.hint.actions

        clock[0] = 16.0
        assert (
            service.latest(
                "actor-env-00",
                "episode-00",
                current_place_node="sm64.castle",
                current_save_slot=None,
                current_t_game_ms=300,
            )
            is None
        )
        snapshot = service.snapshot()
        assert snapshot.requests == 1
        assert snapshot.decisions_completed == 1
        assert snapshot.expired_hints == 1
        assert snapshot.hint_selections == 1
    finally:
        release.set()
        service.stop()
    assert service.snapshot().state is S2HintBiasState.STOPPED
    assert service.snapshot().workers_alive == 0
    assert not any(
        thread.name.startswith("test-s2-hint") for thread in enumerate_threads()
    )


def test_busy_environment_coalesces_to_newest_pixels_and_reuses_pilot_history() -> None:
    entered = Event()
    release = Event()
    client = _CultureClient(
        [
            _BlockedReply(_command(), entered, release),
            _command(press=("B",)),
        ]
    )
    service = _live_service(client)
    try:
        service.request(
            "actor-env-00",
            "episode-00",
            _observation(1, 100),
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        assert entered.wait(2.0)
        service.request(
            "actor-env-00",
            "episode-00",
            _observation(2, 200),
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        final_sequence = service.request(
            "actor-env-00",
            "episode-00",
            _observation(3, 300),
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        release.set()
        _wait_until(lambda: service.snapshot().hints_published == 2)

        issued = service.latest(
            "actor-env-00",
            "episode-00",
            current_place_node="sm64.castle",
            current_save_slot=None,
            current_t_game_ms=300,
        )
        assert issued is not None
        assert issued.request_sequence == final_sequence
        assert len(client.calls) == 2
        assert [int(frame[0, 0, 0]) for frame in client.calls[1][0]] == [1, 3]
        snapshot = service.snapshot()
        assert snapshot.requests == 3
        assert snapshot.coalesced_requests == 1
        assert snapshot.decisions_started == 2
    finally:
        release.set()
        service.stop()


def test_global_decision_capacity_reserves_culture_for_other_roles() -> None:
    entered = (Event(), Event(), Event())
    release = (Event(), Event(), Event())
    client = _CultureClient(
        [
            _BlockedReply(_command(), entered[index], release[index])
            for index in range(3)
        ]
    )
    service = S2HintBiasService(
        client,
        {f"actor-env-{index:02d}": _goal() for index in range(3)},
        max_concurrent_decisions=1,
        thread_name_prefix="test-s2-capacity",
    )
    service.start()
    try:
        for index in range(3):
            env_id = f"actor-env-{index:02d}"
            episode_id = f"episode-{index:02d}"
            service.begin_episode(env_id, episode_id)
            service.request(
                env_id,
                episode_id,
                _observation(index + 1, 100),
                current_place_node="sm64.castle",
                current_save_slot=None,
            )

        assert entered[0].wait(2.0)
        assert not entered[1].wait(0.1)
        snapshot = service.snapshot()
        assert snapshot.max_concurrent_decisions == 1
        assert snapshot.active_decisions == 1
        assert snapshot.pending_requests == 2
        assert len(client.calls) == 1

        release[0].set()
        assert entered[1].wait(2.0)
        assert not entered[2].wait(0.1)
        assert service.snapshot().active_decisions == 1
        assert len(client.calls) == 2

        release[1].set()
        assert entered[2].wait(2.0)
        release[2].set()
        _wait_until(lambda: service.snapshot().decisions_completed == 3)
        assert service.snapshot().active_decisions == 0
    finally:
        for event in release:
            event.set()
        service.stop()


def test_decision_capacity_is_positive_and_cannot_exceed_environment_count() -> None:
    client = _CultureClient([_command()])
    with pytest.raises(ValueError, match="positive integer"):
        S2HintBiasService(
            client,
            {"actor-env-00": _goal()},
            max_concurrent_decisions=0,
        )
    with pytest.raises(ValueError, match="environment count"):
        S2HintBiasService(
            client,
            {"actor-env-00": _goal()},
            max_concurrent_decisions=2,
        )


def test_context_mismatch_never_calls_culture_and_declared_done_is_not_a_hint() -> None:
    client = _CultureClient([_command(declared_done=True)])
    service = _live_service(client, goal=_goal(save_slot="anchor:one"))
    try:
        assert (
            service.request(
                "actor-env-00",
                "episode-00",
                _observation(1, 100),
                current_place_node="sm64.elsewhere",
                current_save_slot="anchor:one",
            )
            is None
        )
        assert client.calls == []
        service.request(
            "actor-env-00",
            "episode-00",
            _observation(2, 200),
            current_place_node="sm64.castle",
            current_save_slot="anchor:one",
        )
        _wait_until(lambda: service.snapshot().decisions_completed == 1)
        assert (
            service.latest(
                "actor-env-00",
                "episode-00",
                current_place_node="sm64.castle",
                current_save_slot="anchor:one",
                current_t_game_ms=200,
            )
            is None
        )
        snapshot = service.snapshot()
        assert snapshot.context_rejected_requests == 1
        assert snapshot.declared_done_discarded == 1
        assert snapshot.available_hints == 0
    finally:
        service.stop()


def test_episode_boundary_discards_late_response_and_resets_visual_history() -> None:
    entered = Event()
    release = Event()
    client = _CultureClient(
        [
            _BlockedReply(_command(), entered, release),
            _command(press=("A",)),
        ]
    )
    service = _live_service(client)
    try:
        service.request(
            "actor-env-00",
            "episode-00",
            _observation(4, 100),
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        assert entered.wait(2.0)
        service.begin_episode("actor-env-00", "episode-01")
        service.request(
            "actor-env-00",
            "episode-01",
            _observation(5, 0),
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        release.set()
        _wait_until(lambda: service.snapshot().hints_published == 1)
        issued = service.latest(
            "actor-env-00",
            "episode-01",
            current_place_node="sm64.castle",
            current_save_slot=None,
            current_t_game_ms=0,
        )
        assert issued is not None
        assert issued.episode_id == "episode-01"
        assert len(client.calls[1][0]) == 1
        assert int(client.calls[1][0][0][0, 0, 0]) == 5
        assert service.snapshot().superseded_decisions == 1
    finally:
        release.set()
        service.stop()


def test_worker_error_is_terminal_health_failure_and_shutdown_joins_worker() -> None:
    client = _CultureClient([RuntimeError("Culture transport offline")])
    service = _live_service(client)
    service.request(
        "actor-env-00",
        "episode-00",
        _observation(1, 100),
        current_place_node="sm64.castle",
        current_save_slot=None,
    )
    _wait_until(lambda: service.snapshot().state is S2HintBiasState.FAILED)

    with pytest.raises(S2HintBiasTerminalError, match="transport offline"):
        service.raise_if_failed()
    with pytest.raises(S2HintBiasTerminalError, match="transport offline"):
        service.latest(
            "actor-env-00",
            "episode-00",
            current_place_node="sm64.castle",
            current_save_slot=None,
            current_t_game_ms=100,
        )
    snapshot = service.snapshot()
    assert snapshot.failures == 1
    assert snapshot.failure_env_id == "actor-env-00"
    service.stop()
    assert service.snapshot().workers_alive == 0
    assert service.snapshot().state is S2HintBiasState.FAILED


def test_culture_transport_outage_drops_hint_but_actor_service_stays_live() -> None:
    client = _CultureClient(
        [
            CultureUnavailableError("Culture transport offline"),
            _command(press=("A",)),
        ]
    )
    service = _live_service(client)
    try:
        service.request(
            "actor-env-00",
            "episode-00",
            _observation(1, 100),
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        _wait_until(lambda: service.snapshot().recoverable_failures == 1)
        service.raise_if_failed()
        assert service.snapshot().state is S2HintBiasState.RUNNING
        assert service.snapshot().last_recoverable_error is not None
        assert service.snapshot().available_hints == 0

        service.request(
            "actor-env-00",
            "episode-00",
            _observation(2, 200),
            current_place_node="sm64.castle",
            current_save_slot=None,
        )
        _wait_until(lambda: service.snapshot().hints_published == 1)
        assert service.snapshot().decisions_completed == 1
    finally:
        service.stop()
