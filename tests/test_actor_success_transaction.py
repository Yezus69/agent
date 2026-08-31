from __future__ import annotations

from threading import Condition, Event, RLock
from types import SimpleNamespace

import pytest

from autodidact.contracts import EpisodeMeta
from autodidact.orchestrator.boot import BootReplayCancelled
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.replay_collector import EpisodeEndReason
from autodidact.orchestrator.runtime_factory import (
    _ActorCollection,
    _ActorSceneLease,
    _RetiredActorSuccess,
)


def _meta() -> EpisodeMeta:
    return EpisodeMeta(
        episode_id="actor-success-episode",
        source="actor",
        config_hash="sha256:actor-success-transaction",
        adapter="sm64",
        speed_x=4.0,
        save_slot_origin=None,
    )


def _lease(meta: EpisodeMeta, device: object) -> _ActorSceneLease:
    return _ActorSceneLease(
        env_id="actor-env-01",
        device=device,  # type: ignore[arg-type]
        observation=SimpleNamespace(),  # type: ignore[arg-type]
        episode_meta=meta,
        _owner=object(),
    )


def _retirement_collection(
    events: list[str],
    *,
    wait_result: bool,
    cancel_during_wait: bool = False,
) -> _ActorCollection:
    collection = object.__new__(_ActorCollection)
    collection._stop = Event()
    collection.cancellation = CancellationToken()
    collection._condition = Condition(RLock())
    collection._retired_success_owner = object()
    collection._retired_successes = {}
    collection._require_scene_lease = lambda _lease: "actor-env-01"  # type: ignore[method-assign]

    def record(_env_id, _action, *, continue_target: bool):
        assert continue_target is False
        events.append("terminal_transition")
        return SimpleNamespace()

    receipt = object()

    def end(_env_id, reason, *, require_collector_boundary: bool = False):
        assert reason is EpisodeEndReason.COMPLETED
        assert require_collector_boundary
        events.append("end_episode")
        return receipt

    collection._record_external_transition = record  # type: ignore[method-assign]
    collection._end_actor_episode = end  # type: ignore[method-assign]

    class _Collector:
        def wait(self, *, timeout_seconds: float) -> bool:
            raise AssertionError(
                "success retirement must not wait for unrelated pending episodes"
            )

        def wait_episode(
            self,
            selected_receipt: object,
            *,
            timeout_seconds: float,
        ) -> bool:
            assert selected_receipt is receipt
            assert 0.0 < timeout_seconds <= 0.25
            events.append("episode_durable_wait")
            if cancel_during_wait:
                collection.cancellation.cancel()
            return wait_result

    collection.collector = _Collector()  # type: ignore[assignment]
    return collection


def test_success_retirement_ignores_unrelated_perpetual_pending_work() -> None:
    events: list[str] = []
    collection = _retirement_collection(events, wait_result=True)
    meta = _meta()
    device = object()

    retired = collection.retire_success(_lease(meta, device))

    assert retired is not None
    assert retired.episode_meta == meta
    assert events == [
        "terminal_transition",
        "end_episode",
        "episode_durable_wait",
    ]
    assert collection._retired_successes == {"actor-env-01": retired}


def test_success_retirement_cancellation_leaves_no_verdict_restart_token() -> None:
    events: list[str] = []
    collection = _retirement_collection(
        events,
        wait_result=False,
        cancel_during_wait=True,
    )

    retired = collection.retire_success(_lease(_meta(), object()))

    assert retired is None
    assert events == [
        "terminal_transition",
        "end_episode",
        "episode_durable_wait",
    ]
    assert collection._retired_successes == {}


def _restart_collection(
    boundary,
) -> tuple[_ActorCollection, _RetiredActorSuccess]:
    collection = object.__new__(_ActorCollection)
    collection._stop = Event()
    collection.cancellation = CancellationToken()
    collection._condition = Condition(RLock())
    collection._retired_success_owner = object()
    collection._retired_successes = {}
    collection._paused_envs = {"actor-env-01"}
    collection._episode_meta = {}
    device = object()
    collection._devices_by_env = {"actor-env-01": device}
    collection._speed_transitions = SimpleNamespace(
        certified_reboot_boundary=boundary
    )
    collection.starts = object()  # type: ignore[assignment]
    collection._begin_power_on_episode = lambda *_args: None  # type: ignore[method-assign]
    retired = _RetiredActorSuccess(
        env_id="actor-env-01",
        device=device,  # type: ignore[arg-type]
        episode_meta=_meta(),
        _owner=collection._retired_success_owner,
    )
    collection._retired_successes[retired.env_id] = retired
    return collection, retired


def test_post_verdict_boot_cancellation_is_an_expected_disposition() -> None:
    holder: dict[str, _ActorCollection] = {}

    def boundary(_device, _starts) -> None:
        holder["collection"].cancellation.cancel()
        raise BootReplayCancelled("normal runtime cancellation")

    collection, retired = _restart_collection(boundary)
    holder["collection"] = collection

    assert collection.restart_after_success(retired) is False
    assert collection._retired_successes == {}


def test_real_post_verdict_reboot_failure_is_not_hidden_by_cancellation() -> None:
    holder: dict[str, _ActorCollection] = {}

    def boundary(_device, _starts) -> None:
        holder["collection"].cancellation.cancel()
        raise RuntimeError("certified reboot corrupted")

    collection, retired = _restart_collection(boundary)
    holder["collection"] = collection

    with pytest.raises(RuntimeError, match="certified reboot corrupted"):
        collection.restart_after_success(retired)
