from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Event

import pytest

import autodidact.orchestrator.speed_transitions as speed_transitions_module
from autodidact.contracts import EpisodeMeta
from autodidact.device import EpisodeAbortedError
from autodidact.orchestrator.boot import BootReplayCancelled
from autodidact.orchestrator.lifecycle import CancellationToken
from autodidact.orchestrator.runtime_factory import _ActorCollection, _FailureBus
from autodidact.orchestrator.seeding import RuntimeSeedStartController
from autodidact.orchestrator.speed_transitions import (
    ActiveSpeedBoundaryError,
    ActorEpisodeSpeedCoordinator,
    SeedSessionSpeedCoordinator,
    SpeedChangeRequest,
    SpeedProvenanceError,
    SpeedTransitionSnapshot,
)


@dataclass
class _SpeedDevice:
    name: str
    speed_x: float = 4.0
    events: list[str] = field(default_factory=list)

    def set_speed(self, speed_x: float) -> None:
        self.events.append(f"{self.name}:set:{float(speed_x)}")
        self.speed_x = float(speed_x)


def _meta(episode_id: str, speed_x: float) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="actor",
        config_hash="sha256:speed-transition-test",
        adapter="sm64",
        speed_x=speed_x,
        save_slot_origin=None,
    )


def _eval_meta(episode_id: str, speed_x: float) -> EpisodeMeta:
    return EpisodeMeta(
        episode_id=episode_id,
        source="eval",
        config_hash="sha256:speed-transition-test",
        adapter="sm64",
        speed_x=speed_x,
        save_slot_origin=None,
    )


def _certified_starts(events: list[str]) -> RuntimeSeedStartController:
    starts = object.__new__(RuntimeSeedStartController)

    def start_from_boot(device: object) -> None:
        assert isinstance(device, _SpeedDevice)
        events.append(f"{device.name}:certified-boot")

    starts.start_from_boot = start_from_boot  # type: ignore[method-assign]
    return starts


def test_actor_request_rotates_each_episode_through_boot_before_per_device_speed() -> (
    None
):
    events: list[str] = []
    first = _SpeedDevice("actor-0", events=events)
    second = _SpeedDevice("actor-1", events=events)
    speeds = ActorEpisodeSpeedCoordinator((first, second))
    first_lease = speeds.begin_episode(first, _meta("episode-0-a", 4.0))
    second_lease = speeds.begin_episode(second, _meta("episode-1-a", 4.0))

    request = speeds.request_speed(2.0)
    assert request.sequence == 1
    assert first.speed_x == second.speed_x == 4.0
    assert events == []
    assert speeds.pending_devices() == (first, second)
    with pytest.raises(ActiveSpeedBoundaryError, match="episode must end"):
        speeds.certified_reboot_boundary(first, _certified_starts(events))

    speeds.end_episode(first_lease)
    first_application = speeds.certified_reboot_boundary(
        first,
        _certified_starts(events),
    )
    assert events == ["actor-0:certified-boot", "actor-0:set:2.0"]
    assert first_application.speed_x == first.speed_x == 2.0
    assert first_application.changed is True
    assert first_application.certified_reboot is True
    assert speeds.has_pending(first) is False
    assert speeds.has_pending(second) is True
    first_next = speeds.begin_episode(first, _meta("episode-0-b", 2.0))

    # The second actor remains on its immutable old-episode speed until its
    # own independent boundary; no fleet-wide mutation occurred.
    assert second.speed_x == second_lease.speed_x == 4.0
    speeds.end_episode(second_lease)
    second_application = speeds.certified_reboot_boundary(
        second,
        _certified_starts(events),
    )
    assert second_application.speed_x == 2.0
    assert events[-2:] == ["actor-1:certified-boot", "actor-1:set:2.0"]
    second_next = speeds.begin_episode(second, _meta("episode-1-b", 2.0))

    # A no-op request is acknowledged without touching either live episode.
    same = speeds.request_speed(2.0)
    assert same.sequence == 2
    assert speeds.pending_devices() == ()
    assert events.count("actor-0:set:2.0") == 1
    assert events.count("actor-1:set:2.0") == 1
    speeds.end_episode(first_next)
    speeds.end_episode(second_next)
    snapshot = speeds.snapshot()
    assert snapshot.applications == 2
    assert snapshot.certified_reboots == 2
    assert snapshot.pending_devices == 0
    assert snapshot.active_boundaries == 0


def test_actor_no_request_preserves_speed_and_meta_and_still_uses_normal_boot() -> None:
    events: list[str] = []
    device = _SpeedDevice("actor-0", events=events)
    speeds = ActorEpisodeSpeedCoordinator((device,))
    lease = speeds.begin_episode(device, _meta("episode-a", 4.0))
    speeds.end_episode(lease)

    application = speeds.certified_reboot_boundary(
        device,
        _certified_starts(events),
    )
    assert application.speed_x == 4.0
    assert application.changed is False
    assert events == ["actor-0:certified-boot"]
    next_lease = speeds.begin_episode(device, _meta("episode-b", 4.0))
    speeds.end_episode(next_lease)


def test_actor_rejects_wrong_meta_and_detects_global_mid_episode_mutation() -> None:
    device = _SpeedDevice("actor-0")
    speeds = ActorEpisodeSpeedCoordinator((device,))
    with pytest.raises(SpeedProvenanceError, match="EpisodeMeta speed_x"):
        speeds.begin_episode(device, _meta("wrong", 2.0))

    lease = speeds.begin_episode(device, _meta("episode", 4.0))
    # This models the forbidden fleet.set_speed path while replay provenance
    # still names the old speed.
    device.set_speed(2.0)
    with pytest.raises(SpeedProvenanceError, match="inside actor episode"):
        speeds.end_episode(lease)


def test_evaluation_speed_is_temporary_and_restores_only_after_certified_boot() -> None:
    events: list[str] = []
    device = _SpeedDevice("actor-0", speed_x=1.0, events=events)
    speeds = ActorEpisodeSpeedCoordinator((device,))

    lease = speeds.begin_evaluation_episode(device, _eval_meta("eval-a", 4.0))
    assert lease.speed_x == device.speed_x == 4.0
    during = speeds.snapshot()
    assert during.active_boundaries == 1
    assert during.pending_devices == 1
    assert during.pending_age_seconds is not None
    assert during.requests == during.applications == 0

    with pytest.raises(ActiveSpeedBoundaryError, match="end_evaluation_episode"):
        speeds.end_episode(lease)
    speeds.end_evaluation_episode(lease)
    assert device.speed_x == 4.0
    assert speeds.snapshot().pending_devices == 1

    application = speeds.certified_reboot_boundary(
        device,
        _certified_starts(events),
    )
    assert application.speed_x == device.speed_x == 1.0
    assert application.changed is True
    assert application.certified_reboot is True
    assert events == [
        "actor-0:set:4.0",
        "actor-0:certified-boot",
        "actor-0:set:1.0",
    ]
    restored = speeds.snapshot()
    assert restored.active_boundaries == restored.pending_devices == 0
    assert restored.pending_age_seconds is None
    assert restored.requests == restored.applications == restored.failures == 0
    assert restored.certified_reboots == 1


def test_evaluation_speed_boundary_rejects_wrong_source_and_counts_set_failure() -> (
    None
):
    class FailingDevice(_SpeedDevice):
        def set_speed(self, speed_x: float) -> None:
            if float(speed_x) == 4.0:
                raise OSError("evaluation speed injection failed")
            super().set_speed(speed_x)

    device = FailingDevice("actor-0", speed_x=1.0)
    speeds = ActorEpisodeSpeedCoordinator((device,))
    with pytest.raises(SpeedProvenanceError, match="source='eval'"):
        speeds.begin_evaluation_episode(device, _meta("not-eval", 4.0))
    with pytest.raises(OSError, match="evaluation speed injection failed"):
        speeds.begin_evaluation_episode(device, _eval_meta("eval", 4.0))

    snapshot = speeds.snapshot()
    assert snapshot.failures == 1
    assert snapshot.active_boundaries == 0
    assert snapshot.pending_devices == 0
    assert snapshot.transitioning_devices == 0
    assert device.speed_x == 1.0


def test_post_evaluation_restore_failure_and_boot_cancellation_remain_retryable() -> (
    None
):
    class FailingRestoreDevice(_SpeedDevice):
        fail_restore = False

        def set_speed(self, speed_x: float) -> None:
            if self.fail_restore and float(speed_x) == 1.0:
                raise OSError("restore failed")
            super().set_speed(speed_x)

    events: list[str] = []
    device = FailingRestoreDevice("actor-0", speed_x=1.0, events=events)
    speeds = ActorEpisodeSpeedCoordinator((device,))
    lease = speeds.begin_evaluation_episode(device, _eval_meta("eval", 4.0))
    speeds.end_evaluation_episode(lease)
    starts = _certified_starts(events)

    def cancel_boot(_device: object) -> None:
        raise BootReplayCancelled("runtime stopping")

    starts.start_from_boot = cancel_boot  # type: ignore[method-assign]
    with pytest.raises(BootReplayCancelled, match="runtime stopping"):
        speeds.certified_reboot_boundary(device, starts)
    cancelled = speeds.snapshot()
    assert cancelled.failures == 0
    assert cancelled.certified_reboots == 0
    assert cancelled.pending_devices == 1
    assert cancelled.transitioning_devices == 0

    starts = _certified_starts(events)
    device.fail_restore = True
    with pytest.raises(OSError, match="restore failed"):
        speeds.certified_reboot_boundary(device, starts)
    failed = speeds.snapshot()
    assert failed.failures == 1
    assert failed.certified_reboots == 1
    assert failed.pending_devices == 1
    assert failed.transitioning_devices == 0


def test_fleet_request_racing_evaluation_start_waits_for_actor_restart() -> None:
    events: list[str] = []
    device = _SpeedDevice("actor-0", speed_x=1.0, events=events)
    speeds = ActorEpisodeSpeedCoordinator((device,))

    speeds.request_speed(2.0)
    lease = speeds.begin_evaluation_episode(device, _eval_meta("eval", 4.0))
    assert lease.speed_x == device.speed_x == 4.0
    speeds.end_evaluation_episode(lease)

    application = speeds.certified_reboot_boundary(
        device,
        _certified_starts(events),
    )
    assert application.speed_x == device.speed_x == 2.0
    assert application.request_sequence == 1
    assert application.changed is True
    snapshot = speeds.snapshot()
    assert snapshot.requests == snapshot.applications == 1
    assert snapshot.pending_devices == snapshot.failures == 0


def test_same_speed_fleet_request_during_evaluation_counts_at_restart() -> None:
    events: list[str] = []
    device = _SpeedDevice("actor-0", speed_x=1.0, events=events)
    speeds = ActorEpisodeSpeedCoordinator((device,))
    lease = speeds.begin_evaluation_episode(device, _eval_meta("eval", 4.0))

    speeds.request_speed(4.0)
    speeds.end_evaluation_episode(lease)
    application = speeds.certified_reboot_boundary(
        device,
        _certified_starts(events),
    )

    assert application.speed_x == device.speed_x == 4.0
    assert application.changed is False
    snapshot = speeds.snapshot()
    assert snapshot.requests == snapshot.applications == 1
    assert snapshot.pending_devices == snapshot.failures == 0


def test_evaluation_restore_pending_age_keeps_oldest_origin_across_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(
        speed_transitions_module.time,
        "monotonic",
        lambda: now[0],
    )
    device = _SpeedDevice("actor-0", speed_x=1.0)
    speeds = ActorEpisodeSpeedCoordinator((device,))
    lease = speeds.begin_evaluation_episode(device, _eval_meta("eval", 4.0))

    now[0] = 200.0
    speeds.request_speed(2.0)
    assert speeds.snapshot().pending_age_seconds == 100.0

    now[0] = 300.0
    speeds.request_speed(3.0)
    assert speeds.snapshot().pending_age_seconds == 200.0

    speeds.end_evaluation_episode(lease)
    application = speeds.certified_reboot_boundary(
        device,
        _certified_starts(device.events),
    )
    assert application.speed_x == 3.0
    assert speeds.snapshot().pending_age_seconds is None


@pytest.mark.parametrize(
    "failure",
    [
        BootReplayCancelled("runtime stopping"),
        EpisodeAbortedError(0, 0, "native transport closed"),
    ],
)
def test_actor_preapplication_abort_does_not_poison_speed_health(
    failure: BaseException,
) -> None:
    device = _SpeedDevice("actor-0")
    speeds = ActorEpisodeSpeedCoordinator((device,))
    lease = speeds.begin_episode(device, _meta("episode", 4.0))
    speeds.request_speed(2.0)
    speeds.end_episode(lease)
    starts = _certified_starts([])

    def fail_boot(_device: object) -> None:
        raise failure

    starts.start_from_boot = fail_boot  # type: ignore[method-assign]

    with pytest.raises(type(failure), match=str(failure)):
        speeds.certified_reboot_boundary(device, starts)

    snapshot = speeds.snapshot()
    assert snapshot.failures == 0
    assert snapshot.pending_devices == 1
    assert snapshot.transitioning_devices == 0


def test_seed_finishes_current_session_then_applies_latest_request_at_next_boundary() -> (
    None
):
    device = _SpeedDevice("seed-0")
    speeds = SeedSessionSpeedCoordinator((device,))
    first = speeds.begin_session(device)
    assert first.speed_x == 4.0

    speeds.request_speed(2.0)
    latest = speeds.request_speed(1.5)
    assert latest.sequence == 2
    assert device.speed_x == 4.0
    assert device.events == []
    assert speeds.has_pending(device) is True
    speeds.end_session(first, _meta("seed-session-a", 4.0))

    second = speeds.begin_session(device)
    assert second.speed_x == device.speed_x == 1.5
    assert second.request_sequence == latest.sequence
    assert device.events == ["seed-0:set:1.5"]
    assert speeds.has_pending(device) is False
    with pytest.raises(SpeedProvenanceError, match="seed EpisodeMeta speed_x"):
        speeds.end_session(second, _meta("seed-session-b-wrong", 2.0))
    speeds.end_session(second, _meta("seed-session-b", 1.5))

    # With no later request the next session preserves the exact applied speed.
    third = speeds.begin_session(device)
    assert third.speed_x == 1.5
    assert device.events == ["seed-0:set:1.5"]
    speeds.end_session(third, _meta("seed-session-c", 1.5))
    snapshot = speeds.snapshot()
    assert snapshot.applications == 1
    assert snapshot.certified_reboots == 0
    assert snapshot.active_boundaries == 0


def test_speed_transition_snapshot_rejects_impossible_health_state() -> None:
    base = {
        "device_count": 2,
        "active_boundaries": 1,
        "pending_devices": 1,
        "transitioning_devices": 0,
        "requests": 1,
        "applications": 1,
        "certified_reboots": 1,
        "failures": 0,
        "latest_request": SpeedChangeRequest(1, 2.0),
        "pending_age_seconds": 0.25,
    }
    snapshot = SpeedTransitionSnapshot(**base)
    assert snapshot.pending_age_seconds == 0.25

    with pytest.raises(ValueError, match="cannot exceed device_count"):
        SpeedTransitionSnapshot(**(base | {"pending_devices": 3}))
    with pytest.raises(ValueError, match="latest request sequence"):
        SpeedTransitionSnapshot(
            **(base | {"latest_request": SpeedChangeRequest(2, 2.0)})
        )
    with pytest.raises(ValueError, match="requires at least one pending device"):
        SpeedTransitionSnapshot(
            **(base | {"pending_devices": 0, "pending_age_seconds": 1.0})
        )


def test_pending_speed_snapshot_exposes_monotonic_request_age() -> None:
    device = _SpeedDevice("seed-0")
    speeds = SeedSessionSpeedCoordinator((device,))
    lease = speeds.begin_session(device)
    speeds.request_speed(2.0)

    snapshot = speeds.snapshot()
    assert snapshot.pending_devices == 1
    assert snapshot.pending_age_seconds is not None
    assert snapshot.pending_age_seconds >= 0.0

    speeds.end_session(lease)
    next_lease = speeds.begin_session(device)
    settled = speeds.snapshot()
    assert settled.pending_devices == 0
    assert settled.pending_age_seconds is None
    speeds.end_session(next_lease)


def _boundary_collection() -> tuple[_ActorCollection, CancellationToken, object]:
    collection = object.__new__(_ActorCollection)
    cancellation = CancellationToken()
    device = object()
    collection._devices_by_env = {"actor-env-00": device}
    collection._stop = Event()
    collection.cancellation = cancellation
    collection.failure_bus = _FailureBus(cancellation)
    collection._condition = Condition()
    collection._paused_envs = {"actor-env-00"}
    collection._end_actor_episode = lambda _env_id, _reason: None
    return collection, cancellation, device


def test_actor_boundary_worker_publishes_exact_terminal_failure() -> None:
    collection, cancellation, _device = _boundary_collection()
    failure = RuntimeError("certified boot proof diverged")

    def fail_boundary(
        _env_id: str,
        _device: object,
        *,
        allow_cancelled: bool = False,
    ) -> bool:
        assert allow_cancelled is True
        raise failure

    collection._certified_reboot_and_begin = fail_boundary

    with pytest.raises(RuntimeError, match="certified boot proof diverged") as caught:
        collection._rotate_one_speed_episode("actor-env-00")

    assert caught.value is failure
    assert collection.failure_bus.failure is failure
    assert cancellation.cancelled is True
    assert collection._paused_envs == set()


def test_actor_boundary_worker_treats_shutdown_boot_cancellation_as_clean() -> None:
    collection, cancellation, _device = _boundary_collection()

    def cancel_boundary(
        _env_id: str,
        _device: object,
        *,
        allow_cancelled: bool = False,
    ) -> bool:
        assert allow_cancelled is True
        cancellation.cancel()
        raise BootReplayCancelled("runtime stopping")

    collection._certified_reboot_and_begin = cancel_boundary

    collection._rotate_one_speed_episode("actor-env-00")

    assert collection.failure_bus.failure is None
    assert collection._paused_envs == set()


def test_actor_boundary_worker_treats_post_boot_shutdown_as_clean() -> None:
    collection, cancellation, _device = _boundary_collection()

    def cancel_after_boot(
        _env_id: str,
        _device: object,
        *,
        allow_cancelled: bool = False,
    ) -> bool:
        assert allow_cancelled is True
        cancellation.cancel()
        return False

    collection._certified_reboot_and_begin = cancel_after_boot

    collection._rotate_one_speed_episode("actor-env-00")

    assert collection.failure_bus.failure is None
    assert collection._paused_envs == set()


def test_actor_boundary_native_abort_uses_supervisor_then_restores_episode() -> None:
    collection, _cancellation, device = _boundary_collection()
    failure = EpisodeAbortedError(0, 0, "native transport closed")
    attempts: list[bool] = []

    def boundary(
        _env_id: str,
        selected_device: object,
        *,
        allow_cancelled: bool = False,
    ) -> bool:
        assert selected_device is device
        attempts.append(allow_cancelled)
        if len(attempts) == 1:
            raise failure
        return True

    class Supervisor:
        def __init__(self) -> None:
            self.failures: list[BaseException] = []
            self.successes = 0

        def handle_failure(self, error: BaseException, restart):
            self.failures.append(error)
            restart()

            class Outcome:
                cancelled = False
                restart_error = None

            return Outcome()

        def record_success(self) -> None:
            self.successes += 1

    supervisor = Supervisor()
    collection._certified_reboot_and_begin = boundary
    collection._restart_supervisors = {"actor-env-00": supervisor}

    collection._rotate_one_speed_episode("actor-env-00")

    assert attempts == [True, True]
    assert supervisor.failures == [failure]
    assert supervisor.successes == 1
    assert collection.failure_bus.failure is None
    assert collection._paused_envs == set()


def test_actor_speed_rotation_selects_pending_devices_round_robin() -> None:
    collection = object.__new__(_ActorCollection)
    devices = tuple(object() for _ in range(3))
    env_ids = tuple(f"actor-env-{index:02d}" for index in range(3))
    collection._devices_by_env = dict(zip(env_ids, devices))
    collection._active_envs = list(env_ids)
    collection._next_speed_rotation_index = 0
    collection._condition = Condition()
    collection._rotation_futures = {}
    collection._paused_envs = set()
    collection._inflight_envs = set()
    collection._episode_meta = {env_id: object() for env_id in env_ids}

    class PendingSpeeds:
        @staticmethod
        def pending_devices() -> tuple[object, ...]:
            return devices

    class RecordingExecutor:
        def __init__(self) -> None:
            self.env_ids: list[str] = []

        def submit(self, _callback, env_id: str) -> Future[None]:
            self.env_ids.append(env_id)
            future: Future[None] = Future()
            future.set_result(None)
            return future

    collection._speed_transitions = PendingSpeeds()
    executor = RecordingExecutor()

    for _ in devices:
        collection._rotate_pending_speed_episodes(executor)

    assert executor.env_ids == list(env_ids)


def _evaluation_collection(
    *,
    cancellation: CancellationToken | None = None,
) -> tuple[
    _ActorCollection,
    _SpeedDevice,
    ActorEpisodeSpeedCoordinator,
    list[EpisodeMeta],
]:
    collection = object.__new__(_ActorCollection)
    device = _SpeedDevice("actor-0", speed_x=1.0)
    speeds = ActorEpisodeSpeedCoordinator((device,))
    actor_lease = speeds.begin_episode(device, _meta("actor-before-eval", 1.0))
    env_id = "actor-env-00"
    token = CancellationToken() if cancellation is None else cancellation
    collection._devices_by_env = {env_id: device}
    collection._active_envs = [env_id]
    collection._episode_meta = {env_id: _meta("actor-before-eval", 1.0)}
    collection._paused_envs = set()
    collection._inflight_envs = set()
    collection._evaluation_envs = set()
    collection._next_evaluation_index = 0
    collection._condition = Condition()
    collection._stop = Event()
    collection.cancellation = token
    collection.failure_bus = _FailureBus(token)
    collection.config_hash = "speed-transition-test"
    collection._evaluation_speed_x = 4.0
    collection._speed_transitions = speeds
    starts = _certified_starts(device.events)
    collection.starts = starts
    restarted: list[EpisodeMeta] = []

    def end_actor(selected_env: str, _reason: object) -> None:
        assert selected_env == env_id
        speeds.end_episode(actor_lease)
        collection._episode_meta.pop(env_id)

    def restart_actor(
        selected_env: str,
        selected_device: object,
        *,
        allow_cancelled: bool = False,
    ) -> bool:
        assert selected_env == env_id
        assert selected_device is device
        assert allow_cancelled is True
        application = speeds.certified_reboot_boundary(device, starts)
        meta = _meta("actor-after-eval", application.speed_x)
        speeds.begin_episode(device, meta)
        collection._episode_meta[env_id] = meta
        restarted.append(meta)
        return True

    collection._end_actor_episode = end_actor
    collection._certified_reboot_and_begin = restart_actor
    return collection, device, speeds, restarted


def test_evaluation_lease_applies_new_fleet_request_at_certified_restart_on_error() -> (
    None
):
    collection, device, speeds, restarted = _evaluation_collection()

    with pytest.raises(RuntimeError, match="evaluation body failed"):
        with collection.lease_evaluation_device() as leased:
            assert leased is device
            assert device.speed_x == 4.0
            assert speeds.snapshot().active_boundaries == 1
            speeds.request_speed(2.0)
            assert device.speed_x == 4.0
            raise RuntimeError("evaluation body failed")

    assert device.speed_x == 2.0
    assert [meta.speed_x for meta in restarted] == [2.0]
    assert collection._paused_envs == set()
    assert collection._evaluation_envs == set()
    snapshot = speeds.snapshot()
    assert snapshot.active_boundaries == 1
    assert snapshot.pending_devices == 0
    assert snapshot.requests == snapshot.applications == 1
    assert snapshot.certified_reboots == 2
    assert snapshot.failures == 0


def test_evaluation_lease_cancellation_ends_provenance_without_actor_restart() -> None:
    token = CancellationToken()
    collection, device, speeds, restarted = _evaluation_collection(
        cancellation=token,
    )

    with collection.lease_evaluation_device():
        assert device.speed_x == 4.0
        token.cancel()

    assert restarted == []
    assert collection._paused_envs == set()
    assert collection._evaluation_envs == set()
    snapshot = speeds.snapshot()
    assert snapshot.active_boundaries == 0
    assert snapshot.pending_devices == 1
    assert snapshot.transitioning_devices == 0
    assert snapshot.failures == 0
