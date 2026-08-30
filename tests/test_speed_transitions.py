from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from autodidact.contracts import EpisodeMeta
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
