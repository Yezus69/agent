"""Episode-boundary emulator speed transitions with provenance checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from threading import RLock
import time

from autodidact.contracts import EpisodeMeta
from autodidact.device import EpisodeAbortedError

from .boot import BootReplayCancelled
from .seeding import RuntimeSeedStartController


class SpeedTransitionError(RuntimeError):
    """Base class for invalid or failed boundary speed transitions."""


class ActiveSpeedBoundaryError(SpeedTransitionError):
    """A speed transition was attempted while an episode/session was active."""


class SpeedProvenanceError(SpeedTransitionError):
    """Device speed and immutable episode provenance disagree."""


@dataclass(frozen=True, slots=True)
class SpeedChangeRequest:
    sequence: int
    speed_x: float

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise TypeError("sequence must be an integer")
        if self.sequence <= 0:
            raise ValueError("sequence must be positive")
        _speed(self.speed_x)


@dataclass(frozen=True, slots=True)
class SpeedBoundaryApplication:
    request_sequence: int
    speed_x: float
    changed: bool
    certified_reboot: bool


@dataclass(frozen=True, slots=True)
class ActorEpisodeSpeedLease:
    episode_id: str
    speed_x: float
    request_sequence: int
    _device_key: int = field(repr=False)
    _owner: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class SeedSessionSpeedLease:
    speed_x: float
    request_sequence: int
    _device_key: int = field(repr=False)
    _owner: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class SpeedTransitionSnapshot:
    device_count: int
    active_boundaries: int
    pending_devices: int
    transitioning_devices: int
    requests: int
    applications: int
    certified_reboots: int
    failures: int
    latest_request: SpeedChangeRequest | None
    pending_age_seconds: float | None = None

    def __post_init__(self) -> None:
        fields = {
            "device_count": self.device_count,
            "active_boundaries": self.active_boundaries,
            "pending_devices": self.pending_devices,
            "transitioning_devices": self.transitioning_devices,
            "requests": self.requests,
            "applications": self.applications,
            "certified_reboots": self.certified_reboots,
            "failures": self.failures,
        }
        for name, value in fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.device_count == 0:
            raise ValueError("device_count must be positive")
        for name, value in (
            ("active_boundaries", self.active_boundaries),
            ("pending_devices", self.pending_devices),
            ("transitioning_devices", self.transitioning_devices),
        ):
            if value > self.device_count:
                raise ValueError(f"{name} cannot exceed device_count")
        if self.active_boundaries + self.transitioning_devices > self.device_count:
            raise ValueError(
                "active_boundaries plus transitioning_devices cannot exceed device_count"
            )
        if self.requests == 0:
            if self.latest_request is not None:
                raise ValueError("latest_request requires at least one request")
        elif (
            type(self.latest_request) is not SpeedChangeRequest
            or self.latest_request.sequence != self.requests
        ):
            raise ValueError("latest_request must identify the latest request sequence")
        if self.applications > self.requests * self.device_count:
            raise ValueError("applications exceed the per-request device maximum")
        if self.pending_age_seconds is not None:
            if (
                isinstance(self.pending_age_seconds, bool)
                or not isinstance(self.pending_age_seconds, (int, float))
                or not math.isfinite(float(self.pending_age_seconds))
                or float(self.pending_age_seconds) < 0.0
            ):
                raise ValueError("pending_age_seconds must be finite and nonnegative")
            if self.pending_devices == 0:
                raise ValueError(
                    "pending_age_seconds requires at least one pending device"
                )


@dataclass(slots=True)
class _DeviceState:
    device: object
    applied_speed_x: float
    applied_request_sequence: int = 0
    active_lease: object | None = None
    transitioning: bool = False
    pending_started_monotonic: float | None = None
    evaluation_restore_speed_x: float | None = None
    evaluation_restore_request_sequence: int | None = None


class _BoundarySpeedCoordinator:
    def __init__(self, devices: tuple[object, ...]) -> None:
        selected = tuple(devices)
        if not selected:
            raise ValueError("at least one speed-controlled device is required")
        if len({id(device) for device in selected}) != len(selected):
            raise ValueError("speed-controlled devices must be unique objects")
        states: dict[int, _DeviceState] = {}
        for device in selected:
            _require_speed_device(device)
            states[id(device)] = _DeviceState(
                device=device,
                applied_speed_x=_device_speed(device),
            )
        self._states = states
        self._lock = RLock()
        self._owner = object()
        self._latest_request: SpeedChangeRequest | None = None
        self._request_sequence = 0
        self._applications = 0
        self._certified_reboots = 0
        self._failures = 0

    def request_speed(self, speed_x: float) -> SpeedChangeRequest:
        """Record a fleet target without mutating any active device."""

        selected = _speed(speed_x)
        with self._lock:
            requested_at = time.monotonic()
            previous_request = self._latest_request
            prepared: list[tuple[_DeviceState, float, bool]] = []
            for state in self._states.values():
                was_pending = state.evaluation_restore_speed_x is not None or (
                    previous_request is not None
                    and state.applied_request_sequence < previous_request.sequence
                )
                prepared.append(
                    (state, self._validated_actual_locked(state), was_pending)
                )
            self._request_sequence += 1
            request = SpeedChangeRequest(self._request_sequence, selected)
            self._latest_request = request
            for state, actual, was_pending in prepared:
                if (
                    actual == selected
                    and not state.transitioning
                    and state.evaluation_restore_speed_x is None
                ):
                    state.applied_request_sequence = request.sequence
                    state.pending_started_monotonic = None
                elif not was_pending or state.pending_started_monotonic is None:
                    state.pending_started_monotonic = requested_at
            return request

    def applied_speed_x(self, device: object) -> float:
        """Return the verified speed to write into a new EpisodeMeta."""

        with self._lock:
            state = self._state_locked(device)
            if state.transitioning:
                raise ActiveSpeedBoundaryError("device speed transition is active")
            return self._validated_actual_locked(state)

    def has_pending(self, device: object) -> bool:
        with self._lock:
            return self._pending_locked(self._state_locked(device))

    def pending_devices(self) -> tuple[object, ...]:
        with self._lock:
            return tuple(
                state.device
                for state in self._states.values()
                if self._pending_locked(state)
            )

    def snapshot(self) -> SpeedTransitionSnapshot:
        with self._lock:
            pending_states = tuple(
                state for state in self._states.values() if self._pending_locked(state)
            )
            pending_devices = len(pending_states)
            now = time.monotonic()
            pending_origins: list[float] = []
            for state in pending_states:
                origin = state.pending_started_monotonic
                if origin is None:
                    raise SpeedProvenanceError(
                        "pending speed transition lacks its monotonic origin"
                    )
                pending_origins.append(origin)
            pending_age_seconds = (
                None
                if not pending_origins
                else max(max(0.0, now - origin) for origin in pending_origins)
            )
            return SpeedTransitionSnapshot(
                device_count=len(self._states),
                active_boundaries=sum(
                    int(state.active_lease is not None)
                    for state in self._states.values()
                ),
                pending_devices=pending_devices,
                transitioning_devices=sum(
                    int(state.transitioning) for state in self._states.values()
                ),
                requests=self._request_sequence,
                applications=self._applications,
                certified_reboots=self._certified_reboots,
                failures=self._failures,
                latest_request=self._latest_request,
                pending_age_seconds=pending_age_seconds,
            )

    def _state_locked(self, device: object) -> _DeviceState:
        try:
            state = self._states[id(device)]
        except KeyError:
            raise KeyError("device is not owned by this speed coordinator") from None
        if state.device is not device:
            raise KeyError("device identity was reused by a foreign object")
        return state

    def _validated_actual_locked(self, state: _DeviceState) -> float:
        actual = _device_speed(state.device)
        if actual != state.applied_speed_x:
            raise SpeedProvenanceError(
                "device speed changed outside an episode/session boundary"
            )
        return actual

    def _pending_locked(self, state: _DeviceState) -> bool:
        request = self._latest_request
        return state.evaluation_restore_speed_x is not None or (
            request is not None and state.applied_request_sequence < request.sequence
        )

    def _apply_pending_locked(
        self,
        state: _DeviceState,
        *,
        certified_reboot: bool,
    ) -> SpeedBoundaryApplication:
        self._validated_actual_locked(state)
        request = self._latest_request
        if request is None or state.applied_request_sequence >= request.sequence:
            if state.evaluation_restore_speed_x is None:
                state.pending_started_monotonic = None
            return SpeedBoundaryApplication(
                request_sequence=state.applied_request_sequence,
                speed_x=state.applied_speed_x,
                changed=False,
                certified_reboot=certified_reboot,
            )
        previous = state.applied_speed_x
        try:
            state.device.set_speed(request.speed_x)  # type: ignore[attr-defined]
            actual = _device_speed(state.device)
            if actual != request.speed_x:
                raise SpeedProvenanceError(
                    "device did not report the requested boundary speed"
                )
        except BaseException:
            self._failures += 1
            raise
        state.applied_speed_x = actual
        state.applied_request_sequence = request.sequence
        if state.evaluation_restore_speed_x is None:
            state.pending_started_monotonic = None
        self._applications += 1
        return SpeedBoundaryApplication(
            request_sequence=request.sequence,
            speed_x=actual,
            changed=actual != previous,
            certified_reboot=certified_reboot,
        )


class ActorEpisodeSpeedCoordinator(_BoundarySpeedCoordinator):
    """Apply actor speed changes only after ending and certified-rebooting."""

    def begin_episode(
        self,
        device: object,
        episode_meta: EpisodeMeta,
    ) -> ActorEpisodeSpeedLease:
        if type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        with self._lock:
            state = self._state_locked(device)
            if state.active_lease is not None or state.transitioning:
                raise ActiveSpeedBoundaryError("actor device already has a boundary")
            if self._pending_locked(state):
                raise ActiveSpeedBoundaryError(
                    "pending actor speed requires a certified reboot boundary"
                )
            actual = self._validated_actual_locked(state)
            if episode_meta.speed_x != actual:
                raise SpeedProvenanceError(
                    "actor EpisodeMeta speed_x is not the applied device speed"
                )
            lease = ActorEpisodeSpeedLease(
                episode_id=episode_meta.episode_id,
                speed_x=actual,
                request_sequence=state.applied_request_sequence,
                _device_key=id(device),
                _owner=self._owner,
            )
            state.active_lease = lease
            return lease

    def begin_evaluation_episode(
        self,
        device: object,
        episode_meta: EpisodeMeta,
    ) -> ActorEpisodeSpeedLease:
        """Apply one temporary evaluation speed at an idle episode boundary.

        The pre-evaluation fleet speed and request sequence remain durable
        process state until a later certified reboot.  A fleet request that
        arrives while evaluation is active supersedes that saved target, but
        is still applied only at the certified actor-restart boundary.
        """

        if type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        if episode_meta.source != "eval":
            raise SpeedProvenanceError(
                "evaluation speed boundary requires source='eval' provenance"
            )
        selected = _speed(episode_meta.speed_x)
        with self._lock:
            state = self._state_locked(device)
            if state.active_lease is not None or state.transitioning:
                raise ActiveSpeedBoundaryError("actor device already has a boundary")
            if state.evaluation_restore_speed_x is not None:
                raise ActiveSpeedBoundaryError(
                    "pending evaluation restore requires a certified reboot boundary"
                )
            was_pending = self._pending_locked(state)
            evaluation_started = time.monotonic()
            previous = self._validated_actual_locked(state)
            previous_sequence = state.applied_request_sequence
            state.transitioning = True
            try:
                if previous != selected:
                    state.device.set_speed(selected)  # type: ignore[attr-defined]
                actual = _device_speed(state.device)
                if actual != selected:
                    raise SpeedProvenanceError(
                        "device did not report the evaluation boundary speed"
                    )
            except BaseException:
                self._failures += 1
                raise
            finally:
                state.transitioning = False
            lease = ActorEpisodeSpeedLease(
                episode_id=episode_meta.episode_id,
                speed_x=actual,
                request_sequence=previous_sequence,
                _device_key=id(device),
                _owner=self._owner,
            )
            state.applied_speed_x = actual
            state.evaluation_restore_speed_x = previous
            state.evaluation_restore_request_sequence = previous_sequence
            if not was_pending or state.pending_started_monotonic is None:
                state.pending_started_monotonic = evaluation_started
            state.active_lease = lease
            return lease

    def end_episode(self, lease: ActorEpisodeSpeedLease) -> None:
        if type(lease) is not ActorEpisodeSpeedLease or lease._owner is not self._owner:
            raise TypeError("actor speed lease was not issued by this coordinator")
        with self._lock:
            state = self._states.get(lease._device_key)
            if state is None or state.active_lease is not lease:
                raise ActiveSpeedBoundaryError("actor speed lease is not active")
            if state.evaluation_restore_speed_x is not None:
                raise ActiveSpeedBoundaryError(
                    "evaluation speed lease requires end_evaluation_episode"
                )
            if _device_speed(state.device) != lease.speed_x:
                raise SpeedProvenanceError("device speed changed inside actor episode")
            state.active_lease = None

    def end_evaluation_episode(self, lease: ActorEpisodeSpeedLease) -> None:
        """End evaluation while retaining its restore for certified reboot."""

        if type(lease) is not ActorEpisodeSpeedLease or lease._owner is not self._owner:
            raise TypeError("actor speed lease was not issued by this coordinator")
        with self._lock:
            state = self._states.get(lease._device_key)
            if state is None or state.active_lease is not lease:
                raise ActiveSpeedBoundaryError("actor speed lease is not active")
            if state.evaluation_restore_speed_x is None:
                raise ActiveSpeedBoundaryError("actor speed lease is not an evaluation")
            if _device_speed(state.device) != lease.speed_x:
                raise SpeedProvenanceError(
                    "device speed changed inside evaluation episode"
                )
            state.active_lease = None

    def _complete_evaluation_restore_locked(
        self,
        state: _DeviceState,
    ) -> SpeedBoundaryApplication:
        previous = self._validated_actual_locked(state)
        restore_speed = state.evaluation_restore_speed_x
        restore_sequence = state.evaluation_restore_request_sequence
        if restore_speed is None or restore_sequence is None:
            raise SpeedProvenanceError("evaluation speed restore state is incomplete")
        latest = self._latest_request
        applies_request = latest is not None and latest.sequence > restore_sequence
        target = latest.speed_x if applies_request else restore_speed
        target_sequence = latest.sequence if applies_request else restore_sequence
        try:
            if previous != target:
                state.device.set_speed(target)  # type: ignore[attr-defined]
            actual = _device_speed(state.device)
            if actual != target:
                raise SpeedProvenanceError(
                    "device did not report the post-evaluation boundary speed"
                )
        except BaseException:
            self._failures += 1
            raise
        state.applied_speed_x = actual
        state.applied_request_sequence = target_sequence
        state.evaluation_restore_speed_x = None
        state.evaluation_restore_request_sequence = None
        state.pending_started_monotonic = None
        if applies_request:
            self._applications += 1
        return SpeedBoundaryApplication(
            request_sequence=target_sequence,
            speed_x=actual,
            changed=actual != previous,
            certified_reboot=True,
        )

    def certified_reboot_boundary(
        self,
        device: object,
        starts: RuntimeSeedStartController,
    ) -> SpeedBoundaryApplication:
        """Certified-reboot an idle actor, then apply its latest speed request."""

        if not isinstance(starts, RuntimeSeedStartController):
            raise TypeError("starts must be RuntimeSeedStartController")
        with self._lock:
            state = self._state_locked(device)
            if state.active_lease is not None or state.transitioning:
                raise ActiveSpeedBoundaryError(
                    "actor episode must end before its certified reboot"
                )
            self._validated_actual_locked(state)
            state.transitioning = True
        try:
            starts.start_from_boot(device)
        except BaseException as error:
            with self._lock:
                state.transitioning = False
                # Cancellation and a native generation abort happen before a
                # speed application.  Shutdown owns the former; the actor's
                # per-device RestartSupervisor owns the latter.  Neither may
                # permanently poison speed provenance health.
                if not isinstance(
                    error,
                    (BootReplayCancelled, EpisodeAbortedError),
                ):
                    self._failures += 1
            raise
        with self._lock:
            try:
                self._certified_reboots += 1
                if state.evaluation_restore_speed_x is not None:
                    return self._complete_evaluation_restore_locked(state)
                return self._apply_pending_locked(
                    state,
                    certified_reboot=True,
                )
            finally:
                state.transitioning = False


class SeedSessionSpeedCoordinator(_BoundarySpeedCoordinator):
    """Let active seed sessions finish, then switch before the next session."""

    def begin_session(self, device: object) -> SeedSessionSpeedLease:
        with self._lock:
            state = self._state_locked(device)
            if state.active_lease is not None or state.transitioning:
                raise ActiveSpeedBoundaryError("seed device already has a boundary")
            state.transitioning = True
            try:
                application = self._apply_pending_locked(
                    state,
                    certified_reboot=False,
                )
            finally:
                state.transitioning = False
            lease = SeedSessionSpeedLease(
                speed_x=application.speed_x,
                request_sequence=application.request_sequence,
                _device_key=id(device),
                _owner=self._owner,
            )
            state.active_lease = lease
            return lease

    def end_session(
        self,
        lease: SeedSessionSpeedLease,
        episode_meta: EpisodeMeta | None = None,
    ) -> None:
        if type(lease) is not SeedSessionSpeedLease or lease._owner is not self._owner:
            raise TypeError("seed speed lease was not issued by this coordinator")
        if episode_meta is not None and type(episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta or None")
        with self._lock:
            state = self._states.get(lease._device_key)
            if state is None or state.active_lease is not lease:
                raise ActiveSpeedBoundaryError("seed speed lease is not active")
            if _device_speed(state.device) != lease.speed_x:
                raise SpeedProvenanceError("device speed changed inside seed session")
            if episode_meta is not None and episode_meta.speed_x != lease.speed_x:
                raise SpeedProvenanceError(
                    "seed EpisodeMeta speed_x is not the applied device speed"
                )
            state.active_lease = None


def _require_speed_device(device: object) -> None:
    _device_speed(device)
    if not callable(getattr(device, "set_speed", None)):
        raise TypeError("device must provide set_speed(speed_x)")


def _device_speed(device: object) -> float:
    try:
        value = getattr(device, "speed_x")
    except AttributeError:
        raise TypeError("device must expose speed_x") from None
    return _speed(value)


def _speed(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError("speed_x must be a finite positive number")
    return float(value)


__all__ = [
    "ActiveSpeedBoundaryError",
    "ActorEpisodeSpeedCoordinator",
    "ActorEpisodeSpeedLease",
    "SeedSessionSpeedCoordinator",
    "SeedSessionSpeedLease",
    "SpeedBoundaryApplication",
    "SpeedChangeRequest",
    "SpeedProvenanceError",
    "SpeedTransitionError",
    "SpeedTransitionSnapshot",
]
