"""Public game-device interface and capability vocabulary."""

from __future__ import annotations

from enum import Enum
from types import MappingProxyType
from typing import Mapping, Protocol, runtime_checkable

from autodidact.contracts import Action, Observation


class ResetTier(str, Enum):
    """Reset capability tier from the architecture contract."""

    A = "A"
    B = "B"
    C = "C"


class DeviceError(RuntimeError):
    """Base class for failures at the game-device boundary."""


class DeviceNotStartedError(DeviceError):
    """An operation requires a live device."""


class UnsupportedResetError(DeviceError):
    """The requested reset tier is not supported by this adapter."""


class InvalidSaveSlotError(DeviceError):
    """A save-state slot is unknown to this device."""


class EpisodeAbortedError(DeviceError):
    """The native transition failed and its episode must be discarded."""

    def __init__(self, instance_id: int, generation: int, detail: str) -> None:
        super().__init__(
            f"SM64 instance {instance_id} aborted generation {generation}: {detail}"
        )
        self.instance_id = instance_id
        self.generation = generation
        self.detail = detail


class ObservationDesyncError(DeviceError):
    """Native frame metadata did not advance in lockstep with the frame."""


def immutable_manifest(**values: object) -> Mapping[str, object]:
    """Return a shallow immutable capability manifest."""

    return MappingProxyType(dict(values))


@runtime_checkable
class GameDevice(Protocol):
    """The complete adapter surface shared by every supported game."""

    def read(self) -> Observation: ...

    def write(self, action: Action) -> None: ...

    def reset(self, tier: ResetTier | str, slot: str | None = None) -> None: ...

    def set_speed(self, speed_x: float) -> None: ...

    def save_state(self) -> str: ...

    def caps(self) -> Mapping[str, object]: ...


__all__ = [
    "DeviceError",
    "DeviceNotStartedError",
    "EpisodeAbortedError",
    "GameDevice",
    "InvalidSaveSlotError",
    "ObservationDesyncError",
    "ResetTier",
    "UnsupportedResetError",
]
