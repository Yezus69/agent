"""Human-envelope game-device adapters."""

from .protocol import (
    DeviceError,
    DeviceNotStartedError,
    EpisodeAbortedError,
    GameDevice,
    InvalidSaveSlotError,
    ObservationDesyncError,
    ResetTier,
    UnsupportedResetError,
)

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
