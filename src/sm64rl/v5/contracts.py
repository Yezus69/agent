"""Boundary contracts retained by the inherited SM64 substrate.

These assertions protect concrete observation and telemetry interfaces.  They do
not define or privilege the learning architecture.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


CAPTURE_SHAPE = (240, 320, 3)
CAPTURE_DTYPE = np.dtype(np.uint8)
ACTOR_OBSERVATION_KEYS = (
    "pixels",
    "recurrent_state",
    "goal",
    "own_last_action",
)
TELEMETRY_FIELDS = (
    "frame",
    "level_id",
    "area_id",
    "is_paused",
    "is_death_anim",
    "mario_xyz_quantized",
)
JUDGE_EVENT_FIELDS = (
    "frame",
    "boot_lineage_id",
    "event",
    "value",
    "level_id",
    "config_hash",
    "ruler_version",
    "schema_version",
    "replayed",
)


class V5ContractError(ValueError):
    """Raised when an inherited module-boundary assertion fails."""


def require_exact_fields(
    value: object,
    *,
    fields: Sequence[str],
    path: str,
) -> Mapping[str, Any]:
    """Return a mapping only when its keys exactly equal ``fields``."""

    if not isinstance(value, Mapping):
        raise V5ContractError(f"{path} must be a mapping")
    expected = set(fields)
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise V5ContractError(
            f"{path} fields differ: missing={missing}, extra={extra}"
        )
    return value


def assert_capture_rgb(value: object) -> np.ndarray:
    """Assert the pinned native capture contract without coercing the input."""

    if not isinstance(value, np.ndarray):
        raise V5ContractError("capture must be a numpy.ndarray")
    if value.shape != CAPTURE_SHAPE:
        raise V5ContractError(
            f"capture shape must be {CAPTURE_SHAPE}, got {value.shape}"
        )
    if value.dtype != CAPTURE_DTYPE:
        raise V5ContractError(
            f"capture dtype must be {CAPTURE_DTYPE}, got {value.dtype}"
        )
    return value


def validate_actor_observation(value: object) -> Mapping[str, Any]:
    """Validate the complete actor observation surface.

    Judge and harness telemetry cannot be smuggled in as extra top-level
    fields because the key set is exact.
    """

    observation = require_exact_fields(
        value,
        fields=ACTOR_OBSERVATION_KEYS,
        path="actor observation",
    )
    assert_capture_rgb(observation["pixels"])
    return observation


@dataclass(frozen=True, slots=True)
class ActorObservation:
    """Typed constructor for the exact four-key actor observation."""

    pixels: np.ndarray
    recurrent_state: object
    goal: object
    own_last_action: object

    def __post_init__(self) -> None:
        assert_capture_rgb(self.pixels)

    def as_dict(self) -> dict[str, object]:
        result = {
            "pixels": self.pixels,
            "recurrent_state": self.recurrent_state,
            "goal": self.goal,
            "own_last_action": self.own_last_action,
        }
        validate_actor_observation(result)
        return result


__all__ = [
    "ACTOR_OBSERVATION_KEYS",
    "ActorObservation",
    "CAPTURE_DTYPE",
    "CAPTURE_SHAPE",
    "JUDGE_EVENT_FIELDS",
    "TELEMETRY_FIELDS",
    "V5ContractError",
    "assert_capture_rgb",
    "require_exact_fields",
    "validate_actor_observation",
]
