"""Sealed V5 telemetry records and boundary masking facts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import math
import struct
from typing import Any

from sm64rl.v5.contracts import (
    TELEMETRY_FIELDS,
    V5ContractError,
    require_exact_fields,
)


DECLARED_TELEMETRY_CONSUMERS = frozenset(
    {
        "training_boundary_masker",
        "hindsight_relabeler",
        "prefix_replay_verifier",
        "probe_scorer",
        "eval_harness",
    }
)

TELEMV1_SIZE = 24
TELEMV1_FLAG_PAUSED = 1 << 0
TELEMV1_FLAG_DEATH_ANIM = 1 << 1
TELEMV1_FLAG_MARIO_HOLDS_BOSS = 1 << 2
TELEMV1_FLAG_GAME_COMPLETE = 1 << 3
TELEMV1_KNOWN_FLAGS = (
    TELEMV1_FLAG_PAUSED
    | TELEMV1_FLAG_DEATH_ANIM
    | TELEMV1_FLAG_MARIO_HOLDS_BOSS
    | TELEMV1_FLAG_GAME_COMPLETE
)
_TELEMV1 = struct.Struct("<IhhBBhfff")
assert _TELEMV1.size == TELEMV1_SIZE
_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1


def _strict_bool(value: object, *, path: str) -> bool:
    if not isinstance(value, bool):
        raise V5ContractError(f"{path} must be a boolean")
    return value


def _floor_i32(value: float, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, float):
        raise V5ContractError(f"{path} must be an f32 value")
    if not math.isfinite(value):
        raise V5ContractError(f"{path} must be finite")
    quantized = math.floor(value)
    if not _I32_MIN <= quantized <= _I32_MAX:
        raise V5ContractError(f"{path} is outside the signed i32 range")
    return quantized


@dataclass(frozen=True, slots=True)
class NativeTelemetryV1:
    """One validated native ``TELEMv1`` payload before field projection."""

    native_frame_idx: int
    level_id: int
    area_id: int
    flags: int
    star_count: int
    mario_x: float
    mario_y: float
    mario_z: float
    mario_xyz_quantized: tuple[int, int, int]

    def __post_init__(self) -> None:
        if type(self.native_frame_idx) is not int or not (
            0 <= self.native_frame_idx <= (1 << 32) - 1
        ):
            raise V5ContractError("TELEMv1 native_frame_idx must fit unsigned u32")
        for name, value in (
            ("level_id", self.level_id),
            ("area_id", self.area_id),
            ("star_count", self.star_count),
        ):
            if type(value) is not int or not -(1 << 15) <= value < (1 << 15):
                raise V5ContractError(f"TELEMv1 {name} must fit signed i16")
        if type(self.flags) is not int or not 0 <= self.flags <= 0xFF:
            raise V5ContractError("TELEMv1 flags must fit unsigned u8")
        if self.flags & ~TELEMV1_KNOWN_FLAGS:
            raise V5ContractError("TELEMv1 flags contain unknown bits")
        expected_quantized = (
            _floor_i32(self.mario_x, path="TELEMv1 mario_x"),
            _floor_i32(self.mario_y, path="TELEMv1 mario_y"),
            _floor_i32(self.mario_z, path="TELEMv1 mario_z"),
        )
        if (
            type(self.mario_xyz_quantized) is not tuple
            or len(self.mario_xyz_quantized) != 3
            or any(
                type(value) is not int or not _I32_MIN <= value <= _I32_MAX
                for value in self.mario_xyz_quantized
            )
        ):
            raise V5ContractError(
                "TELEMv1 mario_xyz_quantized must be an i32 xyz tuple"
            )
        if self.mario_xyz_quantized != expected_quantized:
            raise V5ContractError(
                "TELEMv1 mario_xyz_quantized must equal floor(xyz) as i32"
            )

    @property
    def is_paused(self) -> bool:
        return bool(self.flags & TELEMV1_FLAG_PAUSED)

    @property
    def is_death_anim(self) -> bool:
        return bool(self.flags & TELEMV1_FLAG_DEATH_ANIM)

    @property
    def mario_holds_boss(self) -> bool:
        return bool(self.flags & TELEMV1_FLAG_MARIO_HOLDS_BOSS)

    @property
    def game_complete(self) -> bool:
        return bool(self.flags & TELEMV1_FLAG_GAME_COMPLETE)

    def telemetry_record(self) -> "TelemetryRecord":
        return TelemetryRecord(
            frame=self.native_frame_idx,
            level_id=self.level_id,
            area_id=self.area_id,
            is_paused=self.is_paused,
            is_death_anim=self.is_death_anim,
            mario_xyz_quantized=self.mario_xyz_quantized,
        )


def parse_telem_v1(payload: object) -> NativeTelemetryV1:
    """Parse the exact 24-byte little-endian native telemetry wire."""

    if not isinstance(payload, bytes):
        raise V5ContractError("TELEMv1 payload must be opaque bytes")
    if len(payload) != TELEMV1_SIZE:
        raise V5ContractError(
            f"TELEMv1 payload must be exactly {TELEMV1_SIZE} bytes"
        )
    (
        native_frame_idx,
        level_id,
        area_id,
        flags,
        reserved,
        star_count,
        mario_x,
        mario_y,
        mario_z,
    ) = _TELEMV1.unpack(payload)
    if reserved != 0:
        raise V5ContractError("TELEMv1 reserved byte must be zero")
    if flags & ~TELEMV1_KNOWN_FLAGS:
        raise V5ContractError("TELEMv1 flags contain unknown bits")
    quantized = (
        _floor_i32(mario_x, path="TELEMv1 mario_x"),
        _floor_i32(mario_y, path="TELEMv1 mario_y"),
        _floor_i32(mario_z, path="TELEMv1 mario_z"),
    )
    return NativeTelemetryV1(
        native_frame_idx=native_frame_idx,
        level_id=level_id,
        area_id=area_id,
        flags=flags,
        star_count=star_count,
        mario_x=mario_x,
        mario_y=mario_y,
        mario_z=mario_z,
        mario_xyz_quantized=quantized,
    )


@dataclass(frozen=True, slots=True)
class TelemetryRecord:
    """The exact six-field harness telemetry declaration.

    ``mario_xyz_quantized`` contains the Appendix A1 per-axis
    ``floor(f32) -> i32`` values at one game unit. The declaration keeps the
    value typed as ``object`` because boundary consumers treat it as opaque.
    """

    frame: object
    level_id: object
    area_id: object
    is_paused: bool
    is_death_anim: bool
    mario_xyz_quantized: object

    def __post_init__(self) -> None:
        _strict_bool(self.is_paused, path="telemetry.is_paused")
        _strict_bool(self.is_death_anim, path="telemetry.is_death_anim")
        if self.mario_xyz_quantized is None:
            raise V5ContractError(
                "telemetry.mario_xyz_quantized must be supplied explicitly"
            )

    @classmethod
    def from_mapping(cls, value: object) -> "TelemetryRecord":
        record = require_exact_fields(
            value,
            fields=TELEMETRY_FIELDS,
            path="telemetry",
        )
        return cls(
            frame=record["frame"],
            level_id=record["level_id"],
            area_id=record["area_id"],
            is_paused=_strict_bool(
                record["is_paused"], path="telemetry.is_paused"
            ),
            is_death_anim=_strict_bool(
                record["is_death_anim"], path="telemetry.is_death_anim"
            ),
            mario_xyz_quantized=record["mario_xyz_quantized"],
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "frame": self.frame,
            "level_id": self.level_id,
            "area_id": self.area_id,
            "is_paused": self.is_paused,
            "is_death_anim": self.is_death_anim,
            "mario_xyz_quantized": self.mario_xyz_quantized,
        }


def require_declared_consumer(consumer: object) -> str:
    """Fail closed for every telemetry consumer not declared by the spec."""

    if consumer not in DECLARED_TELEMETRY_CONSUMERS:
        raise PermissionError(f"undeclared telemetry consumer: {consumer!r}")
    return str(consumer)


class BoundaryReason(str, Enum):
    DEATH_RISING = "death_rising"
    NON_DEATH_LEVEL_CHANGE = "non_death_level_change"


@dataclass(frozen=True, slots=True)
class BoundaryEvent:
    frame: object
    reason: BoundaryReason


@dataclass(slots=True)
class BoundaryDetector:
    """Detect daemon notification edges, not B1 interval validity.

    ``BoundaryReason`` events are NOT the B1 interval-validity predicate.
    Hindsight and temporal-distance consumers must use ``BoundaryMask`` to
    apply the pinned adjacent-transition predicate.  One detector tracks one
    ordered telemetry stream; transport and multiplexing are outside this
    module.
    """

    _previous: TelemetryRecord | None = None

    def observe(
        self,
        value: TelemetryRecord | Mapping[str, Any],
    ) -> BoundaryEvent | None:
        current = (
            value
            if isinstance(value, TelemetryRecord)
            else TelemetryRecord.from_mapping(value)
        )
        previous = self._previous
        self._previous = current
        if previous is None:
            return None
        if not previous.is_death_anim and current.is_death_anim:
            return BoundaryEvent(current.frame, BoundaryReason.DEATH_RISING)
        if (
            previous.level_id != current.level_id
            and not previous.is_death_anim
            and not current.is_death_anim
        ):
            return BoundaryEvent(
                current.frame,
                BoundaryReason.NON_DEATH_LEVEL_CHANGE,
            )
        return None


__all__ = [
    "BoundaryDetector",
    "BoundaryEvent",
    "BoundaryReason",
    "DECLARED_TELEMETRY_CONSUMERS",
    "NativeTelemetryV1",
    "TELEMV1_FLAG_DEATH_ANIM",
    "TELEMV1_FLAG_GAME_COMPLETE",
    "TELEMV1_FLAG_MARIO_HOLDS_BOSS",
    "TELEMV1_FLAG_PAUSED",
    "TELEMV1_KNOWN_FLAGS",
    "TELEMV1_SIZE",
    "TelemetryRecord",
    "parse_telem_v1",
    "require_declared_consumer",
]
