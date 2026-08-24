"""Decode and validate the native bridge's fixed telemetry record."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from sm64rl.env.contracts import ContractError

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


def _floor_i32(value: float, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, float):
        raise ContractError(f"{path} must be an f32 value")
    if not math.isfinite(value):
        raise ContractError(f"{path} must be finite")
    quantized = math.floor(value)
    if not _I32_MIN <= quantized <= _I32_MAX:
        raise ContractError(f"{path} is outside the signed i32 range")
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
            raise ContractError("TELEMv1 native_frame_idx must fit unsigned u32")
        for name, value in (
            ("level_id", self.level_id),
            ("area_id", self.area_id),
            ("star_count", self.star_count),
        ):
            if type(value) is not int or not -(1 << 15) <= value < (1 << 15):
                raise ContractError(f"TELEMv1 {name} must fit signed i16")
        if type(self.flags) is not int or not 0 <= self.flags <= 0xFF:
            raise ContractError("TELEMv1 flags must fit unsigned u8")
        if self.flags & ~TELEMV1_KNOWN_FLAGS:
            raise ContractError("TELEMv1 flags contain unknown bits")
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
            raise ContractError(
                "TELEMv1 mario_xyz_quantized must be an i32 xyz tuple"
            )
        if self.mario_xyz_quantized != expected_quantized:
            raise ContractError(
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


def parse_telem_v1(payload: object) -> NativeTelemetryV1:
    """Parse the exact 24-byte little-endian native telemetry wire."""

    if not isinstance(payload, bytes):
        raise ContractError("TELEMv1 payload must be opaque bytes")
    if len(payload) != TELEMV1_SIZE:
        raise ContractError(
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
        raise ContractError("TELEMv1 reserved byte must be zero")
    if flags & ~TELEMV1_KNOWN_FLAGS:
        raise ContractError("TELEMv1 flags contain unknown bits")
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


__all__ = [
    "NativeTelemetryV1",
    "TELEMV1_FLAG_DEATH_ANIM",
    "TELEMV1_FLAG_GAME_COMPLETE",
    "TELEMV1_FLAG_MARIO_HOLDS_BOSS",
    "TELEMV1_FLAG_PAUSED",
    "TELEMV1_KNOWN_FLAGS",
    "TELEMV1_SIZE",
    "parse_telem_v1",
]
