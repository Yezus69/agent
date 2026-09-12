from dataclasses import dataclass
from typing import Protocol

import numpy as np

Factor = tuple[str, str, int]
GAMEPAD: list[Factor] = [("stick_l", "grid", 25), ("stick_r", "grid", 25), ("btn", "tap_hold", 16), ("trig", "tri", 2)]


@dataclass(frozen=True)
class ActionSpec:
    factors: list[Factor]
    names: dict[str, list[str]]


@dataclass(frozen=True)
class Frame:
    frame_id: int
    capture_ns: int
    rgb: np.ndarray


@dataclass(frozen=True)
class Ack:
    command_id: int
    apply_ns: int
    release_ns: int | None


class GameAdapter(Protocol):
    brief: str
    action_spec: ActionSpec
    native_fps: int
    realtime: bool

    def get_frame(self) -> Frame: ...
    def set_pad(self, pad, tap_frames: int = 2) -> int: ...
    def acks(self) -> list[Ack]: ...
    def reset(self) -> None: ...
