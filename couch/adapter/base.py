import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

STICK = {
    "center": 12,
    "forward": 22,
    "back": 2,
    "left": 10,
    "right": 14,
    "forward_left": 20,
    "forward_right": 24,
    "back_left": 0,
    "back_right": 4,
    "half_forward": 17,
    "half_back": 7,
    "half_left": 11,
    "half_right": 13,
    "half_forward_left": 16,
    "half_forward_right": 18,
    "half_back_left": 6,
    "half_back_right": 8,
}


def stick_dir(cell: int) -> tuple[float, float, int]:
    i, j = cell % 5 - 2, cell // 5 - 2
    n = math.hypot(i, j) or 1.0
    return i / n, j / n, max(abs(i), abs(j))


@dataclass(frozen=True)
class ActionSpec:
    factors: list[tuple[str, str, int]]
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


@dataclass(frozen=True)
class ControlHints:
    pause_controls: list[str] = field(default_factory=list)
    confirm_control: str | None = None
    camera_controls: list[str] = field(default_factory=list)


class GameAdapter(Protocol):
    brief: str
    action_spec: ActionSpec
    control_hints: ControlHints
    native_fps: int
    realtime: bool

    def get_frame(self) -> Frame: ...
    def set_pad(self, pad, tap_frames: int = 2) -> int: ...
    def acks(self) -> list[Ack]: ...
    def reset(self) -> None: ...
