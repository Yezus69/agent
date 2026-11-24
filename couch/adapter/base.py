import math
from dataclasses import dataclass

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


RING = sorted((math.atan2(j, i), 5 * (j + 2) + i + 2) for i in range(-2, 3) for j in range(-2, 3) if max(abs(i), abs(j)) == 2)
FINE = [RING[k][0] + ((RING[(k + 1) % 16][0] - RING[k][0]) % (2 * math.pi)) / 2 for k in range(16)]
BETWEEN = [(RING[k][1], RING[(k + 1) % 16][1]) for k in range(16)]
CELLS = 25 + len(FINE)


def stick_dir(cell: int) -> tuple[float, float, int]:
    if cell >= 25:
        return math.cos(FINE[cell - 25]), math.sin(FINE[cell - 25]), 2
    i, j = cell % 5 - 2, cell // 5 - 2
    n = math.hypot(i, j) or 1.0
    return i / n, j / n, max(abs(i), abs(j))


def stick_cell(name: str, half: bool = False) -> int:
    return 12 + (2 - half) * (("right" in name) - ("left" in name) + 5 * (("up" in name) - ("down" in name)))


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
