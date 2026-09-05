"""The N64 pad as an ActionSpace, plus the native mapping the SM64 adapter uses.

Multi-discrete heads: stick(25) A(2) B(2) Z(2) C(5). START is never a
policy action (it opens the pause menu). The stick head is neutral plus
eight directions at three magnitudes, matching the native tables in
``sm64rl.env.actions`` so the body and the emulator agree exactly.

Module-level constants remain for the SM64 adapter and older callers;
game-agnostic code should take the ActionSpace from the GameSpec.
"""

from __future__ import annotations

import numpy as np

from sm64rl.env.actions import (
    A_BUTTON,
    B_BUTTON,
    C_BUTTON_MASKS,
    STICK_DIAGONAL_COMPONENTS,
    STICK_NATIVE_MAGNITUDES,
    Z_TRIG,
)

from agent.gamespec import ActionHead, ActionSpace

_DIR_NAMES = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
_STICK_LABELS = ("neutral",) + tuple(f"{d}{m}" for d in _DIR_NAMES for m in ("-", "+", "++"))

# direction index -> unit (x, y) sign pattern; north is +y
_DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
_STICK_TABLE: list[tuple[int, int]] = [(0, 0)]
for _d in range(8):
    for _m in range(3):
        _sx, _sy = _DIRS[_d]
        _mag = STICK_DIAGONAL_COMPONENTS[_m] if (_sx and _sy) else STICK_NATIVE_MAGNITUDES[_m]
        _STICK_TABLE.append((_sx * _mag, _sy * _mag))
STICK_TABLE = tuple(_STICK_TABLE)
assert len(STICK_TABLE) == 25

N64_ACTIONS = ActionSpace((
    ActionHead("stick", 25, _STICK_LABELS, kind="axis", vectors=STICK_TABLE),
    ActionHead("A", 2, ("", "A")),
    ActionHead("B", 2, ("", "B")),
    ActionHead("Z", 2, ("", "Z")),
    ActionHead("C", 5, ("", "C<", "C>", "C^", "Cv")),        # camera: a button group, tapped, never held
))

HEAD_NAMES = tuple(h.name for h in N64_ACTIONS.heads)
HEAD_SIZES = N64_ACTIONS.sizes
N_HEADS = N64_ACTIONS.n_heads
ONEHOT_DIM = N64_ACTIONS.onehot_dim



def neutral() -> np.ndarray:
    return N64_ACTIONS.neutral()


def to_native(action: np.ndarray) -> tuple[int, int, int]:
    """(stick_x, stick_y, buttons) for one factored N64 action."""
    stick, a, b, z, c = (int(v) for v in action)
    sx, sy = STICK_TABLE[stick]
    buttons = 0
    if a:
        buttons |= A_BUTTON
    if b:
        buttons |= B_BUTTON
    if z:
        buttons |= Z_TRIG
    buttons |= C_BUTTON_MASKS[c]
    return sx, sy, buttons


def onehot(actions: np.ndarray) -> np.ndarray:
    return N64_ACTIONS.onehot(actions)


def describe(action: np.ndarray) -> str:
    return N64_ACTIONS.describe(action)


__all__ = [
    "N64_ACTIONS", "HEAD_NAMES", "HEAD_SIZES", "N_HEADS", "ONEHOT_DIM", "STICK_TABLE",
    "neutral", "to_native", "onehot", "describe",
]
