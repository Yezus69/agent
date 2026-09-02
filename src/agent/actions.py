"""Factored pad action space shared by every body and game adapter.

Multi-discrete heads: stick(25) A(2) B(2) Z(2) C(5). START is never a
policy action (it opens the pause menu). The stick head is neutral plus
eight directions at three magnitudes, matching the native tables in
``sm64rl.env.actions`` so the body and the emulator agree exactly.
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

HEAD_NAMES = ("stick", "A", "B", "Z", "C")
HEAD_SIZES = (25, 2, 2, 2, 5)
N_HEADS = len(HEAD_SIZES)
ONEHOT_DIM = sum(HEAD_SIZES)
_HEAD_OFFSETS = tuple(int(v) for v in np.cumsum((0,) + HEAD_SIZES[:-1]))

# direction index -> unit (x, y) sign pattern; north is +y
_DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
_STICK_TABLE: list[tuple[int, int]] = [(0, 0)]
for _d in range(8):
    for _m in range(3):
        _sx, _sy = _DIRS[_d]
        if _sx and _sy:
            _mag = STICK_DIAGONAL_COMPONENTS[_m]
        else:
            _mag = STICK_NATIVE_MAGNITUDES[_m]
        _STICK_TABLE.append((_sx * _mag, _sy * _mag))
STICK_TABLE = tuple(_STICK_TABLE)
assert len(STICK_TABLE) == 25


def neutral() -> np.ndarray:
    return np.zeros(N_HEADS, dtype=np.int64)


def to_native(action: np.ndarray) -> tuple[int, int, int]:
    """(stick_x, stick_y, buttons) for one factored action."""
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
    """(n, N_HEADS) ints -> (n, ONEHOT_DIM) float32."""
    actions = np.asarray(actions, dtype=np.int64)
    if actions.ndim == 1:
        actions = actions[None]
    out = np.zeros((actions.shape[0], ONEHOT_DIM), dtype=np.float32)
    rows = np.arange(actions.shape[0])
    for h, off in enumerate(_HEAD_OFFSETS):
        out[rows, off + actions[:, h]] = 1.0
    return out


def describe(action: np.ndarray) -> str:
    stick, a, b, z, c = (int(v) for v in action)
    if stick == 0:
        s = "stick:neutral"
    else:
        d, m = divmod(stick - 1, 3)
        s = f"stick:{('E','NE','N','NW','W','SW','S','SE')[d]}{('-','+','++')[m]}"
    parts = [s]
    if a:
        parts.append("A")
    if b:
        parts.append("B")
    if z:
        parts.append("Z")
    if c:
        parts.append(("", "C<", "C>", "C^", "Cv")[c])
    return " ".join(parts)


__all__ = [
    "HEAD_NAMES", "HEAD_SIZES", "N_HEADS", "ONEHOT_DIM", "STICK_TABLE",
    "neutral", "to_native", "onehot", "describe",
]
