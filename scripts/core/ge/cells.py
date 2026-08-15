"""Pixel-only cell identity for the archive explorer.

A cell is a coarse visual bucket: downscale the native frame, quantize,
hash. Two frames in one bucket are "the same place, near enough". This
is the classic downscaled-frame cell of Go-Explore, and it is GENERAL:
nothing here knows what game the pixels came from.

The agent's archive and selection logic consume ONLY these keys - no
game state. Granularity is fixed at construction and stored beside the
archive, because changing it mid-run silently orphans every cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CellParams:
    width: int = 16      # downscaled grid width
    height: int = 12     # downscaled grid height
    levels: int = 8      # gray quantization levels

    def meta(self) -> dict:
        return {"width": self.width, "height": self.height,
                "levels": self.levels}


def _pool(gray: np.ndarray, height: int, width: int) -> np.ndarray:
    """Mean-pool a [H, W] array onto [height, width] without interpolation."""

    h, w = gray.shape
    bh, bw = h // height, w // width
    trimmed = gray[:bh * height, :bw * width]
    return trimmed.reshape(height, bh, width, bw).mean(axis=(1, 3))


def cell_key(frame: np.ndarray, params: CellParams) -> bytes:
    """[H, W, 3] uint8 -> a small bytes key."""

    gray = frame.astype(np.float32).mean(axis=2)
    pooled = _pool(gray, params.height, params.width)
    step = 256.0 / params.levels
    quantized = np.clip(pooled / step, 0, params.levels - 1).astype(np.uint8)
    return quantized.tobytes()
