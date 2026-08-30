"""Deterministic, pixel-only OCR for the SM64 gameplay HUD.

The recognizer is deliberately narrow.  It accepts only the two canonical
RGB observation sizes, decodes the US-port RGBA16 HUD glyphs, and looks at the
fixed coin/star HUD locations used by the bundled native port.  A matching
icon and multiplication sign are part of the decision, so an isolated orange
shape elsewhere in the top of a frame is not treated as a count.

This module does not inspect emulator state.  Construct :class:`Sm64HudOcr`
once and reuse it when reading a stream; construction is the only operation
that reads the checked-in texture assets.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Literal

import numpy as np


_CANONICAL_SHAPES = frozenset({(360, 640, 3), (90, 160, 3)})
SM64_HUD_OCR_IDENTITY = "sm64-us-port-rgba16-template-v1"
_ASSET_SUBDIRECTORY = Path(
    "extern/sm64-port/build/us_pc/textures/segment2"
)
_HEX_BYTE = re.compile(r"0x([0-9a-fA-F]{2})")
_DIGIT_ASSETS = tuple(
    f"segment2.{digit * 0x200:05X}.rgba16.inc.c" for digit in range(10)
)
_SYMBOL_ASSETS = {
    "multiply": "segment2.05600.rgba16.inc.c",
    "coin": "segment2.05800.rgba16.inc.c",
    "star": "segment2.05C00.rgba16.inc.c",
}

# SM64 renders the 16x16 textures through a 15-unit texture rectangle.  The
# PC renderer's exact edge rasterization can vary by one output pixel, so all
# plausible integer sizes are considered.  Coordinates below are the original
# 320x240 HUD coordinates from src/game/hud.c and src/game/print.c.
_HUD_TOP_LOGICAL = 224 - 209
_COIN_ICON_X = 168
_COIN_MULTIPLY_X = 184
_COIN_NUMBER_X = 198
_STAR_RIGHT_MARGIN = 78
_TEXT_ADVANCE = 12

_HIGH_POSITION_RADIUS = 3
_HIGH_MIN_HEADER_SCORE = 0.72
_HIGH_MIN_NUMBER_SCORE = 0.72
_HIGH_MIN_MARGIN = 0.025
_LOW_MIN_HEADER_SCORE = 0.60
_LOW_MIN_NUMBER_SCORE = 0.65
_LOW_MIN_MARGIN = 0.015
_COLOR_RERANK_CANDIDATES = 32

HudField = Literal["star_count", "coin_count"]


class HudOcrAssetError(ValueError):
    """A configured HUD texture asset is absent or malformed."""


@dataclass(frozen=True, slots=True)
class HudCount:
    """One accepted count and its normalized template-match confidence."""

    count: int
    confidence: float

    @property
    def value(self) -> int:
        """Alias useful to callers that model OCR results as scalar values."""

        return self.count


@dataclass(frozen=True, slots=True)
class HudReadout:
    """Independent coin and star readings; either may be undecidable."""

    star_count: HudCount | None
    coin_count: HudCount | None


@dataclass(frozen=True, slots=True)
class _Glyph:
    rgb: np.ndarray
    alpha: np.ndarray
    palette: np.ndarray


@dataclass(frozen=True, slots=True)
class _Alignment:
    size: int
    dx: int
    dy: int
    icon_score: float
    multiply_score: float


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def decode_rgba16_asset(path: str | os.PathLike[str]) -> np.ndarray:
    """Decode one 16x16 C-include asset into read-only uint8 RGBA pixels.

    SM64's RGBA16 format is big-endian RGBA5551.  The conversion intentionally
    mirrors ``SCALE_5_8`` in the bundled PC renderer (integer truncation, not
    bit replication), which makes exact rendered colors useful to the matcher.
    """

    asset_path = Path(path)
    try:
        source = asset_path.read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise HudOcrAssetError(f"cannot read HUD glyph asset {asset_path}") from error
    octets = bytes(int(value, 16) for value in _HEX_BYTE.findall(source))
    if len(octets) != 16 * 16 * 2:
        raise HudOcrAssetError(
            f"HUD glyph asset {asset_path} contains {len(octets)} bytes; expected 512"
        )

    packed_bytes = np.frombuffer(octets, dtype=np.uint8).reshape(16, 16, 2)
    packed = (
        packed_bytes[..., 0].astype(np.uint16) << 8
    ) | packed_bytes[..., 1].astype(np.uint16)
    rgba = np.empty((16, 16, 4), dtype=np.uint8)
    rgba[..., 0] = (((packed >> 11) & 0x1F) * 255 // 31).astype(np.uint8)
    rgba[..., 1] = (((packed >> 6) & 0x1F) * 255 // 31).astype(np.uint8)
    rgba[..., 2] = (((packed >> 1) & 0x1F) * 255 // 31).astype(np.uint8)
    rgba[..., 3] = np.where(packed & 1, 255, 0).astype(np.uint8)
    return _readonly(rgba)


def _glyph_from_rgba(rgba: np.ndarray) -> _Glyph:
    alpha = np.array(rgba[..., 3] != 0, dtype=np.bool_, copy=True)
    if not bool(alpha.any()):
        raise HudOcrAssetError("HUD glyph has no opaque pixels")
    rgb = np.array(rgba[..., :3], dtype=np.uint8, copy=True)
    palette = np.unique(rgb[alpha], axis=0)
    return _Glyph(_readonly(rgb), _readonly(alpha), _readonly(palette))


def _logical_x(logical_x: float, *, width: int, height: int) -> float:
    """Map a widescreen-aware 320x240 HUD x coordinate into the framebuffer."""

    scale = height / 240.0
    return width / 2.0 + (logical_x - 160.0) * scale


def _field_positions(field: HudField, *, width: int, height: int) -> tuple[float, ...]:
    if field == "coin_count":
        logical = (_COIN_ICON_X, _COIN_MULTIPLY_X, _COIN_NUMBER_X)
    else:
        aspect = width / height
        # GFX_DIMENSIONS_RECT_FROM_RIGHT_EDGE applies ceilf before hud.c
        # adds the integer offsets for the x sign and count.
        star_x = math.ceil(160.0 + 120.0 * aspect - _STAR_RIGHT_MARGIN)
        logical = (star_x, star_x + 16.0, star_x + 30.0)
    return tuple(_logical_x(value, width=width, height=height) for value in logical)


def _nearest(array: np.ndarray, size: int) -> np.ndarray:
    indices = np.minimum(np.arange(size, dtype=np.intp) * 16 // size, 15)
    return array[indices[:, None], indices[None, :]]


def _palette_mask(
    pixels: np.ndarray,
    palette: np.ndarray,
    *,
    tolerance: int,
) -> np.ndarray:
    difference = np.abs(
        pixels.astype(np.int16)[..., None, :] - palette.astype(np.int16)
    )
    return np.min(np.max(difference, axis=-1), axis=-1) <= tolerance


def _match_arrays(
    observed: np.ndarray,
    expected_rgb: np.ndarray,
    expected_alpha: np.ndarray,
    *,
    tolerance: int,
) -> float:
    expected_pixels = expected_rgb[expected_alpha].astype(np.int16)
    observed_pixels = observed[expected_alpha].astype(np.int16)
    channel_error = np.max(np.abs(expected_pixels - observed_pixels), axis=-1)
    foreground_score = float(np.mean(channel_error <= tolerance))
    color_score = float(np.mean(np.clip(1.0 - channel_error / 128.0, 0.0, 1.0)))
    return 0.70 * foreground_score + 0.30 * color_score


def _glyph_score(
    frame: np.ndarray,
    glyph: _Glyph,
    *,
    left: int,
    top: int,
    size: int,
    tolerance: int,
) -> float:
    return _scaled_glyph_score(
        frame,
        _nearest(glyph.rgb, size),
        _nearest(glyph.alpha, size),
        left=left,
        top=top,
        tolerance=tolerance,
    )


def _scaled_glyph_score(
    frame: np.ndarray,
    expected_rgb: np.ndarray,
    expected_alpha: np.ndarray,
    *,
    left: int,
    top: int,
    tolerance: int,
) -> float:
    size = expected_alpha.shape[0]
    if left < 0 or top < 0 or left + size > frame.shape[1] or top + size > frame.shape[0]:
        return 0.0
    observed = frame[top : top + size, left : left + size]
    return _match_arrays(
        observed,
        expected_rgb,
        expected_alpha,
        tolerance=tolerance,
    )


def _scaled_glyph_score_grid(
    frame: np.ndarray,
    expected_rgb: np.ndarray,
    expected_alpha: np.ndarray,
    *,
    left: int,
    top: int,
    radius: int,
    tolerance: int,
) -> np.ndarray:
    """Score every integer translation in a small square search window."""

    size = expected_alpha.shape[0]
    first_left = left - radius
    first_top = top - radius
    span = size + 2 * radius
    if (
        first_left < 0
        or first_top < 0
        or first_left + span > frame.shape[1]
        or first_top + span > frame.shape[0]
    ):
        scores = np.empty((2 * radius + 1, 2 * radius + 1), dtype=np.float64)
        for y_index, dy in enumerate(range(-radius, radius + 1)):
            for x_index, dx in enumerate(range(-radius, radius + 1)):
                scores[y_index, x_index] = _scaled_glyph_score(
                    frame,
                    expected_rgb,
                    expected_alpha,
                    left=left + dx,
                    top=top + dy,
                    tolerance=tolerance,
                )
        return scores

    region = frame[
        first_top : first_top + span,
        first_left : first_left + span,
    ]
    windows = np.lib.stride_tricks.sliding_window_view(
        region, (size, size), axis=(0, 1)
    ).transpose(0, 1, 3, 4, 2)
    expected_pixels = expected_rgb[expected_alpha].astype(np.int16)
    observed_pixels = windows[:, :, expected_alpha, :].astype(np.int16)
    error = np.max(np.abs(observed_pixels - expected_pixels), axis=-1)
    foreground_scores = np.mean(error <= tolerance, axis=-1)
    color_scores = np.mean(np.clip(1.0 - error / 128.0, 0.0, 1.0), axis=-1)
    return 0.70 * foreground_scores + 0.30 * color_scores


class Sm64HudOcr:
    """Template recognizer for the US SM64 port's in-game coin/star HUD."""

    identity = SM64_HUD_OCR_IDENTITY

    def __init__(
        self,
        *,
        repo_root: str | os.PathLike[str] | None = None,
        assets_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if repo_root is not None and assets_dir is not None:
            raise ValueError("pass repo_root or assets_dir, not both")
        if assets_dir is None:
            root = (
                Path(repo_root)
                if repo_root is not None
                else Path(__file__).resolve().parents[3]
            )
            asset_root = root / _ASSET_SUBDIRECTORY
        else:
            asset_root = Path(assets_dir)
        if not asset_root.is_dir():
            raise HudOcrAssetError(f"HUD asset directory does not exist: {asset_root}")

        self.asset_dir = asset_root.resolve()
        self._digits = tuple(
            _glyph_from_rgba(decode_rgba16_asset(self.asset_dir / name))
            for name in _DIGIT_ASSETS
        )
        self._symbols = {
            name: _glyph_from_rgba(
                decode_rgba16_asset(self.asset_dir / asset_name)
            )
            for name, asset_name in _SYMBOL_ASSETS.items()
        }
        self._digit_palette = _readonly(
            np.unique(
                np.concatenate([glyph.palette for glyph in self._digits], axis=0),
                axis=0,
            )
        )
        self._sequence_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def read(self, frame: np.ndarray) -> HudReadout:
        """Read both HUD counters independently from one canonical RGB frame."""

        canonical, low_resolution = self._validate_and_normalize(frame)
        return HudReadout(
            star_count=self._read_count(
                canonical, "star_count", low_resolution=low_resolution
            ),
            coin_count=self._read_count(
                canonical, "coin_count", low_resolution=low_resolution
            ),
        )

    def read_count(self, frame: np.ndarray, field: HudField) -> HudCount | None:
        """Read one named counter, returning ``None`` when evidence is weak."""

        if field not in ("star_count", "coin_count"):
            raise ValueError("field must be 'star_count' or 'coin_count'")
        canonical, low_resolution = self._validate_and_normalize(frame)
        return self._read_count(canonical, field, low_resolution=low_resolution)

    @staticmethod
    def _validate_and_normalize(frame: np.ndarray) -> tuple[np.ndarray, bool]:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array")
        if frame.dtype != np.uint8 or frame.shape not in _CANONICAL_SHAPES:
            raise ValueError(
                "frame must be canonical uint8 RGB with shape (360,640,3) "
                "or (90,160,3)"
            )
        if frame.shape == (90, 160, 3):
            return np.repeat(np.repeat(frame, 4, axis=0), 4, axis=1), True
        return frame, False

    def _alignment(
        self,
        frame: np.ndarray,
        field: HudField,
        *,
        low_resolution: bool,
    ) -> _Alignment:
        icon_x, multiply_x, _number_x = _field_positions(
            field, width=frame.shape[1], height=frame.shape[0]
        )
        top = _HUD_TOP_LOGICAL * frame.shape[0] / 240.0
        scale = frame.shape[0] / 240.0
        sizes = range(round(15 * scale) - 1, round(16 * scale) + 2)
        tolerance = 64 if low_resolution else 8
        icon = self._symbols["star" if field == "star_count" else "coin"]
        multiply = self._symbols["multiply"]
        best: _Alignment | None = None
        best_rank = -1.0
        for size in sizes:
            icon_rgb = _nearest(icon.rgb, size)
            icon_alpha = _nearest(icon.alpha, size)
            multiply_rgb = _nearest(multiply.rgb, size)
            multiply_alpha = _nearest(multiply.alpha, size)
            icon_scores = _scaled_glyph_score_grid(
                frame,
                icon_rgb,
                icon_alpha,
                left=round(icon_x),
                top=round(top),
                radius=_HIGH_POSITION_RADIUS,
                tolerance=tolerance,
            )
            multiply_scores = _scaled_glyph_score_grid(
                frame,
                multiply_rgb,
                multiply_alpha,
                left=round(multiply_x),
                top=round(top),
                radius=_HIGH_POSITION_RADIUS,
                tolerance=tolerance,
            )
            ranks = (
                0.60 * icon_scores + 0.40 * multiply_scores
                if field == "coin_count"
                else icon_scores
            )
            flat_index = int(np.argmax(ranks))
            y_index, x_index = np.unravel_index(flat_index, ranks.shape)
            rank = float(ranks[y_index, x_index])
            if rank > best_rank:
                best_rank = rank
                best = _Alignment(
                    size,
                    int(x_index) - _HIGH_POSITION_RADIUS,
                    int(y_index) - _HIGH_POSITION_RADIUS,
                    float(icon_scores[y_index, x_index]),
                    float(multiply_scores[y_index, x_index]),
                )
        assert best is not None
        return best

    def _sequence_templates(
        self,
        *,
        size: int,
        max_value: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (size, max_value)
        cached = self._sequence_cache.get(key)
        if cached is not None:
            return cached

        advance = round(_TEXT_ADVANCE * 360 / 240)
        width = 2 * advance + size
        masks = np.zeros((max_value + 1, size, width), dtype=np.bool_)
        colors = np.zeros((max_value + 1, size, width, 3), dtype=np.uint8)
        scaled = tuple(
            (_nearest(glyph.rgb, size), _nearest(glyph.alpha, size))
            for glyph in self._digits
        )
        for value in range(max_value + 1):
            for index, character in enumerate(str(value)):
                rgb, alpha = scaled[int(character)]
                left = index * advance
                target_rgb = colors[value, :, left : left + size]
                target_alpha = masks[value, :, left : left + size]
                target_rgb[alpha] = rgb[alpha]
                target_alpha[alpha] = True
        result = (_readonly(colors), _readonly(masks))
        self._sequence_cache[key] = result
        return result

    def _number_scores(
        self,
        frame: np.ndarray,
        field: HudField,
        alignment: _Alignment,
        *,
        low_resolution: bool,
    ) -> np.ndarray:
        _icon_x, multiply_x, number_x = _field_positions(
            field, width=frame.shape[1], height=frame.shape[0]
        )
        top = round(_HUD_TOP_LOGICAL * frame.shape[0] / 240.0) + alignment.dy
        max_value = 120 if field == "star_count" else 999
        if field == "coin_count":
            colors, masks = self._sequence_templates(
                size=alignment.size, max_value=max_value
            )
            return self._score_sequences_at(
                frame,
                colors,
                masks,
                left=round(number_x) + alignment.dx,
                top=top,
                low_resolution=low_resolution,
            )

        # hud.c moves a three-digit star count left into the space normally
        # occupied by the multiplication sign.  Score the two legal layouts
        # separately instead of inventing a single permissive crop.
        low_colors, low_masks = self._sequence_templates(
            size=alignment.size, max_value=99
        )
        low_scores = self._score_sequences_at(
            frame,
            low_colors,
            low_masks,
            left=round(number_x) + alignment.dx,
            top=top,
            low_resolution=low_resolution,
        )
        all_colors, all_masks = self._sequence_templates(
            size=alignment.size, max_value=max_value
        )
        high_scores = self._score_sequences_at(
            frame,
            all_colors[100:],
            all_masks[100:],
            left=round(multiply_x) + alignment.dx,
            top=top,
            low_resolution=low_resolution,
        )
        return np.concatenate((low_scores, high_scores))

    def _score_sequences_at(
        self,
        frame: np.ndarray,
        colors: np.ndarray,
        masks: np.ndarray,
        *,
        left: int,
        top: int,
        low_resolution: bool,
    ) -> np.ndarray:
        """Score a batch of same-size number templates at one fixed location."""

        size = colors.shape[1]
        width = colors.shape[2]
        if (
            left < 0
            or top < 0
            or left + width > frame.shape[1]
            or top + size > frame.shape[0]
        ):
            return np.zeros(colors.shape[0], dtype=np.float64)
        observed = frame[top : top + size, left : left + width]
        tolerance = 64 if low_resolution else 8
        observed_alpha = _palette_mask(
            observed, self._digit_palette, tolerance=tolerance
        )

        intersections = np.count_nonzero(masks & observed_alpha[None, ...], axis=(1, 2))
        denominators = np.count_nonzero(masks, axis=(1, 2)) + int(
            np.count_nonzero(observed_alpha)
        )
        shape_scores = np.divide(
            2.0 * intersections,
            denominators,
            out=np.zeros_like(intersections, dtype=np.float64),
            where=denominators != 0,
        )

        # Alpha shape cheaply eliminates almost all legal numbers.  Compare
        # full RGB only for the strongest shapes; 32 covers every one-digit
        # alternative plus ample same-length runners-up while avoiding a large
        # temporary array for all 1,000 coin values on every frame.
        rerank_count = min(_COLOR_RERANK_CANDIDATES, colors.shape[0])
        rerank = np.argpartition(shape_scores, -rerank_count)[-rerank_count:]
        selected_masks = masks[rerank]
        difference = np.max(
            np.abs(
                colors[rerank].astype(np.int16)
                - observed.astype(np.int16)[None, ...]
            ),
            axis=-1,
        )
        similarities = (
            np.clip(1.0 - difference / 128.0, 0.0, 1.0) * selected_masks
        )
        opaque_counts = np.count_nonzero(selected_masks, axis=(1, 2))
        color_scores = np.divide(
            similarities.sum(axis=(1, 2)),
            opaque_counts,
            out=np.zeros(rerank_count, dtype=np.float64),
            where=opaque_counts != 0,
        )
        scores = 0.65 * shape_scores
        scores[rerank] += 0.35 * color_scores
        return scores

    def _read_count(
        self,
        frame: np.ndarray,
        field: HudField,
        *,
        low_resolution: bool,
    ) -> HudCount | None:
        alignment = self._alignment(
            frame, field, low_resolution=low_resolution
        )
        scores = self._number_scores(
            frame,
            field,
            alignment,
            low_resolution=low_resolution,
        )
        order = np.argsort(scores)
        best_value = int(order[-1])
        best_score = float(scores[best_value])
        second_score = float(scores[int(order[-2])])
        margin = best_score - second_score

        if field == "star_count" and best_value >= 100:
            header_score = alignment.icon_score
        else:
            header_score = 0.60 * alignment.icon_score + 0.40 * alignment.multiply_score
        min_header = (
            _LOW_MIN_HEADER_SCORE if low_resolution else _HIGH_MIN_HEADER_SCORE
        )
        min_number = (
            _LOW_MIN_NUMBER_SCORE if low_resolution else _HIGH_MIN_NUMBER_SCORE
        )
        min_margin = _LOW_MIN_MARGIN if low_resolution else _HIGH_MIN_MARGIN
        if (
            header_score < min_header
            or best_score < min_number
            or margin < min_margin
        ):
            return None

        discrimination = min(1.0, margin / 0.15)
        confidence = min(header_score, best_score) * (0.70 + 0.30 * discrimination)
        if low_resolution:
            confidence = min(confidence, 0.85)
        return HudCount(best_value, float(np.clip(confidence, 0.0, 1.0)))


def read_sm64_hud(
    frame: np.ndarray,
    *,
    repo_root: str | os.PathLike[str] | None = None,
    assets_dir: str | os.PathLike[str] | None = None,
) -> HudReadout:
    """One-shot convenience wrapper; reuse ``Sm64HudOcr`` for frame streams."""

    return Sm64HudOcr(repo_root=repo_root, assets_dir=assets_dir).read(frame)


__all__ = [
    "HudCount",
    "HudOcrAssetError",
    "HudReadout",
    "SM64_HUD_OCR_IDENTITY",
    "Sm64HudOcr",
    "decode_rgba16_asset",
    "read_sm64_hud",
]
