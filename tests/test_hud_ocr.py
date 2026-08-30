from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autodidact.culture.hud_ocr import (
    HudOcrAssetError,
    Sm64HudOcr,
    decode_rgba16_asset,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = REPO_ROOT / "extern/sm64-port/build/us_pc/textures/segment2"
DIGIT_ASSETS = tuple(
    ASSET_DIR / f"segment2.{digit * 0x200:05X}.rgba16.inc.c"
    for digit in range(10)
)
SYMBOL_ASSETS = {
    "multiply": ASSET_DIR / "segment2.05600.rgba16.inc.c",
    "coin": ASSET_DIR / "segment2.05800.rgba16.inc.c",
    "star": ASSET_DIR / "segment2.05C00.rgba16.inc.c",
}


def _background() -> np.ndarray:
    y, x = np.indices((360, 640), dtype=np.uint16)
    frame = np.empty((360, 640, 3), dtype=np.uint8)
    frame[..., 0] = (24 + x % 41).astype(np.uint8)
    frame[..., 1] = (88 + y % 47).astype(np.uint8)
    frame[..., 2] = (150 + (x + y) % 71).astype(np.uint8)
    return frame


def _screen_x(logical_x: float) -> int:
    return round(320.0 + (logical_x - 160.0) * 1.5)


def _render_glyph(
    frame: np.ndarray,
    rgba: np.ndarray,
    *,
    logical_x: float,
    dx: int,
    dy: int,
) -> None:
    size = 24
    indices = np.minimum(np.arange(size, dtype=np.intp) * 16 // size, 15)
    scaled = rgba[indices[:, None], indices[None, :]]
    left = _screen_x(logical_x) + dx
    top = round(15 * 1.5) + dy
    target = frame[top : top + size, left : left + size]
    opaque = scaled[..., 3] != 0
    target[opaque] = scaled[..., :3][opaque]


def _render_number(
    frame: np.ndarray,
    value: int,
    *,
    logical_x: float,
    dx: int,
    dy: int,
) -> None:
    for index, character in enumerate(str(value)):
        _render_glyph(
            frame,
            decode_rgba16_asset(DIGIT_ASSETS[int(character)]),
            logical_x=logical_x + index * 12,
            dx=dx,
            dy=dy,
        )


def _render_hud(
    *,
    stars: int,
    coins: int,
    dx: int = 0,
    dy: int = 0,
) -> np.ndarray:
    frame = _background()
    _render_glyph(
        frame,
        decode_rgba16_asset(SYMBOL_ASSETS["coin"]),
        logical_x=168,
        dx=dx,
        dy=dy,
    )
    _render_glyph(
        frame,
        decode_rgba16_asset(SYMBOL_ASSETS["multiply"]),
        logical_x=184,
        dx=dx,
        dy=dy,
    )
    _render_number(frame, coins, logical_x=198, dx=dx, dy=dy)

    star_x = 296
    _render_glyph(
        frame,
        decode_rgba16_asset(SYMBOL_ASSETS["star"]),
        logical_x=star_x,
        dx=dx,
        dy=dy,
    )
    if stars < 100:
        _render_glyph(
            frame,
            decode_rgba16_asset(SYMBOL_ASSETS["multiply"]),
            logical_x=star_x + 16,
            dx=dx,
            dy=dy,
        )
    number_x = star_x + 30 if stars < 100 else star_x + 16
    _render_number(frame, stars, logical_x=number_x, dx=dx, dy=dy)
    return frame


def _downsample(frame: np.ndarray) -> np.ndarray:
    cells = frame.reshape(90, 4, 160, 4, 3)
    return (cells.astype(np.uint16).sum(axis=(1, 3)) // 16).astype(np.uint8)


def test_rgba16_decoder_matches_renderer_contract() -> None:
    glyph = decode_rgba16_asset(DIGIT_ASSETS[0])

    assert glyph.shape == (16, 16, 4)
    assert glyph.dtype == np.uint8
    assert not glyph.flags.writeable
    assert set(np.unique(glyph[..., 3])) == {0, 255}
    assert np.count_nonzero(glyph[..., 3]) > 0


def test_rgba16_decoder_rejects_truncated_asset(tmp_path: Path) -> None:
    malformed = tmp_path / "digit.rgba16.inc.c"
    malformed.write_text("0x00, 0x01,\n", encoding="ascii")

    with pytest.raises(HudOcrAssetError, match="expected 512"):
        decode_rgba16_asset(malformed)


@pytest.mark.parametrize(
    ("stars", "coins", "dx", "dy"),
    [
        (0, 0, 0, 0),
        (7, 42, 2, -2),
        (99, 999, -3, 3),
        (120, 8, 1, 1),
    ],
)
def test_reads_synthetic_native_hud(
    stars: int,
    coins: int,
    dx: int,
    dy: int,
) -> None:
    ocr = Sm64HudOcr(repo_root=REPO_ROOT)
    frame = _render_hud(stars=stars, coins=coins, dx=dx, dy=dy)
    before = frame.copy()

    result = ocr.read(frame)

    assert result.star_count is not None
    assert result.star_count.count == stars
    assert result.star_count.confidence >= 0.75
    assert result.coin_count is not None
    assert result.coin_count.count == coins
    assert result.coin_count.confidence >= 0.75
    np.testing.assert_array_equal(frame, before)


def test_reads_area_downsampled_act_frame_conservatively() -> None:
    ocr = Sm64HudOcr(assets_dir=ASSET_DIR)
    frame = _downsample(_render_hud(stars=0, coins=42, dx=1, dy=-1))

    result = ocr.read(frame)

    assert result.star_count is not None
    assert result.star_count.count == 0
    assert 0.0 < result.star_count.confidence <= 0.85
    assert result.coin_count is not None
    assert result.coin_count.count == 42
    assert 0.0 < result.coin_count.confidence <= 0.85


def test_rejects_digits_without_the_field_symbols() -> None:
    ocr = Sm64HudOcr(repo_root=REPO_ROOT)
    frame = _background()
    _render_number(frame, 0, logical_x=198, dx=0, dy=0)
    star_x = 296
    _render_number(frame, 0, logical_x=star_x + 30, dx=0, dy=0)

    result = ocr.read(frame)

    assert result.star_count is None
    assert result.coin_count is None


def test_blank_frame_is_undecidable() -> None:
    result = Sm64HudOcr(repo_root=REPO_ROOT).read(
        np.zeros((360, 640, 3), dtype=np.uint8)
    )

    assert result.star_count is None
    assert result.coin_count is None


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((360, 640, 3), dtype=np.float32),
        np.zeros((240, 320, 3), dtype=np.uint8),
        np.zeros((360, 640, 4), dtype=np.uint8),
    ],
)
def test_rejects_noncanonical_arrays(frame: np.ndarray) -> None:
    with pytest.raises(ValueError, match="canonical uint8 RGB"):
        Sm64HudOcr(repo_root=REPO_ROOT).read(frame)


def test_rejects_non_array_input() -> None:
    with pytest.raises(TypeError, match="NumPy array"):
        Sm64HudOcr(repo_root=REPO_ROOT).read(object())  # type: ignore[arg-type]


def test_asset_source_is_explicit_and_unambiguous() -> None:
    with pytest.raises(ValueError, match="not both"):
        Sm64HudOcr(repo_root=REPO_ROOT, assets_dir=ASSET_DIR)

    with pytest.raises(HudOcrAssetError, match="does not exist"):
        Sm64HudOcr(assets_dir=REPO_ROOT / "missing-hud-assets")
