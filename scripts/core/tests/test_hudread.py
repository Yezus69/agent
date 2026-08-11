"""Golden tests — hudread.py SV1 star-counter VALUE read (3a).

Synthetic 320x240 frames carry an E3v3-satisfying HUD (static bright
glyphs with dark outlines over per-frame noise) at the measured
STAR_BOX layout: star icon / cross / digit-0 ring. No corpus files
are touched — these pin the construct, not the gate numbers.

Run: .venv/Scripts/python.exe scripts/core/tests/test_hudread.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hudread import (  # noqa: E402
    BANK_PATH, PrototypeBank, StarValueRead, ValueRead,  # noqa: F401
    exclusion_windows, glyph_dist, write_read,
)

RNG = np.random.default_rng(20260808)
# crop-local glyph geometry (crop = frame[10:34, 240:281])
STAR_PX = [(y, x) for y in range(6, 14) for x in range(3, 10)]
CROSS_PX = [(8 + i, 20 + i) for i in range(11)] \
    + [(8 + i, 21 + i) for i in range(10)] \
    + [(8 + i, 30 - i) for i in range(11)] \
    + [(8 + i, 29 - i) for i in range(10)]
DIGIT0_PX = [(6, x) for x in range(34, 40)] \
    + [(13, x) for x in range(34, 40)] \
    + [(y, 34) for y in range(7, 13)] + [(y, 39) for y in range(7, 13)]
DIGIT4_PX = [(y, 38) for y in range(6, 14)] \
    + [(9, x) for x in range(34, 40)] + [(y, 34) for y in range(6, 10)]
BLOCK_PX = [(y, x) for y in range(6, 14) for x in range(34, 40)]


def frame_with(glyphs, dx: int = 0) -> np.ndarray:
    f = RNG.integers(90, 150, (240, 320, 3)).astype(np.uint8)
    px = [(10 + y, 240 + x + dx) for g in glyphs for (y, x) in g]
    on = set(px)
    for (y, x) in px:
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                if (y + oy, x + ox) not in on:
                    f[y + oy, x + ox] = 25
    for (y, x) in px:
        f[y, x] = 235
    return f


def feed(reader, glyphs, n=13, dx=0, start=0):
    out = None
    for i in range(n):
        out = reader.update(start + i, frame_with(glyphs, dx=dx))
    return out


def make_bank() -> PrototypeBank:
    svr = StarValueRead(bank=None)
    r = feed(svr, [STAR_PX, CROSS_PX, DIGIT0_PX])
    assert r.status == "UNCLASSIFIED"
    p = svr.last_parse
    return PrototypeBank({0: p.digit}, p.star, p.cross,
                         0.25, 0.30, 0.30, 0.10,
                         {"instrument": "test-bank"},
                         med_templates={0: p.med_digit},
                         consist=np.ones_like(p.digit, bool),
                         rho=0.6)


def test_glyph_dist_alignment() -> None:
    a = np.zeros((14, 12), bool)
    a[3:10, 4:8] = True
    assert glyph_dist(a, a) == 0.0
    assert glyph_dist(np.roll(a, 1, 1), a) == 0.0
    b = np.zeros((14, 12), bool)
    b[0:2, 0:2] = True
    assert glyph_dist(b, a) == 1.0
    print("ok test_glyph_dist_alignment")


def test_warmup_then_read() -> None:
    bank = make_bank()
    svr = StarValueRead(bank)
    for i in range(12):
        r = svr.update(i, frame_with([STAR_PX, CROSS_PX, DIGIT0_PX]))
        assert r.status == "WARMUP", (i, r.status)
    r = svr.update(12, frame_with([STAR_PX, CROSS_PX, DIGIT0_PX]))
    assert r.status == "READ" and r.value == 0 and r.dist == 0.0, r
    print("ok test_warmup_then_read")


def test_shifted_hud_abstains_never_misreads() -> None:
    """The NCC channel is position-strict (the HUD is crop-fixed; a
    shift search measurably helped foreign digits alias). A displaced
    HUD passes the ±1-aligned fragment test but must ABSTAIN at the
    NCC check — never produce a READ."""
    bank = make_bank()
    r = feed(StarValueRead(bank), [STAR_PX, CROSS_PX, DIGIT0_PX], dx=1)
    assert r.status == "UNKNOWN_GLYPH" and r.value is None, r
    assert r.dist is not None and r.dist <= bank.theta_digit
    print("ok test_shifted_hud_abstains_never_misreads")


def test_unknown_glyph_abstains() -> None:
    bank = make_bank()
    for foreign in (DIGIT4_PX, BLOCK_PX):
        r = feed(StarValueRead(bank), [STAR_PX, CROSS_PX, foreign])
        assert r.status == "UNKNOWN_GLYPH" and r.value is None, r
    print("ok test_unknown_glyph_abstains")


def test_no_hud_and_anchor_gate() -> None:
    bank = make_bank()
    assert feed(StarValueRead(bank), []).status == "NO_HUD"
    assert feed(StarValueRead(bank),
                [STAR_PX, CROSS_PX]).status == "NO_HUD"
    weird_cross = [(y, x) for y in range(8, 14) for x in range(20, 26)]
    r = feed(StarValueRead(bank), [STAR_PX, weird_cross, DIGIT0_PX])
    assert r.status == "NO_HUD", r
    print("ok test_no_hud_and_anchor_gate")


def test_reset_on_gap() -> None:
    bank = make_bank()
    svr = StarValueRead(bank)
    assert feed(svr, [STAR_PX, CROSS_PX, DIGIT0_PX]).status == "READ"
    svr.reset()
    r = svr.update(99, frame_with([STAR_PX, CROSS_PX, DIGIT0_PX]))
    assert r.status == "WARMUP"
    print("ok test_reset_on_gap")


def test_bank_roundtrip() -> None:
    bank = make_bank()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bank.npz"
        bank.save(p)
        assert (Path(td) / "bank.npz.provenance.json").exists()
        b2 = PrototypeBank.load(p)
        assert set(b2.digits) == {0}
        assert np.array_equal(b2.digits[0], bank.digits[0])
        assert np.array_equal(b2.star, bank.star)
        assert b2.theta_digit == bank.theta_digit
        assert b2.rho == bank.rho
        assert np.array_equal(b2.med_templates[0],
                              bank.med_templates[0])
        assert np.array_equal(b2.consist, bank.consist)
        val, dist, ncc = b2.classify(bank.digits[0],
                                     bank.med_templates[0])
        assert val == 0 and dist == 0.0 and ncc > 0.99
        # med window withheld while a template exists -> abstain
        assert b2.classify(bank.digits[0])[0] is None
    print("ok test_bank_roundtrip")


def test_exclusion_windows() -> None:
    level = np.full(700, 16)
    level[100:] = 6
    death = np.zeros(700)
    death[300:330] = 1
    excl = exclusion_windows(level, death)
    assert excl[60] and excl[139] and not excl[59] and not excl[140]
    assert excl[240] and excl[539] and not excl[239] and not excl[540]
    print("ok test_exclusion_windows")


def test_write_read_adapter() -> None:
    from taskstate import TaskState
    ts = TaskState.blank_boot("boot-test")
    read = ValueRead(tick=400, status="READ", value=0, dist=0.0,
                     stable_px=45, digit_px=10)
    assert not write_read(ts, read, gated=False, confidence=0.99)
    assert "star_count" not in ts.counters
    assert write_read(ts, read, gated=True, confidence=0.99)
    f = ts.counters["star_count"]
    assert f.value == 0 and f.tier == "VERIFIED" \
        and f.provenance == "starvalue-v1" and f.updated_tick == 400
    bad = ValueRead(tick=1, status="UNKNOWN_GLYPH", value=None,
                    dist=0.5, stable_px=45, digit_px=10)
    assert not write_read(ts, bad, gated=True, confidence=0.99)
    print("ok test_write_read_adapter")


if __name__ == "__main__":
    test_glyph_dist_alignment()
    test_warmup_then_read()
    test_shifted_hud_abstains_never_misreads()
    test_unknown_glyph_abstains()
    test_no_hud_and_anchor_gate()
    test_reset_on_gap()
    test_bank_roundtrip()
    test_exclusion_windows()
    test_write_read_adapter()
    print("all hudread tests pass")
