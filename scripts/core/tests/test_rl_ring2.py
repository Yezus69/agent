"""Tests for the native telemetry projection."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.ring2 import Ring2Sample  # noqa: E402


class Telem:
    level_id = 16
    area_id = 1
    star_count = 3
    mario_x, mario_y, mario_z = -1328.5, 260.0, 4664.25
    is_paused = False
    is_death_anim = True
    mario_holds_boss = True


def test_sample_projection() -> None:
    sample = Ring2Sample.from_telem_v1(Telem())
    assert sample.valid
    assert (sample.level_id, sample.area_id, sample.star_count) == (16, 1, 3)
    assert (sample.x, sample.y, sample.z) == (-1328.5, 260.0, 4664.25)
    assert sample.is_death_anim and not sample.is_paused
    assert sample.holds_boss
    assert not Ring2Sample.missing().holds_boss


def test_missing_sample_is_invalid() -> None:
    sample = Ring2Sample.missing()
    assert not sample.valid
    assert sample.level_id == -1
    assert (sample.x, sample.y, sample.z) == (0.0, 0.0, 0.0)


if __name__ == "__main__":
    test_sample_projection()
    test_missing_sample_is_invalid()
    print("PASS test_rl_ring2")
