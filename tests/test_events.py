"""Events from pixels: cuts, black frames and HUD changes on a synthetic scrolling world."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.events import EventDetector  # noqa: E402
from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_HUD  # noqa: E402


def test_events_cut_black_and_hud():
    N = 2
    det = EventDetector(N, warmup=20, ema=0.9)
    rng = np.random.default_rng(0)
    world = rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)

    def frame(shift: int, counter: int) -> np.ndarray:
        f = np.roll(world, shift, axis=1).copy()
        f[2:10, 2:30] = 30                     # a HUD box that stays put
        f[4:8, 4:4 + 4 * counter] = 250        # a bar that grows with the counter
        return f

    flags_seen = []
    for s in range(60):
        flags, _ = det.update(np.stack([frame(s * 3, 1), frame(s * 5, 1)]))
        flags_seen.append(flags.copy())
    assert not any(f.any() for f in flags_seen[1:])        # continuous scrolling: no events
    assert det.hud_mask[1:4, 1:12].mean() > 0.5              # the box became HUD
    assert det.hud_mask[20:40, 40:70].mean() < 0.2           # the scrolling world did not
    flags, det_ = det.update(np.stack([frame(180, 3), frame(300, 1)]))            # instance 0's bar grows
    assert flags[0] & FLAG_HUD and det_[0]["hud"] is not None and not (flags[1] & FLAG_HUD)
    assert det_[0]["hud_delta"] > 0
    flags, _ = det.update(np.zeros((N, 90, 160, 3), np.uint8))   # black: a load
    assert all(flags & FLAG_BLACK) and all(flags & FLAG_CUT)
    flags, _ = det.update(np.stack([frame(0, 3), frame(0, 1)]))
    assert all(flags & FLAG_CUT)
