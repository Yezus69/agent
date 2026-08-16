"""Golden: the unchanged-view stretch detector reads film correctly.

Synthesizes a film directory: 8 s of a static view, a cut, then 8 s of
continuously changing views. The detector must report exactly one
stretch (the static block) and give it the right duration, and must
break stretches on file-time gaps (film pauses are not stuck time).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from ge.cells import CellParams
from ge.filmstats import scan_film, stretches_for_env


def write_frame(path: Path, base: np.ndarray, mtime: float) -> None:
    Image.fromarray(base).save(path, quality=90)
    os.utime(path, (mtime, mtime))


def coarse_frame(rng: np.random.Generator) -> np.ndarray:
    """Block-scale structure: iid pixel noise mean-pools to flat gray
    (every frame identical to the detector), so build frames from a
    12x16 pattern upscaled to pixels."""

    pattern = rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)
    return np.repeat(np.repeat(pattern, 20, axis=0), 20, axis=1)


def main() -> int:
    params = CellParams(16, 12, 8)
    rng = np.random.default_rng(5)
    t0 = 1_700_000_000.0
    with tempfile.TemporaryDirectory() as tmp:
        film = Path(tmp)
        static = coarse_frame(rng)
        n = 0
        # 8 s static at 10 Hz (jpeg noise only)
        for k in range(80):
            n += 1
            write_frame(film / f"e0-f{n:06d}.jpg", static, t0 + k * 0.1)
        # 8 s of frames that differ wildly every step
        for k in range(80):
            n += 1
            write_frame(film / f"e0-f{n:06d}.jpg", coarse_frame(rng),
                        t0 + 8.0 + k * 0.1)
        # a second static block AFTER a 10 s file-time gap: the gap
        # must break the stretch even though the view matches
        for k in range(30):
            n += 1
            write_frame(film / f"e0-f{n:06d}.jpg", static,
                        t0 + 26.0 + k * 0.1)

        rows = scan_film(film)[0]
        assert len(rows) == 190, len(rows)
        stretches = [s for s in stretches_for_env(rows, params, 1.35, 1)
                     if s[3] >= 5.0]
        assert len(stretches) == 1, stretches
        (_, _, start_t, dur) = stretches[0]
        assert abs(start_t - t0) < 0.2, start_t - t0
        assert 7.0 <= dur <= 8.5, dur
        short = [s for s in stretches_for_env(rows, params, 1.35, 1)
                 if 2.0 <= s[3] < 5.0]
        assert len(short) == 1 and abs(short[0][2] - (t0 + 26.0)) < 0.2, \
            short
    print("filmstats golden ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
