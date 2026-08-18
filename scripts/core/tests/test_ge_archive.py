"""GOLDEN — ge.archive: batch matching must see its own mints.

The load-bearing check: two identical vectors submitted in ONE match()
call must land in ONE cell. The old code computed the batch distance
matrix once, so later rows were never compared against cells minted
earlier in the same call -- two identical frames in one fleet step
minted two cells (owner's audit 2026-08-17, reproduced), inflating
novelty counts, attempt scores, and the store itself.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from ge.archive import Archive  # noqa: E402


def test_batch_duplicates_share_a_cell() -> None:
    with tempfile.TemporaryDirectory() as td:
        arch = Archive(Path(td), dim=4, tau=1.0, capacity=100)
        v = np.array([[5.0, 5.0, 5.0, 5.0],
                      [5.0, 5.0, 5.0, 5.0],      # identical twin
                      [5.2, 5.0, 5.0, 5.0],      # within tau of row 0
                      [50.0, 0.0, 0.0, 0.0]],    # genuinely new
                     dtype=np.float32)
        out = arch.match(v)
        assert out[0]["new"] is True
        assert out[1]["new"] is False, "identical twin minted a cell"
        assert out[1]["cell"] == out[0]["cell"]
        assert out[2]["new"] is False, "near-duplicate minted a cell"
        assert out[2]["cell"] == out[0]["cell"]
        assert out[3]["new"] is True
        assert arch.n_cells == 2
        # a second call must still match the first call's mints
        out2 = arch.match(v[:1])
        assert out2[0]["new"] is False
        assert out2[0]["cell"] == out[0]["cell"]
        arch.actions_log.close()   # Windows: TemporaryDirectory
        # cannot remove a file the archive still holds open
    print("PASS batch duplicates share a cell")


if __name__ == "__main__":
    test_batch_duplicates_share_a_cell()
    print("ALL PASS test_ge_archive")
