"""Golden tests for the pair-cutter data layer (episodes.py).

Spec: docs/architecture-distilled-2026-08-06.md §4.7 CON ("the
pair-cutter is a pure function with golden tests") and §11.
A pair or segment spanning a death/restart teaches teleportation — the
worst silent poisoning available to this system — so the segmentation
semantics are pinned here exactly.

Run: .venv/Scripts/python.exe scripts/core/tests/test_episodes.py
(also works under pytest). Exit 0 = all golden cases hold.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from episodes import MIN_SEGMENT, load_episodes  # noqa: E402


def _write_fixture(path: Path, T=400, breaks=(), death_edges=(),
                   filler=()) -> None:
    death = np.zeros(T, np.int8)
    for e in death_edges:            # rising edge AT tick e
        death[e:e + 10] = 1
    chunk = np.full(T, 3, np.int16)
    for t in filler:
        chunk[t] = -3
    np.savez(path,
             feat=np.random.default_rng(0).normal(
                 size=(T, 384)).astype(np.float16),
             chunk=chunk, step=np.zeros(T, np.int16),
             events=np.zeros((0, 2), np.float32),
             breaks=np.array(breaks, np.int32), death=death,
             level=np.full(T, 16, np.int16),
             mario=np.zeros((T, 3), np.float32),
             stars=np.zeros(T, np.int16))


def test_break_and_death_cuts() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fix.npz"
        _write_fixture(p, T=400, breaks=(100,), death_edges=(200,))
        eps = load_episodes([p])
        # cuts at 100 (break) and 200 (death rising edge) ->
        # segments [0,100) [101,200) [201,400)
        assert len(eps) == 3, [len(e.feat) for e in eps]
        assert [len(e.feat) for e in eps] == [100, 99, 199]
        assert eps[0].terminated is False
        assert eps[1].terminated is True      # ended at the death cut
        assert eps[2].terminated is False


def test_min_segment_dropped() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fix.npz"
        _write_fixture(p, T=200, breaks=(MIN_SEGMENT - 4,))
        eps = load_episodes([p])
        # head segment is shorter than MIN_SEGMENT -> dropped
        assert len(eps) == 1
        assert len(eps[0].feat) == 200 - (MIN_SEGMENT - 4) - 1


def test_legacy_filler_cut() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fix.npz"
        _write_fixture(p, T=300, filler=(150,))
        eps = load_episodes([p])
        assert [len(e.feat) for e in eps] == [150, 149]


def test_no_segment_contains_death_edge() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fix.npz"
        _write_fixture(p, T=500, death_edges=(120, 340))
        eps = load_episodes([p])
        # cuts at the rising edges 120 and 340 -> [0,120) [121,340)
        # [341,500); the first death tick is never inside a segment.
        assert [len(e.feat) for e in eps] == [120, 219, 159]
        assert [e.terminated for e in eps] == [True, True, False]


def test_optional_arrays_carried() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fix.npz"
        _write_fixture(p, T=200)
        ep = load_episodes([p])[0]
        assert ep.level is not None and len(ep.level) == len(ep.feat)
        assert ep.mario is not None and ep.mario.shape[1] == 3
        assert ep.source == "fix.npz"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all golden tests pass")
