import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from one import climb

from couch.agent.one import EDGE


def test_a_climbing_body_holds_a_direction_for_a_run_and_keeps_it_only_while_the_run_s_mean_read_has_risen():
    rng = np.random.default_rng(0)
    on = np.array([True, True, False])
    acc = np.zeros((2, 3))
    d, left, ref = climb(np.full(3, -1), np.zeros(3, int), np.zeros(3), acc, on, rng)
    assert all(x in EDGE for x in d[:2]) and d[2] == -1 and left.tolist() == [2, 2, 0]
    d0 = d.copy()
    for _ in range(2):
        acc += np.array([[0.4, 0.1, 0.9], [1, 1, 1]])
        d, left, ref = climb(d, left, ref, acc, on, rng)
        assert (d == d0).all()
    assert left.tolist() == [0, 0, 0] and acc[1].tolist() == [2, 2, 0]
    acc += np.array([[0.7, 0.1, 0.9], [1, 1, 1]])
    kept = 0
    for seed in range(40):
        a2 = acc.copy()
        d2, left2, ref2 = climb(d, left, ref, a2, on, np.random.default_rng(seed))
        assert d2[0] == d[0] and left2.tolist() == [2, 2, 0] and abs(ref2[0] - 0.5) < 1e-9 and abs(ref2[1] - 0.1) < 1e-9 and not a2[:, :2].any()
        kept += int(d2[1] == d[1])
    assert kept == 40
    d, left, ref = climb(d, left, ref, acc, on, rng)
    for _ in range(3):
        acc += np.array([[0.2, 0.05, 0.9], [1, 1, 1]])
        d, left, ref = climb(d, left, ref, acc, on, rng) if _ < 2 else (d, left, ref)
    changed = sum(int(climb(d, left, ref, acc.copy(), on, np.random.default_rng(s))[0][0] != d[0]) for s in range(40))
    assert changed > 30
    d3, left3, ref3 = climb(d, left, ref, acc.copy(), np.array([False, True, False]), rng)
    assert d3[0] == -1 and left3[0] == 0 and ref3[0] == 0.0
