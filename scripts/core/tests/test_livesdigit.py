"""Golden tests — livesdigit.py (audit-repair 3a extension, S16).

Pins the derived-truth math, the PURE gate scorer on known-answer
fixtures (binding rule S16-a: BEFORE the gate runs), and the
multi-class classify abstention paths on synthetic templates. No
corpus files are touched.

Run: .venv/Scripts/python.exe scripts/core/tests/test_livesdigit.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livesdigit import (  # noqa: E402
    GATE_BARS, LivesBank, derive_lives, score_lives_gate,
)


def test_derive_lives_golden() -> None:
    death = np.array([0, 0, 1, 1, 0, 0, 1, 0, 1, 1], np.int64)
    lv16 = np.full(10, 16, np.int64)
    lives = derive_lives(death, lv16)
    # rising edges at t=2, t=6, t=8 -> 4,4,3,3,3,3,2,2,1,1
    assert lives.tolist() == [4, 4, 3, 3, 3, 3, 2, 2, 1, 1]
    assert derive_lives(np.zeros(5, np.int64),
                        np.full(5, 16, np.int64)).tolist() == [4] * 5
    assert derive_lives(np.array([1, 1], np.int64),
                        np.array([16, 16], np.int64)).tolist() \
        == [4, 4]
    # TITLE RESET (the v1 -26 defect): game-over -> title -> fresh
    # entry starts at 4 again
    death2 = np.array([0, 1, 0, 1, 0, 0, 0, 1, 0], np.int64)
    level2 = np.array([16, 16, 16, 16, 1, 1, 16, 16, 16], np.int64)
    assert derive_lives(death2, level2).tolist() \
        == [4, 3, 3, 2, 4, 4, 4, 3, 3]
    # sub-zero span (a missed game over) -> INVALID -1 until the
    # next title reset
    death3 = np.zeros(14, np.int64)
    death3[[1, 3, 5, 7, 9]] = 1                  # 5 rising edges
    level3 = np.full(14, 16, np.int64)
    level3[11] = 1                               # title at t=11
    lv = derive_lives(death3, level3)
    assert lv.tolist() == [4, 3, 3, 2, 2, 1, 1, 0, 0, -1, -1, 4,
                           4, 4]
    print("ok test_derive_lives_golden")


def test_score_lives_gate_golden() -> None:
    bars = dict(GATE_BARS)
    bars["LD_distinct_min_n"] = 2
    # minted {4,3}; truth-4 reads: 3 correct + 1 abstain;
    # truth-3 reads: 2 correct; truth-1 (unminted): 1 abstain
    rows = [(4, 4), (4, 4), (4, 4), (4, None),
            (3, 3), (3, 3), (1, None)]
    s = score_lives_gate(rows, [4, 3], bars)
    assert s["n_reads"] == 5 and s["n_misreads"] == 0
    assert s["n_minted_truth_rows"] == 6
    assert abs(s["coverage_on_minted_truth"] - 5 / 6) < 1e-4
    assert s["verdicts"]["LD_MISREAD0"] is True
    assert s["verdicts"]["LD_COVERAGE"] is True   # 5/6 >= .80
    assert s["verdicts"]["LD_DISTINCT"] is True   # 4 and 3, >= 2 each
    assert s["all_pass"] is True
    assert s["per_digit"]["4"]["precision"] == 1.0
    # a positive digit read as another value = misread -> gate FAIL
    s2 = score_lives_gate(rows + [(3, 4)], [4, 3], bars)
    assert s2["n_misreads"] == 1
    assert s2["verdicts"]["LD_MISREAD0"] is False
    assert s2["all_pass"] is False
    assert s2["confusions"] == {"3": {"4": 1}}
    # pooled precision (the D21-F4 lesson): prediction "4" from a
    # truth-3 row lowers precision of value 4
    assert abs(s2["per_digit"]["4"]["precision"] - 3 / 4) < 1e-9
    # single-minted-class bank -> LD_DISTINCT NOT-RUNNABLE, excluded
    # from all_pass (binding rule S16-b), reported beside it
    s3 = score_lives_gate([(4, 4)] * 5, [4], bars)
    assert s3["verdicts"]["LD_DISTINCT"] == "NOT-RUNNABLE"
    assert s3["not_runnable"] == ["LD_DISTINCT"]
    assert s3["all_pass"] is True                 # runnable-only
    print("ok test_score_lives_gate_golden")


def _bank() -> LivesBank:
    t4 = np.zeros((14, 12), bool)
    t4[2:12, 2:5] = True                          # fake '4' ridge
    t3 = np.zeros((14, 12), bool)
    t3[2:12, 7:10] = True                         # fake '3' ridge
    med4 = np.zeros((14, 12), np.float32)
    med4[t4] = 200.0
    med3 = np.zeros((14, 12), np.float32)
    med3[t3] = 200.0
    consist = np.ones((14, 12), bool)
    return LivesBank({4: t4, 3: t3}, {4: 0.2, 3: 0.2},
                     {4: med4, 3: med3}, {4: consist, 3: consist},
                     margin=0.10, rho=0.6,
                     provenance={"instrument": "test",
                                 "class_stats": {}})


def test_classify_and_roundtrip() -> None:
    bank = _bank()
    obs4 = np.zeros((14, 12), bool)
    obs4[3:11, 2:5] = True                        # fragment of '4'
    med4 = np.zeros((14, 12), np.float32)
    med4[bank.templates[4]] = 200.0
    val, dist = bank.classify(obs4, med4)
    assert val == 4 and dist == 0.0
    # foreign fragment (off both templates) -> abstain on theta
    obs_f = np.zeros((14, 12), bool)
    obs_f[0:14, 5:7] = True
    assert bank.classify(obs_f, med4)[0] is None
    # NCC mismatch (flat med window) -> abstain even at dist 0
    assert bank.classify(obs4, np.zeros((14, 12), np.float32))[0] \
        is None
    # margin: OVERLAPPING templates make both dists ~0 -> abstain
    # (disjoint templates cannot exercise margin under ALIGN_SHIFT)
    ta = np.zeros((14, 12), bool)
    ta[2:12, 2:6] = True
    tb = np.zeros((14, 12), bool)
    tb[2:12, 3:7] = True
    consist = np.ones((14, 12), bool)
    meda = np.zeros((14, 12), np.float32)
    meda[ta] = 200.0
    bank_amb = LivesBank({4: ta, 3: tb}, {4: 0.2, 3: 0.2},
                         {4: meda, 3: meda}, {4: consist, 3: consist},
                         margin=0.10, rho=0.6,
                         provenance={"instrument": "test",
                                     "class_stats": {}})
    obs_amb = np.zeros((14, 12), bool)
    obs_amb[2:12, 3:6] = True                     # on the overlap
    assert bank_amb.classify(obs_amb, meda)[0] is None
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bank.npz"
        bank.save(p)
        b2 = LivesBank.load(p)
        assert sorted(b2.templates) == [3, 4]
        assert b2.classify(obs4, med4)[0] == 4
        assert (Path(td) / "bank.npz.provenance.json").exists()
    print("ok test_classify_and_roundtrip")


if __name__ == "__main__":
    test_derive_lives_golden()
    test_score_lives_gate_golden()
    test_classify_and_roundtrip()
    print("all livesdigit tests pass")
