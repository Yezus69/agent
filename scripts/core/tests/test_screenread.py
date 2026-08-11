"""Golden tests — screenread.py SR1 screen classifier (3b).

Pins the mechanical label derivation, the masked-class law, the
abstention path, and the head roundtrip on synthetic fixtures. No
corpus files are touched; the menu-assert path uses tiny synthetic
keyframe JPEGs in a temp dir.

Run: .venv/Scripts/python.exe scripts/core/tests/test_screenread.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screenread import (  # noqa: E402
    ACTIVE, CUT_CORE, FS_START, IDX, MASKED, ScreenHead, TITLE_WIN,
    WORLD_START, derive_labels, score_screen_gate,
)


def _menu_dir(tmp: Path, dark_ok=True, bright_ok=True) -> Path:
    from PIL import Image
    d = tmp / "frames"
    d.mkdir(exist_ok=True)
    dark = np.full((240, 320, 3), 50 if dark_ok else 200, np.uint8)
    bright = np.full((240, 320, 3), 200 if bright_ok else 50,
                     np.uint8)
    Image.fromarray(dark).save(d / "t00040.jpg")
    Image.fromarray(bright).save(d / "t00080.jpg")
    return d


def _fixture(n=2000, flip16=426):
    level = np.full(n, 1, np.int64)
    level[flip16:] = 16
    death = np.zeros(n, np.int64)
    return level, death


def test_labels_world_and_cutscene() -> None:
    level, death = _fixture()
    lab = derive_labels("cap", "u0", Path("."), level, death, None)
    a, b = 426 + CUT_CORE[0], 426 + CUT_CORE[1]
    assert (lab[a:b] == IDX["CUTSCENE"]).all()
    assert lab[426 + WORLD_START - 1] == -1
    assert (lab[426 + WORLD_START:] == IDX["WORLD"]).all()
    # non-p2 corpus: no menu labels even though level==1 early
    assert (lab[:426][lab[:426] >= 0] == IDX["CUTSCENE"]).sum() >= 0
    assert IDX["TITLE"] not in lab and IDX["FILE_SELECT"] not in lab
    print("ok test_labels_world_and_cutscene")


def test_labels_exclusions_and_death() -> None:
    level, death = _fixture()
    death[1200:1230] = 1
    lab = derive_labels("cap", "u0", Path("."), level, death, None)
    # death fade [t-60, t+240) excluded from WORLD
    assert lab[1200] == -1 and lab[1150] == -1 and lab[1439] == -1
    assert lab[1441] == IDX["WORLD"]
    print("ok test_labels_exclusions_and_death")


def test_labels_menu_with_assertion() -> None:
    level, death = _fixture()
    with tempfile.TemporaryDirectory() as td:
        good = _menu_dir(Path(td))
        lab = derive_labels("p2", "u0", good, level, death, None)
        assert (lab[TITLE_WIN[0]:TITLE_WIN[1]] == IDX["TITLE"]).all()
        assert (lab[FS_START:426 - 12] == IDX["FILE_SELECT"]).all()
    with tempfile.TemporaryDirectory() as td:
        bad = _menu_dir(Path(td), bright_ok=False)
        lab = derive_labels("p2", "u0", bad, level, death, None)
        assert IDX["TITLE"] not in lab \
            and IDX["FILE_SELECT"] not in lab
        assert (lab[426 + WORLD_START:] == IDX["WORLD"]).all()
    print("ok test_labels_menu_with_assertion")


def test_labels_provisional_windows() -> None:
    level, death = _fixture()
    level[900:] = 6
    level[1000:] = 9
    wins = [{"flip": 1000, "act": [1002, 1030],
             "dialog": [1034, 1086]}]
    lab = derive_labels("p2", "u0", Path("/nonexistent"), level,
                        death, wins)
    assert (lab[1002:1030] == IDX["ACT_SELECT"]).all()
    assert (lab[1034:1086] == IDX["DIALOG"]).all()
    print("ok test_labels_provisional_windows")


def test_masked_class_law() -> None:
    assert not (set(ACTIVE) & set(MASKED))
    W = np.zeros((384, len(ACTIVE)), np.float32)
    try:
        ScreenHead(W, np.zeros(len(ACTIVE)), np.zeros(384),
                   np.ones(384), 0.5,
                   classes=ACTIVE[:-1] + ("SAVE_PROMPT",))
        raise RuntimeError("masked class accepted")
    except AssertionError:
        pass
    print("ok test_masked_class_law")


def test_head_predict_abstain_roundtrip() -> None:
    # scores = first len(ACTIVE) dims of the feat
    k = len(ACTIVE)
    W = np.zeros((384, k), np.float32)
    for i in range(k):
        W[i, i] = 8.0
    head = ScreenHead(W, np.zeros(k, np.float32),
                      np.zeros(384, np.float32),
                      np.ones(384, np.float32), 0.9)
    f = np.zeros((3, 384), np.float32)
    f[0, IDX["WORLD"]] = 1.0                    # clear WORLD
    f[1, IDX["TITLE"]] = 1.0
    f[1, IDX["DIALOG"]] = 1.0                   # tie -> abstain
    f[2, IDX["CUTSCENE"]] = 1.0
    out = head.predict(f)
    assert out[0][0] == "WORLD" and out[0][1] > 0.9
    assert out[1][0] is None
    assert out[2][0] == "CUTSCENE"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "head.npz"
        head.save(p, {"instrument": "test"})
        h2 = ScreenHead.load(p)
        assert h2.classes == tuple(ACTIVE) and h2.tau == head.tau
        out2 = h2.predict(f)
        assert [x[0] for x in out2] == [x[0] for x in out]
        assert (Path(td) / "head.npz.provenance.json").exists()
    print("ok test_head_predict_abstain_roundtrip")


def test_score_screen_gate_golden() -> None:
    """Known-answer fixture pinning the D21-F4 repair: pooled
    precision must differ from recall-among-named exactly when
    other truth classes leak predictions into a class."""
    bars = {"SR_prec": 0.98, "SR_cover": 0.80, "SR_min_n": 4}
    preds = {
        # truth A: 8 named A, 2 abstain -> recall-among-named 1.0,
        # coverage .8
        "A": ["A"] * 8 + [None] * 2,
        # truth B: 5 named B, 5 leak to A -> precision A = 8/13
        "B": ["B"] * 5 + ["A"] * 5,
        # truth C: n=2 < min_n -> NOT-RUNNABLE
        "C": ["C", "C"],
    }
    s = score_screen_gate(preds, bars, gated=("A", "B", "C"))
    pa = s["per_class"]["A"]
    assert pa["recall_among_named"] == 1.0        # the r1 statistic
    assert abs(pa["precision"] - 8 / 13) < 1e-12  # the r2 statistic
    assert pa["coverage"] == 0.8
    assert pa["n_predictions_of_class"] == 13
    pb = s["per_class"]["B"]
    assert pb["precision"] == 1.0 and pb["coverage"] == 1.0
    assert pb["recall_among_named"] == 0.5
    assert s["confusions_of_named"]["B"] == {"A": 5}
    # verdicts: A fails on precision (8/13 < .98), B fails coverage?
    # no — B coverage 1.0, precision 1.0 -> True; A -> False;
    # C -> NOT-RUNNABLE, excluded from all_pass (binding rule S16-b)
    assert s["verdicts"] == {"SR_A": False, "SR_B": True,
                             "SR_C": "NOT-RUNNABLE"}
    assert s["all_pass"] is False
    assert s["not_runnable"] == ["SR_C"]
    # all-runnable-pass case
    s2 = score_screen_gate({"A": ["A"] * 8 + [None],
                            "B": ["B"] * 8}, bars,
                           gated=("A", "B", "C"))
    assert s2["verdicts"]["SR_A"] is True
    assert s2["verdicts"]["SR_B"] is True
    assert s2["verdicts"]["SR_C"] == "NOT-RUNNABLE"
    assert s2["all_pass"] is True                 # runnable-only
    # rule 7 (D22 R3b): masked classes MUST appear in the machine-
    # readable not_runnable list — the r3 artifact's empty list is
    # the pinned wrong neighbour
    s3 = score_screen_gate({"A": ["A"] * 8 + [None]}, bars,
                           gated=("A",), masked=("M1", "M2"))
    assert s3["all_pass"] is True
    assert len(s3["not_runnable"]) == 2
    assert s3["not_runnable"][0].startswith("SR_M1 (masked class")
    assert s3["not_runnable"][1].startswith("SR_M2 (masked class")
    print("ok test_score_screen_gate_golden")


if __name__ == "__main__":
    test_labels_world_and_cutscene()
    test_labels_exclusions_and_death()
    test_labels_menu_with_assertion()
    test_labels_provisional_windows()
    test_masked_class_law()
    test_head_predict_abstain_roundtrip()
    test_score_screen_gate_golden()
    print("all screenread tests pass")
