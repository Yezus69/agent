import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from scripts.decision_pairs import match, verdict


def test_prefers_late_choices_and_does_not_reuse_trials():
    pads = np.array([[0, 1, 1, 0], [0, 1, 0, 1]])[:, :, None]
    pairs = list(match(pads, [True, True, False, False]))
    assert pairs == [
        dict(t=1, win=0, loss=3, n_changed=1),
        dict(t=1, win=1, loss=2, n_changed=1),
    ]


def test_disagreements_without_action_changes_are_not_choices():
    pads = np.zeros((4, 4, 2), dtype=np.uint8)
    pads[2:, 3, 1] = 1
    assert not list(match(pads, [True, True, False, None]))
    assert list(match(pads, [True, None, False, False])) == [dict(t=2, win=0, loss=3, n_changed=2)]
    assert not list(match(pads, [True] * 4))


def test_missing_or_conflicting_judgments_are_not_failures(tmp_path):
    def write(phase, result):
        folder = tmp_path / phase / "0"
        folder.mkdir(parents=True, exist_ok=True)
        msg = {"content": json.dumps({"achieved": result})}
        (folder / "raw.json").write_text(json.dumps({"choices": [{"message": msg}]}))

    assert verdict(tmp_path, 0) is None
    write("effects", True)
    assert verdict(tmp_path, 0) is None
    write("confirm", False)
    assert verdict(tmp_path, 0) is None
    write("confirm", True)
    assert verdict(tmp_path, 0) is True
