import json
from types import SimpleNamespace

import numpy as np

from couch.memory.ledger import row
from couch.memory.replay import GOAL, TABLES
from couch.teacher.guards import FAMILY, SOURCE
from scripts import m5


def test_owner_score_distinguishes_entries_star_counter_and_verified_events(tmp_path, monkeypatch):
    goals = np.zeros(3, GOAL)
    goals["valid"][1:] = 1
    goals["family"][1] = FAMILY.index("text")
    goals["family"][2] = FAMILY.index("place")
    goals["source"][1:] = SOURCE.index("teacher")
    replay = SimpleNamespace(goals=goals, jpeg=lambda t: b"frame")

    class Recorded:
        def __len__(self):
            return 8

        def __getattr__(self, name):
            return getattr(replay, name)

    rows = [
        row("crossing", t=2),
        row("crossing", t=4),
        row("root_event", t=6),
        row("completion", t=2, instance=1),
        row("completion", t=4, instance=2),
        row("completion", t=5, instance=1, soft=1),
    ]
    ledger = np.zeros(len(rows), TABLES["ledger"])
    for i, entry in enumerate(rows):
        for name, value in entry.items():
            ledger[i][name] = value
    monkeypatch.setattr(m5.Replay, "open", lambda *args: Recorded())
    monkeypatch.setattr(m5.Table, "open", lambda *args: SimpleNamespace(rows=ledger))
    monkeypatch.setattr(
        m5.cv2, "VideoWriter", lambda *args: SimpleNamespace(write=lambda frame: None, release=lambda: None)
    )
    monkeypatch.setattr(m5.cv2, "imdecode", lambda *args: np.zeros((240, 320, 3), np.uint8))
    levels, stars = [16, 16, 6, 6, 9, 9, 9, 9], [0, 0, 0, 0, 0, 0, 1, 1]
    (tmp_path / "telem.bin").write_bytes(
        b"".join(
            m5.TELEM.pack(t, level, 1, 0, 0, star, 0, 0, 0)
            for t, (level, star) in enumerate(zip(levels, stars, strict=True))
        )
    )
    np.arange(8, dtype="<f8").tofile(tmp_path / "wall.bin")
    result = m5.score(tmp_path)
    assert result["castle"]["verified_tick"] == 2
    assert result["painting"]["verified_tick"] == 4
    assert result["star"]["telemetry_tick"] == result["star"]["verified_tick"] == 6
    assert result["star"]["maximum_count"] == 1
    assert result["verified_nonplace_completions"] == 1
    assert json.loads((tmp_path / "m5.json").read_text()) == result
