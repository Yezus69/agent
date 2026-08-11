"""GOLDEN — rl.claim: the ring-1 scorer.

Everything a capability claim is ever built from comes out of BootScore,
so its arithmetic is checked directly. A quiet bug here would not break
a run; it would report a number that isn't true, which is worse.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.adapter import GameState  # noqa: E402
from rl.claim import SCRIPTED_BASELINE, BootScore, checkpoint_shape  # noqa: E402
from rl.games.sm64 import LEVEL_CASTLE_GROUNDS, LEVEL_TITLE  # noqa: E402


def state(x=0.0, y=0.0, z=0.0, *, level=LEVEL_CASTLE_GROUNDS, area=1,
          stars=0, alive=True, valid=True) -> GameState:
    return GameState(valid=valid, position=(x, y, z), counters=(stars,),
                     scene=(level, area), alive=alive, frozen=False,
                     in_world=level >= 4)


def test_a_boot_that_never_leaves_the_menu() -> None:
    score = BootScore("b0", "random")
    for _ in range(10):
        score.observe(state(level=LEVEL_TITLE))
    row = score.row()
    assert row["reached_world"] is False
    assert row["success"] is False and row["stars_gained"] == 0
    assert row["max_displacement"] == 0.0
    assert row["final_scene"] == [LEVEL_TITLE, 1]
    assert row["play_ticks"] == 10


def test_displacement_and_path_length() -> None:
    score = BootScore("b1", "random")
    score.observe(state(level=LEVEL_TITLE))
    for x in (0.0, 300.0, 600.0, 300.0, 0.0):
        score.observe(state(x=x))
    row = score.row()
    assert row["reached_world"] is True
    # furthest point reached vs total ground covered
    assert row["max_displacement"] == 600.0
    assert row["path_length"] == 1200.0


def test_invalid_samples_are_skipped() -> None:
    score = BootScore("b2", "random")
    score.observe(GameState.invalid())
    score.observe(state(x=10.0))
    score.observe(GameState.invalid())
    assert score.row()["play_ticks"] == 1


def test_star_gain_is_measured_against_the_boot_start() -> None:
    score = BootScore("b3", "checkpoint")
    score.observe(state(level=LEVEL_TITLE))
    for _ in range(3):
        score.observe(state(x=10.0, stars=0))
    score.observe(state(x=20.0, stars=1))
    score.observe(state(x=30.0, stars=1))
    row = score.row()
    assert row["stars_start"] == 0 and row["stars_max"] == 1
    assert row["stars_gained"] == 1 and row["success"] is True


def test_deaths_count_rising_edges_only() -> None:
    score = BootScore("b4", "random")
    for alive in (True, False, False, False, True, True, False, True):
        score.observe(state(alive=alive))
    assert score.row()["telemetry_deaths"] == 2


def test_scene_changes_are_deduplicated_runs() -> None:
    score = BootScore("b5", "random")
    for level in (LEVEL_TITLE, LEVEL_TITLE, LEVEL_CASTLE_GROUNDS,
                  LEVEL_CASTLE_GROUNDS, 6, 6, LEVEL_CASTLE_GROUNDS):
        score.observe(state(level=level))
    row = score.row()
    assert row["scenes"] == [[LEVEL_TITLE, 1], [LEVEL_CASTLE_GROUNDS, 1],
                             [6, 1], [LEVEL_CASTLE_GROUNDS, 1]]
    assert row["n_scene_changes"] == 3
    assert row["final_scene"] == [LEVEL_CASTLE_GROUNDS, 1]


def test_star_read_gating_matches_the_instruments_contract() -> None:
    """eye.StarRead is only valid on in-world keyframes, clear of a
    recent death or transition. Feeding it every tick produced phantom
    star events on the first claim runs; the gate is now checked."""

    score = BootScore("b7", "random")
    for _ in range(30):
        score.observe(state(x=1.0))
    assert score.ticks == 30
    assert score.star_read_allowed() is False      # not a keyframe tick
    for _ in range(10):
        score.observe(state(x=1.0))
    assert score.ticks == 40 and score.star_read_allowed() is True

    # a death shuts the reader for 240 decisions
    score.observe(state(alive=False))
    for _ in range(59):
        score.observe(state())
    assert score.ticks == 100 and score.star_read_allowed() is False
    for _ in range(200):
        score.observe(state())
    assert score.ticks == 300 and score.star_read_allowed() is True

    # so does leaving the world
    out = BootScore("b8", "random")
    for _ in range(40):
        out.observe(state(level=LEVEL_TITLE))
    assert out.star_read_allowed() is False


def test_row_is_json_safe_and_labels_its_arm() -> None:
    import json

    score = BootScore("b6", "babble")
    score.observe(state(x=1.0))
    row = score.row()
    assert row["arm"] == "babble" and row["boot_id"] == "b6"
    assert json.loads(json.dumps(row)) == row
    assert row["pixel_instruments"] is False


def test_scripted_baseline_is_cited_not_invented() -> None:
    assert SCRIPTED_BASELINE["fresh_boot_entry_rate"] == 0.800
    assert SCRIPTED_BASELINE["n_boots"] == 20
    assert SCRIPTED_BASELINE["measured"] == "2026-08-08"
    assert "not re-run" in SCRIPTED_BASELINE["note"]


def test_checkpoint_shape_adopts_the_saved_geometry() -> None:
    import tempfile

    import torch

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ck.pt"
        torch.save({"config": {"obs_size": 64, "wm_deter": 128,
                               "run_name": "ignored"}}, path)
        shape = checkpoint_shape(path)
    assert shape == {"obs_size": 64, "wm_deter": 128}


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_claim")
