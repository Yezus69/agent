"""GOLDEN — rl.calibrate: the known-answer pairs, and the kill condition.

WHY THESE FAMILIES AND NOT OTHERS. Every one of them is derived from the
adapter's own channels and from nothing else -- no judgement, no reward,
no human's opinion about the game. Two of them are this repo's own null
laws turned on the judge:

  * APPROACH_VS_RETREAT is the MOVEMENT-MATCHED NULL, which findings.md
    makes binding on any navigation claim ("invisible-target steering
    refuted across 3 families / 9 instrument directions vs
    movement-matched floors"). Equal travel, opposite direction.
  * STAND_VS_APPROACH is the AIM-VS-WALK control. This program's law,
    measured twice, is that a visual signal at range is an ORIENTATION
    signal and an agent satisfies it by AIMING rather than travelling.
    A judge -- or a distilled net -- that prefers the branch which stayed
    put has reproduced that failure, and this is the pair that says so in
    an hour instead of in five.

What this suite proves, and what each test would catch:

  1. DEATH IS SCORED THE RIGHT WAY ROUND and is available with no
     external reference at all, which is why the kill condition rests on
     it: on a new game, with no mined portal, it still works.
  2. A MOVEMENT-MATCHED PAIR IS ACTUALLY MATCHED. If the tolerance were
     ever loosened into "one moved more", the family would be measuring
     a different and much easier question under the same name.
  3. THE STAND-VS-APPROACH PAIR REQUIRES ONE BRANCH TO HAVE STOOD STILL,
     so it cannot quietly become a second approach-vs-retreat.
  4. A PAIR WITH NO SEPARATION IS NOT MINTED. Ground truth that is a coin
     flip is worse than no ground truth.
  5. THE REFERENCE IS READ, NEVER TYPED. With no portal memory the
     directional families are SKIPPED and the skip is counted.
  6. SCORING IGNORES REFUSED AND TIE ROWS, and reports how many it
     ignored -- a judge that is right whenever it commits but almost
     never commits must not hide behind a good accuracy.
  7. THE KILL CONDITION IS DECIDABLE BY A MACHINE, in all three states:
     killed, alive, and not-enough-evidence-yet.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.calibrate import (  # noqa: E402
    CalibrationMiner, STRONG_FAMILIES, kill_check, load_reference, score)


def _record(index: int, branches: list, position=(0.0, 0.0, 0.0),
            scene=(1, 1)) -> dict:
    return {"index": index, "horizon": 20,
            "fork_position": list(position), "fork_scene": list(scene),
            "branches": branches}


def _branch(end, *, alive=True, displacement=None, counter=0, scene=(1, 1)):
    end = list(end)
    if displacement is None:
        displacement = sum(v * v for v in end) ** 0.5
    return {"end_position": end, "end_scene": list(scene), "alive": alive,
            "displacement": float(displacement), "counter_delta": int(counter),
            "chunk": [], "source": "policy"}


REFERENCE = {(1, 1): [1000.0, 0.0, 0.0]}


def test_death_is_scored_the_right_way_round_with_no_reference():
    miner = CalibrationMiner(reference={})
    pairs = miner.mine_one(_record(0, [
        _branch((10.0, 0.0, 0.0), alive=False),
        _branch((20.0, 0.0, 0.0), alive=True)]))
    deaths = [p for p in pairs if p.family == "death"]
    assert len(deaths) == 1, pairs
    pair = deaths[0]
    assert pair.winner == 1, "the survivor is the better branch"
    assert pair.truth == -1.0, (
        "truth is +1 when branch i wins; i died here, so it must be -1")
    assert "death" in STRONG_FAMILIES, (
        "the kill condition rests on the families that need no reference")


def test_a_movement_matched_pair_is_actually_matched():
    miner = CalibrationMiner(REFERENCE, match_tolerance=0.15,
                             approach_margin=100.0)
    # Both travelled 300; one ended 300 nearer the reference and one 300
    # further. Equal motion, opposite direction.
    pairs = miner.mine_one(_record(0, [
        _branch((300.0, 0.0, 0.0), displacement=300.0),
        _branch((-300.0, 0.0, 0.0), displacement=300.0)]))
    matched = [p for p in pairs if p.family == "approach_vs_retreat"]
    assert len(matched) == 1, pairs
    assert matched[0].winner == 0, matched[0].meta()
    # Unequal travel must NOT be minted as movement-matched.
    loose = miner.mine_one(_record(1, [
        _branch((300.0, 0.0, 0.0), displacement=300.0),
        _branch((-80.0, 0.0, 0.0), displacement=80.0)]))
    assert not [p for p in loose if p.family == "approach_vs_retreat"], (
        "a pair whose travels differ by 73% is not movement-matched; "
        "calling it one turns the null into 'one moved more'")


def test_stand_vs_approach_requires_a_branch_that_stood_still():
    miner = CalibrationMiner(REFERENCE, stand_threshold=60.0,
                             approach_margin=100.0)
    pairs = miner.mine_one(_record(0, [
        _branch((5.0, 0.0, 0.0), displacement=5.0),        # stood
        _branch((400.0, 0.0, 0.0), displacement=400.0)]))  # walked
    stand = [p for p in pairs if p.family == "stand_vs_approach"]
    assert len(stand) == 1, pairs
    assert stand[0].winner == 1, (
        "walking toward the reference beats staying put; the opposite "
        "answer is the aim-not-walk failure this program has measured "
        "twice")
    # Two movers is not this family.
    both = miner.mine_one(_record(1, [
        _branch((400.0, 0.0, 0.0), displacement=400.0),
        _branch((-400.0, 0.0, 0.0), displacement=400.0)]))
    assert not [p for p in both if p.family == "stand_vs_approach"], both


def test_a_pair_with_no_separation_is_not_minted():
    miner = CalibrationMiner(REFERENCE, approach_margin=120.0)
    pairs = miner.mine_one(_record(0, [
        _branch((300.0, 0.0, 0.0), displacement=300.0),
        _branch((290.0, 0.0, 0.0), displacement=300.0)]))
    assert not [p for p in pairs if p.family != "death"], (
        "a 10-unit difference in distance-to-reference is a coin flip; "
        "minting it as ground truth poisons the accuracy number")


def test_the_reference_is_read_and_never_typed():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "portals.json"
        path.write_text(json.dumps({"portals": [
            {"scene": [1, 1], "position": [10.0, 0.0, 0.0],
             "observations": 3},
            {"scene": [1, 1], "position": [99.0, 0.0, 0.0],
             "observations": 162}]}), encoding="ascii")
        reference = load_reference(path)
    assert reference[(1, 1)] == [99.0, 0.0, 0.0], (
        "the most-observed portal is the one the record supports")
    assert load_reference(None) == {}
    # With no reference the directional families are SKIPPED and counted,
    # never silently replaced by something typed.
    miner = CalibrationMiner({})
    miner.mine_one(_record(0, [_branch((300.0, 0.0, 0.0)),
                               _branch((-300.0, 0.0, 0.0))]))
    assert miner.skipped.get("no_reference") == 1, miner.skipped


def test_scoring_ignores_refused_and_tie_rows_and_says_how_many():
    rows = [
        {"family": "death", "truth": +1.0, "m": +2.0, "usable": True,
         "horizon": 20},
        {"family": "death", "truth": -1.0, "m": -1.5, "usable": True,
         "horizon": 20},
        {"family": "death", "truth": +1.0, "m": -3.0, "usable": True,
         "horizon": 20},
        {"family": "death", "truth": +1.0, "m": +9.0, "usable": False,
         "horizon": 20},          # refused as position bias
        {"family": "death", "truth": +1.0, "m": +0.01, "usable": True,
         "horizon": 20},          # a tie
    ]
    report = score(rows, tie_floor=0.1)
    assert report["overall"]["n"] == 3, report["overall"]
    assert abs(report["overall"]["accuracy"] - 2.0 / 3.0) < 1e-3, report
    assert report["refused"] == {"unusable": 1, "tie": 1}, report["refused"]
    assert report["by_horizon"]["20"]["n"] == 3, report["by_horizon"]


def test_the_kill_condition_is_decidable_in_all_three_states():
    def rows(n: int, correct: int):
        out = []
        for i in range(n):
            out.append({"family": "death", "truth": +1.0,
                        "m": (+2.0 if i < correct else -2.0),
                        "usable": True, "horizon": 20})
        return out

    thin = kill_check(score(rows(8, 8)), min_n=20)
    assert thin["verdict"] == "insufficient_strong", thin
    assert "directional" in thin, (
        "an under-powered strong family must still report what evidence "
        "DOES exist, or the run reads as a silence")

    dead = kill_check(score(rows(60, 30)), min_n=20)
    assert dead["verdict"] == "killed", dead
    assert "findings.md" in dead["sentence"], (
        "the kill sentence has to say where the numbers go")

    alive = kill_check(score(rows(60, 52)), min_n=20)
    assert alive["verdict"] == "alive", alive
    assert alive["strong"]["ci_low"] > 0.5, alive


def test_at_any_horizon_is_a_disjunction():
    """A judge that works at four seconds and not at one is not killed."""

    rows = ([{"family": "counter", "truth": +1.0, "m": -2.0, "usable": True,
              "horizon": 10} for _ in range(30)]
            + [{"family": "counter", "truth": +1.0, "m": +2.0,
                "usable": True, "horizon": 40} for _ in range(30)])
    report = score(rows)
    verdict = kill_check(report, min_n=20)
    assert verdict["verdict"] == "alive", verdict
    assert verdict["horizons_beating_chance"] == ["40"], verdict


def test_the_module_names_no_game():
    import re

    banned = re.compile(
        r"\b(sm64|mario|luigi|bowser|castle|painting|bob[- ]?omb|nintendo|"
        r"coin|goomba|koopa)\b", re.IGNORECASE)
    source = (REPO / "scripts" / "core" / "rl" / "calibrate.py").read_text(
        encoding="utf-8")
    hits = banned.findall(source)
    assert not hits, f"rl/calibrate.py names a game: {hits}"
    assert "rl.games" not in source


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_calibrate")
