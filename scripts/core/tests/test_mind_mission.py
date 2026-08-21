"""GOLDEN — mind.mission: the reasoner's plan as grounded agent state.
CPU-only, no emulator, no VLM.

Load-bearing claims: numbered plans parse (with [DONE] marks stripped),
arrivals bind to the step whose words they share, the current step
follows the driver's own reports (clamped to real steps) with a
bindings fallback before any report, bindings SURVIVE a replan whose
steps still speak the same words, and the whole structure round-trips
through disk exactly.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from mind.mission import Mission, tokens         # noqa: E402

PLAN = """Some preamble the model wrote.
1. Run toward the large castle across the bridge.
2. Enter the big castle door to reach the Main Lobby. [DONE]
3) Jump into the Bob-omb Battlefield painting.
Lessons: none yet.
"""


def test_parse_and_tokens() -> None:
    mission = Mission()
    assert mission.load_plan(PLAN) == 3
    assert [s["index"] for s in mission.steps] == [1, 2, 3]
    assert "[DONE]" not in mission.steps[1]["text"]
    assert "castle" in mission.steps[0]["tokens"]
    assert "door" in mission.steps[1]["tokens"]
    assert tokens("the castle door") == {"castle", "door"}
    print("PASS parse_and_tokens")


def test_grounding_binds_by_words() -> None:
    mission = Mission()
    mission.load_plan(PLAN)
    grounded = mission.ground("the castle door", (100, 0, 200), (16, 1), 7)
    assert grounded == {"step": 2, "first_arrival": True,
                        "confirmations": 1}, grounded
    grounded = mission.ground("stone bridge", (50, 0, 60), (16, 1), -1)
    assert grounded == {"step": 1, "first_arrival": True,
                        "confirmations": 1}, grounded
    assert mission.ground("zzz qqq", (0, 0, 0), (16, 1), -1) is None
    assert mission.steps[1]["bindings"][0]["bank_index"] == 7
    # THE MILESTONE IS ONCE PER STEP EVER (the reward loop pays on it)
    again = mission.ground("castle door", (101, 0, 201), (16, 1), 8)
    assert again == {"step": 2, "first_arrival": False,
                     "confirmations": 2}, again
    # binding cap: newest 8 kept
    for i in range(12):
        mission.ground("castle door", (i, 0, 0), (16, 1), i)
    assert len(mission.steps[1]["bindings"]) == 8
    print("PASS grounding_binds_by_words")


def test_milestone_needs_corroboration() -> None:
    """L-64: language may PROPOSE progress; it cannot CERTIFY it.

    At HEAD 96fc95c a single token match paid a milestone. All six of
    run4's payments (+60, more than a star is worth) fired outdoors on
    one utterance apiece, 659 seconds before the agent had ever entered
    the castle, while the driver's own reported_step reached 9 ("Collect
    the Star") with 0 stars. A milestone now needs the same name
    confirmed at the same place, in the same scene, `confirm` times.
    """

    mission = Mission()
    mission.load_plan(PLAN)
    # one utterance is not a milestone
    first = mission.ground("castle door", (100, 0, 200), (16, 1), 0,
                           confirm=3, radius=400.0)
    assert first["first_arrival"] is False and first["confirmations"] == 1
    # a second sighting FAR AWAY does not corroborate the first
    far = mission.ground("castle door", (9000, 0, 9000), (16, 1), 1,
                         confirm=3, radius=400.0)
    assert far["confirmations"] == 1, far
    # nor does one in another scene
    other = mission.ground("castle door", (120, 0, 210), (6, 1), 2,
                           confirm=3, radius=400.0)
    assert other["confirmations"] == 1, other
    # three sightings of one place, in one scene, DO
    second = mission.ground("castle door", (120, 0, 210), (16, 1), 3,
                            confirm=3, radius=400.0)
    assert second["confirmations"] == 2 and not second["first_arrival"]
    third = mission.ground("castle door", (90, 0, 190), (16, 1), 4,
                           confirm=3, radius=400.0)
    assert third["confirmations"] == 3 and third["first_arrival"] is True
    assert mission.paid == [["castle", "door"]]
    # and it is paid exactly once, ever
    fourth = mission.ground("castle door", (95, 0, 195), (16, 1), 5,
                            confirm=3, radius=400.0)
    assert fourth["first_arrival"] is False
    print("PASS milestone needs corroboration (L-64)")


def test_current_step_logic() -> None:
    mission = Mission()
    mission.load_plan(PLAN)
    assert mission.current_step()["index"] == 1     # nothing known yet
    mission.ground("castle door", (1, 0, 2), (16, 1), 0)
    assert mission.current_step()["index"] == 2     # first bound step
    mission.observe_step_report(3)
    assert mission.current_step()["index"] == 3     # driver's claim wins
    mission.observe_step_report(99)
    assert mission.current_step()["index"] == 3     # clamped to real steps
    assert mission.current_positions() == []        # step 3 has no bindings
    mission.ground("the painting", (9, 9, 9), (5, 1), 1)
    assert mission.current_positions() == [[9.0, 9.0, 9.0]]
    line = mission.status_line()
    assert "step 3" in line and "STEP:" in line
    print("PASS current_step_logic")


def test_replan_merge_and_persistence() -> None:
    mission = Mission()
    mission.load_plan(PLAN)
    mission.ground("castle door", (5, 0, 5), (16, 1), 2)
    mission.observe_step_report(2)
    mission.observe_scene_entry()
    # a REPLAN with reworded steps keeps knowledge where words survive
    mission.load_plan("1. Approach the castle.\n2. Go through the door.\n")
    door_step = mission.steps[1]
    assert door_step["bindings"], "door binding lost across replan"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mission.json"
        mission.save(path)
        loaded = Mission()
        assert loaded.load(path)
        assert loaded.to_dict() == mission.to_dict()
        assert loaded.report() == mission.report()
    report = mission.report()
    assert report["scene_entries"] == 1 and report["bound"] >= 1
    print("PASS replan_merge_and_persistence")


if __name__ == "__main__":
    test_parse_and_tokens()
    test_grounding_binds_by_words()
    test_milestone_needs_corroboration()
    test_current_step_logic()
    test_replan_merge_and_persistence()
    print("ALL PASS mind mission")
