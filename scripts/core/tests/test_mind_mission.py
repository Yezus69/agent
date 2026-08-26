"""Mission plans bind named arrivals to steps and persist grounded state."""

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


def v(offset: float) -> list:
    """Return a uniform view vector for distance checks."""

    return [float(offset)] * 192  # mission is view-dimension agnostic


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
    grounded = mission.ground("the castle door", v(1.0), (16, 1), 7)
    assert grounded == {"step": 2, "first_arrival": True,
                        "confirmations": 1}, grounded
    # any iterable of 192 floats is a view
    grounded = mission.ground("stone bridge", tuple(v(2.0)), (16, 1), -1)
    assert grounded == {"step": 1, "first_arrival": True,
                        "confirmations": 1}, grounded
    assert mission.ground("zzz qqq", v(0.0), (16, 1), -1) is None
    binding = mission.steps[1]["bindings"][0]
    assert binding["bank_index"] == 7
    assert binding["view"] == v(1.0) and binding["scene"] == [16, 1]
    # An UNPAID milestone stays claimable (a verdict can outlive its
    # leg); once the caller pays and marks it, exact names pay once.
    again = mission.ground("castle door", v(1.01), (16, 1), 8)
    assert again["first_arrival"] is True, again
    mission.mark_paid("the castle door")
    again = mission.ground("castle door", v(1.01), (16, 1), 8)
    assert again == {"step": 2, "first_arrival": False,
                     "confirmations": 3}, again
    # binding cap: newest 8 kept
    for i in range(12):
        mission.ground("castle door", v(float(i)), (16, 1), i)
    assert len(mission.steps[1]["bindings"]) == 8
    print("PASS grounding_binds_by_words")


def test_milestone_needs_corroboration() -> None:
    """A milestone needs repeated visual evidence from the same scene."""

    mission = Mission()
    mission.load_plan(PLAN)
    # One report is not enough.
    first = mission.ground("castle door", v(0.0), (16, 1), 0,
                           confirm=3, radius=1.0)
    assert first["first_arrival"] is False and first["confirmations"] == 1
    # A distant view does not corroborate the first report.
    far = mission.ground("castle door", v(5.0), (16, 1), 1,
                         confirm=3, radius=1.0)
    assert far["confirmations"] == 1, far
    # A nearby view from another scene does not corroborate it either.
    other = mission.ground("castle door", v(0.02), (6, 1), 2,
                           confirm=3, radius=1.0)
    assert other["confirmations"] == 1, other
    # Three nearby views in one scene do corroborate it.
    second = mission.ground("castle door", v(0.02), (16, 1), 3,
                            confirm=3, radius=1.0)
    assert second["confirmations"] == 2 and not second["first_arrival"]
    third = mission.ground("castle door", v(0.01), (16, 1), 4,
                           confirm=3, radius=1.0)
    assert third["confirmations"] == 3 and third["first_arrival"] is True
    # Grounding PROPOSES the milestone; only the caller's payment
    # consumes it, so a bonus refused for a dead leg stays claimable.
    assert mission.paid == []
    mission.mark_paid("castle door")
    assert mission.paid == [["castle", "door"]]
    fourth = mission.ground("castle door", v(0.015), (16, 1), 5,
                            confirm=3, radius=1.0)
    assert fourth["first_arrival"] is False
    print("PASS milestone needs visual corroboration")


def test_viewless_arrival_binds_but_never_corroborates() -> None:
    """A viewless arrival binds but cannot corroborate a place."""

    mission = Mission()
    mission.load_plan(PLAN)
    blind = mission.ground("castle door", None, (16, 1), 0,
                           confirm=2, radius=1.0)
    assert blind == {"step": 2, "first_arrival": False,
                     "confirmations": 0}, blind
    assert mission.steps[1]["bindings"][0]["view"] is None
    assert mission.steps[1]["arrivals"] == 1
    # A viewed arrival cannot pair with the viewless one.
    seen = mission.ground("castle door", v(0.0), (16, 1), 1,
                          confirm=2, radius=1.0)
    assert seen["confirmations"] == 1 and seen["first_arrival"] is False
    # Two nearby viewed arrivals can corroborate each other.
    near = mission.ground("castle door", v(0.01), (16, 1), 2,
                          confirm=2, radius=1.0)
    assert near["confirmations"] == 2 and near["first_arrival"] is True
    # Viewed bindings serve newest first; viewless ones never serve.
    # (Confirmation just certified the step, so read its bindings
    # directly — current_views has correctly moved to the next step.)
    views = [b["view"] for b in reversed(mission.steps[1]["bindings"])
             if b.get("view") is not None]
    assert views == [v(0.01), v(0.0)]
    print("PASS viewless arrival binds but never corroborates")


def test_current_step_logic() -> None:
    mission = Mission()
    mission.load_plan(PLAN)
    assert mission.current_step()["index"] == 1     # nothing known yet
    # An unverified claim cannot advance past the evidence frontier: one
    # hallucinated 'STEP: 6' must not aim the whole curriculum at places
    # the agent has never proven it reached.
    mission.observe_step_report(3)
    assert mission.current_step()["index"] == 1
    # One arrival claim never certifies; CONFIRMED grounding does — a
    # whole course is one scene, so without in-course certification the
    # frontier deadlocks between the last portal and the objective. The
    # hallucination guard lives upstream: the judge's proximity verdict
    # plus view-consistent repeat confirmations.
    mission.ground("stone bridge", v(0.0), (16, 1), 0, confirm=2)
    assert mission.steps[0]["certified"] is False
    assert mission.current_step()["index"] == 1
    mission.ground("stone bridge", v(0.01), (16, 1), 1, confirm=2)
    assert mission.steps[0]["certified"] is True
    assert mission.current_step()["index"] == 2
    # A first-ever scene discovery is hard evidence too: it certifies
    # the step being worked (unbound steps cannot be contradicted), and
    # the claim of 3 clamps to the new frontier.
    mission.observe_scene_entry(new_scene=True)
    assert mission.steps[1]["certified"] is True
    assert mission.current_step()["index"] == 3
    mission.observe_scene_entry(new_scene=True)
    mission.observe_step_report(99)
    assert mission.current_step()["index"] == 3     # clamped to real steps
    assert mission.current_views() == []            # step 3 has no bindings
    mission.ground("the painting", v(9.0), (5, 1), 4)
    assert mission.current_views() == [v(9.0)]
    mission.ground("bob-omb painting", None, (5, 1), 5)   # viewless binds
    mission.ground("the painting", v(9.5), (5, 1), 6)
    assert mission.current_views() == [v(9.5), v(9.0)]    # newest first
    line = mission.status_line()
    assert "step 3" in line and "STEP:" in line
    # A re-crossing into a known scene counts but never certifies.
    before = mission.report()["certified"]
    mission.observe_scene_entry(new_scene=False)
    assert mission.report()["certified"] == before
    print("PASS current_step_logic")


def test_certification_needs_launch_attribution() -> None:
    """A discovery certifies a BOUND step only when launched from its
    own grounded place — the observed wrong-door courtyard entry must
    not certify 'enter the painting'."""

    mission = Mission()
    mission.load_plan(PLAN)
    # Bind step 3 (the painting) without certifying it.
    mission.ground("bob-omb painting", v(9.0), (6, 1), 0, confirm=3)
    mission.observe_step_report(3)
    step = mission.current_step()
    assert step["index"] == 1                      # frontier holds at 1
    mission.observe_scene_entry(new_scene=True)    # unbound step 1: done
    mission.observe_scene_entry(new_scene=True)    # unbound step 2: done
    assert mission.current_step()["index"] == 3
    # Launched far from the painting binding: somewhere else's discovery.
    mission.observe_scene_entry(new_scene=True, launch_view=v(50.0))
    assert mission.steps[2]["certified"] is False
    # Launched without a view: conservative, no certification.
    mission.observe_scene_entry(new_scene=True)
    assert mission.steps[2]["certified"] is False
    # A launch DECK spanning the portal's transition animation and the
    # real launch place attributes by its nearest row: the animation
    # frame alone had defeated single-view attribution. Novelty is NOT
    # required for a bound step — a repeat transit from its own place
    # is the same evidence (requiring it deadlocked the frontier).
    mission.observe_scene_entry(new_scene=False,
                                launch_view=[v(50.0), v(9.05)])
    assert mission.steps[2]["certified"] is True
    print("PASS certification needs launch attribution")


def test_aim_places_fall_back_to_the_launchpad() -> None:
    """Route aims: the current step's bound places, else the newest
    earlier bound step — an unbound frontier still has a route to where
    its work begins."""

    mission = Mission()
    mission.load_plan(PLAN)
    assert mission.aim_places() == []              # nothing bound yet
    mission.ground("stone bridge", v(1.0), (16, 1), 0)
    mission.ground("castle door", v(2.0), (16, 1), 1)
    # Discoveries launched from each step's own bound place certify it.
    mission.observe_scene_entry(new_scene=True, launch_view=v(1.0))
    mission.observe_scene_entry(new_scene=True, launch_view=v(2.0))
    mission.observe_step_report(3)
    assert mission.current_step()["index"] == 3
    # Step 3 is unbound: aims fall back to step 2's door binding.
    places = mission.aim_places()
    assert places == [(v(2.0), [16, 1])], places
    # Once the frontier step binds, its own places take over.
    mission.ground("the painting", v(9.0), (5, 1), 2)
    assert mission.aim_places() == [(v(9.0), [5, 1])]
    print("PASS aim places fall back to the launchpad")


def test_paid_names_block_exact_matches_only() -> None:
    """One paid name must not consume every future milestone that shares
    a single token: a hallucinated 'king bob-omb' cannot swallow the
    genuine 'bob-omb battlefield'."""

    mission = Mission()
    mission.load_plan(PLAN)
    first = mission.ground("king bob-omb", v(0.0), (16, 1), 0)
    assert first["first_arrival"] is True
    mission.mark_paid("king bob-omb")
    other = mission.ground("bob-omb battlefield painting", v(4.0),
                           (16, 1), 1)
    assert other["first_arrival"] is True, (
        "a shared token must not block a different named place")
    mission.mark_paid("bob-omb battlefield painting")
    again = mission.ground("king bob-omb", v(0.01), (16, 1), 2)
    assert again["first_arrival"] is False, "exact names still pay once"
    print("PASS paid names block exact matches only")


def test_stars_and_broad_numbering_advance_the_mission() -> None:
    """A star certifies the step being worked, and the parser accepts
    the numbering styles driver models actually produce."""

    mission = Mission()
    mission.load_plan(PLAN)
    assert mission.current_step()["index"] == 1
    mission.observe_star()
    assert mission.steps[0]["certified"] is True
    assert mission.current_step()["index"] == 2

    styled = Mission()
    n = styled.load_plan("Step 1: cross the stone bridge\n"
                         "**2.** open the castle door\n"
                         "- 3. enter the painting\n"
                         "4: collect the star\n")
    assert n == 4, n
    assert [s["index"] for s in styled.steps] == [1, 2, 3, 4]
    assert "bridge" in styled.steps[0]["tokens"]
    assert "star" in styled.steps[3]["tokens"]
    print("PASS stars certify and broad numbering parses")


def test_replan_merge_and_persistence() -> None:
    mission = Mission()
    mission.load_plan(PLAN)
    mission.ground("castle door", v(0.25), (16, 1), 2)
    mission.mark_paid("castle door")               # the caller paid it
    mission.ground("castle door", None, (16, 1), 3)     # viewless persists too
    mission.observe_step_report(2)
    mission.observe_scene_entry()
    # Reworded steps keep bindings when their tokens still match.
    mission.load_plan("1. Approach the castle.\n2. Go through the door.\n")
    door_step = mission.steps[1]
    assert door_step["bindings"], "door binding lost across replan"
    assert mission.paid, "paid registry lost across replan"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mission.json"
        mission.save(path)
        loaded = Mission()
        assert loaded.load(path)
        assert loaded.to_dict() == mission.to_dict()
        assert loaded.report() == mission.report()
        assert loaded.paid == mission.paid
    report = mission.report()
    assert report["scene_entries"] == 1 and report["bound"] >= 1
    print("PASS replan_merge_and_persistence")


if __name__ == "__main__":
    test_parse_and_tokens()
    test_grounding_binds_by_words()
    test_milestone_needs_corroboration()
    test_viewless_arrival_binds_but_never_corroborates()
    test_current_step_logic()
    test_certification_needs_launch_attribution()
    test_aim_places_fall_back_to_the_launchpad()
    test_paid_names_block_exact_matches_only()
    test_stars_and_broad_numbering_advance_the_mission()
    test_replan_merge_and_persistence()
    print("ALL PASS mind mission")
