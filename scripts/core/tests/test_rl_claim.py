"""GOLDEN — rl.claim: the ring-1 scorer, and the goal deck beside it.

Everything a capability claim is ever built from comes out of BootScore,
so its arithmetic is checked directly. A quiet bug here would not break
a run; it would report a number that isn't true, which is worse.

The goal path is held to the same standard. A goal image is legal in
ring 1 because it is pixels-derived data that rides with the checkpoint
the way the weights do -- and for no other reason -- so the four ways it
could stop being legal are each pinned below: a telemetry coordinate
reaching the policy, the goal being CHOSEN from telemetry at claim time,
a reasoner in the loop, and a hand-authored attempt order, which is a
route by another name (rule 3). The strongest of these is structural:
`GoalDeck` copies images and provenance strings out of the bank and the
ring-2 half is then not readable from the claim path at all, so a later
edit cannot leak a coordinate it does not hold.

And the honesty rule that outlives them: with no pixels-only achievement
test in this repo, `goals_achieved` is reported as null, never as the 0 a
reader would take for a measured failure.
"""

from __future__ import annotations

import dataclasses  # noqa: E402
import json  # noqa: E402
import sys
import tempfile  # noqa: E402
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.claim import (  # noqa: E402
    AGENT_MINTED_GOAL_SOURCES, SCRIPTED_BASELINE, BootScore, ClaimGoalCourse,
    GoalDeck, checkpoint_geometry, checkpoint_shape, merge_goal_reports,
    read_order, resolve_goal_dir)
from rl.config import Config  # noqa: E402
from rl.games.sm64 import LEVEL_CASTLE_GROUNDS, LEVEL_TITLE  # noqa: E402
from rl.goals import Goal, GoalBank  # noqa: E402
from rl.ring2 import PolicyObservation, Ring2Batch, Ring2Sample  # noqa: E402
from rl.vecenv import StepBatch  # noqa: E402

SIZE = 16


def state(x=0.0, y=0.0, z=0.0, *, level=LEVEL_CASTLE_GROUNDS, area=1,
          stars=0, alive=True, valid=True) -> GameState:
    return GameState(valid=valid, position=(x, y, z), counters=(stars,),
                     scene=(level, area), alive=alive, frozen=False,
                     in_world=level >= 4)


def goal_bank(n=3, size=SIZE) -> GoalBank:
    """Three goals, one of which a reasoner proposed rather than the agent."""

    bank = GoalBank(size, capacity=8)
    for i in range(n):
        bank.add(Goal(pixels=np.full((size, size, 3), 10 * (i + 1),
                                     dtype=np.uint8),
                      position=(100.0 * i, 5.0, -3.0), scene=(6, 1),
                      source=("hindsight" if i else "reasoner"),
                      label=f"g{i}", tick=7 * i))
    return bank


def batch_of(n, is_first=False, size=SIZE, obs=None) -> StepBatch:
    if obs is None:
        obs = tuple(PolicyObservation(np.zeros((size, size, 3), dtype=np.uint8))
                    for _ in range(n))
    return StepBatch(
        obs=obs, action=tuple([None] * n), reward=np.zeros(n, np.float32),
        is_first=np.full(n, bool(is_first)), is_terminal=np.zeros(n, bool),
        is_last=np.zeros(n, bool), valid=np.ones(n, bool),
        phase=tuple(["PLAY"] * n), episode_id=np.zeros(n, np.int64),
        telemetry=Ring2Batch(tuple(Ring2Sample.missing() for _ in range(n))),
        info=tuple({} for _ in range(n)))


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


def test_the_deck_cannot_read_a_coordinate() -> None:
    """The ring-2 half of a goal bank stays in the bank.

    A goal's position and scene are training labels. The claim path holds
    images and provenance strings and nothing else, so there is no
    coordinate in it to leak -- not through a bug, and not through a
    later edit that reached for one because it was there.
    """

    deck = GoalDeck.from_bank(goal_bank())
    assert len(deck) == 3 and deck.order_source == "bank_order"
    assert set(GoalDeck.__slots__) == {
        "images", "sources", "labels", "banks", "order_source", "path",
        "obs_size"}, (
        "GoalDeck grew a field: if it holds a position or a scene then the "
        "claim-time selector is able to choose a goal from telemetry")
    for name in ("position", "positions", "scene"):
        assert not hasattr(deck, name), f"the deck exposes {name}"
    blob = json.dumps({key: getattr(deck, key) for key in
                       ("sources", "labels", "banks", "order_source")})
    assert "100.0" not in blob and "-3.0" not in blob, blob

    # A goal a reasoner proposed may ride into a claim run -- it is
    # pixels-derived data like any other picture -- but it is not
    # competence, and the report names it.
    assert deck.source_counts() == {"hindsight": 2, "reasoner": 1}
    assert deck.given_sources() == ["reasoner"], (
        "a goal the agent did not mint from its own play went undisclosed; "
        "a headline may credit only the component that varied")
    assert "reasoner" not in AGENT_MINTED_GOAL_SOURCES


def test_the_attempt_order_comes_from_data_never_a_sequence() -> None:
    """An ordered list of places typed by a human is a route (rule 3)."""

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "goals"
        bank = goal_bank()
        bank.save(directory)
        assert read_order(directory, len(bank)) == (None, "bank_order"), (
            "with nothing measured the order must fall back to the bank's "
            "own, which is the order the agent's experience produced")
        (directory / "order.json").write_text(
            json.dumps({"order": [2, 0, 1], "source": "reach_from_anchor"}),
            encoding="ascii")
        assert read_order(directory, len(bank)) == ([2, 0, 1],
                                                    "reach_from_anchor")
        # A malformed order file is a silently different experiment.
        for junk in (json.dumps({"order": [9, 9]}), "{oops"):
            (directory / "order.json").write_text(junk, encoding="ascii")
            assert read_order(directory, len(bank)) == (None, "bank_order"), (
                f"a claim run obeyed an unreadable order file ({junk!r}) "
                f"instead of the bank's own order")
        (directory / "order.json").unlink()

        loaded = GoalBank.load(directory)
        deck = GoalDeck.from_bank(loaded, [2, 0, 1], "reach_from_anchor",
                                  directory)
        assert deck.banks == [2, 0, 1]
        assert int(deck.image(0)[0, 0, 0]) == 30, (
            "the deck reported an order it did not deal in")
        assert GoalDeck.from_bank(loaded, [1, 1, 5, 0]).banks == [1, 0], (
            "a duplicate or out-of-range index was trusted; the deck would "
            "hand out a goal twice or index past the bank mid-boot")


def test_the_goal_budget_is_derived_and_says_what_it_did_not_measure() -> None:
    """There is no honest pixels-only achievement test in this repo.

    The obvious one -- "the frame looks like the goal frame" in DINO
    space -- is the place-identity question this program measured and
    refuted at AUC 0.64 (findings.md, 2026-08-07), and a near-blind
    instrument wired to an advance rule hands the policy the wrong
    picture without ever saying so. So the rule is a decision budget, the
    budget is derived from the deck rather than typed, and the
    achievement count is reported as UNKNOWN.
    """

    deck = GoalDeck.from_bank(goal_bank())
    even = ClaimGoalCourse(deck, n_envs=1, hold_ticks=0, episode_ticks=3000)
    assert (even.hold_ticks, even.budget_default) == (1000, True), (
        "the default budget is not the episode split over the deck; a "
        "hand-typed number here is a route by the back door")

    course = ClaimGoalCourse(deck, n_envs=2, hold_ticks=3, episode_ticks=300)
    assert course.rule == "fixed_budget"
    seen = []
    for tick in range(9):
        batch = course.attach(batch_of(2, is_first=(tick == 0)))
        seen.append(int(batch.obs[0].goal[0, 0, 0]))
    assert seen == [10, 10, 10, 20, 20, 20, 30, 30, 30], seen
    # Exhausted: goal=None, and the policy's learned absent token takes
    # over rather than the last goal being held forever.
    batch = course.attach(batch_of(2))
    assert batch.obs[0].goal is None and course.cursor[0] == 3

    row = course.row(0)
    assert row["goals_handed_n"] == 3 and row["goals_exhausted"] is True
    assert row["goal_advances"] == ["budget", "budget", "budget"]
    assert [g["source"] for g in row["goals_handed"]] == [
        "reasoner", "hindsight", "hindsight"]
    report = course.report()
    assert report["goals_handed_n"] == 6 and report["given_goal_sources"] == [
        "reasoner"]
    assert report["achievement_measured"] is False
    assert report["goals_achieved"] is None, (
        "a run with no achievement test reported a number for goals reached; "
        "0 would be read as a measured failure, and it is not measured")
    assert "NOT MEASURED" in report["goals_achieved_note"]
    assert "NOT competence" in report["disclosure"]

    # A fresh boot starts the deck again -- the cursor is per instance
    # and must not carry over from the boot before it.
    batch = course.attach(batch_of(2, is_first=True))
    assert course.cursor[0] == 0 and int(batch.obs[0].goal[0, 0, 0]) == 10, (
        "boot 2 inherited boot 1's place in the deck, so every boot after "
        "the first is scored on a different course")


def test_an_injected_judge_advances_and_a_broken_one_cannot_stall() -> None:
    """The hook the missing instrument drops into, and its failure mode."""

    deck = GoalDeck.from_bank(goal_bank())

    class Judge:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, observation) -> bool:
            assert isinstance(observation, PolicyObservation), (
                "the judge was handed something other than pixels")
            self.calls += 1
            return self.calls % 2 == 0

    course = ClaimGoalCourse(deck, 1, hold_ticks=50, judge=Judge())
    assert course.rule == "pixels_judge+budget"
    for _ in range(6):
        course.attach(batch_of(1))
    assert course.achieved[0] == 2
    assert course.row(0)["goal_advances"] == ["achieved", "achieved"]

    class Broken:
        def __call__(self, observation) -> bool:
            raise RuntimeError("no head")

    course = ClaimGoalCourse(deck, 1, hold_ticks=2, judge=Broken())
    for _ in range(9):
        course.attach(batch_of(1))
    assert course.judge_failures >= 4, (
        "a judge that raises was silently treated as a judgement of 'not "
        "yet', which is how a dead instrument becomes the advance rule")
    assert course.achieved[0] == 0 and course.cursor[0] == 3, (
        "the budget backstop did not run under a broken judge, so the whole "
        "claim episode is spent on goal 0")


def test_the_reset_script_does_not_burn_the_deck() -> None:
    """No frame, no goal tick.

    An instance still in the reset script has no PolicyObservation at
    all, and the median reset is 492 decisions (M0). A course that
    counted those would spend the entire deck before the agent was ever
    in the world.
    """

    course = ClaimGoalCourse(GoalDeck.from_bank(goal_bank()), n_envs=2,
                             hold_ticks=2)
    obs = list(batch_of(2).obs)
    obs[1] = None
    out = course.attach(batch_of(2, obs=tuple(obs)))
    assert out.obs[1] is None and out.obs[0].has_goal
    assert course.ticks[1] == 0 and not course.handed[1], (
        "a decision with no frame was charged to the goal budget")


def test_a_goal_the_policy_never_trained_on_fails_loudly() -> None:
    course = ClaimGoalCourse(GoalDeck.from_bank(goal_bank(size=8)), 1,
                             hold_ticks=5)
    try:
        course.attach(batch_of(1, size=SIZE))
    except ValueError:
        return
    raise AssertionError(
        "an 8px goal was pasted onto a 16px observation; a resized goal is a "
        "different experiment being reported as this one")


def test_a_named_but_missing_goal_bank_stops_the_run() -> None:
    """Goals ride WITH the weights, and an absent bank is not an error."""

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoints = root / "checkpoints"
        checkpoints.mkdir(parents=True)
        checkpoint = checkpoints / "latest.pt"
        checkpoint.write_bytes(b"")
        config = Config()
        assert resolve_goal_dir(config, checkpoint, None) == (None, "none"), (
            "a checkpoint with no bank beside it must still run, with every "
            "observation carrying goal=None")
        assert merge_goal_reports([])["loaded"] is False
        goal_bank().save(root / "goals")
        assert resolve_goal_dir(config, checkpoint, None) == (root / "goals",
                                                              "run directory")
        goal_bank().save(checkpoints / "goals")
        found, why = resolve_goal_dir(config, checkpoint, None)
        assert (found, why) == (checkpoints / "goals", "beside the checkpoint")
        found, why = resolve_goal_dir(
            config.replace(claim_goals=str(root / "goals")), checkpoint, None)
        assert (found, why) == (root / "goals", "explicit")
        try:
            resolve_goal_dir(config, checkpoint, str(root / "nope"))
        except FileNotFoundError:
            return
    raise AssertionError(
        "a claim run asked for a named goal bank, did not find it, and ran "
        "anyway: the report would credit an experiment that did not happen")


def test_the_checkpoint_decides_whether_the_policy_can_see_a_goal() -> None:
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ck.pt"
        torch.save({"config": {"obs_size": 64, "wm_deter": 128},
                    "goal_conditioned": True}, path)
        assert checkpoint_geometry(path) == {"obs_size": 64, "wm_deter": 128,
                                             "goal_conditioned": True}
        torch.save({"config": {"obs_size": 64}}, path)      # pre-goals
        assert checkpoint_geometry(path)["goal_conditioned"] is False, (
            "a checkpoint trained before goals existed was run as a goal "
            "run; its heads are the narrow width and it cannot see one")


def test_one_unmeasured_cycle_makes_the_whole_run_unmeasured() -> None:
    deck = GoalDeck.from_bank(goal_bank())
    reports = []
    for _ in range(2):
        course = ClaimGoalCourse(deck, 1, hold_ticks=1)
        for _ in range(3):
            course.attach(batch_of(1))
        reports.append(course.report())
    merged = merge_goal_reports(reports)
    assert merged["goals_handed_n"] == 6 and merged["n_goals"] == 3
    assert merged["goals_achieved"] is None
    measured = dict(reports[0], goals_achieved=2, achievement_measured=True)
    both = merge_goal_reports([measured, dict(measured, goals_achieved=3)])
    assert both["goals_achieved"] == 5 and both["achievement_measured"] is True
    half = merge_goal_reports([measured, reports[0]])
    assert half["goals_achieved"] is None, (
        "one cycle without an achievement test made the run's count a "
        "smaller number instead of a null")


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_claim")
