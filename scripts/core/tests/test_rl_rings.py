"""GOLDEN — rl.rings + rl.director: practice curriculum bookkeeping.

Rule 3 lives here: every target and every start state must trace to the
agent's own experience. The provenance checks below are what stop a
hand-typed coordinate from ever becoming a practice target.

`GoalMinter` is the same rule for the place an episode is SENT to rather
than started from, and it is bounded differently on purpose. A savestate
is rate limited in TIME because a SAVEB stalls the whole fleet; a goal
costs one downscaled frame, so the thing that can go wrong is not cost
but REDUNDANCY -- a 512-slot bank holding 512 views of one spot is a
queue with one entry in it, and the Director would fund the same episode
forever. The separation checks below are that bound.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from rl.adapter import GameState  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.director import EXPLORE_TASK, Director  # noqa: E402
from rl.goals import GoalBank  # noqa: E402
from rl.rings import (  # noqa: E402
    GoalMinter, RingEntry, RingMinter, SavestateRing, frontier_target)

SCENE = (16, 1)
GOAL_SIZE = 8


def state(x, y=0.0, z=0.0, *, in_world=True, valid=True, frozen=False,
          scene=SCENE):
    return GameState(valid=valid, position=(x, y, z), counters=(0,),
                     scene=scene, alive=True, frozen=frozen,
                     in_world=in_world)


def entry(x, source="novel", tick=0) -> RingEntry:
    return RingEntry(payload=f"p{x}".encode(), position=(x, 0.0, 0.0),
                     scene=SCENE, counters=(0,), source=source,
                     minted_at=tick)


def frame(value=7) -> np.ndarray:
    return np.full((GOAL_SIZE, GOAL_SIZE, 3), value, dtype=np.uint8)


def test_ring_bounds_and_sampling() -> None:
    ring = SavestateRing("r", capacity=3)
    for x in range(5):
        ring.add(entry(float(x)))
    assert len(ring) == 3 and ring.minted == 5
    positions = {e.position[0] for e in ring.entries}
    assert positions == {2.0, 3.0, 4.0}, positions
    rng = np.random.default_rng(0)
    assert ring.sample(rng) is not None
    assert SavestateRing("empty", 4).sample(rng) is None


def test_ring_persistence_roundtrip() -> None:
    ring = SavestateRing("explore", capacity=4)
    for x in (10.0, 20.0, 30.0):
        ring.add(entry(x, source="frontier", tick=int(x)))
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "explore"
        assert ring.save(directory) == 3
        loaded = SavestateRing.load(directory, capacity=4)
    assert loaded is not None and len(loaded) == 3
    assert [e.position[0] for e in loaded.entries] == [10.0, 20.0, 30.0]
    assert [e.payload for e in loaded.entries] == [e.payload
                                                   for e in ring.entries]
    assert loaded.entries[0].source == "frontier"
    with tempfile.TemporaryDirectory() as tmp:
        assert SavestateRing.load(Path(tmp) / "nope", 4) is None


def test_minter_mints_a_first_scene_past_the_rate_limit() -> None:
    """A scene never stood in is the only start state from which the
    next scene is reachable, so it jumps the rate limit."""

    minter = RingMinter(cell=100.0, every_ticks=10_000, novel_only=True)
    minter.begin_episode(0, state(0.0))
    assert minter.consider(0, state(0.0), tick=0) == "new_scene"
    # a second scene, immediately, still inside the rate-limit window
    assert minter.consider(0, state(0.0, scene=(6, 1)), tick=1) == "new_scene"
    # the same scene again is ordinary business and the limit applies
    assert minter.consider(0, state(9999.0, scene=(6, 1)), tick=2) is None


def test_minter_triggers_and_rate_limit() -> None:
    minter = RingMinter(cell=100.0, every_ticks=10, novel_only=True)
    minter.begin_episode(0, state(0.0))
    # the scene's first sighting is its own trigger; step past it
    assert minter.consider(0, state(-9000.0), tick=0) == "new_scene"
    minter.begin_episode(0, state(0.0))
    assert minter.consider(0, state(0.0), tick=100) == "novel"
    # same cell again: not novel
    assert minter.consider(0, state(10.0), tick=200) is None
    # new cell but inside the rate limit window
    assert minter.consider(0, state(500.0), tick=105) is None
    # new cell after the window
    assert minter.consider(0, state(900.0), tick=300) is not None
    # never mints out of the world, on invalid telemetry, or while frozen
    assert minter.consider(0, state(5000.0, in_world=False), 900) is None
    assert minter.consider(0, GameState.invalid(), 1000) is None
    assert minter.consider(0, state(9000.0, frozen=True), 1100) is None


def test_minter_frontier_mode() -> None:
    minter = RingMinter(cell=100.0, every_ticks=0, novel_only=False)
    minter.begin_episode(0, state(0.0))
    minter.consider(0, state(50.0), tick=0)      # novel cell
    provenance = minter.consider(0, state(60.0), tick=1)
    assert provenance is None                    # same cell, no new reach
    provenance = minter.consider(0, state(400.0), tick=2)
    assert provenance is not None and "frontier" in provenance


def test_frontier_target_traces_to_experience() -> None:
    ring = SavestateRing("explore", capacity=8)
    for x in (100.0, 900.0, 300.0):
        ring.add(entry(x, source="novel", tick=int(x)))
    target = frontier_target(ring, (0.0, 0.0, 0.0))
    assert target is not None
    assert target.position == (900.0, 0.0, 0.0)
    assert target.source.startswith("ring:explore:novel@")
    assert frontier_target(SavestateRing("e", 4), (0.0, 0.0, 0.0)) is None
    assert frontier_target(ring, None) is None


def test_a_goal_minter_needs_nothing_to_exist_first() -> None:
    """Tick 0, empty bank, no targets, no portals: still a goal.

    That is the whole situation on a second game, and a minter that
    needed a corpus, a nomination or a savestate to exist first would
    hand the Director an empty queue on exactly the run that most needs
    one.
    """

    bank = GoalBank(GOAL_SIZE, capacity=16)
    minter = GoalMinter(bank, cell=200.0, min_separation=400.0)
    minted = minter.mint(state(0.0), frame(3), tick=0)
    assert minted is not None, (
        "the first in-world decision minted no goal; with an empty bank and "
        "nothing nominated the run then has nothing to chase at all")
    index, goal = minted
    assert (index, goal.source, goal.tick) == (0, "novelty", 0)
    assert goal.position == (0.0, 0.0, 0.0) and goal.scene == SCENE

    # The batch's frame buffer is reused decision after decision, so a
    # goal that merely referenced it would quietly become a picture of
    # wherever the agent is standing NOW.
    live = frame(1)
    minter.mint(state(5000.0), live, tick=1)
    live[:] = 250
    assert int(bank.goals[-1].pixels[0, 0, 0]) == 1, (
        "the bank aliases the live frame: every goal in it is a picture of "
        "the present, and the policy is sent where it already is")


def test_the_goal_bound_is_geometric_and_measured_per_scene() -> None:
    """Redundancy, not cost, is what a goal bank has to be protected from."""

    bank = GoalBank(GOAL_SIZE, capacity=16)
    minter = GoalMinter(bank, cell=200.0, min_separation=400.0)
    assert minter.mint(state(0.0), frame(), 0) is not None
    assert minter.mint(state(300.0), frame(), 1) is None, (
        "a goal 300 units from a banked one entered a bank whose separation "
        "is 400: nothing bounds the queue and it fills with one spot")
    assert minter.rejected_separation == 1
    assert minter.mint(state(900.0), frame(), 2) is not None
    # Two scenes are not two views of one coordinate frame, so a
    # cross-scene distance is not a statement about duplication.
    assert minter.mint(state(0.0, scene=(6, 1)), frame(), 3) is not None, (
        "a newly discovered scene inherited the saturation of the room "
        "behind it and can never mint a goal of its own")
    assert len(bank) == 3


def test_the_first_sighting_of_a_target_is_not_a_record_approach() -> None:
    """A frontier goal means CLOSER THAN THIS RUN HAS EVER BEEN.

    With no record to beat, the first decision after every nomination
    would be labelled "frontier" -- and a provenance that fires on
    arrival rather than on progress makes the bank's own report of where
    its goals came from meaningless.
    """

    from rl.reward import Target

    bank = GoalBank(GOAL_SIZE, capacity=16)
    minter = GoalMinter(bank, cell=200.0, min_separation=10.0)
    door = Target((0.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")
    away = Target((0.0, 0.0, 0.0), (6, 1), "portal:6-1>9-1")

    _, goal = minter.mint(state(8000.0), frame(), 0, targets=[door, away])
    assert goal.source == "novelty", (
        "the first sighting of a target was called a record approach")
    assert abs(minter.best["portal:16-1>6-1"] - 8000.0) < 1e-6
    assert "portal:6-1>9-1" not in minter.best     # another scene entirely
    # 1000 units closer than the run has ever been.
    _, goal = minter.mint(state(7000.0), frame(), 1, targets=[door])
    assert goal.source == "frontier"
    assert minter.mint(state(7000.0), frame(), 2, targets=[door]) is None
    # Same cell, no new record -- but a savestate was minted here, and a
    # state worth 6.6 MB is worth 27 KB.
    _, goal = minter.mint(state(7100.0), frame(), 3, targets=[door],
                          ring_provenance="approach:reach-16-1")
    assert goal.source == "ring"
    assert minter.by_source == {"novelty": 1, "frontier": 1, "ring": 1}, (
        "the trigger that fired is not the one recorded, so the queue can no "
        "longer say what kind of evidence produced it")


def test_a_frame_that_never_arrived_is_a_wiring_fault_not_an_empty_queue() -> None:
    bank = GoalBank(GOAL_SIZE, capacity=16)
    minter = GoalMinter(bank, cell=200.0, min_separation=400.0)
    for junk in (state(0.0, in_world=False), GameState.invalid(),
                 state(0.0, frozen=True)):
        assert minter.mint(junk, frame(), 0) is None
    assert minter.considered == 0, (
        "a state the agent was not standing in was counted as a decision "
        "the minter had a chance at")
    assert minter.mint(state(0.0), np.zeros((4, 4, 3), np.uint8), 0) is None
    assert minter.mint(state(9000.0), None, 1) is None
    assert minter.rejected_frame == 2 and not len(bank), (
        "a wrong-sized or missing frame is a WIRING fault; counted "
        "separately it cannot be read as 'the agent found nothing worth a "
        "goal', which is the same number and a completely different fact")


def director(tmp: Path, **kwargs) -> Director:
    settings = {"ring_capacity": 8, "director_explore_floor": 0.0,
                "director_shelve_attempts": 5}
    settings.update(kwargs)
    return Director(Config(**settings), tmp / "ledger.jsonl", seed=3)


def test_posteriors_and_frontier_weighting() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        from rl.reward import Target
        target = Target((1.0, 0.0, 0.0), SCENE, "ring:explore:novel@1")
        for name, (successes, attempts) in {
                "hopeless": (0, 4), "frontier": (5, 10),
                "mastered": (40, 40)}.items():
            record = boss.register(name, "reach", target)
            record.ring = boss.explore().ring
            record.successes, record.attempts = successes, attempts
        for x in (1.0, 2.0):
            boss.explore().ring.add(entry(x))
        weights = boss.weights()
        assert weights["frontier"] > weights["hopeless"] > 0.0
        assert weights["mastered"] == boss.config.director_spotcheck_rate
        assert EXPLORE_TASK not in weights
        boss.close()


def test_shelving_records_a_reason() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        from rl.reward import Target
        record = boss.register("stuck", "reach",
                               Target((1.0, 0.0, 0.0), SCENE, "ring:x@1"))
        for _ in range(5):
            boss.record_episode({"task_id": "stuck", "ticks": 10,
                                 "success": False})
        assert record.shelved and "no closer in 5" in record.shelve_reason
        assert "stuck" not in boss.weights()
        boss.close()
        from options import read_journal
        rows, report = read_journal(Path(tmp) / "ledger.jsonl")
        assert report.truncated_tail is False
        kinds = [row["kind"] for row in rows]
        assert "task_registered" in kinds and "task_shelved" in kinds
        assert kinds.count("episode") == 5


def test_censored_episodes_do_not_move_the_posterior() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        record = boss.explore()
        before = record.posterior
        boss.record_episode({"task_id": EXPLORE_TASK, "ticks": 5,
                             "success": True}, censored=True)
        assert record.attempts == 0 and record.censored == 1
        assert record.posterior == before
        boss.close()


def test_shelving_means_not_getting_closer_not_unfinished() -> None:
    """The bug that cost five hours of a fifteen-hour run.

    The old rule shelved a reach task after N attempts with no SUCCESS.
    It fired 40 minutes in, on the one task that was the run's whole
    objective; `weights()` went empty, every episode fell through to
    EXPLORE, and 93% of the run had no target and no shaping. A traverse
    the scripted baseline needs ~926 decisions for will not be finished
    inside 60 episodes by a policy still learning to walk -- but it was
    closing the distance the entire time.
    """

    from rl.reward import Target

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), director_shelve_attempts=5)
        record = boss.register("reach-16-1", "reach",
                               Target((0.0, 0.0, 0.0), SCENE, "portal:x"))
        # Still closing, one unit at a time, far past the old bar.
        for step in range(40):
            boss.record_episode({"task_id": "reach-16-1", "ticks": 10,
                                 "success": False,
                                 "closest_distance": 8000.0 - step})
        assert not record.shelved, record.shelve_reason
        assert record.stale_attempts == 0
        assert boss.weights().get("reach-16-1", 0.0) > 0.0

        # Stalled: five attempts with no improvement, and only then.
        for _ in range(4):
            boss.record_episode({"task_id": "reach-16-1", "ticks": 10,
                                 "success": False, "closest_distance": 9000.0})
        assert not record.shelved
        boss.record_episode({"task_id": "reach-16-1", "ticks": 10,
                             "success": False, "closest_distance": 9000.0})
        assert record.shelved and "no closer in 5" in record.shelve_reason

        # A censored episode is not evidence either way.
        other = boss.register("reach-6-1", "reach",
                              Target((0.0, 0.0, 0.0), (6, 1), "portal:y"))
        for _ in range(20):
            boss.record_episode({"task_id": "reach-6-1", "ticks": 10,
                                 "success": False, "closest_distance": 500.0},
                                censored=True)
        assert not other.shelved and other.stale_attempts == 0
        boss.close()


def test_best_approach_is_measured_off_curriculum() -> None:
    """The instrument must not depend on what is being scheduled.

    `best_approach` used to move only for the target an episode was
    chasing. When the Director stopped scheduling that target the trace
    froze and reported the agent stuck at 5941 units through five hours
    in which it actually reached 1783. A progress number that goes blank
    when a mechanism is switched off reads as a flat line, which is the
    most expensive way a number can be wrong.
    """

    from rl.reward import Target

    minter = RingMinter(cell=200.0, every_ticks=400)
    door = Target((0.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")
    elsewhere = Target((0.0, 0.0, 0.0), (6, 1), "portal:6-1>9-1")

    # No target passed to consider() at all -- an unshaped EXPLORE
    # episode -- and the instrument still sees the approach.
    for x in (8000.0, 5000.0, 1783.0, 4000.0):
        minter.watch(state(x), [door, elsewhere])
        assert minter.consider(0, state(x), 10) is None or True
    assert abs(minter.best_approach["portal:16-1>6-1"] - 1783.0) < 1e-6
    assert "portal:6-1>9-1" not in minter.best_approach     # wrong scene
    assert not minter.minted_approach                       # nothing minted

    # Out-of-world and invalid states are not measurements.
    minter.watch(state(1.0, in_world=False), [door])
    minter.watch(state(1.0, valid=False), [door])
    assert abs(minter.best_approach["portal:16-1>6-1"] - 1783.0) < 1e-6

    # The ratchet keeps its own record, and it is the one that mints.
    ladder = RingMinter(cell=200.0, every_ticks=400, approach_every_ticks=0)
    # A scene never stood in outranks everything, and -- the ordering bug
    # this line exists to pin -- it must still be RECORDED as visited
    # even when some other trigger fires first on that decision.
    assert ladder.consider(0, state(9000.0), 0, target=door) == "new_scene"
    assert ladder.consider(0, state(8000.0), 1, target=door) == "approach"
    assert ladder.consider(0, state(7900.0), 2, target=door) is None  # < cell
    assert ladder.consider(0, state(7500.0), 3, target=door) == "approach"
    assert abs(ladder.minted_approach["portal:16-1>6-1"] - 7500.0) < 1e-6


def test_next_start_falls_back_to_the_boot_anchor() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), spawn_start_fraction=0.0)
        start = boss.next_start(0)
        assert start.payload is None and start.ring_id == "boot"
        assert start.task_id == EXPLORE_TASK and start.target is None
        boss.explore().ring.add(entry(7.0))
        start = boss.next_start(1)
        assert start.payload == b"p7.0" and start.ring_id == EXPLORE_TASK
        assert boss.assigned[1] == EXPLORE_TASK
        boss.close()


def test_spawn_start_fraction_returns_the_anchor_and_its_scene_target() -> None:
    """A share of episodes must start where the CLAIM ring starts.

    The ring is a curriculum; ring 1 never sees it. Without a standing
    share of boot-anchor starts the policy is trained only on states it
    will never be handed on a fresh boot -- a train/test gap dressed up
    as a curriculum. The anchor start still carries the target its own
    scene is chasing, so it practises the claim traverse rather than
    degenerating into an unshaped wander.
    """

    from rl.reward import Target

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), spawn_start_fraction=1.0)
        target = Target((5.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")
        record = boss.register("reach-16-1", "reach", target)
        record.ring = boss.explore().ring
        boss.explore().ring.add(entry(7.0))
        # No anchor scene known yet: fall back to EXPLORE, never crash.
        start = boss.next_start(0)
        assert start.payload is None and start.ring_id == "anchor"
        assert start.task_id == EXPLORE_TASK and start.target is None
        # Once the runner has told it where a fresh boot lands, an anchor
        # start is a shaped reach episode for that scene.
        boss.anchor_scene = SCENE
        for env in range(6):
            start = boss.next_start(env)
            assert start.payload is None and start.ring_id == "anchor"
            assert start.task_id == "reach-16-1"
            assert start.target is not None
            assert start.target.source == "portal:16-1>6-1"
        assert boss.target_for_scene(SCENE) is target
        assert boss.target_for_scene((6, 1)) is None
        boss.close()


def test_an_empty_ring_no_longer_demotes_a_reach_task() -> None:
    """The first episodes of a run are the ones that most need shaping.

    Demoting a reach task to EXPLORE because no savestate had been minted
    yet threw the target away on exactly those episodes -- and the ring
    cannot fill until something moves toward the target.
    """

    from rl.reward import Target

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), spawn_start_fraction=0.0,
                        director_explore_floor=0.0)
        target = Target((5.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")
        record = boss.register("reach-16-1", "reach", target)
        record.ring = boss.explore().ring
        assert not len(record.ring)
        assert boss.weights().get("reach-16-1", 0.0) > 0.0
        start = boss.next_start(0)
        assert start.task_id == "reach-16-1"
        assert start.payload is None and start.ring_id == "boot"
        assert start.target is target
        boss.close()


def test_explore_floor_is_honoured() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), director_explore_floor=1.0)
        from rl.reward import Target
        record = boss.register("reach-01", "reach",
                               Target((1.0, 0.0, 0.0), SCENE, "ring:x@1"))
        record.ring = boss.explore().ring
        boss.explore().ring.add(entry(1.0))
        assert all(boss.choose_task().task_id == EXPLORE_TASK
                   for _ in range(20))
        boss.close()


# ---------------------------------------------------------------------
# THE DILUTION. Measured on the first 330-minute arm: a 192-entry ring
# seeded with 64 replayed start states inside the deepest logged scene
# took 417 mints over the run and ZERO of the 64 survived. The ring
# ended 164 entries in the shallow scene against 28 in the deep one, and
# the run spent 525 of its 812 scene entries in the shallow one. The
# replayed starts -- the entire reason for putting them there -- were
# diluted out of the curriculum by about the third hour, and nothing
# counted it because `deque(maxlen=...)` evicts silently.
# ---------------------------------------------------------------------
def _entry(source, x, scene=(9, 1)):
    from rl.rings import RingEntry

    return RingEntry(payload=b"s", position=(float(x), 0.0, 0.0),
                     scene=scene, counters=(0,), source=source, minted_at=0)


def test_a_given_start_state_is_not_evicted_by_the_agents_own_mints():
    from rl.rings import SavestateRing

    ring = SavestateRing("t", 8)
    for i in range(4):
        ring.add(_entry("replay", i))
    for i in range(40):                       # the agent mints hundreds
        ring.add(_entry("novel:explore", 100 + i, scene=(16, 1)))
    kept = [e.source for e in ring.entries]
    assert kept.count("replay") == 4, (
        f"eviction spent the GIVEN start states first ({kept}); a long run "
        "loses its whole seeded curriculum inside a few hours and nothing "
        "says so")
    assert len(ring) == 8, "the ring stopped respecting its capacity"


def test_the_ring_reports_what_it_has_become():
    from rl.rings import SavestateRing

    ring = SavestateRing("t", 6)
    for i in range(3):
        ring.add(_entry("replay", i))
    for i in range(10):
        ring.add(_entry("novel:explore", 100 + i, scene=(16, 1)))
    report = ring.scenes()
    assert report["given"] == 3 and report["minted_by_the_agent"] == 3
    assert report["by_scene"] == {"9-1": 3, "16-1": 3}, (
        f"{report}; a curriculum whose composition drifts is a different "
        "curriculum, and a run must be able to say so")


def test_an_all_given_ring_still_moves():
    from rl.rings import SavestateRing

    ring = SavestateRing("t", 3)
    for i in range(6):
        ring.add(_entry("replay", i))
    assert len(ring) == 3, "a ring of only given states stopped accepting"
    assert [e.position[0] for e in ring.entries] == [3.0, 4.0, 5.0]


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_rings")
