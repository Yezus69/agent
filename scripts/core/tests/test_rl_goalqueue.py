"""GOLDEN — rl.director's goal queue: a live queue always yields a goal.

THE MEASUREMENT THIS FILE EXISTS FOR. portal-1, 2026-08-12: the Director
shelved the run's ONLY objective 40 minutes into a 15-hour run under "no
success in 60 attempts". `weights()` went empty, every episode after it
fell through to EXPLORE, and 93% of five hours ran with no target and no
shaping at all. The shelving rule itself was fixed -- it now means NOT
GETTING CLOSER, and test_rl_rings.py pins that -- but a QUEUE of goals
reopens the same hole in a shape no single decision looks wrong in:
goals shelve one at a time, each for a defensible reason, and the run
goes dark with a full bank sitting beside it. `_ensure_live_goal` is the
guard, `test_the_queue_can_never_go_dark` is its test, and
`goal_report()["unshaped_fraction"]` is the number that would have read
0.93 in portal-1's first hour and did not exist.

THE SECOND LAW: A REF IS A CACHE. A goal's identity is the goal object;
its bank index is a number that changes every time the bank evicts. A
ref held across an eviction addresses somebody else's image, and the
policy is then shown a picture of somewhere it was not sent -- which
never crashes and never appears in a log. It appears as a run that does
not learn.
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

from rl.config import Config  # noqa: E402
from rl.director import EXPLORE_TASK, Director, goal_task_id  # noqa: E402
from rl.goals import Goal, GoalBank  # noqa: E402
from rl.reward import Target  # noqa: E402
from rl.rings import RingEntry  # noqa: E402

SCENE = (16, 1)
SIZE = 8


def frame(value=7) -> np.ndarray:
    return np.full((SIZE, SIZE, 3), value, dtype=np.uint8)


def ring_entry(x) -> RingEntry:
    return RingEntry(payload=f"p{x}".encode(), position=(x, 0.0, 0.0),
                     scene=SCENE, counters=(0,), source="novel", minted_at=0)


def bank_of(n: int, capacity: int = 16, x0: float = 0.0, step: float = 1000.0,
            scene=SCENE) -> GoalBank:
    bank = GoalBank(SIZE, capacity=capacity)
    for i in range(n):
        bank.add(Goal(pixels=frame(i + 1), position=(x0 + i * step, 0.0, 0.0),
                      scene=scene, source="novelty", label="somewhere it has "
                      "hardly been", tick=i))
    return bank


def director(tmp: Path, **kwargs) -> Director:
    settings = {"ring_capacity": 8, "director_explore_floor": 0.0,
                "director_shelve_attempts": 5, "spawn_start_fraction": 0.0}
    settings.update(kwargs)
    return Director(Config(**settings), tmp / "ledger.jsonl", seed=3)


def test_an_empty_bank_is_not_a_crash_and_is_counted() -> None:
    """Before the first goal is minted the run is the run it always was."""

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        assert boss.sync_goals(GoalBank(SIZE, 4)) == []
        assert boss.live_goals() == [] and boss.goal_tasks() == []
        start = boss.next_start(0)
        assert start.task_id == EXPLORE_TASK and start.target is None
        assert start.goal is None and start.goal_ref == -1
        assert boss.goal_report()["starts_unshaped"] == 1, (
            "an episode with nothing to chase went uncounted; that is the "
            "exact number portal-1 ran at 0.93 without anyone knowing")
        boss.close()


def test_sync_goals_is_idempotent_and_funds_every_goal() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        bank = bank_of(3)
        fresh = boss.sync_goals(bank)
        assert fresh == [goal_task_id(i) for i in range(3)], fresh
        assert boss.sync_goals(bank) == [], (
            "a re-sync registered the same goals twice: the queue grows "
            "every refresh and the posteriors restart with it")
        weights = boss.weights()
        assert set(weights) == set(fresh) and all(w > 0 for w in
                                                  weights.values())
        boss.close()


def test_every_start_from_a_live_queue_carries_a_picture_and_a_ref() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        bank = bank_of(3)
        boss.sync_goals(bank)
        seen = set()
        for env in range(12):
            start = boss.next_start(env % 4)
            assert start.goal is not None, (
                "a queue with three live goals in it handed out an episode "
                "with nothing to chase")
            assert bank.get(start.goal_ref) is start.goal, (
                "the ref does not address the picture the episode was given, "
                "so the reward is computed against another goal's state")
            # The goal doubles as the episode's Target, which is how every
            # state-space instrument -- the shaping term, closest_distance,
            # the posteriors -- keeps working without knowing about goals.
            assert start.target is not None
            assert start.target.position == start.goal.position
            seen.add(start.task_id)
        assert len(seen) > 1, "allocation collapsed onto a single goal"
        report = boss.goal_report()
        assert (report["starts_with_goal"], report["starts_unshaped"]) == (12, 0)
        boss.close()


def test_a_ref_is_re_resolved_when_the_bank_evicts() -> None:
    """The bank renumbers on eviction; a cached index would lie silently."""

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        bank = bank_of(2, capacity=2)
        boss.sync_goals(bank)
        first = boss.tasks[goal_task_id(0)]
        assert first.goal_ref == 0
        bank.add(Goal(pixels=frame(9), position=(9000.0, 0.0, 0.0),
                      scene=SCENE, source="novelty", tick=9))
        boss.sync_goals(bank)
        # goal 0 was evicted and goal 1 slid down into its index.
        assert first.goal_ref == -1 and first.shelved, (
            "the evicted goal's task still holds ref 0, which now addresses "
            "the goal that slid down into it")
        assert first.shelve_reason == "goal evicted from the bank"
        assert first.task_id not in boss.weights(), (
            "an evicted goal is still fundable, so an episode would be "
            "started for a picture that no longer exists")
        for record in boss.live_goals():
            assert bank.get(record.goal_ref) is record.goal, (
                f"{record.task_id} kept its pre-eviction ref and now points "
                f"at another goal's image: the policy is shown a picture of "
                f"somewhere it was not sent")
        assert boss.goal_report()["evicted"] == 1
        boss.close()


def test_the_queue_can_never_go_dark() -> None:
    """THE portal-1 guard, in its new shape.

    Every goal stalls at once -- no success, never any closer -- which is
    the aggregate of a shelving rule that is correct one task at a time.
    A run may not be left with a full bank and nothing to chase, so the
    goal the agent got CLOSEST to comes straight back off the bench:
    closest, because a distance actually achieved is the only evidence
    available about which goal is nearest to being reachable.
    """

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), director_shelve_attempts=3)
        boss.sync_goals(bank_of(3))
        for _round in range(4):
            for i in range(3):
                for _ in range(3):
                    boss.record_episode({"task_id": goal_task_id(i),
                                         "ticks": 10, "success": False,
                                         "closest_distance": 5000.0 - i})
                assert boss.live_goals(), (
                    "the whole queue is on the shelf and the run is now "
                    "unshaped -- portal-1, 93% of five hours, exactly")
        live = boss.live_goals()
        assert live[0].task_id == goal_task_id(2), (
            "the rescue did not pick the goal the agent got closest to "
            f"(4998 < 4999 < 5000); it picked {live[0].task_id}")
        start = boss.next_start(0)
        assert start.goal is not None and start.target is not None
        report = boss.goal_report()
        assert report["rescues"] >= 1
        assert report["unshaped_fraction"] == 0.0, (
            "an episode ran with nothing to aim at while the bank was full")
        boss.close()


def test_a_goal_is_weighted_exactly_like_a_reach_task() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        boss.sync_goals(bank_of(3))
        done = boss.tasks[goal_task_id(0)]
        done.attempts, done.successes = 60, 60
        assert done.posterior >= boss.config.director_mastered_p
        blind = boss.tasks[goal_task_id(1)]
        blind.goal_ref = -1
        weights = boss.weights()
        assert weights[goal_task_id(0)] == boss.config.director_spotcheck_rate
        assert weights[goal_task_id(2)] > weights[goal_task_id(0)], (
            "a mastered goal keeps taking budget from one at the frontier; "
            "4p(1-p) is the whole allocation rule")
        assert goal_task_id(1) not in weights, (
            "a goal whose image the bank no longer holds is still fundable")
        boss.close()


def test_the_scene_callbacks_answer_with_a_goal_but_never_over_a_rung() -> None:
    """The vec env asks by scene mid-episode; goals do not displace the ladder."""

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp))
        bank = bank_of(2)
        bank.add(Goal(pixels=frame(3), position=(0.0, 0.0, 0.0), scene=(6, 1),
                      source="novelty", tick=3))
        boss.sync_goals(bank)
        here = boss.goal_for_scene(SCENE)
        assert here is not None and here.scene == SCENE
        assert bank.get(boss.goal_ref_for_scene(SCENE)) is here, (
            "the retarget callback's picture and its ref disagree")
        assert boss.goal_for_scene((6, 1)).scene == (6, 1)
        assert boss.target_for_scene((6, 1)) is not None
        assert boss.goal_for_scene((9, 1)) is None
        assert boss.target_for_scene((9, 1)) is None, (
            "a scene with nothing banked in it was handed a target from "
            "another scene's coordinate frame")
        rung = Target((5.0, 0.0, 0.0), SCENE, "portal:16-1>6-1")
        boss.register("reach-16-1", "reach", rung)
        assert boss.target_for_scene(SCENE) is rung, (
            "a minted goal displaced the ladder's own rung, and the run "
            "stopped practising the traverse it was nominated for")
        boss.close()


def test_a_goal_start_draws_from_the_nearest_rung_of_its_ring() -> None:
    """The reverse curriculum reads `aim`, so it works on goals unchanged."""

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), curriculum_fraction=1.0, curriculum_k=1)
        boss.sync_goals(bank_of(1, x0=1000.0))
        record = boss.tasks[goal_task_id(0)]
        record.ring = boss.explore().ring
        for x in (0.0, 900.0, 5000.0):
            record.ring.add(ring_entry(x))
        starts = {boss.next_start(0).payload for _ in range(8)}
        assert starts == {b"p900.0"}, (
            f"a goal episode started from {starts} instead of the ring entry "
            f"nearest the goal; practising a long traverse from the far end "
            f"is the thing the ladder exists to stop")
        boss.close()


def test_an_anchor_start_is_shaped_when_no_rung_owns_the_scene() -> None:
    """The claim ring always starts at the boot anchor, so practice must too.

    A share of episodes start there deliberately (test_rl_rings.py has the
    argument). If those episodes are the unshaped ones, the policy is
    trained without a goal on precisely the states ring 1 will hand it.
    """

    with tempfile.TemporaryDirectory() as tmp:
        boss = director(Path(tmp), spawn_start_fraction=1.0)
        boss.explore().ring.add(ring_entry(7.0))
        boss.sync_goals(bank_of(1))
        boss.anchor_scene = SCENE
        start = boss.next_start(0)
        assert start.ring_id == "anchor" and start.payload is None
        assert start.task_id == goal_task_id(0)
        assert start.goal is not None and start.target is not None, (
            "an anchor start carried no goal: the episodes that rehearse the "
            "claim run are the ones with no shaping")
        assert boss.goal_report()["starts_unshaped"] == 0
        boss.close()


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_goalqueue")
