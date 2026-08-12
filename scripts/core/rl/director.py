"""Director v0 (architecture v3 §7): honest simple scheduling.

Not a planner. It keeps one ledger row per practice task, accumulates a
Beta posterior over that task's success and a median time cost, and
allocates the next episode's start state by expected improvement:

  frontier   tasks whose success rate sits near 1/2 get the budget --
             4p(1-p) is maximal there, and that is where a practice
             episode changes the posterior most;
  mastered   p >= director_mastered_p drops to a retention spot-check
             rate, so competence gets re-measured but not re-ground;
  blocked    N attempts with no success gets SHELVED with the reason
             written down, not silently starved;
  explore    a fixed floor always goes to the no-target EXPLORE task,
             which is what mints new rings and new targets.

Outcome records go through options.DurableJournal -- the existing
durable-journal write path, single-writer, crc-checked, append-only.
v2 built a planner before there was anything to plan over; this earns
sophistication only when the ledger volume demands it.

THE GOAL QUEUE. A practice task may now be A GOAL (rl.goals) rather than
a scene-scoped reach target: one task per goal in the bank, the same Beta
posterior, the same 4p(1-p) allocation, the same journal. The Director
does NOT select goals -- what enters the bank is the minter's business
(rl.rings.GoalMinter) or a reasoner's (config.goal_selector). It
allocates practice among whatever is there, which is the one job it has
ever had.

AND THE FAILURE IT MUST NOT REPEAT. Measured 2026-08-12 (portal-1): the
shelving rule fired 40 minutes into a 15-hour run on the task that was
the run's entire objective, `weights()` went empty, every episode after
it fell through to EXPLORE, and 93% of five hours ran with no target and
no shaping at all. The rule itself was fixed (shelving means NOT GETTING
CLOSER -- see record_episode). With a queue of goals the same accident
takes a new shape: goals are shelved one at a time and nobody notices
until the last one goes, and then the run is unshaped again with a full
bank sitting right there. So this file carries a GUARD and a METRIC:

  guard   `_ensure_live_goal` -- if every banked goal is shelved, the one
          the agent got CLOSEST to comes straight back off the bench.
          Called before any allocation, and again the moment a shelving
          fires, so there is no reachable state in which a non-empty
          queue yields nothing to chase.
  metric  report()["goals"] -- `starts_unshaped` counts episodes handed
          out with nothing to aim at; `unfunded_draws` counts allocations
          that found the weight table empty while goals existed;
          `rescues` counts how often the guard had to fire. In portal-1
          those numbers would have read 93%, thousands, and zero.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from pathlib import Path

import numpy as np

from options import DurableJournal
from rl.goals import Goal
from rl.reward import Target
from rl.rings import SavestateRing
from rl.vecenv import EpisodeStart

EXPLORE_TASK = "explore"

# EpisodeStart belongs to rl.vecenv and this module does not own it. When
# it carries the goal fields, they are used directly; until it does, a
# local subclass adds them without touching that file. `isinstance` still
# holds, every existing consumer reads the same four fields, and the day
# the fields land upstream this shim silently stops being used.
if {"goal", "goal_ref"} <= {f.name for f in dataclass_fields(EpisodeStart)}:
    GoalEpisodeStart = EpisodeStart
else:
    @dataclass(frozen=True, slots=True)
    class GoalEpisodeStart(EpisodeStart):      # type: ignore[no-redef]
        """An EpisodeStart that also carries the goal and its bank index."""

        goal: Goal | None = None
        goal_ref: int = -1


@dataclass
class TaskRecord:
    """One practice task's ledger row."""

    task_id: str
    kind: str                       # "explore" | "reach" | "goal"
    ring: SavestateRing
    target: Target | None = None
    # A goal task carries the Goal itself -- the OBJECT is authoritative,
    # the bank index is a cache. GoalBank.add evicts FIFO and renumbers
    # everything above the hole, so a stored index silently starts
    # pointing at somebody else's image; `sync_goals` re-resolves it.
    goal: Goal | None = None
    goal_ref: int = -1
    seq: int = 0                    # registration order, for tie-breaks
    attempts: int = 0
    successes: int = 0
    censored: int = 0
    ticks: int = 0
    durations: list = field(default_factory=list)
    best_distance: float = float("inf")
    # Attempts since this task last got CLOSER to its target. A reach
    # task that is still closing is not blocked, however long it has
    # gone without finishing -- see the shelving rule in record_episode.
    stale_attempts: int = 0
    shelved: bool = False
    shelve_reason: str | None = None

    @property
    def posterior(self) -> float:
        """Beta(1,1) posterior mean -- the option ledgers' own estimator."""

        return (self.successes + 1.0) / (self.attempts + 2.0)

    @property
    def median_ticks(self) -> float:
        return float(np.median(self.durations)) if self.durations else 0.0

    @property
    def aim(self) -> Target | None:
        """What an episode of this task is chasing, whatever kind it is.

        A goal IS a target with an image attached, so everything measured
        in the state space -- the reverse curriculum's draw, the
        closest-approach trace, the shelving rule -- reads this and never
        has to know which sort of task it is looking at.
        """

        if self.target is not None:
            return self.target
        return None if self.goal is None else self.goal.as_target()

    def row(self) -> dict:
        return {
            "task_id": self.task_id, "kind": self.kind,
            "attempts": self.attempts, "successes": self.successes,
            "censored": self.censored, "posterior": round(self.posterior, 4),
            "median_ticks": self.median_ticks,
            "ring_size": len(self.ring), "ring_minted": self.ring.minted,
            "best_distance": (None if not math.isfinite(self.best_distance)
                              else round(self.best_distance, 1)),
            "stale_attempts": self.stale_attempts,
            "shelved": self.shelved, "shelve_reason": self.shelve_reason,
            "target": None if self.target is None else self.target.source,
            "goal_ref": self.goal_ref,
            "goal": None if self.goal is None else self.goal.meta(),
        }


def scene_task_id(scene) -> str:
    """One reach task per scene, named by the adapter's own scene tuple."""

    return "reach-" + "-".join(str(int(v)) for v in scene)


def goal_task_id(seq: int) -> str:
    """One task per goal, named by REGISTRATION ORDER, not bank index.

    The bank renumbers when it evicts; a task id must not, or the journal
    stops being readable across an eviction.
    """

    return f"goal-{int(seq):04d}"


def goal_key(goal: Goal) -> tuple:
    """A goal's identity, independent of where the bank happens to keep it.

    Provenance plus the decision it was minted on plus the state it was
    minted in: two goals can only collide here by being the same goal.
    """

    return (str(goal.source), int(goal.tick),
            tuple(int(v) for v in goal.scene),
            tuple(round(float(v), 3) for v in goal.position))


class Director:
    def __init__(self, config, journal_path: Path, seed: int = 0,
                 ladder=None, goal_as_target: bool = True) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.tasks: dict[str, TaskRecord] = {}
        self.journal = DurableJournal(journal_path)
        self.assigned: dict[int, str] = {}
        # The ladder (rl.bridge) is the only thing that ever supplies a
        # reach target. Which nominator filled it is the A/B's variable;
        # the Director cannot tell the difference and must not.
        self.ladder = ladder
        # The scene the reset script leaves an instance in -- the one the
        # CLAIM ring always starts in. Filled in by the runner from the
        # first in-world state it sees; None until then.
        self.anchor_scene: tuple | None = None
        # Also hand a goal task's goal to the episode AS A TARGET, so the
        # existing state-space machinery -- potential shaping, the
        # arrival bonus, `closest_distance`, and therefore this file's own
        # posteriors and shelving rule -- works on a goal with no change
        # anywhere else. Set False the day rl.reward grows a term that
        # shapes from EpisodeStart.goal itself, or the two will both pay
        # for the same approach.
        self.goal_as_target = bool(goal_as_target)
        self.goal_ids: dict[tuple, str] = {}   # goal identity -> task id
        self._goal_seq = 0
        self._seq = 0
        # The instruments the portal-1 post-mortem asked for.
        self.starts = 0
        self.starts_with_goal = 0
        self.starts_unshaped = 0
        self.goal_rescues = 0
        self.goals_evicted = 0
        self.unfunded_draws = 0
        self.register(EXPLORE_TASK, "explore", target=None)

    def close(self) -> None:
        self.journal.close()

    # -- tasks ----------------------------------------------------------
    def register(self, task_id: str, kind: str, target: Target | None,
                 goal: Goal | None = None, goal_ref: int = -1) -> TaskRecord:
        if task_id in self.tasks:
            return self.tasks[task_id]
        record = TaskRecord(
            task_id=task_id, kind=kind, target=target,
            goal=goal, goal_ref=int(goal_ref), seq=self._seq,
            ring=SavestateRing(task_id, int(self.config.ring_capacity)))
        self._seq += 1
        self.tasks[task_id] = record
        self.journal.append({
            "kind": "task_registered", "ts": time.time(),
            "task_id": task_id, "task_kind": kind,
            "target": None if target is None else {
                "source": target.source, "scene": list(target.scene),
                "position": [float(v) for v in target.position]},
            "goal": None if goal is None else goal.meta(),
        })
        return record

    def explore(self) -> TaskRecord:
        return self.tasks[EXPLORE_TASK]

    # -- the goal queue ---------------------------------------------------
    def register_goal(self, goal: Goal, goal_ref: int = -1) -> TaskRecord:
        """One task per goal. Idempotent on a goal already registered."""

        key = goal_key(goal)
        known = self.goal_ids.get(key)
        if known is not None:
            record = self.tasks[known]
            record.goal_ref = int(goal_ref)
            return record
        task_id = goal_task_id(self._goal_seq)
        self._goal_seq += 1
        record = self.register(task_id, "goal", None, goal=goal,
                               goal_ref=int(goal_ref))
        self.goal_ids[key] = task_id
        return record

    def sync_goals(self, bank) -> list[str]:
        """Make sure every goal in the bank has a task. Idempotent.

        Also re-resolves every goal_ref, because the bank renumbers when
        it evicts: a ref cached at registration time would quietly start
        addressing another goal's image, and the policy would be shown a
        picture of somewhere it was not sent.

        -> the task ids registered by THIS call.
        """

        goals = list(getattr(bank, "goals", ()) or ())
        fresh: list[str] = []
        present: set[tuple] = set()
        for index, goal in enumerate(goals):
            key = goal_key(goal)
            present.add(key)
            known = self.goal_ids.get(key)
            if known is None:
                fresh.append(self.register_goal(goal, index).task_id)
                continue
            record = self.tasks[known]
            record.goal = goal
            record.goal_ref = index
        for key, task_id in self.goal_ids.items():
            if key in present:
                continue
            record = self.tasks[task_id]
            if record.goal_ref < 0:
                continue
            # Evicted. The state half of the goal is still sound, but the
            # policy can no longer be shown the image, so the task stops
            # being fundable rather than running goal-blind.
            record.goal_ref = -1
            record.shelved = True
            record.shelve_reason = "goal evicted from the bank"
            self.goals_evicted += 1
            self.journal.append({
                "kind": "goal_evicted", "ts": time.time(),
                "task_id": task_id, "goal": record.goal.meta()
                if record.goal is not None else None})
        self._ensure_live_goal()
        return fresh

    def goal_tasks(self) -> list[TaskRecord]:
        return [r for r in self.tasks.values() if r.kind == "goal"]

    def live_goals(self) -> list[TaskRecord]:
        """Goal tasks that can actually be handed out right now."""

        return [r for r in self.tasks.values()
                if r.kind == "goal" and not r.shelved
                and r.goal is not None and r.goal_ref >= 0]

    def _has_live_goal(self) -> bool:
        return any(r.kind == "goal" and not r.shelved and r.goal is not None
                   and r.goal_ref >= 0 for r in self.tasks.values())

    def _ensure_live_goal(self) -> TaskRecord | None:
        """THE GUARD. A queue with goals in it always yields a goal.

        Shelving is right per-task and catastrophic in aggregate: it is
        how portal-1 spent 93% of five hours with nothing to chase. One
        goal going quiet is information; ALL of them going quiet is a
        broken run, and the difference cannot be left to luck. So when the
        last live goal is shelved, the one the agent got CLOSEST to comes
        straight back off the bench -- closest, because a distance the
        agent has actually achieved is the only evidence available about
        which goal is nearest to being reachable, and the newest such goal
        on a tie because it was minted from deeper experience.

        The rescued task's staleness counter is reset, so it gets a full
        window of attempts before it can be shelved again: the guard
        cannot spin, it costs `director_shelve_attempts` episodes per
        rescue, and `goal_rescues` says how often it fired.
        """

        if self._has_live_goal():
            return None
        benched = [r for r in self.tasks.values()
                   if r.kind == "goal" and r.goal is not None
                   and r.goal_ref >= 0]
        if not benched:
            return None
        best = min(benched, key=lambda r: (r.best_distance, -r.seq))
        best.shelved = False
        best.shelve_reason = None
        best.stale_attempts = 0
        self.goal_rescues += 1
        self.journal.append({
            "kind": "goal_queue_rescued", "ts": time.time(),
            "task_id": best.task_id, "rescues": self.goal_rescues,
            "best_distance": (None if not math.isfinite(best.best_distance)
                              else round(best.best_distance, 1)),
            "benched": len(benched)})
        return best

    # -- allocation -------------------------------------------------------
    def weights(self) -> dict:
        config = self.config
        weights: dict[str, float] = {}
        for task_id, record in self.tasks.items():
            if task_id == EXPLORE_TASK or record.shelved:
                continue
            # A goal task is weighted exactly like a reach task: mastered
            # (p >= director_mastered_p) drops to the retention
            # spot-check rate, everything else gets 4p(1-p).
            if record.aim is None:
                continue
            if record.kind == "goal" and record.goal_ref < 0:
                continue
            p = record.posterior
            if p >= float(config.director_mastered_p):
                weights[task_id] = float(config.director_spotcheck_rate)
            else:
                weights[task_id] = max(1e-3, 4.0 * p * (1.0 - p))
        return weights

    def choose_task(self) -> TaskRecord:
        weights = self.weights()
        floor = float(self.config.director_explore_floor)
        if not weights and self.goal_ids:
            # NOTHING FUNDABLE WITH A QUEUE ON THE SHELF: exactly the
            # portal-1 state. Rescue and re-weigh before falling through
            # to EXPLORE, and count it either way -- a run that has to be
            # rescued repeatedly is a run whose goals are unreachable, and
            # that is a finding, not a detail.
            self.unfunded_draws += 1
            if self._ensure_live_goal() is not None:
                weights = self.weights()
        if not weights or self.rng.random() < floor:
            return self.explore()
        keys = sorted(weights)
        values = np.array([weights[k] for k in keys], dtype=np.float64)
        values = values / values.sum()
        return self.tasks[keys[int(self.rng.choice(len(keys), p=values))]]

    def sync_rungs(self) -> list[str]:
        """Make sure every rung on the ladder has a task. Idempotent."""

        if self.ladder is None:
            return []
        fresh = []
        for scene, rung in self.ladder.rungs.items():
            task_id = scene_task_id(scene)
            record = self.tasks.get(task_id)
            if record is None:
                record = self.register(task_id, "reach", rung.as_target())
                fresh.append(task_id)
            elif record.target is None or \
                    record.target.source != rung.source:
                # A re-nomination replaces the target and the posterior
                # it was measured against: they belong to each other.
                record.target = rung.as_target()
                record.attempts = 0
                record.successes = 0
                record.shelved = False
                record.shelve_reason = None
                self.journal.append({
                    "kind": "task_retargeted", "ts": time.time(),
                    "task_id": task_id, "target": rung.source,
                    "label": rung.label})
        return fresh

    def task_for_scene(self, scene) -> "TaskRecord | None":
        """The reach task chasing something in `scene`, if there is one."""

        if scene is None:
            return None
        scene = tuple(scene)
        for record in self.tasks.values():
            if (record.kind == "reach" and not record.shelved
                    and record.target is not None
                    and tuple(record.target.scene) == scene):
                return record
        return None

    def goal_task_for_scene(self, scene) -> "TaskRecord | None":
        """The live goal task in `scene` with the most to learn from.

        The same 4p(1-p) frontier rule the allocator uses, applied
        deterministically: this is a mid-episode callback (the vec env
        asks it when an episode walks into a room it already knows), and
        drawing from `self.rng` here would desync the allocation stream
        from the number of scene crossings a run happened to make.
        """

        if scene is None:
            return None
        scene = tuple(scene)
        best, best_key = None, None
        for record in self.live_goals():
            if tuple(record.goal.scene) != scene:
                continue
            p = record.posterior
            weight = (float(self.config.director_spotcheck_rate)
                      if p >= float(self.config.director_mastered_p)
                      else max(1e-3, 4.0 * p * (1.0 - p)))
            # most to learn from, then least practised, then most
            # recently minted -- and no ties left over.
            key = (weight, -record.attempts, record.seq)
            if best_key is None or key > best_key:
                best, best_key = record, key
        return best

    def _for_scene(self, scene) -> "TaskRecord | None":
        """Whatever `scene` has to practise: a reach task, else a goal."""

        return self.task_for_scene(scene) or self.goal_task_for_scene(scene)

    def goal_for_scene(self, scene) -> Goal | None:
        """The goal an episode standing in `scene` should be chasing.

        This is the `goal_provider` the vec env's retarget callback wants:
        scene in, goal out, nothing else.
        """

        record = self.goal_task_for_scene(scene)
        return None if record is None else record.goal

    def goal_provider(self, scene) -> Goal | None:
        """The vec env's callback name for `goal_for_scene`.

        Same shape as `retarget_provider`: a scene in, the thing to chase
        out, and returning None simply leaves the episode as it was.
        """

        return self.goal_for_scene(scene)

    def goal_ref_for_scene(self, scene) -> int:
        """The bank index that goes with `goal_for_scene`, or -1."""

        record = self.goal_task_for_scene(scene)
        return -1 if record is None else record.goal_ref

    def target_for_scene(self, scene) -> Target | None:
        """What an episode standing in `scene` should be chasing."""

        record = self._for_scene(scene)
        if record is None:
            return None
        if record.target is not None:
            return record.target
        return record.aim if self.goal_as_target else None

    def next_start(self, env_index: int) -> EpisodeStart:
        """What the vec env asks for whenever an episode ends."""

        # THE GUARD, before anything is allocated: see _ensure_live_goal.
        self._ensure_live_goal()
        # A share of episodes starts from the instance's own BOOT ANCHOR
        # rather than a ring savestate. The ring is a curriculum and the
        # claim ring never sees it: without this the policy is trained
        # only on states it will never be handed on a fresh boot. It is
        # still a shaped reach episode -- the same task the anchor's own
        # scene is chasing -- so it practises the claim traverse itself.
        if len(self.explore().ring) and self.rng.random() < float(
                getattr(self.config, "spawn_start_fraction", 0.0)):
            record = self._for_scene(self.anchor_scene) or self.explore()
            self.assigned[env_index] = record.task_id
            return self._start(record, None, "anchor")

        record = self.choose_task()
        entry = self._draw(record)
        # A task is only practised by an episode that STARTS somewhere it
        # can be practised. The shared ring holds states from every scene
        # the agent has been in, so a reach task for one scene can draw a
        # start state in another -- and then the episode is really
        # practising the task that owns the scene it landed in. Crediting
        # it to the task that was drawn smears both posteriors.
        aim = record.aim
        scene = entry.scene if entry is not None else self.anchor_scene
        if (aim is not None and scene is not None
                and tuple(aim.scene) != tuple(scene)):
            record = self._for_scene(scene) or self.explore()
        self.assigned[env_index] = record.task_id
        # An empty ring is not a reason to abandon the task: the boot
        # anchor is a perfectly good start state and is the one the claim
        # ring uses. Demoting to EXPLORE here would have thrown away the
        # shaping on exactly the episodes that need it most -- the first
        # ones, before the agent has minted any ring at all.
        return self._start(
            record,
            None if entry is None else entry.payload,
            record.ring.ring_id if entry is not None else "boot")

    def _start(self, record: TaskRecord, payload, ring_id: str) -> EpisodeStart:
        """Build the episode's start record and count what it carries."""

        # A ref the bank has evicted addresses somebody else's image, so
        # the goal is withheld rather than shown wrong. Its STATE half is
        # still sound and still shapes the episode.
        goal = record.goal if record.goal_ref >= 0 else None
        target = record.target
        if target is None and record.goal is not None and self.goal_as_target:
            target = record.goal.as_target()
        self.starts += 1
        if goal is not None:
            self.starts_with_goal += 1
        if target is None and goal is None:
            # NOTHING TO CHASE. In portal-1 this was 93% of a five-hour
            # run and no number anywhere said so.
            self.starts_unshaped += 1
        return GoalEpisodeStart(
            payload=payload, target=target, task_id=record.task_id,
            ring_id=ring_id, goal=goal,
            goal_ref=record.goal_ref if goal is not None else -1)

    def _draw(self, record: TaskRecord):
        """Reverse curriculum for reach tasks, uniform for exploring."""

        target = record.aim
        if target is None:
            return record.ring.sample(self.rng)
        if self.rng.random() < float(self.config.curriculum_fraction):
            entry = record.ring.sample_near(
                target.position, target.scene,
                int(self.config.curriculum_k), self.rng)
            if entry is not None:
                return entry
        return record.ring.sample(self.rng)

    # -- bookkeeping --------------------------------------------------------
    def record_episode(self, summary: dict, censored: bool = False) -> None:
        task_id = summary.get("task_id", EXPLORE_TASK)
        record = self.tasks.get(task_id)
        if record is None:
            return
        if censored:
            record.censored += 1
        else:
            record.attempts += 1
            if summary.get("success"):
                record.successes += 1
            record.durations.append(int(summary.get("ticks", 0)))
            if len(record.durations) > 200:
                record.durations.pop(0)
        record.ticks += int(summary.get("ticks", 0))
        closest = summary.get("closest_distance")
        improved = False
        if closest is not None and not censored:
            improved = float(closest) < record.best_distance
            record.best_distance = min(record.best_distance, float(closest))
        if not censored:
            record.stale_attempts = 0 if improved else record.stale_attempts + 1
        # SHELVING IS "NOT GETTING CLOSER", NOT "HASN'T FINISHED YET".
        #
        # The old rule shelved a reach task after N attempts with no
        # SUCCESS. Measured 2026-08-12: it fired 40 minutes into a
        # 15-hour run, on the one task that was the run's whole
        # objective. From then on `weights()` was empty, every episode
        # fell through to EXPLORE, and 93% of a five-hour run was spent
        # with no target and no shaping at all. A traverse that the
        # scripted baseline needs ~926 decisions for is not going to be
        # completed inside 60 episodes by a policy still learning to
        # walk -- but it was closing the distance the whole time.
        #
        # A GOAL TASK SHELVES BY THE SAME RULE. A goal the agent has
        # stopped closing on is not the frontier and should not keep
        # taking the budget -- but with a queue, shelving them one at a
        # time walks the run back into the portal-1 state without any
        # single decision looking wrong. That is what `_ensure_live_goal`
        # below is for, and it is called on the same breath as the
        # shelving so the queue is never left empty for even one episode.
        if (record.kind in ("reach", "goal") and not record.shelved
                and record.successes == 0
                and record.stale_attempts
                >= int(self.config.director_shelve_attempts)):
            record.shelved = True
            record.shelve_reason = (
                f"no closer in {record.stale_attempts} attempts "
                f"(best {record.best_distance:.0f})")
            self.journal.append({
                "kind": "task_shelved", "ts": time.time(),
                "task_id": task_id, "reason": record.shelve_reason})
            if record.kind == "goal":
                self._ensure_live_goal()
        self.journal.append({
            "kind": "episode", "ts": time.time(),
            "ring": "practice", "censored": bool(censored), **summary})

    def goal_report(self) -> dict:
        """The numbers that would have caught portal-1 in the first hour."""

        goals = self.goal_tasks()
        live = self.live_goals()
        mastered = [r for r in goals
                    if r.posterior >= float(self.config.director_mastered_p)]
        return {
            "registered": len(goals),
            "live": len(live),
            "shelved": sum(1 for r in goals if r.shelved),
            "mastered": len(mastered),
            "evicted": self.goals_evicted,
            "rescues": self.goal_rescues,
            "unfunded_draws": self.unfunded_draws,
            "starts": self.starts,
            "starts_with_goal": self.starts_with_goal,
            # THE headline. portal-1 ran at 0.93 and nothing said so.
            "starts_unshaped": self.starts_unshaped,
            "unshaped_fraction": (round(self.starts_unshaped
                                        / max(1, self.starts), 3)),
            "closest": {r.task_id: round(r.best_distance, 1) for r in goals
                        if math.isfinite(r.best_distance)},
        }

    def report(self) -> dict:
        return {
            "tasks": [record.row() for record in
                      sorted(self.tasks.values(), key=lambda r: r.task_id)],
            "weights": self.weights(),
            "goals": self.goal_report(),
        }


__all__ = ["Director", "EXPLORE_TASK", "GoalEpisodeStart", "TaskRecord",
           "goal_key", "goal_task_id", "scene_task_id"]
