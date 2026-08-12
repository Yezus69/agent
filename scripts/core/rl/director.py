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
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from options import DurableJournal
from rl.reward import Target
from rl.rings import SavestateRing
from rl.vecenv import EpisodeStart

EXPLORE_TASK = "explore"


@dataclass
class TaskRecord:
    """One practice task's ledger row."""

    task_id: str
    kind: str                       # "explore" | "reach"
    ring: SavestateRing
    target: Target | None = None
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
        }


def scene_task_id(scene) -> str:
    """One reach task per scene, named by the adapter's own scene tuple."""

    return "reach-" + "-".join(str(int(v)) for v in scene)


class Director:
    def __init__(self, config, journal_path: Path, seed: int = 0,
                 ladder=None) -> None:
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
        self.register(EXPLORE_TASK, "explore", target=None)

    def close(self) -> None:
        self.journal.close()

    # -- tasks ----------------------------------------------------------
    def register(self, task_id: str, kind: str,
                 target: Target | None) -> TaskRecord:
        if task_id in self.tasks:
            return self.tasks[task_id]
        record = TaskRecord(
            task_id=task_id, kind=kind, target=target,
            ring=SavestateRing(task_id, int(self.config.ring_capacity)))
        self.tasks[task_id] = record
        self.journal.append({
            "kind": "task_registered", "ts": time.time(),
            "task_id": task_id, "task_kind": kind,
            "target": None if target is None else {
                "source": target.source, "scene": list(target.scene),
                "position": [float(v) for v in target.position]},
        })
        return record

    def explore(self) -> TaskRecord:
        return self.tasks[EXPLORE_TASK]

    # -- allocation -------------------------------------------------------
    def weights(self) -> dict:
        config = self.config
        weights: dict[str, float] = {}
        for task_id, record in self.tasks.items():
            if task_id == EXPLORE_TASK or record.shelved:
                continue
            if record.target is None:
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

    def target_for_scene(self, scene) -> Target | None:
        """What an episode standing in `scene` should be chasing."""

        record = self.task_for_scene(scene)
        return None if record is None else record.target

    def next_start(self, env_index: int) -> EpisodeStart:
        """What the vec env asks for whenever an episode ends."""

        # A share of episodes starts from the instance's own BOOT ANCHOR
        # rather than a ring savestate. The ring is a curriculum and the
        # claim ring never sees it: without this the policy is trained
        # only on states it will never be handed on a fresh boot. It is
        # still a shaped reach episode -- the same task the anchor's own
        # scene is chasing -- so it practises the claim traverse itself.
        if len(self.explore().ring) and self.rng.random() < float(
                getattr(self.config, "spawn_start_fraction", 0.0)):
            record = self.task_for_scene(self.anchor_scene) or self.explore()
            self.assigned[env_index] = record.task_id
            return EpisodeStart(payload=None, target=record.target,
                                task_id=record.task_id, ring_id="anchor")

        record = self.choose_task()
        entry = self._draw(record)
        # A task is only practised by an episode that STARTS somewhere it
        # can be practised. The shared ring holds states from every scene
        # the agent has been in, so a reach task for one scene can draw a
        # start state in another -- and then the episode is really
        # practising the task that owns the scene it landed in. Crediting
        # it to the task that was drawn smears both posteriors.
        scene = entry.scene if entry is not None else self.anchor_scene
        if (record.target is not None and scene is not None
                and tuple(record.target.scene) != tuple(scene)):
            record = self.task_for_scene(scene) or self.explore()
        self.assigned[env_index] = record.task_id
        # An empty ring is not a reason to abandon the task: the boot
        # anchor is a perfectly good start state and is the one the claim
        # ring uses. Demoting to EXPLORE here would have thrown away the
        # shaping on exactly the episodes that need it most -- the first
        # ones, before the agent has minted any ring at all.
        return EpisodeStart(
            payload=None if entry is None else entry.payload,
            target=record.target,
            task_id=record.task_id,
            ring_id=(record.ring.ring_id if entry is not None else "boot"),
        )

    def _draw(self, record: TaskRecord):
        """Reverse curriculum for reach tasks, uniform for exploring."""

        target = record.target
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
        if (record.kind == "reach" and not record.shelved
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
        self.journal.append({
            "kind": "episode", "ts": time.time(),
            "ring": "practice", "censored": bool(censored), **summary})

    def report(self) -> dict:
        return {
            "tasks": [record.row() for record in
                      sorted(self.tasks.values(), key=lambda r: r.task_id)],
            "weights": self.weights(),
        }


__all__ = ["Director", "EXPLORE_TASK", "TaskRecord"]
