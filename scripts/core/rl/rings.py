"""Practice rings and targets, both minted from the agent's own play.

Architecture v3 §7. A ring is a bag of savestates the agent itself
reached; a target is a state the agent itself stood in. Neither is ever
hand-typed -- rule 3 -- and every entry records the provenance that
made it eligible, so a run's curriculum is auditable back to experience.

Minting triggers (all adapter-independent, computed on the abstract
state vector):
  novel      the coarse novelty cell has not been seen before
  frontier   a new furthest point from where this episode started
  approach   a new CLOSEST approach to whatever this run is chasing --
             the reverse curriculum's ratchet. Practising a long
             traverse is hopeless if every episode has to start at the
             beginning of it; minting the best approach so far turns the
             ring into a ladder, and the Director's `sample_near` draw
             then starts most episodes on the top rung. Because an
             approach must beat the record by at least one novelty cell,
             the number of approach mints over a whole run is bounded by
             (initial distance / cell), which is why this trigger can
             safely jump the rate limit that protects the fleet.

Savestate payloads are large (~6.6 MB each on SM64), so rings are small
and rate-limited, and they persist to runs/ between sessions -- practice
that compounds is the whole point of the layer.

The same idea, once more, for GOALS. A savestate is a place the agent can
be PUT BACK; a goal (rl.goals) is a place it can be SENT. Both are mined
from the agent's own play by the same generic triggers on the same
abstract state vector, and neither is ever a coordinate somebody typed.
`GoalMinter` at the bottom of this file is the goal half; it costs an
image instead of a savestate, so it is bounded by geometry rather than by
a clock -- see its own header for why that is the right bound.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl.adapter import GameState
from rl.goals import Goal, GoalBank
from rl.reward import Target, distance


@dataclass(frozen=True, slots=True)
class RingEntry:
    """One savestate plus the abstract state it was captured in."""

    payload: bytes
    position: tuple[float, ...]
    scene: tuple[int, ...]
    counters: tuple[int, ...]
    source: str
    minted_at: int

    def as_target(self) -> Target:
        return Target(position=self.position, scene=self.scene,
                      source=self.source)

    def meta(self) -> dict:
        return {
            "position": list(self.position), "scene": list(self.scene),
            "counters": list(self.counters), "source": self.source,
            "minted_at": self.minted_at, "bytes": len(self.payload),
        }


#: Ring provenances the eviction must not spend first: start states that
#: were GIVEN (replayed out of a corpus, or otherwise injected) rather
#: than minted from the agent's own play.
_SCARCE_RING_SOURCES = frozenset({"replay"})


class SavestateRing:
    """A bounded bag of start states for one practice task."""

    def __init__(self, ring_id: str, capacity: int,
                 protect_given: bool = True) -> None:
        self.ring_id = ring_id
        self.capacity = int(capacity)
        self.protect_given = bool(protect_given)
        # NO maxlen: `add` owns eviction, because a maxlen deque
        # would silently drop the oldest entry before `add` could
        # choose which one to spend.
        self.entries: deque[RingEntry] = deque()
        self.minted = 0

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, entry: RingEntry) -> None:
        """Append, evicting the oldest state the agent MINTED FOR ITSELF.

        A blind FIFO throws away a GIVEN start state -- one replayed out
        of a corpus, or otherwise injected -- as readily as one the agent
        just minted, and the agent mints hundreds. MEASURED on the first
        330-minute arm: a 192-entry ring seeded with 64 replayed states
        inside the deepest logged scene took 417 mints over the run, and
        **ZERO of the 64 survived**. The ring ended 164 entries in the
        shallow scene against 28 in the deep one, and the run spent 525
        of its 812 scene entries in the shallow one -- so the replayed
        start states, which were the entire point of putting them there,
        were diluted out of the curriculum by about the third hour.

        This is the same defect as the goal bank's FIFO, which was fixed
        the same day; the ring was missed because `deque(maxlen=...)`
        evicts silently and there was no counter that would have shown
        it. `ring_scenes()` is now that counter.
        """

        if len(self.entries) >= self.capacity:
            drop = None
            if self.protect_given:
                drop = next((i for i, e in enumerate(self.entries)
                             if e.source not in _SCARCE_RING_SOURCES), None)
            if drop is None:
                drop = 0            # an all-given ring still has to move
            del self.entries[drop]
        self.entries.append(entry)
        self.minted += 1

    def scenes(self) -> dict:
        """How many start states this ring holds per scene, by provenance.

        The instrument the dilution above hid behind. A curriculum whose
        composition drifts is a different curriculum, and a run must be
        able to say so.
        """

        counts: dict[str, int] = {}
        for entry in self.entries:
            key = "-".join(str(int(v)) for v in entry.scene)
            counts[key] = counts.get(key, 0) + 1
        given = sum(1 for e in self.entries
                    if e.source in _SCARCE_RING_SOURCES)
        return {"by_scene": counts, "given": given,
                "minted_by_the_agent": len(self.entries) - given}

    def sample(self, rng: np.random.Generator) -> RingEntry | None:
        if not self.entries:
            return None
        return self.entries[int(rng.integers(0, len(self.entries)))]

    def sample_near(self, position: tuple[float, ...], scene: tuple[int, ...],
                    limit: int, rng: np.random.Generator) \
            -> RingEntry | None:
        """Draw a start state from the `limit` entries nearest a target.

        The reverse curriculum: practising a move is only cheap if the
        episode starts near where the move happens. Which target that is
        comes from the nominator (rl.bridge), so this stays generic --
        it is "start close to whatever we are practising", nothing more.
        """

        rows = [entry for entry in self.entries
                if entry.scene == tuple(scene)
                and len(entry.position) == len(position)]
        if not rows:
            return None
        rows.sort(key=lambda entry: distance(entry.position, position))
        near = rows[:max(1, int(limit))]
        return near[int(rng.integers(0, len(near)))]

    def furthest_from(self, origin: tuple[float, ...]) -> RingEntry | None:
        """The entry deepest into the state space -- a frontier target."""

        best, best_distance = None, -1.0
        for entry in self.entries:
            if len(entry.position) != len(origin):
                continue
            d = distance(entry.position, origin)
            if d > best_distance:
                best, best_distance = entry, d
        return best

    # -- persistence ---------------------------------------------------
    def save(self, directory: Path) -> int:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for stale in directory.glob("entry-*.state"):
            stale.unlink()
        index = []
        for slot, entry in enumerate(self.entries):
            (directory / f"entry-{slot:03d}.state").write_bytes(entry.payload)
            index.append(entry.meta())
        (directory / "index.json").write_text(
            json.dumps({"ring_id": self.ring_id, "minted": self.minted,
                        "entries": index}, indent=1), encoding="ascii")
        return len(index)

    @classmethod
    def load(cls, directory: Path, capacity: int,
             protect_given: bool = True) -> "SavestateRing | None":
        directory = Path(directory)
        index_path = directory / "index.json"
        if not index_path.exists():
            return None
        index = json.loads(index_path.read_text(encoding="ascii"))
        ring = cls(index.get("ring_id", directory.name), capacity,
                   protect_given=protect_given)
        for slot, meta in enumerate(index.get("entries", [])):
            path = directory / f"entry-{slot:03d}.state"
            if not path.exists():
                continue
            ring.entries.append(RingEntry(
                payload=path.read_bytes(),
                position=tuple(float(v) for v in meta["position"]),
                scene=tuple(int(v) for v in meta["scene"]),
                counters=tuple(int(v) for v in meta["counters"]),
                source=str(meta["source"]),
                minted_at=int(meta["minted_at"]),
            ))
        ring.minted = int(index.get("minted", len(ring.entries)))
        return ring


class RingMinter:
    """Decides WHEN a state is worth a savestate. Rate limited."""

    def __init__(self, cell: float, every_ticks: int,
                 novel_only: bool = True,
                 approach_every_ticks: int | None = None) -> None:
        self.cell = float(cell)
        self.every_ticks = int(every_ticks)
        self.novel_only = bool(novel_only)
        # An approach record is rare by construction but the FIRST few
        # are not, so the ratchet keeps its own, much shorter, floor
        # rather than none at all.
        self.approach_every_ticks = int(
            approach_every_ticks if approach_every_ticks is not None
            else max(1, self.every_ticks // 8))
        self.seen: set[tuple] = set()
        self.scenes: set[tuple] = set()
        self.last_mint_tick = -10 ** 9
        self.last_approach_tick = -10 ** 9
        self.episode_origin: dict[int, tuple[float, ...]] = {}
        self.episode_best: dict[int, float] = {}
        # target label -> the closest any episode has ever got to it.
        # `best_approach` is the INSTRUMENT: updated for every known
        # target on every played decision, whatever the episode is
        # chasing. `minted_approach` is the RATCHET: the record the
        # savestate ladder has actually captured, which only moves when a
        # state is minted.
        self.best_approach: dict[str, float] = {}
        self.minted_approach: dict[str, float] = {}

    def begin_episode(self, env_index: int, state: GameState) -> None:
        if state.valid:
            self.episode_origin[env_index] = state.position
        else:
            self.episode_origin.pop(env_index, None)
        self.episode_best[env_index] = 0.0

    def cell_key(self, state: GameState) -> tuple:
        return (state.scene,) + tuple(
            int(math.floor(v / self.cell)) for v in state.position)

    def watch(self, state: GameState, targets) -> None:
        """Record the closest approach to `targets`, minting nothing.

        THE INSTRUMENT MUST NOT DEPEND ON THE CURRICULUM. `best_approach`
        used to be updated only for the target an episode was chasing, so
        when the Director stopped scheduling that target the trace froze
        -- and reported the agent stuck at 5941 units through five hours
        in which it actually reached 1783 (measured 2026-08-12). A
        progress number that goes blank when the mechanism is switched
        off is worse than no number: it reads as a flat line.
        """

        if not state.valid or not state.in_world:
            return
        for target in targets:
            if target is None or tuple(state.scene) != tuple(target.scene):
                continue
            if len(state.position) != len(target.position):
                continue
            reach = distance(state.position, target.position)
            if reach < self.best_approach.get(target.source, float("inf")):
                self.best_approach[target.source] = reach

    def consider(self, env_index: int, state: GameState, tick: int,
                 target: Target | None = None) -> str | None:
        """-> a provenance string when this state should be captured."""

        if not state.valid or not state.in_world or state.frozen:
            return None
        # BOOKKEEPING FIRST, always. Every early return below used to be
        # able to skip it, which left the scene unregistered and made a
        # later decision in the same scene look like a first visit.
        new_scene = state.scene not in self.scenes
        self.scenes.add(state.scene)
        key = self.cell_key(state)
        novel = key not in self.seen
        self.seen.add(key)
        # A scene the agent has never stood in is the rarest thing that
        # can happen and the only start state from which the NEXT scene
        # is reachable. It jumps the rate limit; nothing else does.
        if new_scene:
            self.last_mint_tick = tick
            self.episode_best[env_index] = 0.0
            return "new_scene"
        # The reverse curriculum's ratchet, checked before the novelty
        # rate limit because a record approach is worth more than any
        # novel cell and is bounded in number by its own margin rule.
        if (target is not None and tuple(state.scene) == tuple(target.scene)
                and len(state.position) == len(target.position)):
            reach = distance(state.position, target.position)
            record = self.minted_approach.get(target.source, float("inf"))
            if reach < record - self.cell and (
                    tick - self.last_approach_tick
                    >= self.approach_every_ticks):
                # The record is only consumed when the state is actually
                # captured; a rate-limited record stands so the next
                # decision can still mint it.
                self.minted_approach[target.source] = reach
                self.last_approach_tick = tick
                self.last_mint_tick = tick
                return "approach"
        origin = self.episode_origin.get(env_index)
        frontier = False
        if origin is not None and len(origin) == len(state.position):
            reach = distance(state.position, origin)
            if reach > self.episode_best.get(env_index, 0.0) + self.cell:
                self.episode_best[env_index] = reach
                frontier = True
        eligible = novel if self.novel_only else (novel or frontier)
        if not eligible:
            return None
        # A SAVEB stalls the whole fleet, so the limit is global, and a
        # skipped candidate is simply not minted.
        if tick - self.last_mint_tick < self.every_ticks:
            return None
        self.last_mint_tick = tick
        if novel and frontier:
            return "novel+frontier"
        return "novel" if novel else "frontier"


def frontier_target(ring: SavestateRing, anchor: tuple[float, ...] | None) \
        -> Target | None:
    """Propose the deepest state in a ring as a reach target.

    Provenance is the ring entry's own: this is a place the agent stood.
    """

    if anchor is None or not len(ring):
        return None
    entry = ring.furthest_from(anchor)
    if entry is None:
        return None
    return Target(position=entry.position, scene=entry.scene,
                  source=f"ring:{ring.ring_id}:{entry.source}"
                         f"@{entry.minted_at}")


# ---------------------------------------------------------------------------
# goals the agent mints for itself
# ---------------------------------------------------------------------------
class GoalMinter:
    """Decides WHEN a state the agent is standing in is worth a GOAL.

    Same provenance rule as everything above -- the agent's own play,
    never a typed coordinate (rule 3) -- and a deliberately different
    trigger policy, because the two costs are nothing alike.

    RingMinter is rate limited in TIME: a savestate is ~6.6 MB and a
    SAVEB stalls the whole fleet, so it mints at most one per
    `ring_mint_every_ticks` decisions and a skipped candidate is simply
    lost. A goal is one obs_size image -- already downscaled, already in
    the batch, 27 KB at 96x96 -- so time is not the scarce thing here.
    REDUNDANCY is. A 512-slot bank holding 512 views of one spot is a
    queue with one entry in it, and the Director would fund the same
    episode over and over. So the bound is GEOMETRIC, not temporal: a new
    goal must sit at least `goal_min_separation` from every goal already
    banked IN THE SAME SCENE, which caps the queue at the number of
    separated places the agent has actually stood in. That is the same
    shape of argument that bounds the approach ratchet above -- a margin
    rule, not a clock -- and it is why this class takes no every_ticks.

    Separation is measured within a scene only. Two scenes are not two
    views of one coordinate frame, so a cross-scene distance is not a
    statement about duplication; a goal in a scene that has none yet is
    always admitted, which stops a newly discovered room from inheriting
    the saturation of the room behind it.

    Triggers, in the order they are tested, all computed on the abstract
    state vector, none of them knowing a game:

      frontier  a new closest approach to something the run already knows
                -- a portal, a rung, another goal. The deepest the agent
                has ever pushed toward a named place is the best evidence
                it owns about where "onward" is. Bounded by its own
                margin: a record must beat the previous one by a whole
                novelty cell, so the number of frontier goals per target
                is at most (initial distance / cell).
      ring      the decision a savestate was just minted on. A start
                state and a goal are two halves of one reverse
                curriculum -- where an episode may BEGIN and where it may
                be SENT -- and a state worth 6.6 MB is worth 27 KB.
      novelty   a coarse novelty cell the agent has hardly visited. This
                is the COLD-START trigger and the only one that needs
                nothing to exist first: on a fresh game, with an empty
                bank, an empty portal memory and no targets at all, the
                first in-world decision with a frame mints goal 0.

    The bank is held rather than handed back a goal to file, because the
    separation rule is a statement about the bank as it stands: a minter
    that proposed and let somebody else file would answer the question
    against a bank one mint out of date, and near-duplicates would enter
    in pairs.
    """

    __slots__ = ("bank", "cell", "min_separation", "novelty_visits",
                 "visits", "best", "considered", "minted", "by_source",
                 "rejected_separation", "rejected_frame")

    def __init__(self, bank: GoalBank, cell: float, min_separation: float,
                 novelty_visits: int = 1) -> None:
        if not (cell > 0):
            raise ValueError("goal novelty cell size must be positive")
        self.bank = bank
        self.cell = float(cell)
        self.min_separation = float(min_separation)
        # "Hardly visited" in cell entries. 1 = the cell's first sighting.
        self.novelty_visits = int(novelty_visits)
        self.visits: dict[tuple, int] = {}
        # target source -> the closest this minter has ever seen. Its own
        # record, not RingMinter's: the two ratchets mint different things
        # under different rules and sharing one would couple them.
        self.best: dict[str, float] = {}
        self.considered = 0
        self.minted = 0
        self.by_source: dict[str, int] = {}
        self.rejected_separation = 0
        self.rejected_frame = 0

    def cell_key(self, state: GameState) -> tuple:
        return (state.scene,) + tuple(
            int(math.floor(v / self.cell)) for v in state.position)

    def separated(self, position: tuple[float, ...], scene) -> bool:
        """Is this far enough from every banked goal in the same scene?"""

        scene = tuple(int(v) for v in scene)
        for goal in self.bank.goals:
            if tuple(goal.scene) != scene:
                continue
            if len(goal.position) != len(position):
                continue
            if distance(goal.position, position) < self.min_separation:
                return False
        return True

    def consider(self, state: GameState, targets=(),
                 ring_provenance: str | None = None) -> str | None:
        """-> a provenance string when this state is worth a goal.

        Pure decision plus bookkeeping; mints nothing. `targets` is
        whatever the run already knows about (rungs, portals, banked
        goals as targets) -- the frontier trigger measures against all of
        them, never only the one being practised, for the reason written
        over RingMinter.watch.
        """

        if not state.valid or not state.in_world or state.frozen:
            return None
        # BOOKKEEPING FIRST, always. This file has already paid once for
        # an early return that skipped it (see RingMinter.consider).
        self.considered += 1
        key = self.cell_key(state)
        visits = self.visits.get(key, 0) + 1
        self.visits[key] = visits
        record = False
        for target in targets or ():
            if target is None or tuple(state.scene) != tuple(target.scene):
                continue
            if len(state.position) != len(target.position):
                continue
            reach = distance(state.position, target.position)
            previous = self.best.get(target.source)
            if previous is None:
                # First sighting of this target SEEDS the record. It is
                # not a new closest approach -- there is nothing yet for
                # it to be closer than -- and calling it one would label
                # the first decision after every nomination "frontier".
                self.best[target.source] = reach
            elif reach < previous - self.cell:
                self.best[target.source] = reach
                record = True
        if record:
            return "frontier"
        if ring_provenance:
            return "ring"
        if visits <= self.novelty_visits:
            return "novelty"
        return None

    def mint(self, state: GameState, frame, tick: int, targets=(),
             ring_provenance: str | None = None) -> tuple[int, Goal] | None:
        """Consider, then file. -> (bank index, goal) or None.

        The index is the goal_ref an episode is assigned by; it is the
        bank's CURRENT index and the bank renumbers when it evicts, so
        nothing may store it without a way to re-resolve it (the Director
        re-resolves on every queue sync).
        """

        source = self.consider(state, targets=targets,
                               ring_provenance=ring_provenance)
        if source is None:
            return None
        if not self._usable(frame):
            # A wiring fault (wrong size, native resolution, no frame),
            # not a policy fact. Counted so it cannot pass unnoticed as
            # "the agent found nothing worth a goal".
            self.rejected_frame += 1
            return None
        if not self.separated(state.position, state.scene):
            self.rejected_separation += 1
            return None
        goal = Goal(
            pixels=np.array(frame, dtype=np.uint8, copy=True),
            position=tuple(float(v) for v in state.position),
            scene=tuple(int(v) for v in state.scene),
            source=source, label=_GOAL_LABELS[source], tick=int(tick))
        index = self.bank.add(goal)
        self.minted += 1
        self.by_source[source] = self.by_source.get(source, 0) + 1
        return index, goal

    def _usable(self, frame) -> bool:
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            return False
        if frame.ndim != 3 or frame.shape[2] != 3:
            return False
        size = int(self.bank.obs_size)
        return frame.shape[0] == size and frame.shape[1] == size

    def report(self) -> dict:
        return {
            "considered": self.considered, "minted": self.minted,
            "by_source": dict(self.by_source),
            "banked": len(self.bank), "cells": len(self.visits),
            "rejected_separation": self.rejected_separation,
            "rejected_frame": self.rejected_frame,
            "records": {k: round(v, 1) for k, v in self.best.items()},
        }


# Labels ride with a goal into whatever names it later (a reasoner deck,
# a report). They describe the EVIDENCE, never the game.
_GOAL_LABELS = {
    "frontier": "a place this run got closer to something it knows than "
                "it ever had before",
    "ring": "a place this run kept a start state in",
    "novelty": "a place the agent has hardly been",
}


__all__ = [
    "GoalMinter",
    "RingEntry",
    "RingMinter",
    "SavestateRing",
    "frontier_target",
]
