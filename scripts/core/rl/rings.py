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
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl.adapter import GameState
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


class SavestateRing:
    """A bounded bag of start states for one practice task."""

    def __init__(self, ring_id: str, capacity: int) -> None:
        self.ring_id = ring_id
        self.capacity = int(capacity)
        self.entries: deque[RingEntry] = deque(maxlen=self.capacity)
        self.minted = 0

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, entry: RingEntry) -> None:
        self.entries.append(entry)
        self.minted += 1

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
    def load(cls, directory: Path, capacity: int) -> "SavestateRing | None":
        directory = Path(directory)
        index_path = directory / "index.json"
        if not index_path.exists():
            return None
        index = json.loads(index_path.read_text(encoding="ascii"))
        ring = cls(index.get("ring_id", directory.name), capacity)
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


__all__ = [
    "RingEntry",
    "RingMinter",
    "SavestateRing",
    "frontier_target",
]
