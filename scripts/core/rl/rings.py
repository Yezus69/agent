"""Practice rings and goals, both minted from the agent's own play.

Architecture v3 §7, rebuilt under L-79 (2026-08-22). A ring is a bag of
savestates the agent itself reached; a goal is a place it can be SENT.
Neither is ever hand-typed -- rule 3 -- and every entry records the
provenance that made it eligible, so a run's curriculum is auditable
back to experience.

WHAT CHANGED AND WHY. The minting triggers used to be computed on
telemetry coordinates: floor(position/cell) novelty cells, an
episode-origin displacement ratchet, and a closest-approach ratchet in
world units. The next game will not supply coordinates (L-79), so:

  * NOVELTY now keys on the PLACE identity the caller supplies — the
    place graph's tolerant view cluster ((scene..., place_id),
    rl.view.PlaceIndex; L-52: every place-recall is tolerant). The
    trigger is the same "first sighting mints"; only the key changed.
  * NEW SCENE is unchanged — a scene id is an event the screen also
    announces (the fade), carried by the harness as scaffolding.
  * The APPROACH and DISPLACEMENT ratchets are RETIRED, not ported:
    both ranked states by coordinate distance, and their view-space
    translation would rank by pose (L-2) — a camera turn would beat a
    stride. When the reachability metric (rl.reach) has measured live
    behavior behind it, a temporal-distance approach ratchet can be
    rebuilt on it; nothing new may be built on coordinates meanwhile.

Savestate payloads are large (~6.6 MB each on SM64), so rings are small
and rate-limited, and they persist to runs/ between sessions -- practice
that compounds is the whole point of the layer.

Goals cost an image instead of a savestate, so the GoalMinter's bound is
GEOMETRIC in VIEW space, not temporal: a new goal must sit at least
`min_separation_tau` of view distance from every goal already banked in
the same scene, which caps the queue at the number of visually
separated places the agent has actually stood in.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl.adapter import GameState
from rl.goals import Goal, GoalBank
from rl.view import VIEW_DIM, as_deck, deck_distance


@dataclass(frozen=True, slots=True, eq=False)
class RingEntry:
    """One savestate plus the state evidence it was captured in.

    `view`/`deck` are the pixel state (what the curriculum may measure
    with); `position` is telemetry riding as record metadata (L-41).
    """

    payload: bytes
    scene: tuple[int, ...]
    counters: tuple[int, ...]
    source: str
    minted_at: int
    view: object = None            # np.float32[VIEW_DIM] | None
    deck: object = None            # np.float32[K, VIEW_DIM] | None
    position: tuple[float, ...] = ()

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
        shallow scene against 28 in the deep one -- the replayed start
        states were diluted out of the curriculum by about the third
        hour. Same defect as the goal bank's FIFO; `ring_scenes()` is
        the counter it hid behind.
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

    # -- persistence ---------------------------------------------------
    def save(self, directory: Path) -> int:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for stale in directory.glob("entry-*.state"):
            stale.unlink()
        index = []
        views = np.zeros((len(self.entries), VIEW_DIM), dtype=np.float32)
        has_view = np.zeros(len(self.entries), dtype=bool)
        decks: list[np.ndarray] = []
        for slot, entry in enumerate(self.entries):
            (directory / f"entry-{slot:03d}.state").write_bytes(entry.payload)
            index.append(entry.meta())
            if entry.view is not None:
                views[slot] = np.asarray(entry.view, dtype=np.float32)
                has_view[slot] = True
            decks.append(as_deck(entry.deck) if entry.deck is not None
                         else np.zeros((0, VIEW_DIM), dtype=np.float32))
        deck_lens = np.asarray([d.shape[0] for d in decks], dtype=np.int64)
        deck_rows = (np.concatenate(decks, axis=0) if decks
                     else np.zeros((0, VIEW_DIM), dtype=np.float32))
        np.savez_compressed(directory / "views.npz", views=views,
                            has_view=has_view, deck_rows=deck_rows,
                            deck_lens=deck_lens)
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
        views = has_view = deck_rows = deck_lens = None
        views_path = directory / "views.npz"
        if views_path.exists():
            blob = np.load(views_path)
            views = blob["views"]
            has_view = blob["has_view"]
            deck_rows = blob["deck_rows"]
            deck_lens = blob["deck_lens"]
        ring = cls(index.get("ring_id", directory.name), capacity,
                   protect_given=protect_given)
        offset = 0
        for slot, meta in enumerate(index.get("entries", [])):
            path = directory / f"entry-{slot:03d}.state"
            length = int(deck_lens[slot]) if deck_lens is not None else 0
            deck = (np.asarray(deck_rows[offset:offset + length],
                               dtype=np.float32) if length else None)
            offset += length
            if not path.exists():
                continue
            ring.entries.append(RingEntry(
                payload=path.read_bytes(),
                scene=tuple(int(v) for v in meta["scene"]),
                counters=tuple(int(v) for v in meta["counters"]),
                source=str(meta["source"]),
                minted_at=int(meta["minted_at"]),
                view=(np.asarray(views[slot], dtype=np.float32)
                      if has_view is not None and bool(has_view[slot])
                      else None),
                deck=deck,
                position=tuple(float(v) for v in meta.get("position", [])),
            ))
        ring.minted = int(index.get("minted", len(ring.entries)))
        return ring


class RingMinter:
    """Decides WHEN a state is worth a savestate. Rate limited.

    Triggers (the caller supplies the visual place key; nothing here
    reads a coordinate):
      new_scene  a scene the agent has never stood in — the rarest event
                 and the only start state from which the NEXT scene is
                 reachable. Jumps the rate limit; nothing else does.
      novel      the place key has not been seen before (L-52 tolerant
                 identity via rl.view.PlaceIndex, keyed by the caller).
    """

    def __init__(self, cell: float | None = None,
                 every_ticks: int = 400, novel_only: bool = True,
                 approach_every_ticks: int | None = None) -> None:
        # `cell` and `approach_every_ticks` accepted and ignored for one
        # transition: the coordinate grid and the approach ratchet they
        # configured are gone (L-79; see the module header). `novel_only`
        # is likewise INERT now: its False branch admitted the retired
        # displacement-frontier trigger, so with that gone, novel places
        # are the only rate-limited trigger either way.
        del cell, approach_every_ticks
        self.every_ticks = int(every_ticks)
        self.novel_only = bool(novel_only)
        self.seen: set[tuple] = set()
        self.scenes: set[tuple] = set()
        self.last_mint_tick = -10 ** 9

    def begin_episode(self, env_index: int, state: GameState) -> None:
        """Kept for call-site stability; the displacement ratchet that
        consumed the leg origin is retired (module header)."""

        del env_index, state

    def consider(self, env_index: int, state: GameState, tick: int,
                 place_key=None) -> str | None:
        """-> a provenance string when this state should be captured."""

        del env_index
        if not state.valid or not state.in_world or state.frozen:
            return None
        # BOOKKEEPING FIRST, always. Every early return below used to be
        # able to skip it, which left the scene unregistered and made a
        # later decision in the same scene look like a first visit.
        new_scene = state.scene not in self.scenes
        self.scenes.add(state.scene)
        novel = False
        if place_key is not None:
            key = tuple(place_key)
            novel = key not in self.seen
            self.seen.add(key)
        if new_scene:
            self.last_mint_tick = tick
            return "new_scene"
        if not novel:
            return None
        # A SAVEB stalls the whole fleet, so the limit is global, and a
        # skipped candidate is simply not minted.
        if tick - self.last_mint_tick < self.every_ticks:
            return None
        self.last_mint_tick = tick
        return "novel"


# ---------------------------------------------------------------------------
# goals the agent mints for itself
# ---------------------------------------------------------------------------
class GoalMinter:
    """Decides WHEN a state the agent is standing in is worth a GOAL.

    Same provenance rule as everything above -- the agent's own play,
    never a typed coordinate (rule 3). RingMinter is rate limited in
    TIME (a savestate stalls the fleet); a goal is one obs_size image,
    so the bound here is GEOMETRIC in view space: a new goal must sit at
    least `min_separation_tau` from every goal already banked IN THE
    SAME SCENE (separation across scenes says nothing — two scenes are
    not two views of one frame — so a goal in a scene that has none yet
    is always admitted).

    Triggers, all on the caller-supplied place key, none knowing a game:
      ring      the decision a savestate was just minted on. A start
                state and a goal are two halves of one reverse
                curriculum, and a state worth 6.6 MB is worth 27 KB.
      novelty   a place the agent has hardly visited. The COLD-START
                trigger: on a fresh game, with an empty bank and no
                targets at all, the first in-world decision with a
                frame mints goal 0.
    (The coordinate closest-approach "frontier" trigger is retired with
    the ratchets; see the module header.)
    """

    __slots__ = ("bank", "min_separation_tau", "novelty_visits",
                 "visits", "considered", "minted", "by_source",
                 "rejected_separation", "rejected_frame")

    def __init__(self, bank: GoalBank, cell: float | None = None,
                 min_separation: float | None = None,
                 min_separation_tau: float = 1.8,
                 novelty_visits: int = 1) -> None:
        # `cell`/`min_separation` (world units) accepted and ignored for
        # one transition (L-79).
        del cell, min_separation
        self.bank = bank
        self.min_separation_tau = float(min_separation_tau)
        # "Hardly visited" in place visits. 1 = the place's first sighting.
        self.novelty_visits = int(novelty_visits)
        self.visits: dict[tuple, int] = {}
        self.considered = 0
        self.minted = 0
        self.by_source: dict[str, int] = {}
        self.rejected_separation = 0
        self.rejected_frame = 0

    def separated(self, view, scene) -> bool:
        """Is this view far enough from every banked goal in the scene?"""

        if view is None:
            return False
        scene = tuple(int(v) for v in scene)
        for goal in self.bank.goals:
            if tuple(goal.scene) != scene:
                continue
            if deck_distance(view, goal.deck) < self.min_separation_tau:
                return False
        return True

    def consider(self, state: GameState, place_key=None,
                 ring_provenance: str | None = None) -> str | None:
        """-> a provenance string when this state is worth a goal.

        Pure decision plus bookkeeping; mints nothing.
        """

        if not state.valid or not state.in_world or state.frozen:
            return None
        # BOOKKEEPING FIRST, always. This file has already paid once for
        # an early return that skipped it.
        self.considered += 1
        visits = None
        if place_key is not None:
            key = tuple(place_key)
            visits = self.visits.get(key, 0) + 1
            self.visits[key] = visits
        if ring_provenance:
            return "ring"
        if visits is not None and visits <= self.novelty_visits:
            return "novelty"
        return None

    def mint(self, state: GameState, frame, tick: int, place_key=None,
             ring_provenance: str | None = None,
             deck=None) -> tuple[int, Goal] | None:
        """Consider, then file. -> (bank REF, goal) or None.

        `deck` is the caller's recent-view evidence of this place (the
        act path's last seconds of same-scene views); the goal's own
        view always leads it.
        """

        source = self.consider(state, place_key=place_key,
                               ring_provenance=ring_provenance)
        if source is None:
            return None
        if not self._usable(frame):
            # A wiring fault (wrong size, native resolution, no frame),
            # not a policy fact. Counted so it cannot pass unnoticed as
            # "the agent found nothing worth a goal".
            self.rejected_frame += 1
            return None
        if state.view is None or not self.separated(state.view, state.scene):
            self.rejected_separation += 1
            return None
        goal = Goal(
            pixels=np.array(frame, dtype=np.uint8, copy=True),
            scene=tuple(int(v) for v in state.scene),
            source=source,
            view=np.asarray(state.view, dtype=np.float32),
            deck=(as_deck(deck) if deck is not None else None),
            position=tuple(float(v) for v in state.position),
            label=_GOAL_LABELS[source], tick=int(tick))
        ref = self.bank.add(goal)
        self.minted += 1
        self.by_source[source] = self.by_source.get(source, 0) + 1
        return ref, goal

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
            "banked": len(self.bank), "places": len(self.visits),
            "rejected_separation": self.rejected_separation,
            "rejected_frame": self.rejected_frame,
        }


# Labels ride with a goal into whatever names it later (a reasoner deck,
# a report). They describe the EVIDENCE, never the game.
_GOAL_LABELS = {
    "ring": "a place this run kept a start state in",
    "novelty": "a place the agent has hardly been",
}


__all__ = [
    "GoalMinter",
    "RingEntry",
    "RingMinter",
    "SavestateRing",
]
