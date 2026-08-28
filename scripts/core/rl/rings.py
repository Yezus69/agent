"""Mint practice starts and visual goals from places the agent reaches.

Savestate rings preserve reusable starts; goal banks preserve distinct views.
Both stay bounded and retain their provenance.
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

    `view` and `deck` are the visual state used by the curriculum.
    `position` is metadata and is never used for comparisons.
    """

    payload: bytes
    scene: tuple[int, ...]
    counters: tuple[int, ...]
    source: str
    minted_at: int
    view: object = None            # np.float32[VIEW_DIM] | None
    deck: object = None            # np.float32[K, VIEW_DIM] | None
    position: tuple[float, ...] = ()
    #: Curriculum-assigned retention rank (route depth at mint time):
    #: within a crowded scene the LOWEST rank evicts first, so the deep
    #: rungs of an ascent outlive the churn at its base.
    rank: float = 0.0

    def meta(self) -> dict:
        return {
            "position": list(self.position), "scene": list(self.scene),
            "counters": list(self.counters), "source": self.source,
            "minted_at": self.minted_at, "bytes": len(self.payload),
            "rank": round(float(self.rank), 3),
        }


#: Sources preserved ahead of states minted during ordinary play.
#: Frontier rungs are the ascent itself — each was the deepest point
#: ever reached when banked, and mint churn was observed to evict the
#: summit rung before practice could use it. The archive never forgets
#: its deepest cells.
_SCARCE_RING_SOURCES = frozenset({"replay", "frontier"})


class SavestateRing:
    """A bounded bag of start states for one practice task."""

    def __init__(self, ring_id: str, capacity: int,
                 protect_given: bool = True) -> None:
        self.ring_id = ring_id
        self.capacity = int(capacity)
        self.protect_given = bool(protect_given)
        # `add` selects which entry to evict, so the deque has no maxlen.
        self.entries: deque[RingEntry] = deque()
        self.minted = 0

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, entry: RingEntry) -> None:
        """Append an entry; evict from the MOST-represented scene first.

        A busy frontier mints constantly, and age-order eviction lets its
        flood churn out the few deep rungs from rarer scenes — observed:
        every in-course anchor evicted by lobby-door arrivals, and the
        ladder lost its top. Scene-share eviction keeps practice starts
        spread across regions; scarce sources stay protected as before.
        """

        if len(self.entries) >= self.capacity:
            shares: dict[tuple, int] = {}
            for held in self.entries:
                shares[held.scene] = shares.get(held.scene, 0) + 1
            redundancy = self._redundancy()
            drop, best = None, None
            for i, held in enumerate(self.entries):
                if self.protect_given \
                        and held.source in _SCARCE_RING_SOURCES:
                    continue
                # crowded scene first, then the MOST REDUNDANT view
                # (nearest to another same-scene anchor), then oldest.
                # The ring is a coverage net: clustered anchors thin
                # out, isolated outposts survive whatever their age or
                # hop-rank (rank-based eviction favored long flat loops
                # over short steep ascents and starved the climb).
                key = (-shares[held.scene], redundancy[i], i)
                if best is None or key < best:
                    drop, best = i, key
            if drop is None:
                drop = 0            # an all-given ring still has to move
            del self.entries[drop]
        self.entries.append(entry)
        self.minted += 1

    def _redundancy(self) -> list:
        """Per-entry distance to its nearest same-scene anchor: a SMALL
        value means a redundant, clustered view (evicted sooner under a
        minimized key). Viewless entries read as maximally redundant;
        a scene's lone viewed anchor reads as never-redundant."""

        views: dict[tuple, list] = {}
        for i, held in enumerate(self.entries):
            if held.view is not None:
                views.setdefault(held.scene, []).append(
                    (i, np.asarray(held.view, dtype=np.float32)))
        out = [0.0] * len(self.entries)
        for scene, rows in views.items():
            if len(rows) < 2:
                for i, _ in rows:
                    out[i] = float("inf")      # the lone anchor is kept
                continue
            mat = np.stack([v for _, v in rows])
            gaps = np.linalg.norm(mat[:, None, :] - mat[None, :, :], axis=2)
            np.fill_diagonal(gaps, np.inf)
            nearest = gaps.min(axis=1)
            for (i, _), gap in zip(rows, nearest):
                out[i] = float(gap)
        return out

    def scenes(self) -> dict:
        """Count retained start states by scene and source category."""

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
                rank=float(meta.get("rank", 0.0)),
            ))
        ring.minted = int(index.get("minted", len(ring.entries)))
        return ring


class RingMinter:
    """Select visual places worth retaining as reusable start states.

    A first visit to a scene bypasses the rate limit. Other captures require
    a new caller-supplied visual place key and respect the global rate limit.
    """

    def __init__(self, cell: float | None = None,
                 every_ticks: int = 400, novel_only: bool = True,
                 approach_every_ticks: int | None = None) -> None:
        # Minting is visual; these coordinate-based options have no effect.
        del cell, approach_every_ticks
        self.every_ticks = int(every_ticks)
        self.novel_only = bool(novel_only)
        # place key -> sighting count (capped): a place mints on its
        # SECOND sighting, when it has proven it can be re-identified.
        self.seen: dict[tuple, int] = {}
        self.scenes: set[tuple] = set()
        self.last_mint_tick = -10 ** 9
        # env -> tick of its last frontier mint (its own short cooldown;
        # a deep push may bank several rungs per minute, and each mint
        # raises the bar that gates the next).
        self._frontier_last: dict[int, int] = {}

    def begin_episode(self, env_index: int, state: GameState) -> None:
        """Accept the episode hook; minting has no per-episode state."""

        del env_index, state

    def consider(self, env_index: int, state: GameState, tick: int,
                 place_key=None, stalled: bool = False,
                 uncovered: bool = False,
                 frontier: bool = False,
                 quiet: bool = True,
                 outpost: bool = False) -> str | None:
        """-> a provenance string when this state should be captured.

        `stalled` marks a state where the agent's own competence is
        failing (goals keep expiring here). Novelty minting can never
        reach such states — they are the opposite of novel — yet they
        are exactly where practice belongs: recovery is learned by
        starting legs inside the trap.

        `uncovered` marks a crossing into a scene the ring holds no
        entry for. A known scene whose rungs were all evicted can only
        re-arm through rare in-scene events, while re-entry itself is
        rare without rungs — the ring maintains SCENE COVERAGE, so the
        crossing itself re-mints (observed: the course's rungs died and
        the ladder lost its top for a whole block).

        `frontier` marks route progress: the caller found this place
        strictly closer to the mission's aims than every start the ring
        holds. Banking it is the ratchet that decomposes a long climb
        into one-time discoveries — without it, every leg inside one
        scene restarts the whole ascent (observed: twelve course
        entries, zero summit approaches). Frontier mints skip the
        global budget; each raises the very bar that gates the next,
        and a short per-env cooldown spaces the fleet stalls of SAVEB.

        `quiet` says the state is dynamically calm (low view flow). A
        savestate of a slide RESUMES the slide, so an unstable capture
        is a rung that throws its climbers back down — observed: every
        upper-slope rung banked mid-tumble, every restored leg lost.
        Frontier, stall, and novelty mints require calm; scene entries
        (new_scene, coverage) stay exempt or the rarest events of all
        would go unbanked.

        `outpost` marks a place far, in view space, from EVERY anchored
        start: the ring is a coverage net over visited terrain, and the
        caller found a hole in it. This is the trigger that cannot
        saturate — hop-depth bars were permanently owned by long flat
        loops, aim-cost topped out at its own aim, and stalls dried up
        with competence, which together froze the ladder below the
        summit. Rate-limited by the global budget like ordinary mints.
        """

        if not state.valid or not state.in_world or state.frozen:
            return None
        if frontier and quiet and tick - self._frontier_last.get(
                int(env_index), -10 ** 9) >= 100:
            self._frontier_last[int(env_index)] = tick
            self.last_mint_tick = tick     # a mint charges the budget
            self.scenes.add(state.scene)
            return "frontier"
        # Register every valid observation before applying trigger filters.
        new_scene = state.scene not in self.scenes
        self.scenes.add(state.scene)
        confirmed = False
        if place_key is not None:
            key = tuple(place_key)
            count = self.seen.get(key, 0) + 1
            if count <= 3:
                self.seen[key] = count
            # Confirmation, not first sighting: churned keys (water,
            # particles) never resolve twice, so they never mint.
            confirmed = count == 2
        if new_scene or uncovered:
            self.last_mint_tick = tick
            return "new_scene" if new_scene else "coverage"
        # Outposts need a CONFIRMED place: water and particle churn
        # never re-identifies, so the same wave minted the same "hole"
        # forever (observed: three moat outposts at one spot). Real
        # terrain confirms within seconds and still banks.
        if outpost and quiet and confirmed \
                and tick - self.last_mint_tick >= self.every_ticks:
            self.last_mint_tick = tick
            return "outpost"
        if not quiet or (not confirmed and not stalled):
            return None
        # A SAVEB stalls the whole fleet, so the limit is global, and a
        # skipped candidate is simply not minted.
        if tick - self.last_mint_tick < self.every_ticks:
            return None
        self.last_mint_tick = tick
        return "novel" if confirmed else "stall"


# ---------------------------------------------------------------------------
# goals the agent mints for itself
# ---------------------------------------------------------------------------
class GoalMinter:
    """Select visually distinct states as goals.

    A candidate must be at least `min_separation_tau` from banked goals in
    the same scene. A state is considered when it also produced a savestate
    or when its visual place is first RE-identified (visit
    `novelty_visits` + 1): a place that never resolves twice is
    representational churn, not somewhere to send the policy.
    """

    __slots__ = ("bank", "min_separation_tau", "novelty_visits",
                 "visits", "considered", "minted", "by_source",
                 "rejected_separation", "rejected_frame")

    def __init__(self, bank: GoalBank, cell: float | None = None,
                 min_separation: float | None = None,
                 min_separation_tau: float = 1.8,
                 novelty_visits: int = 1) -> None:
        # Goal separation is measured in view space, not world coordinates.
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
        # Count each valid candidate before selecting a trigger.
        self.considered += 1
        visits = None
        if place_key is not None:
            key = tuple(place_key)
            visits = self.visits.get(key, 0) + 1
            self.visits[key] = visits
        if ring_provenance:
            return "ring"
        # The novelty trigger fires on the first RE-identification of the
        # place, never its first sighting: unconfirmed keys are churn.
        if visits is not None and visits == self.novelty_visits + 1:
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
