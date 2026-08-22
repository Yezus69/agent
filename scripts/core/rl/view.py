"""THE PIXEL STATE SPACE (L-79): what every game gives you — the screen.

The portability constraint, stated as code: Minecraft and Fortnite will
not hand this stack the character's coordinates, so the state vector the
goal/ring/graph machinery measures with cannot be telemetry position.
This module is the replacement currency, and it is the ge/ line's
proven one: the pooled-gray frame vector (12x16 gray, /255 — the same
192-dim vector whose tolerant clustering carried the archive explorer
into the castle; L-1: exact hashes die under a free camera, tolerant
leader-clustering works).

Three things live here, all game-agnostic, all pure numpy:

  * `view_vec`     frame -> the 192-dim view vector. A FIXED function
                   of pixels, forever: a stored view can never go stale
                   the way a training network's embedding can (L-59's
                   aliasing argument, applied to representations).
  * `PlaceIndex`   leader clustering of view vectors into PLACE ids,
                   partitioned by scene (two dark rooms in different
                   scenes must not merge). This is the LegMap made
                   persistent (L-52: every place-recall is tolerant;
                   there is NO valid use of an exact pixel key under a
                   free camera).
  * decks          a DECK is a small set of views of one place. L-2:
                   two views of one place under different cameras are
                   far apart in every raw visual metric, so a
                   single-view goal-arrival test is pose-poisoned
                   (L-24's measured null, 0/40). Arrival is therefore
                   judged against a deck, and decks accumulate views.

Distances are plain L2 over the 192-dim vector. The working tolerances
ride in config (they are granularities, like cell sizes, calibrated per
frame pipeline — the golden suite calibrates them on the mock world).
"""

from __future__ import annotations

import numpy as np

#: Pooled grid — the ge/ line's calibrated shape (12 rows x 16 cols).
VIEW_H = 12
VIEW_W = 16
VIEW_DIM = VIEW_H * VIEW_W


def _pool(gray: np.ndarray, height: int, width: int) -> np.ndarray:
    """Mean-pool [H, W] onto [height, width] without interpolation.
    (ge.cells._pool, kept dependency-free: rl must not import ge.)"""

    h, w = gray.shape
    bh, bw = h // height, w // width
    trimmed = gray[:bh * height, :bw * width]
    return trimmed.reshape(height, bh, width, bw).mean(axis=(1, 3))


def view_vec(frame: np.ndarray) -> np.ndarray:
    """[H, W, 3] uint8 frame -> (VIEW_DIM,) float32 in [0, 1]."""

    gray = np.asarray(frame, dtype=np.float32).mean(axis=2)
    return (_pool(gray, VIEW_H, VIEW_W).ravel() / 255.0).astype(np.float32)


def view_distance(a, b) -> float:
    """L2 between two view vectors."""

    return float(np.linalg.norm(np.asarray(a, dtype=np.float32)
                                - np.asarray(b, dtype=np.float32)))


# --------------------------------------------------------------------------
# decks
# --------------------------------------------------------------------------
def as_deck(views) -> np.ndarray:
    """Normalize anything view-shaped into a [K, VIEW_DIM] f32 deck."""

    deck = np.asarray(views, dtype=np.float32)
    if deck.ndim == 1:
        deck = deck[None, :]
    if deck.ndim != 2 or deck.shape[1] != VIEW_DIM:
        raise ValueError(f"a deck must be [K, {VIEW_DIM}], got {deck.shape}")
    return deck


def deck_distance(view, deck) -> float:
    """min L2 from `view` to any view in `deck` (inf on an empty deck)."""

    deck = as_deck(deck)
    if deck.shape[0] == 0:
        return float("inf")
    view = np.asarray(view, dtype=np.float32)
    return float(np.min(np.linalg.norm(deck - view[None, :], axis=1)))


def deck_extend(deck, view, min_gap: float, cap: int = 8) -> np.ndarray:
    """Add `view` to `deck` unless a near-duplicate is already held.

    A deck exists to cover POSES, so a new view earns a slot only when
    it is at least `min_gap` from every held view. At `cap` the nearest
    existing view is replaced, which keeps the deck spread instead of
    letting it silt up with one angle.
    """

    deck = as_deck(deck)
    view = np.asarray(view, dtype=np.float32)
    if deck.shape[0] == 0:
        return view[None, :].copy()
    gaps = np.linalg.norm(deck - view[None, :], axis=1)
    if float(gaps.min()) < float(min_gap):
        return deck
    if deck.shape[0] < int(cap):
        return np.vstack([deck, view[None, :]])
    out = deck.copy()
    out[int(np.argmin(gaps))] = view
    return out


# --------------------------------------------------------------------------
# the place index
# --------------------------------------------------------------------------
class PlaceIndex:
    """Leader clustering of views into PLACE ids, partitioned by scene.

    `assign(view, scene)` returns the id of the nearest leader within
    `tau` in that scene, minting a new leader otherwise. Ids are global
    and monotone — a place id never changes meaning (the L-59 rule,
    applied to places). The whole index is agent state and rides with
    the checkpoint (L-65: the exploration ratchets are agent state).
    """

    __slots__ = ("tau", "capacity", "vecs", "scene_of", "visits",
                 "n", "_by_scene")

    def __init__(self, tau: float, capacity: int = 400_000) -> None:
        if not (float(tau) > 0):
            raise ValueError("place tau must be positive")
        self.tau = float(tau)
        self.capacity = int(capacity)
        self.vecs = np.zeros((0, VIEW_DIM), dtype=np.float32)
        self.scene_of: list[tuple] = []
        self.visits: list[int] = []
        self.n = 0
        self._by_scene: dict[tuple, list[int]] = {}

    def __len__(self) -> int:
        return self.n

    def _rows(self, scene: tuple) -> list[int]:
        return self._by_scene.get(scene, [])

    def assign(self, view, scene) -> tuple[int, bool, float]:
        """-> (place_id, is_new, distance-to-leader)."""

        scene = tuple(int(v) for v in scene)
        view = np.asarray(view, dtype=np.float32)
        rows = self._rows(scene)
        if rows:
            gaps = np.linalg.norm(self.vecs[rows] - view[None, :], axis=1)
            j = int(np.argmin(gaps))
            if float(gaps[j]) <= self.tau:
                pid = rows[j]
                self.visits[pid] += 1
                return pid, False, float(gaps[j])
        if self.n >= self.capacity:
            # A full index stops minting and reports the nearest leader
            # anyway: a bounded memory must degrade to coarser recall,
            # never to a crash mid-run.
            if rows:
                return rows[j], False, float(gaps[j])
            return -1, False, float("inf")
        pid = self.n
        if self.vecs.shape[0] == self.n:
            grow = max(1024, self.vecs.shape[0])
            self.vecs = np.vstack(
                [self.vecs, np.zeros((grow, VIEW_DIM), dtype=np.float32)])
        self.vecs[pid] = view
        self.scene_of.append(scene)
        self.visits.append(1)
        self._by_scene.setdefault(scene, []).append(pid)
        self.n += 1
        return pid, True, float("inf")

    def lookup(self, view, scene) -> tuple[int, float]:
        """Nearest leader in `scene` WITHOUT minting: (place_id, dist).
        (-1, inf) when the scene holds no places yet."""

        scene = tuple(int(v) for v in scene)
        rows = self._rows(scene)
        if not rows:
            return -1, float("inf")
        view = np.asarray(view, dtype=np.float32)
        gaps = np.linalg.norm(self.vecs[rows] - view[None, :], axis=1)
        j = int(np.argmin(gaps))
        return rows[j], float(gaps[j])

    def centroid(self, pid: int) -> np.ndarray | None:
        if 0 <= int(pid) < self.n:
            return self.vecs[int(pid)]
        return None

    # -- persistence (exact roundtrip) ---------------------------------
    def state_arrays(self) -> dict:
        return {
            "index_vecs": self.vecs[:self.n].copy(),
            "index_scenes": np.asarray(
                [list(s) for s in self.scene_of], dtype=np.int64
            ).reshape(self.n, -1) if self.n else
            np.zeros((0, 0), dtype=np.int64),
            "index_visits": np.asarray(self.visits, dtype=np.int64),
        }

    def load_arrays(self, arrays) -> None:
        vecs = np.asarray(arrays["index_vecs"], dtype=np.float32)
        scenes = np.asarray(arrays["index_scenes"], dtype=np.int64)
        visits = np.asarray(arrays["index_visits"], dtype=np.int64)
        self.n = int(vecs.shape[0])
        self.vecs = vecs.copy()
        self.scene_of = [tuple(int(v) for v in scenes[i])
                         for i in range(self.n)]
        self.visits = [int(v) for v in visits]
        self._by_scene = {}
        for pid, scene in enumerate(self.scene_of):
            self._by_scene.setdefault(scene, []).append(pid)


__all__ = [
    "PlaceIndex", "VIEW_DIM", "VIEW_H", "VIEW_W", "as_deck",
    "deck_distance", "deck_extend", "view_distance", "view_vec",
]
