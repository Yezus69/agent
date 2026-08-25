"""Reduce frames to compact visual states for goals, places, and curriculum.

Nearby states form places; view decks let one place span several camera poses.
"""

from __future__ import annotations

import math

import numpy as np

#: Pooled grid shape: 12 rows by 16 columns, all three color channels.
#: Color is load-bearing: portals in visual worlds differ chiefly by
#: color field (a grayscale thumbnail cannot tell two paintings apart).
VIEW_H = 12
VIEW_W = 16
VIEW_C = 3
VIEW_DIM = VIEW_H * VIEW_W * VIEW_C

#: 1/(255*sqrt(3)): per-channel scaling that keeps L2 distances between
#: color views on the same scale as the old single-channel views, so
#: every distance threshold keeps its calibration.
_VIEW_SCALE = 1.0 / (255.0 * math.sqrt(VIEW_C))


def _pool(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Mean-pool [H, W, C] onto [height, width, C] without interpolation."""

    h, w = image.shape[:2]
    bh, bw = h // height, w // width
    trimmed = image[:bh * height, :bw * width]
    return trimmed.reshape(height, bh, width, bw, -1).mean(axis=(1, 3))


def view_vec(frame: np.ndarray) -> np.ndarray:
    """[H, W, 3] uint8 frame -> (VIEW_DIM,) float32."""

    frame = np.asarray(frame, dtype=np.float32)
    return (_pool(frame, VIEW_H, VIEW_W).ravel()
            * _VIEW_SCALE).astype(np.float32)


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
    and monotone, so a place id never changes meaning. The complete index
    is checkpointed as agent state.

    `set_embedder` re-keys the index on a learned view embedding: raw
    leader views stay the stored truth (and the checkpoint format), but
    nearest-leader distance moves to embedding space under `etau`. The
    embeddings themselves are derived state, recomputed on every re-key
    and never persisted.
    """

    __slots__ = ("tau", "capacity", "vecs", "scene_of", "visits",
                 "n", "_by_scene", "evecs", "embed_fn", "etau",
                 "embed_version")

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
        self.evecs: np.ndarray | None = None
        self.embed_fn = None
        self.etau = 0.0
        self.embed_version = -1

    def __len__(self) -> int:
        return self.n

    @property
    def match_tau(self) -> float:
        """The tolerance in whichever space the index currently keys on."""

        return self.etau if self.embed_fn is not None else self.tau

    def set_embedder(self, fn, tau: float, version: int = 0) -> None:
        """Key the index on `fn(views [N, VIEW_DIM]) -> [N, D]` under
        `tau`, re-embedding every existing leader in one pass so queries
        and leaders always speak the same embedding version."""

        self.embed_fn = fn
        self.etau = float(tau)
        self.embed_version = int(version)
        probe = fn(np.zeros((1, VIEW_DIM), dtype=np.float32))
        dim = int(np.asarray(probe, dtype=np.float32).shape[1])
        self.evecs = np.zeros((self.vecs.shape[0], dim), dtype=np.float32)
        if self.n:
            self.evecs[:self.n] = np.asarray(
                fn(self.vecs[:self.n]), dtype=np.float32)

    def _query(self, view: np.ndarray):
        """-> (query point, leader matrix, tolerance) in the live space."""

        if self.embed_fn is not None:
            q = np.asarray(self.embed_fn(view[None, :]),
                           dtype=np.float32)[0]
            return q, self.evecs, self.etau
        return view, self.vecs, self.tau

    def _rows(self, scene: tuple) -> list[int]:
        return self._by_scene.get(scene, [])

    def assign(self, view, scene) -> tuple[int, bool, float]:
        """-> (place_id, is_new, distance-to-leader)."""

        scene = tuple(int(v) for v in scene)
        view = np.asarray(view, dtype=np.float32)
        q, leaders, tau = self._query(view)
        rows = self._rows(scene)
        if rows:
            gaps = np.linalg.norm(leaders[rows] - q[None, :], axis=1)
            j = int(np.argmin(gaps))
            if float(gaps[j]) <= tau:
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
            if self.evecs is not None:
                self.evecs = np.vstack(
                    [self.evecs, np.zeros((grow, self.evecs.shape[1]),
                                          dtype=np.float32)])
        self.vecs[pid] = view
        if self.evecs is not None:
            self.evecs[pid] = q
        self.scene_of.append(scene)
        self.visits.append(1)
        self._by_scene.setdefault(scene, []).append(pid)
        self.n += 1
        return pid, True, float("inf")

    def lookup(self, view, scene) -> tuple[int, float]:
        """Nearest leader in `scene` WITHOUT minting: (place_id, dist).
        (-1, inf) when the scene holds no places yet. The distance is in
        the live keying space; compare it against `match_tau`."""

        scene = tuple(int(v) for v in scene)
        rows = self._rows(scene)
        if not rows:
            return -1, float("inf")
        view = np.asarray(view, dtype=np.float32)
        q, leaders, _tau = self._query(view)
        gaps = np.linalg.norm(leaders[rows] - q[None, :], axis=1)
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
        if self.embed_fn is not None:
            # Embeddings are derived state: recompute for the loaded
            # leaders under the live embedder.
            self.set_embedder(self.embed_fn, self.etau, self.embed_version)


__all__ = [
    "PlaceIndex", "VIEW_C", "VIEW_DIM", "VIEW_H", "VIEW_W", "as_deck",
    "deck_distance", "deck_extend", "view_distance", "view_vec",
]
