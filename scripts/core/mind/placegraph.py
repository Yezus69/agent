"""Persistent place memory: the agent's hippocampus, not its eyes.

The owner's 2026-08-18 directive resolves NORTHSTAR open item #1: the
policy consults the map AT ACT TIME. This module is that map. It exists
because the deployment contract forbids raw telemetry in the observation
(position is privileged data the policy must not see), yet an agent that
cannot remember where it has been re-buys every discovery at full price.
The resolution: position telemetry enters HERE, is folded into voxel
statistics, and only SUMMARIES (visit counts, hazard rates, an
egocentric direction to the nearest frontier) leave through
`features()` — 16 floats, the VEC_MEMORY block of mind.obs.

Laws that shaped every choice below:
  * L-1/L-2 -- camera-proof by construction: keys come from the
    position channel (the owner-approved map channel), never from
    pixels, so no camera spin can mint a "new place".
  * L-52 -- every place-recall is voxel-tolerant: the key is
    (scene..., floor(x/cell), floor(y/cell), floor(z/cell)) with
    cell = cfg.memory_cell (200 units). No exact-coordinate keys.
  * L-6 -- scarcity is signal: the frontier score pays
    1/sqrt(scene entries) so a room the fleet has hardly ever stood in
    outranks a well-trodden one with the same local geometry.
  * L-7 -- the VLM binds names and nothing else: `annotate` stores
    bounded labels; nothing here ranks by them or acts on them.

Egocentric convention (tested in test_mind_placegraph.py): heading and
directions are unit vectors in the xz plane (x = position[0],
z = position[2]; y is vertical and never enters headings). For heading h
and world direction d, cos = h.d and sin = h_x*d_z - h_z*d_x, so a
frontier due +z of an agent heading +x reads sin = +1.

Per-env stream state (previous node, heading EMA, episode visit set,
recent-key window) is transient by design: it describes a LEG, not the
world, so `begin_episode` clears it and `save`/`load` ignore it. The
graph itself — nodes, edges, annotations, scene tallies — is continual-
learning state and roundtrips exactly.

Pure numpy + stdlib. No torch, no game names.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from pathlib import Path

import numpy as np

from mind.obs import MEMORY_DIM, symlog
from rl.adapter import GameState
from rl.reward import SceneCounts

SCHEMA = 2

#: EMA rates and windows, pinned by the design contract (section 7).
HEADING_RATE = 0.3            # per-sample EMA rate of the heading vector
NOVELTY_RATE = 0.05           # per-visit EMA rate of node model-novelty
SPEED_RATE = 0.2              # per-sample EMA rate of travel speed
SPEED_SCALE = 50.0            # units/tick that reads as "full speed"
MIN_HEADING_SPEED = 1.0       # units/tick below which no heading update
STUCK_WINDOW = 100            # recent observations the stuck score reads
STUCK_MIN = 20                # below this many observations, score is 0
FRONTIER_CACHE_TOP = 32       # size of the lazily-refreshed frontier cache
FRONTIER_REFRESH_EVERY = 50   # observe() calls between cache refreshes
ANNOTATION_CAP = 8            # labels per node (deduped; extras dropped)

#: A single-tick displacement above this is a teleport (death respawn,
#: savestate restore), not locomotion, and must not steer the heading.
#: SM64's fastest honest travel is ~50 units/tick (the economy audit's
#: max_step_units); the mock world's jump burst peaks near 150. Respawn
#: teleports measure in the thousands.
TELEPORT_SPEED = 300.0


class _Node:
    """One voxel's lifetime statistics. Annotations live in their own
    dict so the npz arrays stay purely numeric."""

    __slots__ = ("visits", "first_tick", "last_tick", "deaths",
                 "star_events", "scene_events", "nov", "position")

    def __init__(self, tick: int, position) -> None:
        self.visits = 0
        self.first_tick = int(tick)
        self.last_tick = int(tick)
        self.deaths = 0            # deaths observed AT this node
        self.star_events = 0       # counter gains observed at this node
        self.scene_events = 0      # scene transitions LAUNCHED from here
        self.nov = 0.0             # model-novelty EMA (rate 0.05, from 0)
        self.position = tuple(float(v) for v in position)


class _Track:
    """One env's transient stream state (a leg, not the world)."""

    __slots__ = ("prev_key", "heading", "speed", "episode_keys", "revisits",
                 "recent")

    def __init__(self) -> None:
        self.prev_key: tuple | None = None
        self.heading: list[float] | None = None      # raw EMA, un-normalized
        self.speed = 0.0                             # units/tick, EMA
        self.episode_keys: set = set()
        self.revisits: deque = deque(maxlen=STUCK_WINDOW)
        self.recent: deque = deque(maxlen=STUCK_WINDOW)


class PlaceGraph:
    """Voxel-keyed spatial+episodic memory, shared across the fleet."""

    def __init__(self, cell: float) -> None:
        if not (float(cell) > 0):
            raise ValueError("memory cell size must be positive")
        self.cell = float(cell)
        self._nodes: dict[tuple, _Node] = {}
        # directed edges (key_a, key_b) -> [tries, deaths], recorded only
        # between successive DISTINCT nodes of one env's unbroken stream.
        self._edges: dict[tuple, list] = {}
        self._annotations: dict[tuple, list] = {}
        self._scene_visits: dict[tuple, int] = {}
        self._scene_nodes: dict[tuple, int] = {}
        self._tracks: dict[int, _Track] = {}
        self._cache: list | None = None       # cached frontier keys
        self._since_refresh = 0
        self._observations = 0

    # -- keys -----------------------------------------------------------
    def key(self, state: GameState) -> tuple:
        """(scene..., ix, iy, iz). The voxel spans the FIRST THREE
        position channels; extra channels (velocity, ...) never key."""

        return tuple(int(v) for v in state.scene) + tuple(
            int(math.floor(float(p) / self.cell))
            for p in state.position[:3])

    # -- the per-env stream ----------------------------------------------
    def begin_episode(self, env: int) -> None:
        """Clear env-local state: visit set, windows, heading, stream."""

        self._tracks[int(env)] = _Track()

    def _track(self, env: int) -> _Track:
        track = self._tracks.get(int(env))
        if track is None:
            track = _Track()
            self._tracks[int(env)] = track
        return track

    def observe(self, env: int, prev: GameState | None, state: GameState,
                died: bool, counter_gain: int, novelty: float | None,
                tick: int) -> tuple | None:
        """Fold one decision into the map. Returns the current node key,
        or None (and breaks the env's edge stream) when the state is
        invalid or out of world."""

        track = self._track(env)
        if state is None or not state.valid or not state.in_world:
            track.prev_key = None
            return None

        key = self.key(state)
        scene = key[:-3]
        node = self._nodes.get(key)
        if node is None:
            node = _Node(tick, state.position)
            self._nodes[key] = node
            self._scene_nodes[scene] = self._scene_nodes.get(scene, 0) + 1
        node.visits += 1
        node.last_tick = int(tick)
        node.position = tuple(float(v) for v in state.position)
        if died:
            node.deaths += 1
        if counter_gain is not None and int(counter_gain) > 0:
            node.star_events += int(counter_gain)
        if novelty is not None:
            node.nov += NOVELTY_RATE * (float(novelty) - node.nov)
        self._scene_visits[scene] = self._scene_visits.get(scene, 0) + 1
        self._observations += 1
        self._since_refresh += 1

        # episode-local revisit tracking (voxel-keyed, L-52 tolerant)
        track.revisits.append(1.0 if key in track.episode_keys else 0.0)
        track.episode_keys.add(key)
        track.recent.append(key)

        # directed edges between successive distinct nodes of the stream
        prev_key = track.prev_key
        if prev_key is not None and prev_key != key:
            edge = self._edges.get((prev_key, key))
            if edge is None:
                edge = [0, 0]
                self._edges[(prev_key, key)] = edge
            edge[0] += 1
            if died:
                edge[1] += 1
            if prev_key[:-3] != scene:
                # the node a scene transition was LAUNCHED from is the
                # portal's location; mark it so features() can say so.
                source = self._nodes.get(prev_key)
                if source is not None:
                    source.scene_events += 1
        track.prev_key = key

        # heading EMA from position deltas: same scene, honest speed,
        # and not a death frame (a death's delta is not locomotion).
        if (prev is not None and prev.valid and prev.in_world and not died
                and tuple(prev.scene) == tuple(state.scene)
                and len(prev.position) >= 3 and len(state.position) >= 3):
            dx = float(state.position[0]) - float(prev.position[0])
            dz = float(state.position[2]) - float(prev.position[2])
            speed = math.hypot(dx, dz)
            if speed <= TELEPORT_SPEED:
                track.speed += SPEED_RATE * (speed - track.speed)
            if MIN_HEADING_SPEED < speed <= TELEPORT_SPEED:
                ux, uz = dx / speed, dz / speed
                if track.heading is None:
                    track.heading = [ux, uz]
                else:
                    track.heading[0] += HEADING_RATE * (ux - track.heading[0])
                    track.heading[1] += HEADING_RATE * (uz - track.heading[1])
        return key

    # -- features: what leaves this module -------------------------------
    def features(self, env: int, state: GameState) -> np.ndarray:
        """The VEC_MEMORY block: 16 float32 summaries, all in [-1, 1].
        Zeros for invalid/out-of-world states and for unknowns (no
        heading yet, no frontier in this scene)."""

        out = np.zeros(MEMORY_DIM, dtype=np.float32)
        if state is None or not state.valid or not state.in_world:
            return out
        key = self.key(state)
        scene = key[:-3]
        node = self._nodes.get(key)
        visits = node.visits if node is not None else 0

        out[0] = min(1.0, math.log1p(visits) / 10.0)
        out[1] = 1.0 if visits <= 1 else 0.0
        track = self._tracks.get(int(env))
        if track is not None and len(track.revisits) > 0:
            out[2] = sum(track.revisits) / len(track.revisits)
        if node is not None and node.visits > 0:
            out[3] = min(1.0, node.deaths / node.visits)
        out[4] = self._unexplored_fraction(key)

        heading = self._heading_unit(track)
        px = float(state.position[0])
        pz = float(state.position[2])
        best_key: tuple | None = None
        best_d = float("inf")
        for fkey in self._frontier_keys():
            if fkey == key or fkey[:-3] != scene:
                continue
            fnode = self._nodes.get(fkey)
            if fnode is None:
                continue
            d = math.hypot(fnode.position[0] - px, fnode.position[2] - pz)
            if d < best_d:
                best_d, best_key = d, fkey
        if best_key is not None and best_d > 1e-6:
            out[7] = min(1.0, symlog(best_d / self.cell) / 5.0)
            if heading is not None:
                fnode = self._nodes[best_key]
                dx = (fnode.position[0] - px) / best_d
                dz = (fnode.position[2] - pz) / best_d
                hx, hz = heading
                out[5] = max(-1.0, min(1.0, hx * dx + hz * dz))
                out[6] = max(-1.0, min(1.0, hx * dz - hz * dx))
        # L-71 (2026-08-21): slots 8 and 9 used to carry the WORLD-FRAME
        # heading unit vector -- a compass read off consecutive telemetry
        # positions, in a frame the policy's screen-relative controls do
        # not share, while obs.py asserted "raw position never appears
        # here". They now carry two frame-INVARIANT facts the agent
        # genuinely needs: COMMITMENT (|heading EMA|: 1 = holding a line,
        # 0 = wandering -- the exact quantity L-57 says the actor cannot
        # produce by itself) and SPEED.
        if track is not None:
            if track.heading is not None:
                out[8] = min(1.0, math.hypot(track.heading[0],
                                             track.heading[1]))
            out[9] = min(1.0, max(0.0, track.speed / SPEED_SCALE))

        out[10] = min(1.0, math.log1p(self._scene_visits.get(scene, 0)) / 10.0)
        out[11] = min(1.0, math.log1p(self._scene_nodes.get(scene, 0)) / 10.0)
        if node is not None:
            out[12] = max(0.0, min(1.0, node.nov))
        out[13] = self._stuck(track)
        out[14] = 1.0 if self._scene_visits.get(scene, 0) <= 1 else 0.0
        if node is not None and (node.star_events > 0
                                 or node.scene_events > 0):
            out[15] = 1.0
        return out

    def _heading_unit(self, track: _Track | None) -> tuple | None:
        if track is None or track.heading is None:
            return None
        hx, hz = track.heading
        norm = math.hypot(hx, hz)
        if norm < 1e-6:
            return None
        return (hx / norm, hz / norm)

    def _stuck(self, track: _Track | None) -> float:
        if track is None or len(track.recent) < STUCK_MIN:
            return 0.0
        total = len(track.recent)
        return 1.0 - len(set(track.recent)) / total

    def _unexplored_fraction(self, key: tuple) -> float:
        scene, voxel = key[:-3], key[-3:]
        missing = 0
        for axis in range(3):
            for delta in (-1, 1):
                neighbor = list(voxel)
                neighbor[axis] += delta
                if scene + tuple(neighbor) not in self._nodes:
                    missing += 1
        return missing / 6.0

    # -- the frontier -----------------------------------------------------
    def _score(self, key: tuple, node: _Node,
               scene_counts: SceneCounts | None) -> float:
        score = (self._unexplored_fraction(key) * 2.0
                 + 1.0 / math.sqrt(node.visits)
                 # CLAMPED (2026-08-21): the model-novelty channel used
                 # to be ensemble disagreement at ~4e-05 -- a term that
                 # could not move a score built from quantities of size
                 # 1-3. RND novelty is normalized in standard deviations
                 # and reaches 5, so unclamped it would OWN the
                 # frontier. One vote each, like every other term.
                 + min(1.0, node.nov))
        if scene_counts is not None:
            entries = scene_counts.counts.get(key[:-3], 0)
            score += 2.0 / math.sqrt(max(1, entries))    # L-6 scarcity
        return score

    def _frontier_keys(self) -> list:
        """The cached frontier for features(): refreshed lazily every
        FRONTIER_REFRESH_EVERY observations or when absent. Scored
        WITHOUT the scene-scarcity term — features() has no access to
        the shared SceneCounts, and the direction hint needs geometry
        (where is unexplored), not economy (which room is cheap)."""

        if self._cache is None or self._since_refresh >= FRONTIER_REFRESH_EVERY:
            scored = sorted((-self._score(k, n, None), k)
                            for k, n in self._nodes.items())
            self._cache = [k for _, k in scored[:FRONTIER_CACHE_TOP]]
            self._since_refresh = 0
        return self._cache

    def frontier(self, top: int, scene_counts: SceneCounts) -> list:
        """Top `top` nodes by frontier score: unexplored-neighbor
        fraction * 2 + 1/sqrt(visits) + min(1, model-novelty) +
        2/sqrt(scene entries). Deterministic (ties break on the key)."""

        scored = sorted((-self._score(k, n, scene_counts), k)
                        for k, n in self._nodes.items())
        out = []
        for negscore, k in scored[:max(0, int(top))]:
            node = self._nodes[k]
            out.append({"key": k, "position": node.position,
                        "scene": k[:-3], "score": float(-negscore)})
        return out

    # -- annotations (bound names from the VLM; L-7: stored, never ranked)
    def annotate(self, key, label: str) -> None:
        key = tuple(int(v) for v in key)
        label = str(label).strip()
        if not label:
            return
        labels = self._annotations.setdefault(key, [])
        if label in labels or len(labels) >= ANNOTATION_CAP:
            return
        labels.append(label)

    def annotations(self, key) -> list:
        return list(self._annotations.get(tuple(int(v) for v in key), ()))

    # -- introspection ----------------------------------------------------
    def node(self, key) -> dict | None:
        """Read-only snapshot of one node (None when unknown)."""

        record = self._nodes.get(tuple(int(v) for v in key))
        if record is None:
            return None
        return {"visits": record.visits, "first_tick": record.first_tick,
                "last_tick": record.last_tick, "deaths": record.deaths,
                "star_events": record.star_events,
                "scene_events": record.scene_events,
                "novelty": record.nov, "position": record.position}

    def edge(self, key_a, key_b) -> dict | None:
        """Read-only snapshot of one directed edge (None when unknown)."""

        pair = (tuple(int(v) for v in key_a), tuple(int(v) for v in key_b))
        record = self._edges.get(pair)
        if record is None:
            return None
        return {"tries": record[0], "deaths": record[1]}

    def node_count(self) -> int:
        return len(self._nodes)

    def scene_count(self) -> int:
        return len(self._scene_nodes)

    def stats(self) -> dict:
        return {
            "nodes": len(self._nodes),
            "edges": len(self._edges),
            "scenes": len(self._scene_nodes),
            "observations": self._observations,
            "deaths": sum(n.deaths for n in self._nodes.values()),
            "star_events": sum(n.star_events for n in self._nodes.values()),
            "annotations": sum(len(v) for v in self._annotations.values()),
        }

    # -- persistence (continual-learning state; exact roundtrip) ----------
    def save(self, directory) -> None:
        """Write placegraph.npz (numeric arrays) + placegraph.json
        (annotations, scene tallies, meta). Atomic via tmp + replace."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._nodes)
        edge_keys = sorted(self._edges)

        def _key_array(rows: list) -> np.ndarray:
            if rows:
                return np.asarray(rows, dtype=np.int64)
            return np.zeros((0, 0), dtype=np.int64)

        nodes = [self._nodes[k] for k in keys]
        if nodes:
            positions = np.asarray([n.position for n in nodes],
                                   dtype=np.float64)
        else:
            positions = np.zeros((0, 3), dtype=np.float64)
        arrays = {
            "node_keys": _key_array(keys),
            "node_visits": np.asarray([n.visits for n in nodes],
                                      dtype=np.int64),
            "node_first": np.asarray([n.first_tick for n in nodes],
                                     dtype=np.int64),
            "node_last": np.asarray([n.last_tick for n in nodes],
                                    dtype=np.int64),
            "node_deaths": np.asarray([n.deaths for n in nodes],
                                      dtype=np.int64),
            "node_stars": np.asarray([n.star_events for n in nodes],
                                     dtype=np.int64),
            "node_scene_events": np.asarray([n.scene_events for n in nodes],
                                            dtype=np.int64),
            "node_novelty": np.asarray([n.nov for n in nodes],
                                       dtype=np.float64),
            "node_pos": positions,
            "edge_src": _key_array([a for a, _ in edge_keys]),
            "edge_dst": _key_array([b for _, b in edge_keys]),
            "edge_tries": np.asarray([self._edges[e][0] for e in edge_keys],
                                     dtype=np.int64),
            "edge_deaths": np.asarray([self._edges[e][1] for e in edge_keys],
                                      dtype=np.int64),
        }
        tmp_npz = directory / "placegraph.tmp.npz"
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, directory / "placegraph.npz")

        meta = {
            "schema": SCHEMA,
            "cell": self.cell,
            "observations": self._observations,
            "scene_visits": [{"scene": list(s), "visits": int(v)}
                             for s, v in sorted(self._scene_visits.items())],
            "annotations": [{"key": list(k), "labels": list(v)}
                            for k, v in sorted(self._annotations.items())
                            if v],
        }
        tmp_json = directory / "placegraph.tmp.json"
        with open(tmp_json, "w", encoding="ascii") as handle:
            json.dump(meta, handle, indent=1)
        os.replace(tmp_json, directory / "placegraph.json")

    def load(self, directory) -> None:
        """Exact restore of nodes/edges/annotations/tallies. Per-env
        stream state and the frontier cache start empty (they describe
        legs, which do not survive a process boundary)."""

        directory = Path(directory)
        with open(directory / "placegraph.json", "r",
                  encoding="ascii") as handle:
            meta = json.load(handle)
        if int(meta.get("schema", -1)) != SCHEMA:
            raise ValueError(f"placegraph schema {meta.get('schema')!r} "
                             f"!= {SCHEMA}")
        self.cell = float(meta["cell"])
        self._nodes = {}
        self._edges = {}
        self._scene_nodes = {}
        with np.load(directory / "placegraph.npz") as data:
            node_keys = data["node_keys"]
            for i in range(node_keys.shape[0]):
                key = tuple(int(v) for v in node_keys[i])
                node = _Node(int(data["node_first"][i]), data["node_pos"][i])
                node.visits = int(data["node_visits"][i])
                node.last_tick = int(data["node_last"][i])
                node.deaths = int(data["node_deaths"][i])
                node.star_events = int(data["node_stars"][i])
                node.scene_events = int(data["node_scene_events"][i])
                node.nov = float(data["node_novelty"][i])
                self._nodes[key] = node
                scene = key[:-3]
                self._scene_nodes[scene] = self._scene_nodes.get(scene, 0) + 1
            edge_src = data["edge_src"]
            edge_dst = data["edge_dst"]
            for i in range(edge_src.shape[0]):
                pair = (tuple(int(v) for v in edge_src[i]),
                        tuple(int(v) for v in edge_dst[i]))
                self._edges[pair] = [int(data["edge_tries"][i]),
                                     int(data["edge_deaths"][i])]
        self._scene_visits = {
            tuple(int(v) for v in entry["scene"]): int(entry["visits"])
            for entry in meta.get("scene_visits", ())}
        self._annotations = {
            tuple(int(v) for v in entry["key"]):
                [str(label) for label in entry["labels"]]
            for entry in meta.get("annotations", ())}
        self._observations = int(meta.get("observations", 0))
        self._tracks = {}
        self._cache = None
        self._since_refresh = 0


__all__ = ["PlaceGraph", "SCHEMA"]
