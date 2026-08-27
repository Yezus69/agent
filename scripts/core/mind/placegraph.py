"""Persistent visual place graph consulted by the policy at act time.

Places are tolerant clusters of pooled frame vectors, partitioned by scene.
Nodes retain visits, transitions, hazards, portals, and bounded annotations;
``features`` exposes 16 topological and view-flow summaries. Per-leg stream
state is transient, while the graph and place index persist in checkpoints.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from collections import deque
from pathlib import Path

import numpy as np

from mind.obs import MEMORY_DIM
from rl.adapter import GameState
from rl.view import PlaceIndex

SCHEMA = 3

#: EMA rates and windows.
FLOW_RATE = 0.3               # per-sample EMA rate of the view-flow vector
NOVELTY_RATE = 0.05           # per-visit EMA rate of node model-novelty
SPEED_RATE = 0.2              # per-sample EMA rate of view speed
MIN_FLOW_SPEED = 0.01         # view delta below which no flow update
STUCK_WINDOW = 100            # recent observations the stuck score reads
STUCK_MIN = 20                # below this many observations, score is 0
FRONTIER_CACHE_TOP = 32       # size of the lazily-refreshed frontier cache
FRONTIER_REFRESH_EVERY = 50   # observe() calls between cache refreshes
ANNOTATION_CAP = 8            # labels per node (deduped; extras dropped)
PROXIMITY_DEPTH = 8           # BFS hop cap for the proximity features
NEIGHBOR_SATURATION = 6       # out-degree at which a node reads "explored"


class _Node:
    """One place's lifetime statistics. Annotations live in their own
    dict so the npz arrays stay purely numeric."""

    __slots__ = ("visits", "first_tick", "last_tick", "deaths",
                 "star_events", "scene_events", "nov")

    def __init__(self, tick: int) -> None:
        self.visits = 0
        self.first_tick = int(tick)
        self.last_tick = int(tick)
        self.deaths = 0            # deaths observed AT this node
        self.star_events = 0       # counter gains observed at this node
        self.scene_events = 0      # scene transitions LAUNCHED from here
        self.nov = 0.0             # model-novelty EMA (rate 0.05, from 0)


class _Track:
    """One env's transient stream state (a leg, not the world)."""

    __slots__ = ("prev_key", "prev_view", "flow", "speed", "episode_keys",
                 "revisits", "recent")

    def __init__(self) -> None:
        self.prev_key: tuple | None = None
        self.prev_view: np.ndarray | None = None
        self.flow: np.ndarray | None = None          # raw EMA of unit deltas
        self.speed = 0.0                             # view units/tick, EMA
        self.episode_keys: set = set()
        self.revisits: deque = deque(maxlen=STUCK_WINDOW)
        self.recent: deque = deque(maxlen=STUCK_WINDOW)


class PlaceGraph:
    """Visually-keyed spatial+episodic memory, shared across the fleet."""

    def __init__(self, index: PlaceIndex, teleport_delta: float = 2.5,
                 speed_scale: float = 0.5) -> None:
        self.index = index
        self.teleport_delta = float(teleport_delta)
        self.speed_scale = float(speed_scale)
        self._nodes: dict[tuple, _Node] = {}
        # directed edges (key_a, key_b) -> [tries, deaths], recorded only
        # between successive DISTINCT nodes of one env's unbroken stream.
        self._edges: dict[tuple, list] = {}
        self._out_degree: dict[tuple, int] = {}
        self._adjacency: dict[tuple, set] = {}       # undirected, for BFS
        self._annotations: dict[tuple, list] = {}
        self._scene_visits: dict[tuple, int] = {}
        self._scene_nodes: dict[tuple, int] = {}
        self._tracks: dict[int, _Track] = {}
        self._cache: list | None = None       # cached frontier keys
        self._proximity: dict[str, dict] = {}  # kind -> {key: hops}
        self._since_refresh = 0
        self._observations = 0

    # -- keys -----------------------------------------------------------
    def key(self, state: GameState) -> tuple | None:
        """(scene..., place_id), MINTING a new place when the view is
        novel. None for a viewless/invalid state. The act path computes
        this once per decision and hands it to observe()/features() and
        the reward engine's novelty term, so one decision assigns once."""

        if state is None or not state.valid or state.view is None:
            return None
        pid, _new, _dist = self.index.assign(state.view, state.scene)
        if pid < 0:
            return None
        return tuple(int(v) for v in state.scene) + (int(pid),)

    def peek_key(self, state: GameState) -> tuple | None:
        """Nearest place WITHOUT minting (for read-only consumers)."""

        if state is None or not state.valid or state.view is None:
            return None
        return self.node_of(state.view, state.scene)

    def node_of(self, view, scene) -> tuple | None:
        """Nearest node key for a raw (view, scene) pair, without minting."""

        if view is None:
            return None
        pid, dist = self.index.lookup(view, scene)
        if pid < 0 or dist > self.index.match_tau:
            return None
        return tuple(int(v) for v in scene) + (int(pid),)

    # -- the per-env stream ----------------------------------------------
    def begin_episode(self, env: int) -> None:
        """Clear env-local state: visit set, windows, flow, stream."""

        self._tracks[int(env)] = _Track()

    def _track(self, env: int) -> _Track:
        track = self._tracks.get(int(env))
        if track is None:
            track = _Track()
            self._tracks[int(env)] = track
        return track

    def observe(self, env: int, prev: GameState | None, state: GameState,
                died: bool, counter_gain: int, novelty: float | None,
                tick: int, key: tuple | None = None) -> tuple | None:
        """Fold one decision into the map. Returns the current node key,
        or None (and breaks the env's edge stream) when the state is
        invalid, out of world, or viewless."""

        track = self._track(env)
        if state is None or not state.valid or not state.in_world \
                or state.view is None:
            track.prev_key = None
            track.prev_view = None
            return None

        if key is None:
            key = self.key(state)
        if key is None:
            track.prev_key = None
            track.prev_view = None
            return None
        scene = key[:-1]
        node = self._nodes.get(key)
        if node is None:
            node = _Node(tick)
            self._nodes[key] = node
            self._scene_nodes[scene] = self._scene_nodes.get(scene, 0) + 1
        node.visits += 1
        node.last_tick = int(tick)
        if died:
            node.deaths += 1
        if counter_gain is not None and int(counter_gain) > 0:
            node.star_events += int(counter_gain)
        if novelty is not None:
            node.nov += NOVELTY_RATE * (float(novelty) - node.nov)
        self._scene_visits[scene] = self._scene_visits.get(scene, 0) + 1
        self._observations += 1
        self._since_refresh += 1

        # Episode-local revisit tracking uses tolerant visual places.
        track.revisits.append(1.0 if key in track.episode_keys else 0.0)
        track.episode_keys.add(key)
        track.recent.append(key)

        view = np.asarray(state.view, dtype=np.float32)
        delta = None
        if track.prev_view is not None:
            delta = view - track.prev_view
        big_delta = (delta is not None
                     and float(np.linalg.norm(delta)) > self.teleport_delta)
        prev_key = track.prev_key
        # Suppress large within-scene visual jumps caused by cuts or restores.
        # Cross-scene jumps remain valid evidence of a portal transition.
        same_scene = prev_key is not None and prev_key[:-1] == scene
        jump = big_delta and same_scene

        # directed edges between successive distinct nodes of the stream
        if prev_key is not None and prev_key != key and not jump:
            edge = self._edges.get((prev_key, key))
            if edge is None:
                edge = [0, 0]
                self._edges[(prev_key, key)] = edge
                self._out_degree[prev_key] = \
                    self._out_degree.get(prev_key, 0) + 1
                self._adjacency.setdefault(prev_key, set()).add(key)
                self._adjacency.setdefault(key, set()).add(prev_key)
            edge[0] += 1
            if died:
                edge[1] += 1
            if prev_key[:-1] != scene:
                # the node a scene transition was LAUNCHED from is the
                # portal's location; mark it so features() can say so.
                source = self._nodes.get(prev_key)
                if source is not None:
                    source.scene_events += 1
        track.prev_key = key

        # view-flow EMA: speed and directional consistency of frame
        # change. A death frame or a jump is not locomotion.
        if delta is not None and not died and prev is not None \
                and prev.valid and tuple(prev.scene) == tuple(state.scene):
            speed = float(np.linalg.norm(delta))
            if not jump:
                track.speed += SPEED_RATE * (speed - track.speed)
            if MIN_FLOW_SPEED < speed and not jump:
                unit = delta / speed
                if track.flow is None:
                    track.flow = unit.copy()
                else:
                    track.flow += FLOW_RATE * (unit - track.flow)
        track.prev_view = view
        return key

    # -- features: what leaves this module -------------------------------
    def features(self, env: int, state: GameState,
                 key: tuple | None = None) -> np.ndarray:
        """The VEC_MEMORY block: 16 float32 summaries, all in [-1, 1].
        Zeros for invalid/out-of-world/viewless states and for unknowns
        (no flow yet, no frontier known)."""

        out = np.zeros(MEMORY_DIM, dtype=np.float32)
        if state is None or not state.valid or not state.in_world \
                or state.view is None:
            return out
        if key is None:
            key = self.peek_key(state)
        if key is None:
            return out
        scene = key[:-1]
        node = self._nodes.get(key)
        visits = node.visits if node is not None else 0

        out[0] = min(1.0, math.log1p(visits) / 10.0)
        out[1] = 1.0 if visits <= 1 else 0.0
        track = self._tracks.get(int(env))
        if track is not None and len(track.revisits) > 0:
            out[2] = sum(track.revisits) / len(track.revisits)
        if node is not None and node.visits > 0:
            out[3] = min(1.0, node.deaths / node.visits)
        out[4] = self._frontierness(key)

        # Hop proximities (refreshed with the frontier cache): how close
        # the map says the agent stands to known danger, known doors,
        # and its own frontier. Topological, camera-proof, game-free.
        self._refresh_caches_if_due()
        out[5] = self._proximity_feature("hazard", key)
        out[6] = self._proximity_feature("portal", key)
        out[7] = self._proximity_feature("frontier", key)

        # View-flow consistency and speed summarize committed motion.
        if track is not None:
            if track.flow is not None:
                out[8] = min(1.0, float(np.linalg.norm(track.flow)))
            out[9] = min(1.0, max(0.0, track.speed / self.speed_scale))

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

    def _frontierness(self, key: tuple) -> float:
        """Map outgoing degree to 1 for open and 0 for saturated places."""

        return max(0.0, 1.0 - self._out_degree.get(key, 0)
                   / float(NEIGHBOR_SATURATION))

    def _stuck(self, track: _Track | None) -> float:
        if track is None or len(track.recent) < STUCK_MIN:
            return 0.0
        total = len(track.recent)
        return 1.0 - len(set(track.recent)) / total

    # -- proximity maps ----------------------------------------------------
    def _proximity_feature(self, kind: str, key: tuple) -> float:
        hops = self._proximity.get(kind, {}).get(key)
        if hops is None:
            return 0.0
        return max(0.0, (PROXIMITY_DEPTH - hops) / float(PROXIMITY_DEPTH))

    def _bfs_hops(self, sources: list, depth: int = PROXIMITY_DEPTH) -> dict:
        hops = {key: 0 for key in sources}
        frontier = list(sources)
        for level in range(1, int(depth) + 1):
            nxt = []
            for key in frontier:
                for neighbor in self._adjacency.get(key, ()):
                    if neighbor not in hops:
                        hops[neighbor] = level
                        nxt.append(neighbor)
            if not nxt:
                break
            frontier = nxt
        return hops

    #: Extra cost a traversal pays per observed death fraction on its
    #: edge: a step that has killed prices like a five-step detour.
    ROUTE_DEATH_WEIGHT = 4.0

    def route_map(self, targets: list) -> dict:
        """Risk-adjusted cost from every node to the nearest target.

        This is the map used as a planner AND a value function: Dijkstra
        over experienced edges, each priced 1 + death_weight * (observed
        deaths / tries) in its cheapest traversed direction. A goal whose
        node sits at lower cost than the agent's own node is a stepping
        stone along an experienced route, and a lethal shortcut prices
        above a safe detour. Unknown targets are ignored; an empty result
        means no target is on the map."""

        sources = [tuple(int(v) for v in t) for t in targets
                   if t is not None and tuple(int(v) for v in t)
                   in self._nodes]
        if not sources:
            return {}
        # Cheapest traversed direction prices each undirected pair: the
        # reverse of an experienced edge is an estimate, not a fiction.
        cost_of: dict[tuple, float] = {}
        for (a, b), (tries, deaths) in self._edges.items():
            pair = (a, b) if a <= b else (b, a)
            cost = 1.0 + self.ROUTE_DEATH_WEIGHT * deaths / max(1, tries)
            held = cost_of.get(pair)
            if held is None or cost < held:
                cost_of[pair] = cost
        best = {key: 0.0 for key in sources}
        frontier = [(0.0, key) for key in sources]
        heapq.heapify(frontier)
        while frontier:
            cost, key = heapq.heappop(frontier)
            if cost > best.get(key, float("inf")):
                continue
            for neighbor in self._adjacency.get(key, ()):
                pair = (key, neighbor) if key <= neighbor else (neighbor,
                                                                key)
                total = cost + cost_of[pair]
                if total < best.get(neighbor, float("inf")):
                    best[neighbor] = total
                    heapq.heappush(frontier, (total, neighbor))
        return best

    def star_nodes(self) -> list:
        """Keys of every node where a counter gain was ever observed —
        the objective's own locations, once experienced, are the
        permanent aims the route map descends toward."""

        return [key for key, node in self._nodes.items()
                if node.star_events > 0]

    def _refresh_caches_if_due(self) -> None:
        # Cache refresh cost grows with the graph, so refresh large maps less
        # often while keeping small maps responsive: the refresh runs
        # inline on the act path, and at tens of thousands of nodes each
        # one costs on the order of 100 ms.
        due = max(FRONTIER_REFRESH_EVERY, len(self._nodes) // 10)
        if self._cache is not None and self._since_refresh < due:
            return
        scored = heapq.nsmallest(
            FRONTIER_CACHE_TOP,
            ((-self._score(k, n, None), k) for k, n in self._nodes.items()
             if n.visits >= 2))
        self._cache = [k for _, k in scored]
        self._since_refresh = 0
        hazards = [k for k, n in self._nodes.items() if n.deaths > 0]
        portals = [k for k, n in self._nodes.items() if n.scene_events > 0]
        self._proximity = {
            "hazard": self._bfs_hops(hazards),
            "portal": self._bfs_hops(portals),
            "frontier": self._bfs_hops(self._cache),
        }

    # -- the frontier -----------------------------------------------------
    def _score(self, key: tuple, node: _Node, scene_counts) -> float:
        score = (self._frontierness(key) * 2.0
                 + 1.0 / math.sqrt(node.visits)
                 # Give normalized RND novelty at most one vote.
                 + min(1.0, node.nov))
        if scene_counts is not None:
            entries = scene_counts.counts.get(key[:-1], 0)
            score += 2.0 / math.sqrt(max(1, entries))
        return score

    def frontier(self, top: int, scene_counts) -> list:
        """Top `top` CONFIRMED nodes by frontier score: frontier-ness * 2
        + 1/sqrt(visits) + min(1, model-novelty) + 2/sqrt(scene entries).
        Single-observation nodes are excluded — real traversal resolves a
        place on consecutive decisions, so a key seen exactly once is
        representational churn (water, particles), not a frontier. Each
        row carries the node's leader VIEW (the index centroid) so the
        director can pair it with banked goal views. Ties break on the
        key for deterministic ordering."""

        scored = heapq.nsmallest(
            max(0, int(top)),
            ((-self._score(k, n, scene_counts), k)
             for k, n in self._nodes.items() if n.visits >= 2))
        out = []
        for negscore, k in scored:
            centroid = self.index.centroid(k[-1])
            out.append({"key": k, "scene": k[:-1],
                        "view": centroid,
                        "score": float(-negscore)})
        return out

    # -- annotations (stored labels never affect rank directly) ---------
    def annotate(self, key, label: str) -> None:
        if key is None:
            return
        key = tuple(int(v) for v in key)
        label = str(label).strip()
        if not label:
            return
        labels = self._annotations.setdefault(key, [])
        if label in labels or len(labels) >= ANNOTATION_CAP:
            return
        labels.append(label)

    def annotations(self, key) -> list:
        if key is None:
            return []
        return list(self._annotations.get(tuple(int(v) for v in key), ()))

    def stream_speed(self, env: int) -> float | None:
        """The env's view-flow speed EMA (units/tick), or None before
        any flow. High speed means falling, sliding, or a cut — a state
        not worth returning to."""

        track = self._tracks.get(int(env))
        if track is None:
            return None
        return float(track.speed)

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
                "novelty": record.nov}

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

    def place_count(self) -> int:
        return len(self.index)

    def observation_count(self) -> int:
        return self._observations

    def stats(self) -> dict:
        return {
            "nodes": len(self._nodes),
            "edges": len(self._edges),
            "scenes": len(self._scene_nodes),
            "places": len(self.index),
            "observations": self._observations,
            "deaths": sum(n.deaths for n in self._nodes.values()),
            "star_events": sum(n.star_events for n in self._nodes.values()),
            "annotations": sum(len(v) for v in self._annotations.values()),
        }

    # -- persistence (continual-learning state; exact roundtrip) ----------
    def save(self, directory) -> None:
        """Write placegraph.npz (numeric arrays incl. the place index) +
        placegraph.json (annotations, scene tallies, meta). Atomic via
        tmp + replace."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._nodes)
        edge_keys = sorted(self._edges)

        def _key_array(rows: list) -> np.ndarray:
            if rows:
                return np.asarray(rows, dtype=np.int64)
            return np.zeros((0, 0), dtype=np.int64)

        nodes = [self._nodes[k] for k in keys]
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
            "edge_src": _key_array([a for a, _ in edge_keys]),
            "edge_dst": _key_array([b for _, b in edge_keys]),
            "edge_tries": np.asarray([self._edges[e][0] for e in edge_keys],
                                     dtype=np.int64),
            "edge_deaths": np.asarray([self._edges[e][1] for e in edge_keys],
                                      dtype=np.int64),
            **self.index.state_arrays(),
        }
        tmp_npz = directory / "placegraph.tmp.npz"
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, directory / "placegraph.npz")

        meta = {
            "schema": SCHEMA,
            "tau": self.index.tau,
            "teleport_delta": self.teleport_delta,
            "speed_scale": self.speed_scale,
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
        """Exact restore of nodes/edges/annotations/tallies/index.
        Per-env stream state and the caches start empty (they describe
        legs, which do not survive a process boundary)."""

        directory = Path(directory)
        with open(directory / "placegraph.json", "r",
                  encoding="ascii") as handle:
            meta = json.load(handle)
        if int(meta.get("schema", -1)) != SCHEMA:
            raise ValueError(f"placegraph schema {meta.get('schema')!r} "
                             f"!= {SCHEMA}")
        self.index.tau = float(meta["tau"])
        self.teleport_delta = float(meta.get("teleport_delta",
                                             self.teleport_delta))
        self.speed_scale = float(meta.get("speed_scale", self.speed_scale))
        self._nodes = {}
        self._edges = {}
        self._out_degree = {}
        self._adjacency = {}
        self._scene_nodes = {}
        with np.load(directory / "placegraph.npz") as data:
            self.index.load_arrays(data)
            # Bind every array ONCE: NpzFile.__getitem__ decompresses the
            # whole member per access, and indexing through it inside the
            # loops turned a two-minute load into hours at a mature graph
            # (observed: 45+ min stuck in zipfile CRC at 28k nodes).
            node_keys = data["node_keys"]
            first = data["node_first"]
            visits = data["node_visits"]
            last = data["node_last"]
            deaths = data["node_deaths"]
            stars = data["node_stars"]
            scene_events = data["node_scene_events"]
            novelty = data["node_novelty"]
            for i in range(node_keys.shape[0]):
                key = tuple(int(v) for v in node_keys[i])
                node = _Node(int(first[i]))
                node.visits = int(visits[i])
                node.last_tick = int(last[i])
                node.deaths = int(deaths[i])
                node.star_events = int(stars[i])
                node.scene_events = int(scene_events[i])
                node.nov = float(novelty[i])
                self._nodes[key] = node
                scene = key[:-1]
                self._scene_nodes[scene] = self._scene_nodes.get(scene, 0) + 1
            edge_src = data["edge_src"]
            edge_dst = data["edge_dst"]
            edge_tries = data["edge_tries"]
            edge_deaths = data["edge_deaths"]
            for i in range(edge_src.shape[0]):
                pair = (tuple(int(v) for v in edge_src[i]),
                        tuple(int(v) for v in edge_dst[i]))
                self._edges[pair] = [int(edge_tries[i]),
                                     int(edge_deaths[i])]
                self._out_degree[pair[0]] = \
                    self._out_degree.get(pair[0], 0) + 1
                self._adjacency.setdefault(pair[0], set()).add(pair[1])
                self._adjacency.setdefault(pair[1], set()).add(pair[0])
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
        self._proximity = {}
        self._since_refresh = 0


__all__ = ["PlaceGraph", "SCHEMA"]
