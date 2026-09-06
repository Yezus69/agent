"""Route memory: how the agent itself walked each hop of its map.

The atlas records THAT the agent went from place u to place v; this store records HOW: the view it saw at
u when it set off, the actions it pressed until it was localised at v, and the view it arrived with. That
is the mushroom body's one-shot memory applied to every hop, not only to valued windows: in a world that
answers the same way to the same presses from the same spot, a walk the agent made once is a walk it can
make again by replaying it, and the pilot (a learned generaliser) only has to fill the gaps.

Two rules make the replay honest without coordinates or state restore, both pixel-only:
  * a route is replayed only when the current view matches its start view closely (the camera looks the
    same way as when the presses were recorded: a stick is camera-relative, so a matching view means a
    matching frame of reference);
  * a hop planned BACKWARDS along an edge (v -> u was walked, u -> v was not) has no forward route, but if
    the current view at u matches the view the recorded walk ARRIVED with, the frame of reference matches
    and the way back is the opposite of the recorded stick sum: a heading, held for as long as the walk
    took. Live, backwards hops were the majority of land hops and drove the avatar away from its goal
    (sealed progress cosine -0.32); nothing the pilot was trained on could answer them.

Every replay reports back: a route that keeps failing is retired; the edge's own success statistics live
in the atlas.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class RouteStore:
    PER_EDGE = 4          # routes kept per directed edge (different camera frames, different walks)
    MAX_FAILS = 3         # a route that failed this often without a success is retired

    def __init__(self, feat_dim: int, axis_vectors: np.ndarray, *, axis: int = 0, capacity: int = 12_000, min_len: int = 2,
                 max_len: int = 60) -> None:
        self.D = int(feat_dim)
        self.axis = int(axis)
        self.cap = int(capacity)
        self.min_len = int(min_len)
        self.max_len = int(max_len)
        self.vec = np.asarray(axis_vectors, dtype=np.float32)          # (S,2) per axis value
        self.start = np.zeros((self.cap, self.D), dtype=np.float16)
        self.end = np.zeros((self.cap, self.D), dtype=np.float16)
        self.actions: list[np.ndarray | None] = [None] * self.cap
        self.edge = np.full((self.cap, 2), -1, dtype=np.int64)
        self.ok = np.zeros(self.cap, dtype=np.int32)
        self.fail = np.zeros(self.cap, dtype=np.int32)
        self.born = np.zeros(self.cap, dtype=np.int64)
        self.by_edge: dict[tuple[int, int], list[int]] = {}
        self.n = 0
        self.free: list[int] = []
        self.step = 0
        self.stats = {"routes": 0, "replays": 0, "replay_ok": 0, "replay_fail": 0, "reverse": 0, "retired": 0}

    # -- recording --------------------------------------------------------------------------------
    def add(self, u: int, v: int, start_feat: np.ndarray, end_feat: np.ndarray, actions: np.ndarray, step: int) -> int | None:
        """A walk u -> v just happened with these presses (k, n_heads). Returns the route id."""
        if u < 0 or v < 0 or u == v:
            return None
        k = len(actions)
        if k < self.min_len or k > self.max_len:
            return None
        ids = self.by_edge.setdefault((int(u), int(v)), [])
        if len(ids) >= self.PER_EDGE:
            # replace the least trusted (most fails, then oldest)
            worst = max(ids, key=lambda j: (self.fail[j] - self.ok[j], -self.born[j]))
            ids.remove(worst)
            rid = worst
        elif self.free:
            rid = self.free.pop()
        elif self.n < self.cap:
            rid = self.n
            self.n += 1
        else:
            return None
        self.start[rid] = np.asarray(start_feat, dtype=np.float16)
        self.end[rid] = np.asarray(end_feat, dtype=np.float16)
        self.actions[rid] = np.asarray(actions, dtype=np.int8).copy()
        self.edge[rid] = (int(u), int(v))
        self.ok[rid] = 0
        self.fail[rid] = 0
        self.born[rid] = int(step)
        ids.append(rid)
        self.stats["routes"] = sum(len(x) for x in self.by_edge.values())
        return rid

    # -- recall -------------------------------------------------------------------------------------
    def _alive(self, rid: int) -> bool:
        return self.actions[rid] is not None and not (self.fail[rid] >= self.MAX_FAILS and self.ok[rid] == 0)

    def best(self, u: int, v: int, feat: np.ndarray) -> tuple[int, float]:
        """The route u -> v whose START view is most like ``feat``: (id, cosine) or (-1, 0)."""
        ids = [j for j in self.by_edge.get((int(u), int(v)), []) if self._alive(j)]
        if not ids:
            return -1, 0.0
        f = np.asarray(feat, dtype=np.float32)
        sims = self.start[ids].astype(np.float32) @ f
        k = int(np.argmax(sims))
        return ids[k], float(sims[k])

    def best_reverse(self, u: int, v: int, feat: np.ndarray) -> tuple[int, float, np.ndarray | None, int]:
        """For a hop u -> v planned backwards along a walk v -> u: the recorded walk whose ARRIVAL view at u
        is most like ``feat``. Returns (id, cosine, the way back as a mean axis vector, decisions)."""
        ids = [j for j in self.by_edge.get((int(v), int(u)), []) if self._alive(j)]
        if not ids:
            return -1, 0.0, None, 0
        f = np.asarray(feat, dtype=np.float32)
        sims = self.end[ids].astype(np.float32) @ f
        k = int(np.argmax(sims))
        rid = ids[k]
        acts = self.actions[rid]
        way = -self.vec[acts[:, self.axis].astype(np.int64)].mean(0)
        return rid, float(sims[k]), way, int(len(acts))

    def report(self, rid: int, success: bool) -> None:
        if rid < 0 or rid >= self.n or self.actions[rid] is None:
            return
        self.stats["replays"] += 1
        if success:
            self.ok[rid] += 1
            self.stats["replay_ok"] += 1
        else:
            self.fail[rid] += 1
            self.stats["replay_fail"] += 1
            if not self._alive(rid):
                self.stats["retired"] += 1

    # -- persistence ---------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        ids = [j for j in range(self.n) if self.actions[j] is not None]
        if not ids:
            return
        lens = np.array([len(self.actions[j]) for j in ids])
        acts = np.concatenate([self.actions[j] for j in ids]) if ids else np.zeros((0, 1), np.int8)
        np.savez(path / "routes.npz", ids=np.array(ids), start=self.start[ids], end=self.end[ids], edge=self.edge[ids],
                 ok=self.ok[ids], fail=self.fail[ids], born=self.born[ids], lens=lens, acts=acts)
        (path / "routes.json").write_text(json.dumps(self.stats))

    def load(self, path: str | Path) -> None:
        z = np.load(Path(path) / "routes.npz")
        offs = np.concatenate([[0], np.cumsum(z["lens"])])
        for k, _ in enumerate(z["ids"]):
            u, v = z["edge"][k]
            rid = self.add(int(u), int(v), z["start"][k], z["end"][k], z["acts"][offs[k]:offs[k + 1]], int(z["born"][k]))
            if rid is not None:
                self.ok[rid], self.fail[rid] = int(z["ok"][k]), int(z["fail"][k])

    def summary(self) -> dict:
        return {"routes": self.stats["routes"], "edges_with_routes": len(self.by_edge), **{k: v for k, v in self.stats.items() if k != "routes"}}


__all__ = ["RouteStore"]
