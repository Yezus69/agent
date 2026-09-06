"""Route memory: how the agent itself walked each hop of its map.

The atlas records THAT the agent went from place u to place v; this store records HOW: the view it saw at
u when it set off, the actions it pressed until it was localised at v, the view it arrived with, and - from
the odometry - WHERE v lies relative to u: the displacement walked, in the frame of the camera at departure,
with the camera headings at departure and arrival. That is the mushroom body's one-shot memory applied to
every hop, not only to valued windows.

Three ways to use a route, all pixel-only:
  * RECKON (the default when the odometry can relate the camera's heading now to the heading at the route's
    departure - the same odometry frame, or frames linked through a recognised place): the hop's target is a
    point at a known bearing and distance in the current camera frame; the arbiter walks toward it by dead
    reckoning, re-aiming every decision. A hop planned BACKWARDS along an edge is the same point negated:
    the way back is exactly the walk, whatever the sticks did. Live before this, backwards hops were the
    majority of land hops and were steered by heuristics (progress cosine -0.32 to +0.02).
  * REPLAY: when the current view matches the route's start view closely (the camera looks the same way as
    when the presses were recorded, so the camera-relative presses transfer), press the recorded actions
    again. Exact but open-loop: the fallback when the frames cannot be related.
  * TURN-AND-REWIND: a backwards hop whose arrival view matches the current view: hold "back" until the
    picture stops rotating, then the recorded sticks in reverse order. The last fallback.

Every use reports back: a route that keeps failing is retired; the edge's own success statistics live in
the atlas.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agent.odometry import wrap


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
        # geometry from the odometry: displacement (right, forward) in the departure camera frame, the
        # departure and arrival headings and their odometry frame, and whether the walk pressed the camera
        self.disp = np.zeros((self.cap, 2), dtype=np.float32)
        self.psi = np.zeros((self.cap, 2), dtype=np.float32)          # departure, arrival heading
        self.frame = np.full(self.cap, -1, dtype=np.int64)            # odometry frame of the walk (-1: no geometry)
        self.has_cam = np.zeros(self.cap, dtype=bool)
        self.by_edge: dict[tuple[int, int], list[int]] = {}
        self.n = 0
        self.free: list[int] = []
        self.step = 0
        self.stats = {"routes": 0, "replays": 0, "replay_ok": 0, "replay_fail": 0, "reverse": 0, "retired": 0,
                      "reckon": 0, "reckon_ok": 0}

    # -- recording --------------------------------------------------------------------------------
    def add(self, u: int, v: int, start_feat: np.ndarray, end_feat: np.ndarray, actions: np.ndarray, step: int,
            geometry: tuple | None = None) -> int | None:
        """A walk u -> v just happened with these presses (k, n_heads). ``geometry``: (frame, psi_dep, psi_arr,
        disp_right, disp_forward, has_cam) from the odometry, or None. Returns the route id."""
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
        if geometry is not None:
            frame, psi_dep, psi_arr, dr, df, has_cam = geometry
            self.frame[rid] = int(frame)
            self.psi[rid] = (float(psi_dep), float(psi_arr))
            self.disp[rid] = (float(dr), float(df))
            self.has_cam[rid] = bool(has_cam)
        else:
            self.frame[rid] = -1
            self.disp[rid] = 0.0
            self.has_cam[rid] = False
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

    ANCHOR_COS = 0.95     # a view this alike means the camera looks the way it looked then (sealed: ~2 degrees)
    MIN_TARGET = 3.0      # map units (running decisions): a place's localisation region is ~4 decisions across, so a
                          # nearer target lies inside the start uncertainty
    RECENT = 300          # without a view anchor, a route's recorded heading is trusted only this fresh (decisions)

    def reckon(self, u: int, v: int, frame_now: int, psi_now: float, links, feat: np.ndarray | None = None,
               min_dist: float = 0.5, step: int | None = None) -> tuple[int, float, float, float, bool] | None:
        """The hop u -> v as a point in the CURRENT camera frame, from a recorded walk u -> v (forward) or
        v -> u (backwards, the point negated). The heading relation between then and now comes from the walk's own
        view when the current view matches it (the start view forwards, the arrival view backwards: a match at
        cosine >= ANCHOR_COS pins the heading to ~2 degrees, far better than any integrated heading over
        minutes), else from the integrated heading for a recent route in a related frame.
        Returns (route id, right, forward, distance, backwards) or None. Prefers anchored routes, then trust."""
        best = None
        f_now_view = np.asarray(feat, dtype=np.float32) if feat is not None else None
        for backwards, key in ((False, (int(u), int(v))), (True, (int(v), int(u)))):
            ids = [j for j in self.by_edge.get(key, []) if self._alive(j) and self.frame[j] >= 0]
            for rid in ids:
                dr, df = float(self.disp[rid, 0]), float(self.disp[rid, 1])
                if backwards:
                    dr, df = -dr, -df
                dist = float(np.hypot(dr, df))
                if dist < min_dist:
                    continue
                psi_dep, psi_arr = float(self.psi[rid, 0]), float(self.psi[rid, 1])
                sim = 0.0
                if f_now_view is not None:
                    ref = self.end[rid] if backwards else self.start[rid]
                    sim = float(ref.astype(np.float32) @ f_now_view)
                if sim >= self.ANCHOR_COS:
                    # the camera looks the way it looked at the route's departure (forwards) or arrival (backwards)
                    delta = 0.0 if not backwards else float(wrap(psi_arr - psi_dep))
                    anchored = True
                else:
                    turn = links.between(int(self.frame[rid]), int(frame_now))
                    if turn is None:
                        continue
                    if step is not None and step - int(self.born[rid]) > self.RECENT:
                        continue
                    delta = float(wrap(psi_now - (psi_dep + turn)))
                    anchored = False
                # the point in the departure camera frame -> the current camera frame, which has turned left by
                # delta since departure: right' = right cos d + fwd sin d, fwd' = fwd cos d - right sin d
                cs, sn = np.cos(delta), np.sin(delta)
                r_now = dr * cs + df * sn
                f_now = df * cs - dr * sn
                trust = int(self.ok[rid]) - int(self.fail[rid])
                score = (1 if anchored else 0, trust, sim)
                if best is None or score > best[0]:
                    best = (score, rid, r_now, f_now, dist, backwards)
        if best is None:
            return None
        _, rid, r_now, f_now, dist, backwards = best
        return rid, float(r_now), float(f_now), float(dist), bool(backwards)

    def reckon_path(self, path: list[int], frame_now: int, psi_now: float, links, feat: np.ndarray | None = None,
                    step: int | None = None) -> tuple[int, float, float, float, int] | None:
        """The far end of a planned path as one point in the current camera frame: the hops' recorded walks
        composed (each hop's point in the current frame, summed), as far along the path as geometry exists.
        A single hop is ~1-3 map units while a place's localisation region is a similar size, so one hop's point
        is mostly the start-position mismatch; a leg-long target (3-4 hops) makes that mismatch a small angle.
        Returns (first route id, right, forward, distance, hops composed) or None."""
        r_sum = f_sum = 0.0
        first, hops = -1, 0
        prev_rid = -1
        for a, b in zip(path[:-1], path[1:]):
            rk = self.reckon(a, b, frame_now, psi_now, links, feat if hops == 0 else None, min_dist=0.0, step=step)
            if rk is None:
                break
            rid, r_now, f_now, dist, backwards = rk
            # a later hop's heading relates to the first only through the integrated heading: compose only walks
            # recorded close together in time (drift between their recordings is then small)
            if prev_rid >= 0 and abs(int(self.born[rid]) - int(self.born[prev_rid])) > self.RECENT:
                break
            r_sum += r_now
            f_sum += f_now
            if first < 0:
                first = rid
            prev_rid = rid
            hops += 1
        if hops == 0:
            return None
        d = float(np.hypot(r_sum, f_sum))
        if d < self.MIN_TARGET:
            return None                    # inside the start uncertainty: the walk would circle a point (live, v5u)
        return first, float(r_sum), float(f_sum), d, hops

    def report(self, rid: int, success: bool, reckoned: bool = False) -> None:
        if rid < 0 or rid >= self.n or self.actions[rid] is None:
            return
        self.stats["replays"] += 1
        if reckoned:
            self.stats["reckon"] += 1
        if success:
            self.ok[rid] += 1
            self.stats["replay_ok"] += 1
            if reckoned:
                self.stats["reckon_ok"] += 1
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
                 ok=self.ok[ids], fail=self.fail[ids], born=self.born[ids], lens=lens, acts=acts,
                 disp=self.disp[ids], psi=self.psi[ids], frame=self.frame[ids], has_cam=self.has_cam[ids])
        (path / "routes.json").write_text(json.dumps(self.stats))

    def load(self, path: str | Path) -> None:
        z = np.load(Path(path) / "routes.npz")
        offs = np.concatenate([[0], np.cumsum(z["lens"])])
        has_geo = "disp" in z.files
        for k, _ in enumerate(z["ids"]):
            u, v = z["edge"][k]
            geo = None
            if has_geo and int(z["frame"][k]) >= 0:
                geo = (int(z["frame"][k]), float(z["psi"][k][0]), float(z["psi"][k][1]), float(z["disp"][k][0]),
                       float(z["disp"][k][1]), bool(z["has_cam"][k]))
            rid = self.add(int(u), int(v), z["start"][k], z["end"][k], z["acts"][offs[k]:offs[k + 1]], int(z["born"][k]), geo)
            if rid is not None:
                self.ok[rid], self.fail[rid] = int(z["ok"][k]), int(z["fail"][k])

    def summary(self) -> dict:
        return {"routes": self.stats["routes"], "edges_with_routes": len(self.by_edge),
                "with_geometry": int((self.frame[:self.n] >= 0).sum()),
                **{k: v for k, v in self.stats.items() if k != "routes"}}


__all__ = ["RouteStore"]
