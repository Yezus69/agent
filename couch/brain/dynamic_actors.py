"""Pure-Pixel 3D World-Frame Dynamic Actor Tracker & Predictive Intercept/Dodge Geometry (H1/H6 strict).

Separates truly moving 3D entities (enemies, bosses, rolling hazards, NPCs, moving obstacles, PvP players)
from static foreground props (trees, signs, pillars) strictly by 6-DoF ego-motion-compensated 3D world
velocity from SpatialEye3D + mean-centered DINOv3 identity matching.

Outputs universal physical invariants per tracked actor (< 1.5 ms CPU per 10 Hz tick):
  - Filtered 3D world position & velocity (alpha-beta / constant-velocity tracker)
  - `is_moving` classification (immune to camera pans & 1-tick depth jitter)
  - `closing_speed` & `ttc_s` (time-to-collision with ego for reactive dodge / spacing)
  - `predict_world(k_ticks)` (0.5-1.5 s predictive lead position for intercepting or flanking moving targets)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from couch.brain.motor.body_schema import extract_foreground_objects
from couch.brain.spatial3d import SpatialState3D, world_to_grav


@dataclass
class ActorTrack3D:
    track_id: int
    pos_world: np.ndarray  # (3,) filtered world meters
    vel_world: np.ndarray  # (3,) filtered meters / tick (at 10 Hz)
    start_pos_world: np.ndarray  # (3,) initial world position when track formed
    feat: np.ndarray  # (768,) unit mean-centered DINOv3 descriptor
    uv: np.ndarray  # (2,) latest screen projection
    depth_m: float
    size_m: np.ndarray  # (2,) (width_m, height_m)
    hits: int = 1
    missed: int = 0
    speed_ema: float = 0.0
    is_moving: bool = False
    closing_speed: float = 0.0
    ttc_s: float = 99.0

    def predict_world(self, k_ticks: float) -> np.ndarray:
        """Constant-velocity 3D world prediction k ticks ahead (damped beyond 10 ticks)."""
        t_eff = min(float(k_ticks), 10.0) + 0.4 * max(0.0, float(k_ticks) - 10.0)
        return (self.pos_world + self.vel_world * t_eff).astype(np.float32)

    def rel_grav(self, st: SpatialState3D, lead_ticks: float = 0.0) -> np.ndarray:
        pw = self.predict_world(lead_ticks) if lead_ticks > 0.0 else self.pos_world
        return world_to_grav(st, pw - st.ego_pos_world)

    def vel_grav(self, st: SpatialState3D) -> np.ndarray:
        return world_to_grav(st, self.vel_world)


class DynamicActorTracker3D:
    """Multi-object 3D world-frame tracker on top of SpatialEye3D (resets cleanly on scene cuts)."""

    def __init__(
        self,
        max_tracks: int = 12,
        max_missed: int = 4,
        alpha: float = 0.52,
        beta: float = 0.28,
        tick_hz: float = 10.0,
    ):
        self.max_tracks = int(max_tracks)
        self.max_missed = int(max_missed)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.tick_hz = float(tick_hz)
        self.reset()

    def reset(self):
        self._next_id = 1
        self.tracks: list[ActorTrack3D] = []
        self._prev_ego_w: np.ndarray | None = None

    def step(self, st: SpatialState3D) -> list[ActorTrack3D]:
        """Update all 3D foreground object tracks and return active tracks sorted by threat/proximity."""
        if st.is_fade or st.scene_cut:
            self.reset()
            if not st.is_fade:
                self._prev_ego_w = st.ego_pos_world.astype(np.float32).copy()
            return []

        ego_w = st.ego_pos_world.astype(np.float32)
        ego_vel_w = (ego_w - self._prev_ego_w) if self._prev_ego_w is not None else np.zeros(3, dtype=np.float32)
        self._prev_ego_w = ego_w.copy()

        # Predict existing tracks forward by 1 tick
        preds = [tr.pos_world + 0.75 * tr.vel_world for tr in self.tracks]

        # Extract non-avatar foreground 3D objects
        av_uv = st.avatar_uv if st.has_avatar else np.array([-1.0, -1.0], dtype=np.float32)
        raw_objs = extract_foreground_objects(st, max_objects=8)
        objs = [
            o
            for o in raw_objs
            if math.hypot(float(o["uv"][0] - av_uv[0]), float(o["uv"][1] - av_uv[1])) >= 0.12
            and 0.8 <= float(o["depth_m"]) <= 22.0
        ]

        # Greedy joint 3D-metric + DINOv3-identity association
        used_tr: set[int] = set()
        used_obj: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            p_pred = preds[ti]
            for oi, o in enumerate(objs):
                d3 = float(np.linalg.norm(o["pos_world"] - p_pred))
                cos = float(np.dot(o["feat"], tr.feat))
                if d3 < 2.6 and cos > 0.42:
                    score = cos - 0.22 * d3
                    pairs.append((score, ti, oi))
        pairs.sort(key=lambda x: x[0], reverse=True)

        for _, ti, oi in pairs:
            if ti in used_tr or oi in used_obj:
                continue
            used_tr.add(ti)
            used_obj.add(oi)
            tr = self.tracks[ti]
            o = objs[oi]
            p_pred = preds[ti]
            innov = o["pos_world"] - p_pred
            # Clamp single-tick depth-bleed spikes (> 1.4 m/tick) to preserve smooth world velocity
            in_norm = float(np.linalg.norm(innov))
            if in_norm > 1.4:
                innov = innov * (1.4 / in_norm)
            new_pos = p_pred + self.alpha * innov
            new_vel = 0.85 * tr.vel_world + self.beta * innov
            # Clamp unphysical speed (> 1.6 m/tick = 16 m/s)
            vn = float(np.linalg.norm(new_vel))
            if vn > 1.6:
                new_vel = new_vel * (1.6 / vn)
            tr.pos_world = new_pos.astype(np.float32)
            tr.vel_world = new_vel.astype(np.float32)
            nf = 0.80 * tr.feat + 0.20 * o["feat"]
            tr.feat = (nf / max(float(np.linalg.norm(nf)), 1e-6)).astype(np.float32)
            tr.uv = o["uv"].copy()
            tr.depth_m = float(o["depth_m"])
            tr.size_m = o["size_m"].copy()
            tr.hits += 1
            tr.missed = 0
            spd_xz = math.hypot(float(tr.vel_world[0]), float(tr.vel_world[2]))
            tr.speed_ema = 0.65 * tr.speed_ema + 0.35 * spd_xz
            net_disp = math.hypot(
                float(tr.pos_world[0] - tr.start_pos_world[0]),
                float(tr.pos_world[2] - tr.start_pos_world[2]),
            )
            tr.is_moving = bool(tr.hits >= 3 and tr.speed_ema >= 0.14 and net_disp >= 0.75)

        # Coast unmatched tracks briefly before pruning
        kept: list[ActorTrack3D] = []
        for ti, tr in enumerate(self.tracks):
            if ti not in used_tr:
                tr.missed += 1
                tr.pos_world = preds[ti].astype(np.float32)
                tr.vel_world = (0.75 * tr.vel_world).astype(np.float32)
            if tr.missed <= self.max_missed:
                kept.append(tr)

        # Spawn tracks for unmatched foreground objects
        for oi, o in enumerate(objs):
            if oi in used_obj or len(kept) >= self.max_tracks:
                continue
            kept.append(
                ActorTrack3D(
                    track_id=self._next_id,
                    pos_world=o["pos_world"].copy(),
                    vel_world=np.zeros(3, dtype=np.float32),
                    start_pos_world=o["pos_world"].copy(),
                    feat=o["feat"].copy(),
                    uv=o["uv"].copy(),
                    depth_m=float(o["depth_m"]),
                    size_m=o["size_m"].copy(),
                )
            )
            self._next_id += 1

        # Compute universal ego-relative closing speed & TTC for every active track
        for tr in kept:
            to_ego = ego_w - tr.pos_world
            dist = math.hypot(float(to_ego[0]), float(to_ego[2]))
            if dist > 0.2:
                u_hat = np.array([to_ego[0] / dist, 0.0, to_ego[2] / dist], dtype=np.float32)
                rel_v = tr.vel_world - ego_vel_w
                closing = float(np.dot(rel_v, u_hat))
            else:
                closing = 0.0
            tr.closing_speed = closing
            if tr.is_moving and closing > 0.08:
                tr.ttc_s = float(np.clip(dist / (closing * self.tick_hz), 0.0, 20.0))
            else:
                tr.ttc_s = 99.0

        self.tracks = kept
        self.tracks.sort(key=lambda tr: (not tr.is_moving, tr.ttc_s, tr.depth_m))
        return list(self.tracks)

    def nearest_moving(self, st: SpatialState3D) -> ActorTrack3D | None:
        mov = [tr for tr in self.tracks if tr.is_moving and tr.missed <= 1]
        if not mov:
            return None
        return min(mov, key=lambda tr: float(np.linalg.norm(tr.pos_world - st.ego_pos_world)))

    def incoming_threat(
        self, st: SpatialState3D, ttc_thr_s: float = 1.6, dist_thr_m: float = 6.0
    ) -> ActorTrack3D | None:
        """Return nearest moving actor on a collision trajectory within `ttc_thr_s` seconds (for dodge!)."""
        threats = [
            tr
            for tr in self.tracks
            if tr.is_moving
            and tr.missed == 0
            and tr.ttc_s <= ttc_thr_s
            and float(np.linalg.norm(tr.pos_world - st.ego_pos_world)) <= dist_thr_m
        ]
        if not threats:
            return None
        return min(threats, key=lambda tr: tr.ttc_s)

    def dodge_vector_grav(self, st: SpatialState3D, threat: ActorTrack3D) -> np.ndarray:
        """Compute clean perpendicular 3D sidestep vector (in gravity frame) away from an incoming actor."""
        rel_g = threat.rel_grav(st)
        vel_g = threat.vel_grav(st)
        vx, vz = float(vel_g[0]), float(vel_g[2])
        vn = math.hypot(vx, vz)
        if vn > 0.05:
            # Two perpendicular escape directions to incoming velocity vector
            p1 = np.array([-vz / vn, 0.0, vx / vn], dtype=np.float32)
            p2 = -p1
            # Choose the perpendicular side pointing AWAY from actor center
            side_vec = p1 if (p1[0] * rel_g[0] + p1[2] * rel_g[2]) <= 0.0 else p2
            return (3.5 * side_vec).astype(np.float32)
        d = math.hypot(float(rel_g[0]), float(rel_g[2]))
        if d > 0.2:
            return np.array([-3.5 * rel_g[0] / d, 0.0, -3.5 * rel_g[2] / d], dtype=np.float32)
        return np.array([3.0, 0.0, 0.0], dtype=np.float32)
