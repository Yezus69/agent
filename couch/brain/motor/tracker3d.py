"""Metric 3D Target & Intent Tracker for Gate 1 (H1/H6 strict, zero game-specific logic).

Maintains a unified, camera-invariant 3D goal representation across all universal motor intents:
  - goto  : navigate to any visible 3D spot, elevated ledge, or doorway (lifted from pixel (u0, v0)
            or direct relative 3D vector (dx, dy, dz) in gravity-aligned meters). Combines SpatialEye3D
            6-DoF odometry (object permanence off-screen) with gentle DINOv3 visual-3D drift correction.
  - look  : signed camera yaw / pitch sweep tracked via SpatialEye3D 6-DoF rotation.
  - orbit : circle around a static or moving visible 3D foreground object in a commanded direction.
  - recover: escape blockage/walls toward open walkable 3D space without hand-coded escape scripts.

Produces IDENTICAL (target_canvas[6,15,20], goal_vec[16]) tensors for both offline 3D hindsight
relabeling and live 10 Hz closed-loop play.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from couch.brain.spatial3d import SpatialState3D, grav_to_world, project_grav_to_uv, world_to_grav

GRID_H, GRID_W = 15, 20
TARGET_CH = 6
GOAL_DIM = 16
EGO_DIM = 16

MODES = ("goto", "look", "orbit", "recover", "enter", "interact", "confirm")
MODE_IDX = {m: i for i, m in enumerate(MODES)}
_CORE_MODE_IDX = {"goto": 0, "look": 1, "orbit": 2, "recover": 3, "enter": 0, "interact": 0, "confirm": 1}

_YS = (np.arange(GRID_H, dtype=np.float32) + 0.5) / GRID_H
_XS = (np.arange(GRID_W, dtype=np.float32) + 0.5) / GRID_W
_GRID_V, _GRID_U = np.meshgrid(_YS, _XS, indexing="ij")


def extract_ego_vec(st: SpatialState3D) -> np.ndarray:
    """Compact 16-d physical ego state vector purely from SpatialState3D (no prev_pad shortcut)."""
    inv_wall = 1.0 / (1.0 + max(float(st.wall_ahead_dist_m), 0.0)) if np.isfinite(st.wall_ahead_dist_m) else 0.0
    dpos = np.clip(st.ego_dpos_grav.astype(np.float32), -2.0, 2.0)
    return np.array(
        [
            1.0 if st.has_avatar else 0.0,
            1.0 if st.is_first_person else 0.0,
            float(st.avatar_uv[0]) * 2.0 - 1.0,
            float(st.avatar_uv[1]) * 2.0 - 1.0,
            float(st.avatar_feet_uv[0]) * 2.0 - 1.0,
            float(st.avatar_feet_uv[1]) * 2.0 - 1.0,
            float(np.clip(st.ego_height_above_ground / 2.5, 0.0, 2.0)),
            float(st.ego_airborne_prob),
            float(st.blocked_score),
            float(inv_wall),
            float(dpos[0]),
            float(dpos[1]),
            float(dpos[2]),
            float(np.clip(st.cam_dyaw_deg / 20.0, -2.0, 2.0)),
            float(np.clip(st.cam_dpitch_deg / 20.0, -2.0, 2.0)),
            float(np.clip(st.ego_speed_xz, 0.0, 2.0)),
        ],
        dtype=np.float32,
    )


def _centered_dino_grid(dino_patches: np.ndarray | None) -> np.ndarray | None:
    if dino_patches is None:
        return None
    f = dino_patches.astype(np.float32)
    f = f - f.mean(axis=(0, 1), keepdims=True)
    n = np.linalg.norm(f, axis=-1, keepdims=True)
    return (f / np.maximum(n, 1e-6)).astype(np.float32)


def _sample_patch_feat(f15: np.ndarray, u: float, v: float) -> np.ndarray:
    gy = int(np.clip(round(v * GRID_H - 0.5), 0, GRID_H - 1))
    gx = int(np.clip(round(u * GRID_W - 0.5), 0, GRID_W - 1))
    feat = f15[gy, gx].copy()
    fn = float(np.linalg.norm(feat))
    return (feat / max(fn, 1e-6)).astype(np.float32)


def _lift_uv_to_grav(st: SpatialState3D, u: float, v: float, radius: int = 3) -> np.ndarray:
    """Lift normalized pixel (u, v) to robust median metric 3D point in st's gravity-aligned cam frame."""
    H, W = st.depth_m.shape
    cy = int(np.clip(round(v * H), 0, H - 1))
    cx = int(np.clip(round(u * W), 0, W - 1))
    y0, y1 = max(0, cy - radius), min(H, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(W, cx + radius + 1)
    mk = st.valid_mask[y0:y1, x0:x1]
    if mk.any():
        return np.median(st.points_grav[y0:y1, x0:x1][mk], axis=0).astype(np.float32)
    # Fallback: unproject at median valid depth
    d_med = float(np.median(st.depth_m[st.valid_mask])) if st.valid_mask.any() else 6.0
    K = st.K_norm.astype(np.float64) if st.K_norm is not None else np.array([[0.9, 0, 0.5], [0, 1.2, 0.5], [0, 0, 1]])
    p_cam = np.array([(u - K[0, 2]) * d_med / max(K[0, 0], 1e-4), (v - K[1, 2]) * d_med / max(K[1, 1], 1e-4), d_med])
    return (st.R_level.astype(np.float64) @ p_cam).astype(np.float32)


def _downsample_points_15x20(points_grav: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(points_grav.transpose(2, 0, 1)[None].astype(np.float32))
    return F.adaptive_avg_pool2d(t, (GRID_H, GRID_W))[0].numpy()  # (3, 15, 20)


def build_goal_tensors(
    mode: str,
    rel_grav: np.ndarray,
    rem_yaw_deg: float = 0.0,
    rem_pitch_deg: float = 0.0,
    proj_uvz: tuple[float, float, float] | None = None,
    pts_15x20: np.ndarray | None = None,
    ego_feet_grav: np.ndarray | None = None,
    dino_sim_15x20: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build standardized (target_canvas[6,15,20], goal_vec[16]) from metric 3D intent state.

    Shared verbatim between offline 3D hindsight relabeling and live 10 Hz execution.
    """
    g = np.asarray(rel_grav, dtype=np.float32)
    dx, dy, dz = float(g[0]), float(g[1]), float(g[2])
    dist_xz = math.hypot(dx, dz)
    dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
    u3 = g / max(dist_3d, 0.25)
    bearing = math.atan2(dx, dz) if dist_xz > 0.08 else 0.0

    m_oh = np.zeros(4, dtype=np.float32)
    m_oh[_CORE_MODE_IDX.get(mode, 0)] = 1.0

    goal_vec = np.array(
        [
            math.tanh(dx / 4.0),
            math.tanh(dy / 2.5),
            math.tanh(dz / 4.0),
            float(u3[0]),
            float(u3[1]),
            float(u3[2]),
            math.log1p(dist_xz) / 3.0,
            float(np.clip(dy / 2.5, -1.5, 1.5)),
            math.sin(bearing),
            math.cos(bearing),
            float(np.clip(rem_yaw_deg / 90.0, -1.5, 1.5)),
            float(np.clip(rem_pitch_deg / 45.0, -1.5, 1.5)),
            m_oh[0],
            m_oh[1],
            m_oh[2],
            m_oh[3],
        ],
        dtype=np.float32,
    )

    canvas = np.zeros((TARGET_CH, GRID_H, GRID_W), dtype=np.float32)
    in_view = False
    if proj_uvz is not None:
        u_p, v_p, z_p = proj_uvz
        if z_p > 0.25 and -0.05 <= u_p <= 1.05 and -0.05 <= v_p <= 1.05:
            in_view = True
            du = (_GRID_U - float(u_p)) / 0.11
            dv = (_GRID_V - float(v_p)) / 0.13
            canvas[0] = np.exp(-0.5 * (du * du + dv * dv))

    if (
        pts_15x20 is not None
        and ego_feet_grav is not None
        and mode in ("goto", "orbit", "recover", "enter", "interact")
    ):
        p_tgt = ego_feet_grav.astype(np.float32) + g
        diff = pts_15x20 - p_tgt[:, None, None]  # (3, 15, 20)
        d2 = (diff * diff).sum(axis=0)
        sigma = max(1.2, 0.22 * dist_3d)
        canvas[1] = np.exp(-0.5 * d2 / (sigma * sigma))
        canvas[3] = np.clip((p_tgt[1] - pts_15x20[1]) / 2.5, -1.0, 1.0)

    if dino_sim_15x20 is not None:
        canvas[2] = np.clip(dino_sim_15x20, -1.0, 1.0)

    # Channel 4: directional azimuth alignment field across columns (active even when target is behind camera!)
    if mode in ("goto", "orbit", "recover", "enter", "interact") and dist_xz > 0.15:
        col_angle = (_GRID_U - 0.5) * 1.15  # approx horizontal angle in radians across FOV
        canvas[4] = np.cos(col_angle - bearing).astype(np.float32)
    elif mode == "look":
        sgn = 1.0 if rem_yaw_deg >= 0 else -1.0
        canvas[4] = (sgn * (_GRID_U - 0.5) * 2.0 * min(1.0, abs(rem_yaw_deg) / 45.0)).astype(np.float32)

    canvas[5] = 1.0 if in_view else 0.0
    return canvas, goal_vec


def pick_open_recovery_target(st: SpatialState3D) -> np.ndarray:
    """Choose an open, unblocked walkable 3D offset (dx, dy, dz) in current gravity frame for RECOVER."""
    H, W = st.depth_m.shape
    open_m = st.walkable_mask & (~st.wall_mask) & (~st.cliff_mask) & (~st.avatar_mask) & st.valid_mask
    feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
    if open_m.sum() >= 60:
        pts = st.points_grav[open_m]
        rel = pts - feet[None, :]
        dist_xz = np.hypot(rel[:, 0], rel[:, 2])
        good = (dist_xz >= 2.5) & (dist_xz <= 12.0) & (rel[:, 1] > -0.6) & (rel[:, 1] < 1.2)
        if good.sum() >= 25:
            rel_g = rel[good]
            # Pick the most open (furthest-clear, well-separated from walls) direction among visible walkable ground
            idx = int(np.argmax(np.hypot(rel_g[:, 0], rel_g[:, 2])))
            v = rel_g[idx].copy()
            n = float(np.hypot(v[0], v[2]))
            if n > 5.0:
                v[0] *= 5.0 / n
                v[2] *= 5.0 / n
            return v.astype(np.float32)
    # Completely nose-to-wall with no open floor visible: retreat 4m back-sideways away from wall normal
    wl = st.wall_mask & st.valid_mask
    side = 1.0
    if wl.sum() >= 40:
        nx_mean = float(np.median(st.normals_grav[wl, 0]))
        side = 1.0 if nx_mean >= 0.0 else -1.0
    return np.array([side * 2.5, 0.0, -3.5], dtype=np.float32)


class TargetTracker3D:
    """Stateful per-body 3D intent & target tracker built purely on SpatialState3D."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.mode: str = "goto"
        self.active: bool = False
        self.target_world: np.ndarray | None = None
        self.target_feat: np.ndarray | None = None
        self.rem_yaw_deg: float = 0.0
        self.rem_pitch_deg: float = 0.0
        # Orbit state
        self.orbit_side: float = 1.0
        self.orbit_radius_m: float = 3.0
        self.orbit_target_deg: float = 180.0
        self.orbit_accum_deg: float = 0.0
        self._prev_orbit_ang: float | None = None
        # Pending deferred initialization (when set_intent is called before first SpatialState3D arrives)
        self._pending: dict | None = None
        self.ticks_in_intent: int = 0
        self._look_stuck_ticks: int = 0
        self.elevated_portal: bool = False

    def set_intent(
        self,
        mode: str,
        uv: np.ndarray | tuple[float, float] | None = None,
        rel_3d: np.ndarray | None = None,
        param: float = 0.0,
        st: SpatialState3D | None = None,
        target_world: np.ndarray | None = None,
        target_feat: np.ndarray | None = None,
        elevated_portal: bool = False,
    ):
        """Set a new motor intent (immediately anchored if `st` or `target_world` is provided)."""
        m = str(mode).lower()
        if m == "ledge":
            m = "goto"
        if m not in MODE_IDX:
            raise ValueError(f"Unknown intent mode {mode!r}; expected one of {MODES}")
        self.mode = m
        self.active = True
        self.ticks_in_intent = 0
        self._look_stuck_ticks = 0
        self.elevated_portal = bool(elevated_portal)
        self.target_world = None if target_world is None else np.asarray(target_world, dtype=np.float32).copy()
        self.target_feat = None if target_feat is None else np.asarray(target_feat, dtype=np.float32).copy()
        self.rem_yaw_deg = 0.0
        self.rem_pitch_deg = 0.0
        self.orbit_accum_deg = 0.0
        self._prev_orbit_ang = None
        if self.target_world is not None and m in ("goto", "enter", "interact", "orbit"):
            self._pending = None
            if m == "orbit":
                self.orbit_side = 1.0 if float(param) >= 0.0 else -1.0
                self.orbit_target_deg = 180.0
                if st is not None and not st.is_fade:
                    d_w = self.target_world - st.ego_pos_world
                    d0 = math.hypot(float(d_w[0]), float(d_w[2]))
                    self.orbit_radius_m = float(np.clip(d0 * 0.72, 2.2, 4.4))
                    self._prev_orbit_ang = math.atan2(
                        float(st.ego_pos_world[0] - self.target_world[0]),
                        float(st.ego_pos_world[2] - self.target_world[2]),
                    )
            return
        self._pending = dict(
            mode=m,
            uv=np.asarray(uv, dtype=np.float32).copy() if uv is not None else None,
            rel_3d=np.asarray(rel_3d, dtype=np.float32).copy() if rel_3d is not None else None,
            param=float(param),
        )
        if st is not None and not st.is_fade:
            self._anchor_pending(st)

    def _anchor_pending(self, st: SpatialState3D):
        p = self._pending
        if p is None:
            return
        self._pending = None
        m = p["mode"]
        feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
        f15 = _centered_dino_grid(st.dino_patches)

        if m == "look":
            deg = float(p["param"])
            if abs(deg) <= 2.0:
                deg = 90.0 if deg >= 0.0 else -90.0
            self.rem_yaw_deg = deg
            self.rem_pitch_deg = 0.0
            self.target_world = st.ego_pos_world.copy()
        elif m == "confirm":
            self.rem_yaw_deg = 0.0
            self.rem_pitch_deg = 0.0
            self.target_world = st.ego_pos_world.copy()
        elif m == "recover":
            rel_g = pick_open_recovery_target(st)
            self.target_world = (st.ego_pos_world + grav_to_world(st, rel_g)).astype(np.float32)
        elif m in ("goto", "orbit", "enter", "interact"):
            if p["rel_3d"] is not None:
                rel_g = p["rel_3d"].astype(np.float32)
                self.target_world = (st.ego_pos_world + grav_to_world(st, rel_g)).astype(np.float32)
            elif p["uv"] is not None:
                u0, v0 = float(p["uv"][0]), float(p["uv"][1])
                p_cam_g = _lift_uv_to_grav(st, u0, v0)
                rel_g = p_cam_g - feet
                self.target_world = (st.ego_pos_world + grav_to_world(st, rel_g)).astype(np.float32)
                if f15 is not None:
                    self.target_feat = _sample_patch_feat(f15, u0, v0)
            else:
                self.target_world = (st.ego_pos_world + grav_to_world(st, np.array([0.0, 0.0, 4.0]))).astype(np.float32)

            if m == "orbit":
                self.orbit_side = 1.0 if p["param"] >= 0.0 else -1.0
                self.orbit_target_deg = 180.0
                d_w = self.target_world - st.ego_pos_world
                d0 = math.hypot(float(d_w[0]), float(d_w[2]))
                self.orbit_radius_m = float(np.clip(d0 * 0.72, 2.2, 4.4))
                self._prev_orbit_ang = math.atan2(float(st.ego_pos_world[0] - self.target_world[0]),
                                                  float(st.ego_pos_world[2] - self.target_world[2]))

    def observe(self, st: SpatialState3D, local_map=None) -> dict:
        """Update 3D tracking on new SpatialState3D and emit standardized goal tensors & physical state."""
        if st.is_fade:
            canvas, gvec = build_goal_tensors(self.mode, np.zeros(3, dtype=np.float32))
            return dict(
                canvas=canvas,
                goal_vec=gvec,
                rel_grav=np.zeros(3, dtype=np.float32),
                obj_rel_grav=np.zeros(3, dtype=np.float32),
                rem_yaw_deg=self.rem_yaw_deg,
                rem_pitch_deg=self.rem_pitch_deg,
                orbit_side=self.orbit_side,
                orbit_radius_m=self.orbit_radius_m,
                orbit_accum_deg=self.orbit_accum_deg,
                proj_uvz=(0.5, 0.5, -1.0),
                in_view=False,
                arrived=False,
                needs_jump=False,
                detour_ratio=1.0,
                los_clear=True,
                turn_angle_deg=0.0,
                look_saturated=False,
                elevated_portal=self.elevated_portal,
            )

        if self._pending is not None:
            self._anchor_pending(st)
        elif st.scene_cut and self.target_world is not None:
            # Scene cut reset world origin: re-anchor recovery/open target cleanly
            if self.mode == "recover":
                rel_g = pick_open_recovery_target(st)
                self.target_world = (st.ego_pos_world + grav_to_world(st, rel_g)).astype(np.float32)

        feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
        f15 = _centered_dino_grid(st.dino_patches)
        pts_15 = _downsample_points_15x20(st.points_grav)
        sim15 = None

        if self.mode == "look":
            if self.ticks_in_intent > 0:
                self.rem_yaw_deg -= float(st.cam_dyaw_deg)
                self.rem_pitch_deg -= float(st.cam_dpitch_deg)
                if abs(float(st.cam_dyaw_deg)) < 2.5:
                    self._look_stuck_ticks += 1
                else:
                    self._look_stuck_ticks = 0
            rel_grav = np.zeros(3, dtype=np.float32)
            obj_rel_grav = np.zeros(3, dtype=np.float32)
            proj_uvz = (0.5, 0.5, -1.0)
            look_saturated = bool(self.ticks_in_intent >= 6 and self._look_stuck_ticks >= 6)
            arrived = abs(self.rem_yaw_deg) < 12.0 or look_saturated
        elif self.mode == "confirm":
            rel_grav = np.zeros(3, dtype=np.float32)
            obj_rel_grav = np.zeros(3, dtype=np.float32)
            proj_uvz = (0.5, 0.5, -1.0)
            arrived = self.ticks_in_intent >= 6
        else:
            if self.target_world is None:
                self.target_world = (st.ego_pos_world + grav_to_world(st, np.array([0.0, 0.0, 4.0]))).astype(np.float32)

            # Re-project anchored 3D world point and gently re-lock via DINOv3 patch similarity when visible
            raw_rel = world_to_grav(st, self.target_world - st.ego_pos_world)
            proj_uvz = project_grav_to_uv(st, feet + raw_rel)
            if f15 is not None and self.target_feat is not None:
                sim15 = (f15 * self.target_feat[None, None, :]).sum(axis=-1).astype(np.float32)
                u_p, v_p, z_p = proj_uvz
                if z_p > 1.2 and 0.05 <= u_p <= 0.95 and 0.05 <= v_p <= 0.95:
                    gy0 = int(np.clip(round(v_p * GRID_H - 0.5), 0, GRID_H - 1))
                    gx0 = int(np.clip(round(u_p * GRID_W - 0.5), 0, GRID_W - 1))
                    r_win = 2
                    sub = sim15[max(0, gy0 - r_win) : min(GRID_H, gy0 + r_win + 1),
                                max(0, gx0 - r_win) : min(GRID_W, gx0 + r_win + 1)]
                    if sub.size > 0:
                        best_flat = int(np.argmax(sub))
                        best_sim = float(sub.ravel()[best_flat])
                        if best_sim > 0.60:
                            by = max(0, gy0 - r_win) + best_flat // sub.shape[1]
                            bx = max(0, gx0 - r_win) + best_flat % sub.shape[1]
                            u_m, v_m = (bx + 0.5) / GRID_W, (by + 0.5) / GRID_H
                            p_vis_g = _lift_uv_to_grav(st, u_m, v_m)
                            rel_vis = p_vis_g - feet
                            dist_cur = max(float(np.linalg.norm(raw_rel)), 1.0)
                            if float(np.linalg.norm(rel_vis - raw_rel)) < max(1.8, 0.35 * dist_cur):
                                p_vis_w = st.ego_pos_world + grav_to_world(st, rel_vis)
                                blend = 0.25 if self.mode == "orbit" else 0.18
                                blended = (1.0 - blend) * self.target_world + blend * p_vis_w
                                self.target_world = blended.astype(np.float32)
                                raw_rel = world_to_grav(st, self.target_world - st.ego_pos_world)
                                proj_uvz = project_grav_to_uv(st, feet + raw_rel)

            obj_rel_grav = raw_rel.copy()

            if self.mode == "orbit":
                # Update signed orbit angle around object in world XZ plane
                ang = math.atan2(float(st.ego_pos_world[0] - self.target_world[0]),
                                 float(st.ego_pos_world[2] - self.target_world[2]))
                if self._prev_orbit_ang is not None:
                    da = (ang - self._prev_orbit_ang + math.pi) % (2.0 * math.pi) - math.pi
                    self.orbit_accum_deg += math.degrees(da) * self.orbit_side
                self._prev_orbit_ang = ang

                # Dynamic 3D tangent + standoff waypoint on the orbit circle around obj_rel_grav
                rx, rz = float(obj_rel_grav[0]), float(obj_rel_grav[2])
                d = math.hypot(rx, rz)
                if d > 0.2:
                    rhat_x, rhat_z = rx / d, rz / d
                else:
                    rhat_x, rhat_z = 0.0, 1.0
                # side = +1 => move right around object (CW from above / positive right tangent);
                # side = -1 => move left around object!
                tx, tz = self.orbit_side * rhat_z, -self.orbit_side * rhat_x
                rad_err = float(np.clip(d - self.orbit_radius_m, -2.0, 2.5))
                wx = 2.6 * tx + 0.85 * rad_err * rhat_x
                wz = 2.6 * tz + 0.85 * rad_err * rhat_z
                rel_grav = np.array([wx, 0.0, wz], dtype=np.float32)
                proj_uvz = project_grav_to_uv(st, feet + rel_grav)
                arrived = self.orbit_accum_deg >= self.orbit_target_deg
            elif self.mode == "recover":
                # If our current recovery point is reached or stays blocked, refresh open 3D point
                if self.ticks_in_intent > 0 and (
                    math.hypot(float(raw_rel[0]), float(raw_rel[2])) < 1.2
                    or (self.ticks_in_intent % 12 == 0 and st.blocked_score > 0.65)
                ):
                    rel_g = pick_open_recovery_target(st)
                    self.target_world = (st.ego_pos_world + grav_to_world(st, rel_g)).astype(np.float32)
                    raw_rel = rel_g
                    proj_uvz = project_grav_to_uv(st, feet + raw_rel)
                rel_grav = raw_rel
                arrived = (self.ticks_in_intent >= 15) and (st.blocked_score < 0.35)
            elif self.mode == "enter":
                rel_grav = raw_rel
                # Never declare early arrival before an actual scene_cut when entering a door/portal/painting!
                arrived = bool(st.scene_cut)
            elif self.mode == "interact":
                rel_grav = raw_rel
                dist_xz = math.hypot(float(rel_grav[0]), float(rel_grav[2]))
                arrived = dist_xz < 1.35 and self.ticks_in_intent >= 6
            else:
                rel_grav = raw_rel
                dist_xz = math.hypot(float(rel_grav[0]), float(rel_grav[2]))
                arrived = dist_xz < 1.0 and abs(float(rel_grav[1])) < 0.75

            # Gate 2 Geodesic Obstacle Routing: when a persistent LocalSpatialMap3D detects a barrier,
            # fence, tree, moat, or cliff along the straight ray, replace immediate motor target with the
            # unobstructed 2.5-3.2m geodesic sub-waypoint curving cleanly around the obstacle!
            needs_jump = False
            detour_ratio = 1.0
            los_clear = True
            is_detour_wp = False
            turn_angle_deg = 0.0
            raw_dist_xz = math.hypot(float(raw_rel[0]), float(raw_rel[2]))
            use_detour_map = (
                local_map is not None
                and self.target_world is not None
                and (
                    (self.mode in ("goto", "interact") and raw_dist_xz > 1.6)
                    or (self.mode == "enter" and raw_dist_xz > 3.5)
                )
            )
            if use_detour_map:
                q = local_map.query_target(
                    st,
                    self.target_world,
                    allow_wall_endpoint=(self.mode in ("enter", "interact")),
                    lookahead_m=3.2,
                )
                needs_jump = bool(q["needs_jump"])
                detour_ratio = float(q["detour_ratio"])
                los_clear = bool(q["los_clear"])
                turn_angle_deg = float(q["turn_angle_deg"])
                if not los_clear or detour_ratio > 1.25:
                    rel_grav = q["waypoint_rel_grav"]
                    proj_uvz = project_grav_to_uv(st, feet + rel_grav)
                    is_detour_wp = raw_dist_xz > 3.2
            elif self.mode in ("goto", "enter", "interact"):
                d_r = math.hypot(float(rel_grav[0]), float(rel_grav[2]))
                turn_angle_deg = math.degrees(math.atan2(float(rel_grav[0]), float(rel_grav[2]))) if d_r > 0.25 else 0.0

        if self.mode in ("look", "confirm"):
            needs_jump = False
            detour_ratio = 1.0
            los_clear = True
            is_detour_wp = False
            turn_angle_deg = 0.0
        else:
            look_saturated = False

        canvas, goal_vec = build_goal_tensors(
            mode=self.mode,
            rel_grav=rel_grav,
            rem_yaw_deg=self.rem_yaw_deg,
            rem_pitch_deg=self.rem_pitch_deg,
            proj_uvz=proj_uvz,
            pts_15x20=pts_15,
            ego_feet_grav=feet,
            dino_sim_15x20=sim15,
        )
        self.ticks_in_intent += 1
        in_view = bool(proj_uvz[2] > 0.25 and 0.0 <= proj_uvz[0] <= 1.0 and 0.0 <= proj_uvz[1] <= 1.0)
        return dict(
            canvas=canvas,
            goal_vec=goal_vec,
            rel_grav=rel_grav,
            obj_rel_grav=obj_rel_grav,
            rem_yaw_deg=self.rem_yaw_deg,
            rem_pitch_deg=self.rem_pitch_deg,
            orbit_side=self.orbit_side,
            orbit_radius_m=self.orbit_radius_m,
            orbit_accum_deg=self.orbit_accum_deg,
            proj_uvz=proj_uvz,
            in_view=in_view,
            arrived=arrived,
            needs_jump=needs_jump,
            detour_ratio=detour_ratio,
            los_clear=los_clear,
            is_detour_wp=is_detour_wp,
            turn_angle_deg=turn_angle_deg,
            look_saturated=bool(look_saturated) if self.mode == "look" else False,
            elevated_portal=self.elevated_portal,
        )
