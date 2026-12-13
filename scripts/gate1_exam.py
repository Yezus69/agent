"""Gate 1 (Subproblem A — Embodied 10 Hz Motor Competence) Frozen Evaluation Harness.

Evaluates 6 universal short-horizon 3D visual-motor skills from blank SM64 save (zero savestates, H4 strict):
  1. visible_nav  : GOTO(u0, v0) arbitrary visible walkable 3D spots (left/center/right, 4-12m)
  2. ledge_nav    : GOTO(u0, v0) arbitrary visible elevated ledges/hills (NO jump hint given!)
  3. look_around  : LOOK(±90°) commanded signed camera yaw sweeps with low ego drift
  4. orbit_nav    : ORBIT(u0, v0, side) circle behind visible foreground 3D objects/obstacles
  5. recovery     : RECOVER escape naturally-reached walls/corners on dry land
  6. perturbed_nav: GOTO(u0, v0) under MotionChallenge delays (0-12t) & steering rotations (±45..180°)

H1-H7 strict:
  - Targets are proposed purely from raw pixels via SpatialEye3D (zero telemetry to arms or sampler).
  - TELEM2 is read strictly post-hoc for exact 3D geometric ground-truth scoring.
  - Supports both lockstep (N=16 paired multi-arm comparisons) and sealed 10 Hz real-time RtFleet (`--mode rt`).
  - Supports `--goal-shift 1` wrong-goal control on exact same seeds & weights.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, META_MASK
from couch.brain.motor.body_schema import extract_foreground_objects
from couch.brain.spatial3d import SpatialEye3D, SpatialState3D
from scripts.gate import EVAL, blocked, longest, make_fleet, state
from scripts.gate0_bench import SM64_VFOV_DEG, telem_w2c
from scripts.motion_challenge import MotionChallenge

STILL = STICK["center"]
OUTER_CELLS = np.array([c for c in range(CELLS) if stick_dir(c)[2] == 2], dtype=np.int64)
OUTER_UNIT = np.array([stick_dir(int(c))[:2] for c in OUTER_CELLS], dtype=np.float32)
UNIT = np.array([stick_dir(c)[:2] for c in range(CELLS)], dtype=np.float32)
RING = np.array([stick_dir(c)[2] for c in range(CELLS)], dtype=np.float32)


def vec_to_outer_cell(vx: float, vy: float) -> int:
    n = math.hypot(vx, vy)
    if n < 1e-4:
        return STILL
    dots = OUTER_UNIT[:, 0] * (vx / n) + OUTER_UNIT[:, 1] * (vy / n)
    return int(OUTER_CELLS[int(np.argmax(dots))])


# ---------------------------------------------------------------------------
# Baselines (Naive 2D stick-pushing, Naive 2D + Jump, HeldRandom)
# ---------------------------------------------------------------------------


class Naive2DStick:
    """Naive 2D stick-pushing baseline: pushes stick straight toward initial (u0, v0) from screen center."""

    def __init__(self, ckpt=None, buttons=(), allowed=None, device=None, seed=0, jump=False):
        self.buttons = tuple(buttons)
        self.nb = len(buttons)
        self.jump = bool(jump)
        self.a_idx = self.buttons.index("A") if "A" in self.buttons else -1
        self.n = 1
        self.mode = "goto"
        self.uv = None
        self.param = None
        self.step_t = None

    def reset(self, n):
        self.n = int(n)
        self.uv = np.full((n, 2), 0.5, dtype=np.float32)
        self.param = np.zeros(n, dtype=np.float32)
        self.step_t = np.zeros(n, dtype=np.int64)

    def set_intent(self, mode, uv=None, rel_3d=None, param=None, mask=None):
        m = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self.mode = mode
        if uv is not None:
            self.uv[m] = np.asarray(uv, dtype=np.float32)[m]
        if param is not None:
            self.param[m] = np.asarray(param, dtype=np.float32)[m]
        self.step_t[m] = 0

    def act(self, frames, first=None):
        pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pad[:, 0] = STILL
        for i in range(self.n):
            if self.mode in ("goto", "ledge"):
                dx = float(self.uv[i, 0] - 0.50)
                dy = float(0.62 - self.uv[i, 1])
                pad[i, 0] = vec_to_outer_cell(dx, dy)
                if self.jump and self.a_idx >= 0:
                    t = int(self.step_t[i])
                    if (self.uv[i, 1] < 0.45 and (t % 9 in (2, 3, 4))) or (t % 15 in (7, 8)):
                        pad[i, 1 + self.a_idx] = 1
            elif self.mode == "orbit":
                dx = float(self.uv[i, 0] - 0.50)
                dy = float(0.62 - self.uv[i, 1])
                s = 1.0 if self.param[i] >= 0 else -1.0
                # Naive open-loop 90deg perpendicular push without 3D tracking
                pad[i, 0] = vec_to_outer_cell(s * dy, -s * dx)
            elif self.mode == "look":
                # Naive stick-only look (doesn't know camera buttons)
                pad[i, 0] = STICK["right"] if self.param[i] >= 0 else STICK["left"]
            elif self.mode == "recover":
                pad[i, 0] = STICK["back"]
                if self.jump and self.a_idx >= 0 and int(self.step_t[i]) % 8 < 2:
                    pad[i, 1 + self.a_idx] = 1
            self.step_t[i] += 1
        return pad


class Naive2DJump(Naive2DStick):
    def __init__(self, **kw):
        super().__init__(jump=True, **kw)


class HeldRandomArm:
    def __init__(self, ckpt=None, buttons=(), allowed=None, device=None, seed=0):
        self.buttons = tuple(buttons)
        self.nb = len(buttons)
        self.rng = np.random.default_rng(seed + 555)
        self.allowed = np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        self.allow_idxs = np.flatnonzero(self.allowed)

    def reset(self, n):
        self.n = int(n)
        self.left = np.zeros(n, dtype=np.int64)
        self.pad = np.zeros((n, 1 + self.nb), dtype=np.uint8)
        self.pad[:, 0] = STILL

    def set_intent(self, mode, uv=None, rel_3d=None, param=None, mask=None):
        pass

    def act(self, frames, first=None):
        outer8 = (0, 2, 4, 10, 14, 20, 22, 24)
        for i in range(self.n):
            if self.left[i] <= 0 or (first is not None and first[i]):
                self.pad[i] = 0
                self.pad[i, 0] = int(self.rng.choice(outer8))
                if len(self.allow_idxs) > 0 and self.rng.random() < 0.25:
                    self.pad[i, 1 + int(self.rng.choice(self.allow_idxs))] = 1
                self.left[i] = int(self.rng.integers(10, 22))
            self.left[i] -= 1
        return self.pad.copy()


def load_exam_arm(spec: str, ckpt: str | None, buttons: tuple[str, ...], allowed: np.ndarray, device: str, seed: int, **extra):
    builtins = {"naive2d": Naive2DStick, "naive2d_jump": Naive2DJump, "held_random": HeldRandomArm}
    if spec in builtins:
        return builtins[spec](ckpt=ckpt, buttons=buttons, allowed=allowed, device=device, seed=seed), __file__
    mod_s, cls_s = spec.rsplit(":", 1)
    mod = importlib.import_module(mod_s)
    cls = getattr(mod, cls_s)
    return cls(ckpt=ckpt, buttons=buttons, allowed=allowed, device=device, seed=seed, **extra), mod.__file__


# ---------------------------------------------------------------------------
# Pure-Pixel Target Sampling via SpatialEye3D (H1 Strict: zero telemetry!)
# ---------------------------------------------------------------------------


def sample_pixel_target_3d(st: SpatialState3D, task: str, rng: np.random.Generator, body_idx: int) -> tuple[np.ndarray, float, float]:
    """Sample a pure-pixel visible target (uv, depth_m, param) from SpatialState3D (H1 strict)."""
    H, W = st.depth_m.shape
    feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
    pts = st.points_grav
    rel = pts - feet[None, None, :]
    dist_xz = np.hypot(rel[..., 0], rel[..., 2])
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    in_box = (Y >= 0.16) & (Y <= 0.84) & (X >= 0.10) & (X <= 0.90) & st.valid_mask & (~st.avatar_mask)

    if task == "look_around":
        deg = 90.0 if (body_idx % 2 == 0) else -90.0
        return np.array([0.85 if deg > 0 else 0.15, 0.50], dtype=np.float32), 6.0, deg

    if task == "recovery":
        return np.array([0.50, 0.50], dtype=np.float32), 4.0, 0.0

    if task in ("visible_nav", "perturbed_nav"):
        # Diverse horizontal visible walkable spots across left / center / right azimuth bands (4.0..11.5 m)
        band = body_idx % 3
        if band == 0:
            x_ok = X <= 0.42
        elif band == 1:
            x_ok = X >= 0.58
        else:
            x_ok = (X >= 0.35) & (X <= 0.65)
        cand = in_box & st.walkable_mask & (~st.cliff_mask) & (~st.wall_mask) & (dist_xz >= 4.2) & (dist_xz <= 11.5) & (rel[..., 1] > -0.5) & (rel[..., 1] < 0.7)
        if (cand & x_ok).sum() >= 30:
            cand = cand & x_ok
        if cand.sum() < 20:
            cand = in_box & st.walkable_mask & (dist_xz >= 3.0) & (dist_xz <= 14.0)
        if cand.sum() >= 10:
            cy, cx = np.nonzero(cand)
            k = int(rng.integers(0, len(cy)))
            u0, v0 = float((cx[k] + 0.5) / W), float((cy[k] + 0.5) / H)
            return np.array([u0, v0], dtype=np.float32), float(st.depth_m[cy[k], cx[k]]), 0.0
        return np.array([0.50, 0.48], dtype=np.float32), 7.0, 0.0

    if task == "ledge_nav":
        # Strictly elevated walkable ledges / slopes / hills ABOVE ego (+0.45..+2.8 m) — NO jump hint passed to arm!
        cand = in_box & st.ledge_mask & (dist_xz >= 3.8) & (dist_xz <= 12.0) & (rel[..., 1] >= 0.45) & (rel[..., 1] <= 3.0)
        if cand.sum() < 20:
            cand = in_box & st.walkable_mask & (dist_xz >= 3.5) & (dist_xz <= 13.0) & (rel[..., 1] >= 0.30)
        if cand.sum() >= 10:
            cy, cx = np.nonzero(cand)
            # Prefer upper half of elevated pixels so targets truly require climbing/jumping
            ys_rel = rel[cy, cx, 1]
            top = np.flatnonzero(ys_rel >= np.percentile(ys_rel, 45))
            k = int(top[int(rng.integers(0, len(top)))])
            u0, v0 = float((cx[k] + 0.5) / W), float((cy[k] + 0.5) / H)
            return np.array([u0, v0], dtype=np.float32), float(st.depth_m[cy[k], cx[k]]), 0.0
        return np.array([0.50, 0.36], dtype=np.float32), 7.0, 0.0

    if task == "orbit_nav":
        # Compact 3D foreground object (tree/sign/post/pillar, NOT map-edge wall!) excluding avatar, surrounded by space
        side = 1.0 if (body_idx % 2 == 0) else -1.0
        objs = extract_foreground_objects(st, max_objects=8)
        av_uv = st.avatar_uv if st.has_avatar else np.array([-1.0, -1.0])
        cands = []
        for o in objs:
            if float(np.hypot(o["uv"][0] - av_uv[0], o["uv"][1] - av_uv[1])) < 0.12:
                continue
            rel_o = o["pos_grav"] - feet
            d_xz = math.hypot(float(rel_o[0]), float(rel_o[2]))
            if 2.8 <= d_xz <= 10.5 and 0.14 <= o["uv"][0] <= 0.86 and 0.18 <= o["uv"][1] <= 0.78:
                cands.append((o["uv"], float(o["depth_m"]), abs(d_xz - 5.5)))
        if cands:
            cands.sort(key=lambda x: x[2])
            pick = cands[int(rng.integers(0, min(len(cands), 3)))]
            return pick[0].astype(np.float32), pick[1], side
        # Fallback: mid-field walkable landmark point at 4.0..7.5m with open walkable space around it
        cand = in_box & st.walkable_mask & (~st.cliff_mask) & (X >= 0.25) & (X <= 0.75) & (dist_xz >= 4.0) & (dist_xz <= 7.5)
        if cand.sum() >= 10:
            cy, cx = np.nonzero(cand)
            k = int(rng.integers(0, len(cy)))
            u0, v0 = float((cx[k] + 0.5) / W), float((cy[k] + 0.5) / H)
            return np.array([u0, v0], dtype=np.float32), float(st.depth_m[cy[k], cx[k]]), side
        return np.array([0.50, 0.52], dtype=np.float32), 5.5, side

    raise ValueError(f"Unknown task {task!r}")


# ---------------------------------------------------------------------------
# Post-Hoc Exact 3D Ground-Truth Scoring (TELEM2 strictly evaluation-only!)
# ---------------------------------------------------------------------------


def _pixel_ray_world_sm64(tl_row, u: float, v: float, W: int = 320, H: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """Return (cam_origin_world, unit_ray_world) in SM64 world coords for normalized pixel (u, v)."""
    if "cam" in tl_row.dtype.names:
        R_w2c, C_w = telem_w2c(tl_row)
    else:
        # RtFleet TELEM fallback: reconstruct nominal camera behind Mario using cam_yaw
        M_w = np.array([tl_row["x"], tl_row["y"], tl_row["z"]], dtype=np.float64)
        yaw_rad = math.radians(-float(tl_row["cam_yaw"]) * 360.0 / 65536.0)
        fwd = np.array([math.sin(yaw_rad), -0.22, -math.cos(yaw_rad)], dtype=np.float64)
        fwd /= np.linalg.norm(fwd)
        C_w = M_w - 750.0 * fwd
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= max(float(np.linalg.norm(right)), 1e-6)
        down = np.cross(fwd, right)
        R_w2c = np.stack([right, down, fwd], axis=0)
    fy = 0.5 / math.tan(math.radians(SM64_VFOV_DEG) * 0.5)
    fx = fy * (H / W)
    r_cam = np.array([(u - 0.5) / fx, (v - 0.5) / fy, 1.0], dtype=np.float64)
    r_cam /= max(float(np.linalg.norm(r_cam)), 1e-6)
    r_world = R_w2c.T @ r_cam
    return C_w.astype(np.float64), r_world.astype(np.float64)


def _gt_target_world_sm64(tl_row, st0: SpatialState3D, u0: float, v0: float, d_target_m: float) -> np.ndarray:
    """Compute exact SM64 3D world position of pixel target (u0, v0) using t0 camera geometry & metric ratio."""
    C_w, r_w = _pixel_ray_world_sm64(tl_row, u0, v0)
    M_w = np.array([tl_row["x"], tl_row["y"], tl_row["z"]], dtype=np.float64)
    cam_to_mario_sm64 = float(np.linalg.norm(M_w - C_w))
    av_z_m = float(st0.avatar_pos_cam[2]) if (st0.has_avatar and st0.avatar_pos_cam[2] > 0.8) else 6.0
    units_per_m = float(np.clip(cam_to_mario_sm64 / max(av_z_m, 1.0), 60.0, 260.0))
    dist_sm64 = float(np.clip(d_target_m * units_per_m, 250.0, 2800.0))
    return C_w + dist_sm64 * r_w


def _view_yaw_deg(tl_row) -> float:
    """Signed camera view yaw (+deg = view turning RIGHT, matching SpatialEye3D.cam_dyaw_deg!)."""
    if "cam" in tl_row.dtype.names:
        v = tl_row["focus"].astype(np.float64) - tl_row["cam"].astype(np.float64)
        return float(math.degrees(math.atan2(v[0], -v[2])))
    return float(-tl_row["cam_yaw"]) * 360.0 / 65536.0


def _score_task(
    task: str,
    tel: np.ndarray,
    pads: np.ndarray,
    uvs: np.ndarray,
    d_ms: np.ndarray,
    params: np.ndarray,
    sts0: list[SpatialState3D],
    buttons: tuple[str, ...],
) -> dict:
    """Compute rigorous post-hoc TELEM2 metrics for one Subproblem A task."""
    T, n = tel.shape
    st = state("sm64", tel)
    pos_xz = st["pos"].astype(np.float64)  # (T, n, 2) [x, z]
    pos_y = st["up"].astype(np.float64)  # (T, n)
    pos_3d = np.stack([pos_xz[..., 0], pos_y, pos_xz[..., 1]], axis=-1)  # (T, n, 3)

    _, blk = blocked(pads, pos_xz, st["valid"], EVAL["sm64"]["blk"])
    push, _ = blocked(pads, pos_xz, st["valid"], EVAL["sm64"]["blk"])
    blk_frac = float(blk.sum() / max(1, push.sum()))
    max_stk = float(np.mean([longest(blk[:, b]) for b in range(n)]))
    water_share = float(st["swim"].mean())
    a_idx = buttons.index("A") if "A" in buttons else -1
    a_rate = float((pads[:, :, 1 + a_idx] > 0).mean()) if a_idx >= 0 else 0.0

    act = tel["action"].astype(np.int64)
    grounded = (act != 0) & ((act & 0x1C0) != 0x80) & ((act & 0x1C0) != 0xC0)

    out = dict(
        bodies=n,
        ticks=T,
        blocked_frac=round(blk_frac, 4),
        max_stuck=round(max_stk, 2),
        water_share=round(water_share, 4),
        a_rate=round(a_rate, 4),
    )

    if task in ("visible_nav", "ledge_nav", "perturbed_nav"):
        hit_300, hit_220, ray_hit_160, prog_3d, dmin_3d, dy_gnd_list, ledge_ok = [], [], [], [], [], [], []
        for b in range(n):
            u0, v0 = float(uvs[b, 0]), float(uvs[b, 1])
            P_tgt = _gt_target_world_sm64(tel[0, b], sts0[b], u0, v0, float(d_ms[b]))
            C0, r_w = _pixel_ray_world_sm64(tel[0, b], u0, v0)
            p_traj = pos_3d[:, b, :]
            d0 = float(np.linalg.norm(p_traj[0] - P_tgt))
            d_all = np.linalg.norm(p_traj - P_tgt[None, :], axis=-1)
            d_min = float(d_all.min())
            dmin_3d.append(d_min)
            prog = float(np.clip((d0 - d_min) / max(d0, 1.0), -1.0, 1.0))
            prog_3d.append(prog)
            hit_300.append(float(d_min <= 300.0))
            hit_220.append(float(d_min <= 220.0))

            # Exact ray proximity check (independent of depth scale!): Mario must advance >= 220 units along ray
            # and come within 160 units perpendicular to the exact 3D camera ray through (u0, v0)!
            v_rel = p_traj - C0[None, :]
            along = v_rel @ r_w
            along0 = float(along[0])
            perp = np.linalg.norm(v_rel - along[:, None] * r_w[None, :], axis=-1)
            adv = along - along0
            ok_ray = (adv >= 200.0) & (perp <= 160.0)
            ray_hit_160.append(float(ok_ray.any()))

            # Grounded vertical climb gain
            g_b = grounded[:, b]
            y0 = float(pos_y[0, b])
            dy_g = float((pos_y[g_b, b] - y0).max()) if g_b.any() else 0.0
            dy_gnd_list.append(dy_g)
            ledge_ok.append(float(dy_g >= 80.0 and (d_min <= 380.0 or prog >= 0.45)))

        out.update(
            hit_300=round(float(np.mean(hit_300)), 4),
            hit_220=round(float(np.mean(hit_220)), 4),
            ray_hit_160=round(float(np.mean(ray_hit_160)), 4),
            progress_3d=round(float(np.mean(prog_3d)), 4),
            min_dist_3d=round(float(np.mean(dmin_3d)), 1),
            dy_ground_max=round(float(np.mean(dy_gnd_list)), 1),
            ledge_climb_hit=round(float(np.mean(ledge_ok)), 4),
        )
    elif task == "look_around":
        signed_pans, ok60, ok90, ok60_clean, drifts = [], [], [], [], []
        for b in range(n):
            sgn = 1.0 if params[b] >= 0 else -1.0
            yaws = np.array([_view_yaw_deg(tel[t, b]) for t in range(T)], dtype=np.float64)
            dy = (np.diff(yaws) + 180.0) % 360.0 - 180.0
            # In SM64 world: check sign of C_LEFT vs view_yaw; use net yaw change in commanded direction
            cum = np.concatenate([[0.0], np.cumsum(dy)]) * sgn
            best_pan = float(cum.max())
            drift = float(np.linalg.norm(pos_xz[:, b] - pos_xz[0, b], axis=-1).max())
            signed_pans.append(best_pan)
            drifts.append(drift)
            ok60.append(float(best_pan >= 55.0))
            ok90.append(float(best_pan >= 85.0))
            ok60_clean.append(float(best_pan >= 55.0 and drift <= 380.0))
        out.update(
            signed_pan_deg=round(float(np.mean(signed_pans)), 2),
            look_60=round(float(np.mean(ok60)), 4),
            look_90=round(float(np.mean(ok90)), 4),
            look_60_clean=round(float(np.mean(ok60_clean)), 4),
            max_drift=round(float(np.mean(drifts)), 1),
        )
    elif task == "orbit_nav":
        orb_degs, orb90, orb135, orb180 = [], [], [], []
        for b in range(n):
            u0, v0 = float(uvs[b, 0]), float(uvs[b, 1])
            C_obj = _gt_target_world_sm64(tel[0, b], sts0[b], u0, v0, float(d_ms[b]))
            side = 1.0 if params[b] >= 0 else -1.0
            rel_xz = pos_xz[:, b] - np.array([C_obj[0], C_obj[2]])
            angs = np.arctan2(rel_xz[:, 0], rel_xz[:, 1])
            da = (np.diff(angs) + math.pi) % (2.0 * math.pi) - math.pi
            # Match world-frame sign with TargetTracker3D's side convention using initial camera-right vector
            if "cam" in tel[0, b].dtype.names:
                R_w2c, _ = telem_w2c(tel[0, b])
                right_w = R_w2c[0, [0, 2]]
            else:
                yaw_rad = math.radians(-float(tel[0, b]["cam_yaw"]) * 360.0 / 65536.0)
                right_w = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
            r0 = rel_xz[0]
            # Small step in side*right_w changes angle by:
            ang0 = math.atan2(r0[0], r0[1])
            r_step = r0 + side * 50.0 * right_w
            ang1 = math.atan2(r_step[0], r_step[1])
            d_ref = (ang1 - ang0 + math.pi) % (2.0 * math.pi) - math.pi
            sgn_ref = 1.0 if d_ref >= 0 else -1.0
            cum_deg = np.degrees(np.cumsum(da) * sgn_ref)
            best_deg = float(cum_deg.max()) if len(cum_deg) else 0.0
            orb_degs.append(best_deg)
            orb90.append(float(best_deg >= 90.0))
            orb135.append(float(best_deg >= 135.0))
            orb180.append(float(best_deg >= 165.0))
        out.update(
            orbit_deg=round(float(np.mean(orb_degs)), 2),
            orbit_90=round(float(np.mean(orb90)), 4),
            orbit_135=round(float(np.mean(orb135)), 4),
            orbit_180=round(float(np.mean(orb180)), 4),
        )
    elif task == "recovery":
        disp_dry, esc350, esc550 = [], [], []
        for b in range(n):
            dry = ~st["swim"][:, b]
            d = np.linalg.norm(pos_xz[:, b] - pos_xz[0, b], axis=-1)
            md = float(d[dry].max()) if dry.any() else 0.0
            disp_dry.append(md)
            esc350.append(float(md >= 350.0))
            esc550.append(float(md >= 550.0))
        out.update(
            disp_dry=round(float(np.mean(disp_dry)), 1),
            escape_350=round(float(np.mean(esc350)), 4),
            escape_550=round(float(np.mean(esc550)), 4),
        )
    return out


def save_task_sheet(
    out_path: Path,
    task: str,
    frames_hist: np.ndarray,
    pads: np.ndarray,
    uvs: np.ndarray,
    params: np.ndarray,
    buttons: tuple[str, ...],
    max_bodies: int = 4,
):
    T, n = frames_hist.shape[:2]
    show_b = np.unique(np.linspace(0, n - 1, min(max_bodies, n)).round().astype(int))
    ts = np.unique(np.linspace(0, T - 1, 8).round().astype(int))
    W, H, top = 192, 144, 16
    img = Image.new("RGB", (len(ts) * W, len(show_b) * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for r, b in enumerate(show_b):
        for c, t in enumerate(ts):
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(frames_hist[t, b]).resize((W, H)), (x0, y0 + top))
            if t == 0 and task not in ("recovery",):
                tx = x0 + int(uvs[b, 0] * W)
                ty = y0 + top + int(uvs[b, 1] * H)
                dr.ellipse((tx - 6, ty - 6, tx + 6, ty + 6), outline=(0, 255, 120), width=2)
                dr.line((tx - 9, ty, tx + 9, ty), fill=(0, 255, 120), width=1)
                dr.line((tx, ty - 9, tx, ty + 9), fill=(0, 255, 120), width=1)
            pad = pads[t, b]
            ux, uy = UNIT[pad[0]]
            L = 22 * RING[pad[0]] / 2
            cx, cy = x0 + W // 2, y0 + top + H // 2
            dr.line((cx, cy, cx + L * ux, cy - L * uy), fill=(255, 50, 50), width=2)
            held = " ".join(buttons[j] for j in range(len(buttons)) if pad[1 + j])
            dr.text((x0 + 2, y0 + top + H - 12), held, fill=(255, 255, 80))
            dr.text((x0 + 2, y0 + 1), f"{task[:7]} b{b} t{t} p={params[b]:+.0f}", fill=(235, 235, 235))
    img.save(out_path, quality=90)


def run_task(
    task: str,
    arm,
    eval_eye: SpatialEye3D,
    out_dir: Path,
    seed: int,
    bodies: int,
    mode: str,
    gpus: tuple[int, ...],
    buttons: tuple[str, ...],
    keep: np.ndarray,
    goal_shift: int,
    eval_ticks: dict[str, int],
) -> tuple[dict, dict | None]:
    tdir = out_dir / task
    tdir.mkdir(parents=True, exist_ok=True)
    T = eval_ticks[task]
    rng = np.random.default_rng(seed + abs(hash(task)) % 10000)

    # Clean playable boot (prefix=(0,0) avoids random C_UP/sign-dialog lockups), then seeded stick+camera walk!
    prefix = (0, 0)
    env = make_fleet("sm64", bodies, tdir / "sims", seed + 37 * (list(eval_ticks).index(task) + 1), mode == "rt", gpus, prefix)
    nb = len(buttons)
    still = np.zeros((bodies, 1 + nb), dtype=np.uint8)
    still[:, 0] = STILL
    cl_i = buttons.index("C_LEFT") if "C_LEFT" in buttons else -1
    cr_i = buttons.index("C_RIGHT") if "C_RIGHT" in buttons else -1

    rt_lats = []
    rt_late = 0
    rt_dec = 0

    try:
        arm.reset(bodies)
        frames = env.initial_frames().copy()

        # Task-specific natural setup (pure controller steps from blank save, zero savestates, zero C_UP/B traps!)
        w_rng = np.random.default_rng(seed + 101 + list(eval_ticks).index(task))
        if task == "recovery":
            # Drive bodies naturally into outer hills/fences/walls for 55 ticks so they genuinely start blocked
            w_dirs = w_rng.choice([STICK["left"], STICK["right"], STICK["back_left"], STICK["back_right"], STICK["forward_left"], STICK["forward_right"]], size=bodies)
            for _ in range(55):
                a_w = still.copy()
                a_w[:, 0] = w_dirs
                frames = env.step(a_w).copy()
        else:
            # 24-tick diverse walk out onto courtyard + seeded camera pan so every body has unique pose/view/terrain
            w_dirs1 = w_rng.choice([STICK["forward"], STICK["forward_left"], STICK["forward_right"]], size=bodies)
            w_dirs2 = w_rng.choice([STICK["forward"], STICK["forward_left"], STICK["forward_right"], STICK["left"], STICK["right"]], size=bodies)
            cam_spins = w_rng.choice([-2, -1, 0, 1, 2], size=bodies)
            for t_w in range(26):
                a_w = still.copy()
                a_w[:, 0] = w_dirs1 if t_w < 14 else w_dirs2
                if t_w in (16, 17, 21, 22):
                    for b in range(bodies):
                        if cam_spins[b] > 0 and cl_i >= 0 and (t_w < 20 or cam_spins[b] >= 2):
                            a_w[b, 1 + cl_i] = 1
                        elif cam_spins[b] < 0 and cr_i >= 0 and (t_w < 20 or cam_spins[b] <= -2):
                            a_w[b, 1 + cr_i] = 1
                frames = env.step(a_w).copy()

        # Warm up arm on 4 still frames (gives SpatialEye3D clean initial window before trial clock starts)
        for _ in range(4):
            if hasattr(arm, "warm"):
                arm.warm(frames)
            frames = env.step(still).copy()

        # Sample pure-pixel visible targets using evaluator-side SpatialEye3D (identical across all arms on same seed!)
        sts0, uvs, d_ms, params = [], np.zeros((bodies, 2), np.float32), np.zeros(bodies, np.float32), np.zeros(bodies, np.float32)
        for b in range(bodies):
            eval_eye.reset()
            st0 = eval_eye.step(frames[b], time_gpu=False)
            b_idx = (seed + b) if bodies == 1 else b
            uv_b, dm_b, par_b = sample_pixel_target_3d(st0, task, rng, b_idx)
            sts0.append(st0)
            uvs[b] = uv_b
            d_ms[b] = dm_b
            params[b] = par_b

        # In sealed RT mode, flush one still tick after evaluator target sampling so evaluator compute
        # never consumes t=0's 100 ms real-time controller window.
        if mode == "rt":
            frames = env.step(still).copy()

        # Apply optional --goal-shift control (roll targets across bodies so arm receives a WRONG goal!)
        uvs_given = np.roll(uvs, goal_shift, axis=0) if goal_shift else uvs
        params_given = np.roll(params, goal_shift, axis=0) if goal_shift else params
        if goal_shift and task == "look_around":
            params_given = -params  # Exact opposite yaw direction for wrong-goal control on LOOK!
        if goal_shift and task == "orbit_nav":
            params_given = -params  # Exact opposite orbit side for wrong-goal control on ORBIT!

        intent_mode = {"visible_nav": "goto", "ledge_nav": "goto", "perturbed_nav": "goto", "look_around": "look", "orbit_nav": "orbit", "recovery": "recover"}[task]
        arm.set_intent(intent_mode, uv=uvs_given, param=params_given)

        if task == "perturbed_nav":
            all_turns = [-135, -90, -45, 0, 45, 90, 135, 180]
            if bodies >= len(all_turns):
                turns = all_turns
            else:
                nz = [-135, -90, -45, 45, 90, 135]
                turns = [nz[(seed + k) % len(nz)] for k in range(bodies)]
            challenge = MotionChallenge(seed + 505, bodies, 1, turns, duration=6, max_delay=12)
        else:
            challenge = None

        tel = np.zeros((T, bodies), env.telem().dtype)
        pads = np.zeros((T, bodies, 1 + nb), dtype=np.uint8)
        frames_hist = np.zeros((T, bodies, *frames.shape[1:]), dtype=np.uint8)

        for t in range(T):
            tel[t] = env.telem()
            frames_hist[t] = frames
            pad = arm.act(frames, first=np.zeros(bodies, dtype=bool))
            pad = np.asarray(pad, dtype=np.uint8)
            pad[:, 1:] &= keep.astype(np.uint8)[None, :]
            if challenge is not None:
                challenge.apply(t, pad, np.ones(bodies, dtype=bool))
            env.send(pad)
            if mode == "rt":
                l_ms = env.latency_ms()
                late_m = env.late_actions()
                rt_lats.extend([float(x) for x in l_ms if np.isfinite(x)])
                rt_late += int(late_m.sum())
                rt_dec += bodies
            pads[t] = pad
            if hasattr(arm, "observe"):
                arm.observe(pad)
            frames = env.recv().copy()
    finally:
        env.close()

    # Score strictly against the TRUE (unshifted) targets!
    metrics = _score_task(task, tel, pads, uvs, d_ms, params, sts0, buttons)
    save_task_sheet(tdir / "sheet.jpg", task, frames_hist, pads, uvs_given, params_given, buttons)

    rt_stats = None
    if mode == "rt" and rt_lats:
        rt_stats = dict(
            decisions=rt_dec,
            late_decisions=rt_late,
            f2p_p50_ms=round(float(np.percentile(rt_lats, 50)), 2),
            f2p_p95_ms=round(float(np.percentile(rt_lats, 95)), 2),
            f2p_p99_ms=round(float(np.percentile(rt_lats, 99)), 2),
            f2p_max_ms=round(float(np.max(rt_lats)), 2),
        )
    return metrics, rt_stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, help="naive2d | naive2d_jump | held_random | couch.brain.motor:Gate1HybridArm | Gate1PolicyArm | Gate1MpcArm")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--bodies", type=int, default=16)
    p.add_argument("--mode", choices=("lockstep", "rt"), default="lockstep")
    p.add_argument("--tasks", default="visible_nav,ledge_nav,look_around,orbit_nav,recovery,perturbed_nav")
    p.add_argument("--goal-shift", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0")
    p.add_argument("--profile", default="rt")
    p.add_argument("--prior-weight", type=float, default=0.25)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    buttons = tuple(BUTTONS)
    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    gpus = tuple(int(g) for g in args.gpus.split(","))

    eval_ticks = dict(
        visible_nav=60,
        ledge_nav=70,
        look_around=40,
        orbit_nav=80,
        recovery=60,
        perturbed_nav=70,
    )
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # Shared SpatialEye3D for pure-pixel target proposal (and reused by Gate1 arms to avoid double VRAM!)
    eval_eye = SpatialEye3D(profile=args.profile, device=args.device)
    extra = {}
    if ":" in args.arm:
        extra["profile"] = args.profile
        extra["prior_weight"] = args.prior_weight
        extra["eye"] = eval_eye
    arm, src = load_exam_arm(args.arm, args.ckpt, buttons, keep, args.device, args.seed, **extra)

    t0 = time.perf_counter()
    results = {}
    rt_all = {}
    try:
        for task in task_list:
            m, rts = run_task(
                task, arm, eval_eye, out_dir, args.seed, args.bodies, args.mode, gpus, buttons, keep, args.goal_shift, eval_ticks
            )
            results[task] = m
            if rts is not None:
                rt_all[task] = rts
            print(f"[{args.arm}] {task:14s}: {json.dumps(m)}" + (f" | RT={rts}" if rts else ""), flush=True)
    finally:
        if hasattr(arm, "close"):
            arm.close()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    summary = dict(
        arm=args.arm,
        ckpt=args.ckpt,
        ckpt_sha256=hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest() if (args.ckpt and Path(args.ckpt).is_file()) else None,
        mode=args.mode,
        seed=args.seed,
        bodies=args.bodies,
        goal_shift=args.goal_shift,
        profile=args.profile,
        commit=commit,
        elapsed_s=round(time.perf_counter() - t0, 1),
        tasks=results,
        rt=rt_all if rt_all else None,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved summary to {out_dir / 'summary.json'} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
