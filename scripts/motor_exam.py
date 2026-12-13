"""Subproblem A (Embodied 10 Hz Motor Competence) frozen evaluation harness.

Evaluates five universal short-horizon visual-motor skills from blank SM64 save:
  - visible_nav:   GOTO(u0, v0) arbitrary visible ground/obstacle spots
  - ledge_nav:     GOTO(u0, v0) visible elevated ledges/hills/steps (no jump hint!)
  - look_around:   LOOK(dir)    commanded left/right camera sweeps
  - orbit_nav:     ORBIT(u0, v0, side) circle left/right behind visible foreground objects
  - recovery:      RECOVER      escape from stuck/blocked/water traps
  - perturbed_nav: GOTO(u0, v0) under MotionChallenge delays & steering rotations

H1-H7 strict: telemetry is read ONLY for post-play scoring; never passed to any arm or target sampler.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.adapter.sm64_senses import BUTTONS, META_MASK
from couch.brain.motor.perception import locate_avatar_depth, sample_pixel_targets
from couch.brain.tri_eye import TriEye
from scripts.gate import EVAL, allowed_buttons, blocked, longest, make_fleet, state
from scripts.motion_challenge import MotionChallenge

STILL = STICK["center"]
OUTER_CELLS = np.array([c for c in range(CELLS) if stick_dir(c)[2] == 2], dtype=np.int64)
OUTER_UNIT = np.array([stick_dir(int(c))[:2] for c in OUTER_CELLS], dtype=np.float32)
UNIT = np.array([stick_dir(c)[:2] for c in range(CELLS)], dtype=np.float32)
RING = np.array([stick_dir(c)[2] for c in range(CELLS)], dtype=np.float32)
HFOV_RAD = 2.0 * math.atan(math.tan(math.radians(45.0) / 2.0) * (320.0 / 240.0))


def vec_to_outer_cell(vx: float, vy: float) -> int:
    n = math.hypot(vx, vy)
    if n < 1e-4:
        return STILL
    dots = OUTER_UNIT[:, 0] * (vx / n) + OUTER_UNIT[:, 1] * (vy / n)
    return int(OUTER_CELLS[int(np.argmax(dots))])


class Naive2DStick:
    """Naive 2D stick-pushing baseline: pushes stick straight toward initial (u0, v0) relative to screen center."""

    def __init__(self, ckpt=None, buttons=(), allowed=None, device=None, seed=0, jump=False):
        self.buttons = tuple(buttons)
        self.nb = len(buttons)
        self.jump = bool(jump)
        self.a_idx = self.buttons.index("A") if "A" in self.buttons else -1
        self.rng = np.random.default_rng(seed + 101)
        self.n = 1
        self.mode = "goto"
        self.uv = None
        self.param = None
        self.step_in_trial = None

    def reset(self, n):
        self.n = int(n)
        self.uv = np.full((n, 2), 0.5, dtype=np.float32)
        self.param = np.zeros(n, dtype=np.float32)
        self.step_in_trial = np.zeros(n, dtype=np.int64)

    def set_intent(self, mode, uv=None, param=None, goal_frame=None, mask=None):
        m = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self.mode = mode
        if uv is not None:
            self.uv[m] = np.asarray(uv, dtype=np.float32)[m]
        if param is not None:
            self.param[m] = np.asarray(param, dtype=np.float32)[m]
        self.step_in_trial[m] = 0

    def act(self, frames, first):
        pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pad[:, 0] = STILL
        for i in range(self.n):
            if self.mode in ("goto", "ledge"):
                # Naive 2D vector from nominal avatar feet (0.50, 0.68) to initial target (u0, v0)
                dx = float(self.uv[i, 0] - 0.50)
                dy = float(0.68 - self.uv[i, 1])  # screen-up = stick-forward (+y)
                pad[i, 0] = vec_to_outer_cell(dx, dy)
                if self.jump and self.a_idx >= 0:
                    # Naive periodic jump when aiming high or every 12 ticks
                    t = int(self.step_in_trial[i])
                    if (self.uv[i, 1] < 0.48 and (t % 10 in (2, 3, 4))) or (t % 16 in (8, 9)):
                        pad[i, 1 + self.a_idx] = 1
            elif self.mode == "orbit":
                # Naive 2D pushes straight at the object (or naive 90deg without tracking)
                dx = float(self.uv[i, 0] - 0.50)
                dy = float(0.68 - self.uv[i, 1])
                pad[i, 0] = vec_to_outer_cell(dx, dy)
            elif self.mode == "look":
                # Naive 2D stick-pushing tries pushing stick in look direction (doesn't know camera buttons)
                pad[i, 0] = STICK["right"] if self.param[i] >= 0 else STICK["left"]
            elif self.mode == "recover":
                # Naive reverse stick push
                pad[i, 0] = STICK["back"]
                if self.jump and self.a_idx >= 0 and int(self.step_in_trial[i]) % 8 < 2:
                    pad[i, 1 + self.a_idx] = 1
            else:
                pad[i, 0] = STICK["forward"]
            self.step_in_trial[i] += 1
        return pad


class Naive2DJump(Naive2DStick):
    def __init__(self, **kw):
        super().__init__(jump=True, **kw)


class HeldRandomArm:
    def __init__(self, ckpt=None, buttons=(), allowed=None, device=None, seed=0):
        self.buttons = tuple(buttons)
        self.nb = len(buttons)
        self.rng = np.random.default_rng(seed + 555)
        self.press = [self.buttons.index(b) for b in ("A", "C_LEFT", "C_RIGHT") if b in self.buttons]

    def reset(self, n):
        self.n = int(n)
        self.left = np.zeros(n, np.int64)
        self.pad = np.zeros((n, 1 + self.nb), np.uint8)
        self.pad[:, 0] = STILL

    def set_intent(self, mode, uv=None, param=None, goal_frame=None, mask=None):
        pass

    def act(self, frames, first):
        outer8 = (0, 2, 4, 10, 14, 20, 22, 24)
        for i in range(self.n):
            if self.left[i] <= 0 or first[i]:
                self.pad[i] = 0
                self.pad[i, 0] = int(self.rng.choice(outer8))
                if self.press and self.rng.random() < 0.25:
                    self.pad[i, 1 + int(self.rng.choice(self.press))] = 1
                self.left[i] = int(self.rng.integers(10, 24))
            self.left[i] -= 1
        return self.pad.copy()


def load_motor_arm(spec, ckpt, buttons, allowed, device, seed):
    builtin = {"naive2d": Naive2DStick, "naive2d_jump": Naive2DJump, "held_random": HeldRandomArm}
    if spec in builtin:
        return builtin[spec](ckpt=ckpt, buttons=buttons, allowed=allowed, device=device, seed=seed), __file__
    mod, name = spec.rsplit(":", 1)
    if mod.endswith(".py"):
        s = importlib.util.spec_from_file_location(Path(mod).stem, mod)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    else:
        m = importlib.import_module(mod)
    cls = getattr(m, name)
    return cls(ckpt=ckpt, buttons=buttons, allowed=allowed, device=device, seed=seed), m.__file__


def ray_point_3d(u: float, v: float, cam: np.ndarray, focus: np.ndarray, fov_deg: float = 45.0, w: int = 320, h: int = 240) -> np.ndarray:
    """Exact 3D unit ray direction from SM64 camera through image coordinates (u, v)."""
    fwd = focus - cam
    fwd = fwd / (np.linalg.norm(fwd) + 1e-8)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right = right / (np.linalg.norm(right) + 1e-8)
    up = np.cross(right, fwd)
    tan_y = math.tan(math.radians(fov_deg) / 2.0)
    tan_x = tan_y * (w / h)
    d = fwd + (2.0 * u - 1.0) * tan_x * right + (1.0 - 2.0 * v) * tan_y * up
    return d / (np.linalg.norm(d) + 1e-8)


def project_telem2(pt, cam, focus, fov_deg=45.0, w=320, h=240):
    fwd = focus - cam
    fwd = fwd / (np.linalg.norm(fwd) + 1e-8)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right = right / (np.linalg.norm(right) + 1e-8)
    up = np.cross(right, fwd)
    rel = pt - cam
    z = float(np.dot(rel, fwd))
    if z <= 1e-3:
        return None
    x = float(np.dot(rel, right))
    y = float(np.dot(rel, up))
    fy = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    fx = fy * (h / w)
    return 0.5 + 0.5 * (x / z) * fx, 0.5 - 0.5 * (y / z) * fy, z


def ray_world_dir(u: float, cam_yaw_i16: float) -> np.ndarray:
    """Horizontal world unit direction (dx, dz) of screen column u given SM64 cam_yaw."""
    cy = float(cam_yaw_i16) * (2.0 * math.pi / 65536.0)
    fwd = np.array([-math.sin(cy), -math.cos(cy)], dtype=np.float64)
    right = np.array([math.cos(cy), -math.sin(cy)], dtype=np.float64)
    ang = math.atan((2.0 * float(u) - 1.0) * math.tan(HFOV_RAD / 2.0))
    d = math.cos(ang) * fwd + math.sin(ang) * right
    return d / (np.linalg.norm(d) + 1e-8)


def unwrap_deg(deg_seq: np.ndarray) -> np.ndarray:
    rad = np.deg2rad(deg_seq)
    return np.rad2deg(np.unwrap(rad))


def make_start_walk(task: str, n: int, seed: int, buttons: tuple[str, ...]) -> np.ndarray:
    """Deterministic seeded Phase-A walk placing bodies across diverse Castle Grounds terrain (blank save)."""
    rng = np.random.default_rng([seed, hash(task) & 0xFFFFFFFF])
    nb = len(buttons)
    a_idx = buttons.index("A")
    cl_idx = buttons.index("C_LEFT")
    cr_idx = buttons.index("C_RIGHT")

    if task == "recovery":
        # Push bodies decisively into cliffs, castle walls, trees, fences, and moat water so they start genuinely trapped!
        T_walk = 95
        pads = np.zeros((T_walk, n, 1 + nb), dtype=np.uint8)
        pads[:, :, 0] = STILL
        dirs = np.array([0, 2, 4, 10, 14, 20, 22, 24], dtype=np.uint8)
        chosen = dirs[np.arange(n) % len(dirs)]
        rng.shuffle(chosen)
        for b in range(n):
            d1 = int(rng.choice([20, 22, 24, 10, 14, 2]))
            pads[:30, b, 0] = d1
            pads[30:, b, 0] = int(chosen[b])
        return pads

    # For visible_nav, ledge_nav, look_around, orbit_nav, perturbed_nav:
    # Fan bodies out over Castle Grounds (trees, sign, grass hills, bridge, castle ramp, terraces)
    T_walk = 72
    pads = np.zeros((T_walk, n, 1 + nb), dtype=np.uint8)
    pads[:, :, 0] = STILL
    fwd_fan = np.array([20, 21, 22, 23, 24, 10, 14, 15, 19], dtype=np.uint8)
    all_outer = np.array([0, 2, 4, 10, 14, 20, 22, 24], dtype=np.uint8)
    for b in range(n):
        dur = int(rng.integers(32, T_walk - 10))
        t = 0
        seg = 0
        while t < dur:
            ln = int(rng.integers(12, 24))
            st_cell = int(rng.choice(fwd_fan if seg == 0 else all_outer))
            pads[t:min(dur, t + ln), b, 0] = st_cell
            if seg >= 1 and rng.random() < 0.35:
                btn = cl_idx if rng.random() < 0.5 else cr_idx
                pads[t, b, 1 + btn] = 1
                if t + 1 < dur:
                    pads[t + 1, b, 1 + btn] = 1
            if rng.random() < 0.25 and t + 5 < dur:
                pads[t + 4:min(dur, t + 7), b, 1 + a_idx] = 1
            t += ln
            seg += 1
        pads[dur:, b, 0] = STILL
        pads[dur:, b, 1:] = 0
    return pads


def score_task(task: str, tel: np.ndarray, pads: np.ndarray, uv_true: np.ndarray, param_true: np.ndarray, has_cam: bool):
    """Telemetry-only evaluation scoring after play finishes."""
    T, n = tel.shape
    st = state("sm64", tel)
    pos_xz = st["pos"].astype(np.float64)  # (T, n, 2)
    y = st["up"]  # (T, n)
    act = tel["action"].astype(np.int64)
    mario = act != 0
    air = mario & ((act & 0x1C0) == 0x80)
    swim = mario & ((act & 0x1C0) == 0xC0)
    dry_ground = mario & (~air) & (~swim) & st["ctrl"]
    push, blk = blocked(pads, st["pos"], st["valid"], EVAL["sm64"]["blk"])
    blk_frac = blk.sum(0) / np.maximum(1, push.sum(0))
    max_stk = np.array([longest(blk[:, b]) for b in range(n)], dtype=np.float64)
    water_share = swim.mean(0)
    a_rate = (pads[:, :, 1] > 0).mean(0)

    p0_xz = pos_xz[0]  # (n, 2)
    y0 = y[0]
    cam_yaw_deg = tel["cam_yaw"].astype(np.float64) * 360.0 / 65536.0  # (T, n)

    per_b = dict(
        blocked_frac=blk_frac,
        max_stuck=max_stk,
        water_share=water_share,
        a_rate=a_rate,
    )

    if task in ("visible_nav", "perturbed_nav", "ledge_nav"):
        bearing_hit = np.zeros(n, dtype=np.float64)
        ray_hit_075 = np.zeros(n, dtype=np.float64)
        ray_hit_050 = np.zeros(n, dtype=np.float64)
        ray_hold_075 = np.zeros(n, dtype=np.float64)
        ray3d_hit_180 = np.zeros(n, dtype=np.float64)
        ray3d_hit_120 = np.zeros(n, dtype=np.float64)
        min_ray3d_dist = np.full(n, 2000.0, dtype=np.float64)
        min_uv_err = np.full(n, 1.0, dtype=np.float64)
        max_along = np.zeros(n, dtype=np.float64)
        dy_max_ground = np.zeros(n, dtype=np.float64)
        ledge_hit = np.zeros(n, dtype=np.float64)
        ledge_hit_tight = np.zeros(n, dtype=np.float64)

        for b in range(n):
            u0, v0 = float(uv_true[b, 0]), float(uv_true[b, 1])
            wdir = ray_world_dir(u0, tel[0, b]["cam_yaw"])
            if has_cam:
                cam0 = tel[0, b]["cam"].astype(np.float64)
                foc0 = tel[0, b]["focus"].astype(np.float64)
                rdir0 = ray_point_3d(u0, v0, cam0, foc0)
                p0_3d = np.array([tel[0, b]["x"], tel[0, b]["y"], tel[0, b]["z"]], dtype=np.float64)
                z0_along = float(np.dot(p0_3d - cam0, rdir0))
            else:
                cam0 = foc0 = rdir0 = None
                z0_along = 0.0

            best_uv = 1.0
            best_r3d = 2000.0
            best_along = 0.0
            best_dy = 0.0
            got_bearing = False
            got_ledge = False
            got_ledge_tight = False

            for t in range(4, T):
                if not mario[t, b]:
                    continue
                dp_xz = pos_xz[t, b] - p0_xz[b]
                dist_xz = float(np.linalg.norm(dp_xz))
                along = float(np.dot(dp_xz, wdir))
                if dry_ground[t, b]:
                    if along > best_along:
                        best_along = along
                    dy = float(y[t, b] - y0[b])
                    if dy > best_dy:
                        best_dy = dy
                    if dist_xz >= 300.0:
                        cos_a = along / max(dist_xz, 1e-6)
                        ang_err = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
                        if ang_err <= 22.0:
                            got_bearing = True
                        if dy >= 100.0 and ang_err <= 38.0:
                            got_ledge = True
                        if dy >= 150.0 and ang_err <= 30.0:
                            got_ledge_tight = True
                    if has_cam and dist_xz >= 220.0:
                        pt = np.array([tel[t, b]["x"], tel[t, b]["y"], tel[t, b]["z"]], dtype=np.float64)
                        pr = project_telem2(pt, cam0, foc0)
                        if pr is not None:
                            err = math.hypot(pr[0] - u0, pr[1] - v0)
                            if err < best_uv:
                                best_uv = err
                        rel_c = pt - cam0
                        along_r = float(np.dot(rel_c, rdir0))
                        if along_r > z0_along * 0.5:
                            perp = float(np.linalg.norm(rel_c - along_r * rdir0))
                            if perp < best_r3d:
                                best_r3d = perp
            bearing_hit[b] = float(got_bearing)
            min_uv_err[b] = best_uv
            min_ray3d_dist[b] = best_r3d
            ray3d_hit_180[b] = float(best_r3d <= 180.0 and water_share[b] < 0.05)
            ray3d_hit_120[b] = float(best_r3d <= 120.0 and water_share[b] < 0.05)
            ray_hit_075[b] = float(best_uv <= 0.075)
            ray_hit_050[b] = float(best_uv <= 0.050)
            ray_hold_075[b] = float(best_uv <= 0.075 and water_share[b] == 0.0 and blk_frac[b] < 0.20)
            max_along[b] = best_along
            dy_max_ground[b] = best_dy
            ledge_hit[b] = float(got_ledge)
            ledge_hit_tight[b] = float(got_ledge_tight)

        per_b.update(
            bearing_hit=bearing_hit,
            max_along=max_along,
            dy_max_ground=dy_max_ground,
            ledge_hit=ledge_hit,
            ledge_hit_tight=ledge_hit_tight,
        )
        if has_cam:
            per_b.update(
                ray3d_hit_180=ray3d_hit_180,
                ray3d_hit_120=ray3d_hit_120,
                min_ray3d_dist=min_ray3d_dist,
                ray_hit_075=ray_hit_075,
                ray_hit_050=ray_hit_050,
                ray_hold_075=ray_hold_075,
                min_uv_err=min_uv_err,
            )

    elif task == "look_around":
        # Remember SM64 sign convention verified empirically:
        #   LOOK(dir=+1, pan view RIGHT -> world shifts LEFT): cam_yaw DECREASES (negative delta)!
        #   LOOK(dir=-1, pan view LEFT  -> world shifts RIGHT): cam_yaw INCREASES (positive delta)!
        signed_pan = np.zeros(n, dtype=np.float64)
        look_60 = np.zeros(n, dtype=np.float64)
        look_90 = np.zeros(n, dtype=np.float64)
        look_60_clean = np.zeros(n, dtype=np.float64)
        drift = np.zeros(n, dtype=np.float64)
        for b in range(n):
            unw = unwrap_deg(cam_yaw_deg[:, b])
            # Signed view pan in commanded direction: pan_right = -(unw - unw[0])
            pan = -(unw - unw[0]) * float(param_true[b])
            signed_pan[b] = float(pan.max())
            d_end = float(np.linalg.norm(pos_xz[:, b] - p0_xz[b], axis=-1).max())
            drift[b] = d_end
            look_60[b] = float(signed_pan[b] >= 60.0 and water_share[b] == 0.0)
            look_90[b] = float(signed_pan[b] >= 90.0 and water_share[b] == 0.0)
            # Clean camera turn: rotated >=60 deg with minimal unwanted walking drift (<350 units)
            look_60_clean[b] = float(signed_pan[b] >= 60.0 and d_end < 350.0 and water_share[b] == 0.0)
        per_b.update(signed_pan_deg=signed_pan, look_60=look_60, look_90=look_90, look_60_clean=look_60_clean, max_drift=drift)

    elif task == "orbit_nav":
        # Anchor 3D pivot O at 550 units along the ray from Mario toward visible object (u0, v0).
        # Compute unwrapped signed angular sweep around O in commanded side:
        #   side = +1 (circle RIGHT around object -> counter-clockwise around O from top-down, since Mario starts at -dir and moves +right!)
        #   Wait: verify sign! Let fwd=(0,-1), right=(+1,0), O=(0,-550), M0=(0,0) -> vec(O->M0)=(0,+550).
        #   If Mario moves RIGHT to (+550,-550), vec(O->M)=(+550,0).
        #   Angle atan2(vx, vz): at M0 = 0 deg, at (+550,-550) = +90 deg, behind O at (0,-1100) = +180 deg!
        #   So increasing atan2(x-Ox, z-Oz) is EXACTLY circling RIGHT (+1)!
        orbit_deg = np.zeros(n, dtype=np.float64)
        orbit_90 = np.zeros(n, dtype=np.float64)
        orbit_135 = np.zeros(n, dtype=np.float64)
        for b in range(n):
            wdir = ray_world_dir(float(uv_true[b, 0]), tel[0, b]["cam_yaw"])
            pivot = p0_xz[b] + 550.0 * wdir
            rel = pos_xz[:, b] - pivot[None]  # (T, 2)
            rad = np.linalg.norm(rel, axis=-1)
            ang = unwrap_deg(np.degrees(np.arctan2(rel[:, 0], rel[:, 1])))
            signed_sweep = (ang - ang[0]) * float(param_true[b])
            # Count progress only on dry land within reasonable orbit range [120, 1500]
            valid_t = mario[:, b] & (~swim[:, b]) & (rad >= 120.0) & (rad <= 1500.0)
            best_sw = float(signed_sweep[valid_t].max()) if valid_t.any() else 0.0
            orbit_deg[b] = best_sw
            orbit_90[b] = float(best_sw >= 90.0 and water_share[b] < 0.15)
            orbit_135[b] = float(best_sw >= 135.0 and water_share[b] < 0.15)
        per_b.update(orbit_deg=orbit_deg, orbit_90=orbit_90, orbit_135=orbit_135)

    elif task == "recovery":
        disp_dry = np.zeros(n, dtype=np.float64)
        esc_250 = np.zeros(n, dtype=np.float64)
        esc_450 = np.zeros(n, dtype=np.float64)
        started_wet = swim[0].astype(np.float64)
        exited_water = np.zeros(n, dtype=np.float64)
        for b in range(n):
            d_all = np.linalg.norm(pos_xz[:, b] - p0_xz[b], axis=-1)
            dry_m = mario[:, b] & (~swim[:, b])
            best_d = float(d_all[dry_m].max()) if dry_m.any() else 0.0
            disp_dry[b] = best_d
            esc_250[b] = float(best_d >= 250.0)
            esc_450[b] = float(best_d >= 450.0)
            exited_water[b] = float(bool(swim[0, b]) and bool(dry_m[5:].any()))
        per_b.update(disp_dry=disp_dry, escape_250=esc_250, escape_450=esc_450, started_wet=started_wet, exited_water=exited_water)

    summary = {}
    for k, v in per_b.items():
        summary[k] = round(float(np.mean(v)), 4)
    return summary, {k: [round(float(x), 4) for x in v] for k, v in per_b.items()}


def save_contact_sheet(path: Path, frames_hist: np.ndarray, pads_hist: np.ndarray, tel: np.ndarray,
                       uv_true: np.ndarray, param_true: np.ndarray, task: str, buttons: tuple[str, ...], bodies_show: int = 8):
    """Save visual contact sheet (up to 8 bodies x 8 timestamps) with target reticle and stick overlay."""
    T, n = frames_hist.shape[:2]
    bs = np.linspace(0, n - 1, min(bodies_show, n)).round().astype(int)
    ts = np.unique(np.linspace(0, T - 1, 8).round().astype(int))
    W, H, top = 200, 150, 16
    img = Image.new("RGB", (len(ts) * W, len(bs) * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    has_cam = "cam" in tel.dtype.names
    for r, b in enumerate(bs):
        cam0 = tel[0, b]["cam"].astype(np.float64) if has_cam else None
        foc0 = tel[0, b]["focus"].astype(np.float64) if has_cam else None
        for c, t in enumerate(ts):
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(frames_hist[t, b]).resize((W, H)), (x0, y0 + top))
            # Draw initial target reticle on t=0
            if t == 0 and task in ("visible_nav", "ledge_nav", "orbit_nav", "perturbed_nav"):
                tx = x0 + int(float(uv_true[b, 0]) * W)
                ty = y0 + top + int(float(uv_true[b, 1]) * H)
                col = (255, 255, 0) if task == "ledge_nav" else ((0, 255, 255) if task == "orbit_nav" else (0, 255, 0))
                dr.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], outline=col, width=2)
                dr.line([(tx - 10, ty), (tx + 10, ty)], fill=col, width=1)
                dr.line([(tx, ty - 10), (tx, ty + 10)], fill=col, width=1)
            # Draw stick vector + pressed buttons
            pad = pads_hist[t, b]
            ux, uy = UNIT[int(pad[0])]
            L = 24.0 * float(RING[int(pad[0])]) / 2.0
            cx, cy = x0 + W // 2, y0 + top + H // 2
            dr.line([(cx, cy), (cx + L * ux, cy - L * uy)], fill=(255, 50, 50), width=2)
            held = " ".join(buttons[j] for j in range(len(buttons)) if pad[1 + j])
            dr.text((x0 + 3, y0 + top + H - 12), held, fill=(255, 255, 0))
            p_str = f" p={param_true[b]:+.0f}" if task in ("look_around", "orbit_nav") else ""
            dr.text((x0 + 2, y0 + 2), f"b{b} t{t} y={tel[t,b]['y']:.0f}{p_str}", fill=(230, 230, 230))
    img.save(path, quality=90)


def run_single(args, task: str, sampler_eye: TriEye):
    out = Path(args.out) / task
    out.mkdir(parents=True, exist_ok=True)
    n = args.bodies
    T_trial = {"visible_nav": 70, "perturbed_nav": 75, "ledge_nav": 80, "look_around": 35, "orbit_nav": 70, "recovery": 45}[task]
    keep = allowed_buttons("sm64", BUTTONS, "yaml", []) & (~META_MASK)
    arm, src = load_motor_arm(args.arm, args.ckpt, BUTTONS, keep, args.device, args.seed)
    arm.reset(n)

    walk_pads = make_start_walk(task, n, args.seed, BUTTONS)
    env = make_fleet("sm64", n, out / "sims", args.seed, args.mode == "rt", tuple(int(g) for g in args.gpus.split(",")), (15, 25))
    still = np.zeros((n, 1 + len(BUTTONS)), dtype=np.uint8)
    still[:, 0] = STILL

    challenge = None
    if task == "perturbed_nav":
        degs = [-135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0]
        challenge = MotionChallenge(args.seed + 77, n, 1, degs[:min(len(degs), n)], duration=8, max_delay=8)

    try:
        frames = env.initial_frames().copy()
        # Warm-up
        for _ in range(4):
            if hasattr(arm, "warm"):
                arm.warm(frames)
            frames = env.step(still).copy()

        # Execute deterministic Phase-A walk (identical across all arms on this seed!)
        for wt in range(len(walk_pads)):
            wp = walk_pads[wt].copy()
            wp[:, 1:] *= keep
            env.send(wp)
            if hasattr(arm, "observe"):
                arm.observe(wp)
            frames = env.recv().copy()

        # Sample visual target purely from pixels at t0 (ZERO telemetry!)
        rng_tgt = np.random.default_rng([args.seed, 999, hash(task) & 0xFFFFFFFF])
        st0 = sampler_eye.encode_static(frames)
        if task in ("visible_nav", "perturbed_nav"):
            uv_true, tgt_valid = sample_pixel_targets(st0["depth_raw"], st0["depth_hi"], "goto", rng_tgt)
            param_true = np.zeros(n, dtype=np.float32)
            intent_mode = "goto"
        elif task == "ledge_nav":
            uv_true, tgt_valid = sample_pixel_targets(st0["depth_raw"], st0["depth_hi"], "ledge", rng_tgt)
            param_true = np.zeros(n, dtype=np.float32)
            intent_mode = "goto"  # Unified GOTO! Zero jump hint!
        elif task == "orbit_nav":
            uv_true, tgt_valid = sample_pixel_targets(st0["depth_raw"], st0["depth_hi"], "orbit", rng_tgt)
            param_true = np.where(np.arange(n) % 2 == 0, 1.0, -1.0).astype(np.float32)
            intent_mode = "orbit"
        elif task == "look_around":
            uv_true = np.full((n, 2), 0.5, dtype=np.float32)
            tgt_valid = np.ones(n, dtype=bool)
            param_true = np.where(np.arange(n) % 2 == 0, 1.0, -1.0).astype(np.float32)
            intent_mode = "look"
        else:  # recovery
            uv_true = np.full((n, 2), 0.5, dtype=np.float32)
            tgt_valid = np.ones(n, dtype=bool)
            param_true = np.zeros(n, dtype=np.float32)
            intent_mode = "recover"

        # Apply control shift/flip if requested (for paired causal verification!)
        uv_given = np.roll(uv_true, args.goal_shift, axis=0) if args.goal_shift else uv_true.copy()
        param_given = -param_true if args.flip_param else param_true.copy()

        # Pass current frame + intent to arm (reset arm's trial state at t0!)
        arm.reset(n)
        if hasattr(arm, "set_intent"):
            arm.set_intent(intent_mode, uv=uv_given, param=param_given)

        tel = np.zeros((T_trial, n), env.telem().dtype)
        pads_rec = np.zeros((T_trial, n, 1 + len(BUTTONS)), dtype=np.uint8)
        frames_rec = np.zeros((T_trial, n, 240, 320, 3), dtype=np.uint8)
        lat = np.full((T_trial, n), np.nan, dtype=np.float32)
        late = np.zeros((T_trial, n), dtype=bool)
        sent = still.copy()

        t_loop = time.perf_counter()
        for t in range(T_trial):
            first = env.dones() | (t == 0)
            tel[t] = env.telem()
            frames_rec[t] = frames
            pad = arm.act(frames, first).astype(np.uint8)
            pad[:, 1:] *= keep
            if challenge is not None:
                challenge.apply(t, pad, np.ones(n, dtype=bool))
            env.send(pad)
            if args.mode == "rt":
                lat[t] = env.latency_ms()
                late[t] = env.late_actions()
            sent = np.where(late[t][:, None], sent, pad)
            pads_rec[t] = sent
            if hasattr(arm, "observe"):
                arm.observe(sent.copy())
            frames = env.recv().copy()
        loop_s = time.perf_counter() - t_loop
        rt_stats = env.deadline_stats() if args.mode == "rt" else None
    finally:
        env.close()
        if hasattr(arm, "close"):
            arm.close()

    has_cam = "cam" in tel.dtype.names
    summary, per_body = score_task(task, tel, pads_rec, uv_true, param_true, has_cam)
    ms = lat[np.isfinite(lat)]
    meta = dict(
        task=task,
        arm=args.arm,
        ckpt=args.ckpt,
        ckpt_sha256=hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest() if args.ckpt else None,
        mode=args.mode,
        seed=args.seed,
        bodies=n,
        ticks=T_trial,
        goal_shift=args.goal_shift,
        flip_param=args.flip_param,
        loop_s=round(loop_s, 2),
        frame_to_pad_ms={q: round(float(np.percentile(ms, p)), 2) for q, p in (("p50", 50), ("p95", 95), ("p99", 99))} if len(ms) else None,
        rt=rt_stats,
        tgt_valid_frac=round(float(tgt_valid.mean()), 4),
        summary=summary,
        per_body=per_body,
    )
    (out / "result.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.savez_compressed(out / "tape.npz", tel=tel, pad=pads_rec, uv_true=uv_true, uv_given=uv_given, param_true=param_true, lat=lat, late=late)
    save_contact_sheet(out / "sheet.jpg", frames_rec, pads_rec, tel, uv_true, param_true, task, BUTTONS)
    print(f"[{task:13s}] {args.arm:16s} shift={args.goal_shift} flip={int(args.flip_param)} | {json.dumps(summary)} | lat={meta['frame_to_pad_ms']}", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--tasks", default="visible_nav,ledge_nav,look_around,orbit_nav,recovery,perturbed_nav")
    p.add_argument("--out", required=True)
    p.add_argument("--bodies", type=int, default=16)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--mode", choices=("lockstep", "rt"), default="rt")
    p.add_argument("--goal-shift", type=int, default=0)
    p.add_argument("--flip-param", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    sampler_eye = TriEye(device=args.device, batch_size=args.bodies, use_vjepa=False, use_cudagraph=True)
    all_res = {}
    for task in tasks:
        all_res[task] = run_single(args, task, sampler_eye)["summary"]
    (out / "summary.json").write_text(json.dumps(dict(arm=args.arm, ckpt=args.ckpt, mode=args.mode, seed=args.seed, bodies=args.bodies, tasks=all_res), indent=2) + "\n")


if __name__ == "__main__":
    main()
