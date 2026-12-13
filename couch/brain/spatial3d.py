"""Gate 0 Pure-Pixel 3D Spatial Eye & Avatar-vs-Camera Motion Separator.

Bootstrapped strictly from open-weight real-world 3D foundation models (H2 compliant, zero human
gameplay data, zero telemetry inputs, same code for every 3D game/house/robot under H1/H6):
  - Depth Anything 3 (DA3-BASE / DA3-SMALL / DA3-LARGE): causal sliding-window 6-DoF camera pose
    (extrinsics, intrinsics) + multi-view consistent depth.
  - MoGe-2 (moge-2-vits-normal / moge-2-vitb-normal): single-frame metric 3D point cloud, neural
    3D surface normals, metric depth scale, and sky validity mask.

Recovers:
  1. Gravity-aligned metric 3D scene geometry: walkable ground, vertical walls, elevated ledges,
     cliff/drop-off edges, and passable doorways/archways.
  2. Metric-anchored 6-DoF camera motion across time (rotation + metric translation + optical
     gravity horizon).
  3. General 3rd-person avatar 3D motion separation (world translation, physically-continuous 3D
     jump arc height & dY, camera-invariant 3D wall blockage) that reduces algebraically to
     1st-person ego motion when no independent foreground avatar is present.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


PROFILES = {
    "fast": dict(
        da3_repo="depth-anything/DA3-SMALL",
        da3_window=4,
        da3_hw=(238, 322),
        moge_repo="microsoft/moge-2-vits-normal",
        moge_tokens=500,
    ),
    "rt": dict(
        da3_repo="depth-anything/DA3-BASE",
        da3_window=4,
        da3_hw=(238, 322),
        moge_repo="microsoft/moge-2-vits-normal",
        moge_tokens=1200,
    ),
    "hq": dict(
        da3_repo="depth-anything/DA3-LARGE",
        da3_window=2,
        da3_hw=(238, 322),
        moge_repo="microsoft/moge-2-vitb-normal",
        moge_tokens=1600,
    ),
}


@dataclass
class SpatialState3D:
    # Dense HxW pure-pixel 3D geometry maps (numpy float32 / bool)
    depth_m: np.ndarray            # (H, W) metric depth in meters (MoGe-2)
    points_grav: np.ndarray        # (H, W, 3) gravity-aligned metric 3D points (right, up, fwd) in meters
    normals_grav: np.ndarray       # (H, W, 3) gravity-aligned unit normals (+Y = straight up)
    valid_mask: np.ndarray         # (H, W) bool (False = sky/invalid)
    walkable_mask: np.ndarray      # (H, W) bool horizontal walkable ground
    wall_mask: np.ndarray          # (H, W) bool vertical walls/obstacles
    ledge_mask: np.ndarray         # (H, W) bool elevated walkable ledges above ego
    cliff_mask: np.ndarray         # (H, W) bool drop-off / depth-cliff edges bordering ground
    doorway_mask: np.ndarray       # (H, W) bool passable openings between flanking walls
    avatar_mask: np.ndarray        # (H, W) bool detected foreground 3rd-person avatar (all False in 1st-person)

    # Camera 6-DoF motion & pose (pure pixels, metric-anchored)
    vfov_deg: float                # estimated vertical FOV (degrees)
    metric_scale: float            # MoGe/DA3 scale factor converting DA3 window -> meters
    gravity_up_cam: np.ndarray     # (3,) unit gravity-up vector in OpenCV camera frame
    R_level: np.ndarray            # (3, 3) rotation OpenCV cam -> gravity-aligned (right, up, fwd)
    R_rel: np.ndarray              # (3, 3) OpenCV relative camera rotation R_t @ R_{t-1}^T
    cam_dyaw_deg: float            # signed camera yaw step (+ right, - left) in degrees
    cam_dpitch_deg: float          # signed camera pitch step (+ up, - down) in degrees
    cam_dtrans_grav: np.ndarray    # (3,) metric camera step (right, up, fwd) in prev gravity frame (m)
    cam_R_world: np.ndarray        # (3, 3) integrated world->cam rotation (world +Y = gravity up)
    cam_pos_world: np.ndarray      # (3,) integrated camera position in world meters (right, up, fwd)

    # General avatar-vs-camera separation (reduces to camera ego when has_avatar=False!)
    has_avatar: bool               # True if compact foreground 3rd-person avatar present
    is_first_person: bool          # True if no independent 3rd-person avatar (true 1st-person or camera-locked)
    avatar_uv: np.ndarray          # (2,) normalized (u, v) of avatar torso centroid ([0.5, 0.5] in 1st-person)
    avatar_feet_uv: np.ndarray     # (2,) normalized (u, v) of avatar feet ([0.5, 0.95] in 1st-person)
    avatar_pos_cam: np.ndarray     # (3,) metric 3D avatar position in OpenCV cam frame (zeros in 1st-person!)
    ego_dpos_grav: np.ndarray      # (3,) agent 3D world displacement (right, up, fwd) in meters! (camera-invariant!)
    ego_speed_xz: float            # horizontal 3D world speed ||ego_dpos_grav[x,z]|| in meters/step
    ego_dy_world: float            # vertical 3D world displacement ego_dpos_grav[y] in meters/step
    ego_height_above_ground: float # meters above local ground plane directly below avatar (0 in grounded 1st-person)
    ego_pos_world: np.ndarray      # (3,) integrated agent 3D world position in meters
    ego_airborne_prob: float       # smooth [0, 1] airborne/jump indicator from 3D height above ground
    wall_ahead_dist_m: float       # distance (m) to nearest wall straight ahead of ego (inf if clear)
    blocked_score: float           # camera-invariant [0, 1] blockage score (1 = stopped / blocked in 3D world)

    # Compact downsampled 3D spatial grid (15x20) ready for fast 10 Hz neural MotorBrain!
    grid_15x20: np.ndarray         # (12, 15, 20) float32 dense 3D spatial channels
    step_ms: float                 # GPU compute time for this step (ms)


def _rel_yaw_pitch_deg(R_rel: np.ndarray) -> tuple[float, float]:
    f1 = R_rel[2, :]  # cam1 forward axis in cam0 OpenCV frame (x_right, y_down, z_fwd)
    yaw = float(np.degrees(np.arctan2(f1[0], f1[2])))
    pitch = float(np.degrees(np.arcsin(np.clip(-f1[1], -1.0, 1.0))))
    return yaw, pitch


def _gravity_level_matrix(up_cam: np.ndarray) -> np.ndarray:
    """Build 3x3 rotation OpenCV cam -> gravity-aligned (X_right, Y_up, Z_fwd)."""
    up = up_cam / max(float(np.linalg.norm(up_cam)), 1e-6)
    z_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd = z_cam - float(np.dot(z_cam, up)) * up
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-4:
        alt = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        fwd = alt - float(np.dot(alt, up)) * up
        fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    else:
        fwd /= fn
    right = np.cross(fwd, up)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    fwd = np.cross(up, right)
    return np.stack([right, up, fwd], axis=0)


def _estimate_gravity_up_cam(normal_cam: np.ndarray, valid_mask: np.ndarray) -> tuple[Optional[np.ndarray], float]:
    """Pure-pixel gravity-up estimator from horizontal ground normals via 2-step IRLS."""
    H = normal_cam.shape[0]
    sub_n = normal_cam[int(H * 0.30) :: 2, ::2]
    sub_m = valid_mask[int(H * 0.30) :: 2, ::2]
    pts = sub_n[sub_m]
    if len(pts) < 40:
        return None, 0.0
    cand = pts[pts[:, 1] < -0.55]
    if len(cand) < 25:
        return None, 0.0
    mu = cand.mean(axis=0)
    mn = float(np.linalg.norm(mu))
    if mn < 0.2:
        return None, 0.0
    mu = mu / mn
    for _ in range(2):
        dots = cand @ mu
        w = np.clip((dots - 0.80) / 0.20, 0.0, 1.0) ** 2
        if w.sum() < 15.0:
            break
        mu_new = (cand * w[:, None]).sum(axis=0)
        n2 = float(np.linalg.norm(mu_new))
        if n2 > 1e-4:
            mu = mu_new / n2
    conf = float(np.clip(len(cand) / 400.0, 0.0, 1.0))
    return mu.astype(np.float64), conf


def _unproject_uv_depth(u_norm: float, v_norm: float, z_m: float, K_norm: np.ndarray) -> np.ndarray:
    """Unproject normalized (u, v) in [0,1] with normalized intrinsics K_norm and metric depth z_m."""
    fx, fy = max(float(K_norm[0, 0]), 1e-4), max(float(K_norm[1, 1]), 1e-4)
    cx, cy = float(K_norm[0, 2]), float(K_norm[1, 2])
    x = (u_norm - cx) * z_m / fx
    y = (v_norm - cy) * z_m / fy
    return np.array([x, y, z_m], dtype=np.float64)


def _extract_components(
    cand: np.ndarray,
    log_d: np.ndarray,
    d_s: np.ndarray,
    min_px: int,
    max_dlog: float = 0.14,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast C-level depth-edge-split connected components (< 0.3 ms via scipy.ndimage.label)."""
    if not cand.any():
        return []
    # Split components across sharp 3D depth edges (relaxed for close < 3.5m foreground bodies)
    thr = np.where(d_s < 3.5, 0.28, max_dlog).astype(np.float32)
    dx = np.abs(np.diff(log_d, axis=1, prepend=log_d[:, :1]))
    dy = np.abs(np.diff(log_d, axis=0, prepend=log_d[:1, :]))
    edge = (dx > thr) | (dy > thr)
    split_cand = cand & (~edge)
    lbl, n_comp = ndimage.label(split_cand)
    if n_comp == 0:
        lbl, n_comp = ndimage.label(cand)
    if n_comp == 0:
        return []
    counts = np.bincount(lbl.ravel())
    keep_ids = np.nonzero(counts[1:] >= min_px)[0] + 1
    if len(keep_ids) == 0:
        return []
    ys_all, xs_all = np.nonzero(lbl > 0)
    l_all = lbl[ys_all, xs_all]
    order = np.argsort(l_all, kind="mergesort")
    ys_s, xs_s, ls_s = ys_all[order], xs_all[order], l_all[order]
    uniq, starts, lens = np.unique(ls_s, return_index=True, return_counts=True)
    comps = []
    for u, st, ln in zip(uniq.tolist(), starts.tolist(), lens.tolist()):
        if ln >= min_px:
            comps.append((ys_s[st : st + ln].astype(np.int32), xs_s[st : st + ln].astype(np.int32)))
    return comps


def _detect_avatar_3d(
    depth_m: np.ndarray,
    points_cam: np.ndarray,
    points_grav: np.ndarray,
    normals_grav: np.ndarray,
    valid_mask: np.ndarray,
    K_norm: np.ndarray,
    R_level: np.ndarray,
    pred_uv: Optional[np.ndarray] = None,
    pred_z_m: Optional[float] = None,
    body_h_m: Optional[float] = None,
    body_w_px: Optional[float] = None,
    had_avatar: bool = False,
    prev_cam_attached: bool = False,
) -> dict:
    """General 3D foreground avatar detector & leg-contact segmenter (zero color/game rules).

    Key geometric principles (universal across SM64, Elden Ring, GTA, and 1st-person houses/robots):
      1. Compact two-sided horizontal depth protrusion + isolated vertical-normal-on-ground cue
         at 120x160 resolution cleanly isolates foreground bodies while rejecting wide walls,
         fences, and empty flat floors.
      2. Depth-edge-aware connected components prevent merging an airborne avatar with a touching
         background tree/building in 2D.
      3. Downward depth-consistent extension from torso to ground contact recovers true feet and
         detects bottom-clipped camera-attached 1st-person modes (e.g. C_UP).
      4. Ground-contact & physical depth continuity prevent monocular depth teleportation when an
         avatar jumps into mid-air against the sky/far wall, recovering exact 3D jump arcs.
    """
    H, W = depth_m.shape
    h, w = H // 2, W // 2
    d_s = depth_m[::2, ::2]
    log_d = np.log(np.maximum(d_s, 0.2))
    p_c = points_cam[::2, ::2]
    n_up = normals_grav[::2, ::2, 1]
    mk = valid_mask[::2, ::2]

    inv_d = np.where(mk, 1.0 / np.maximum(d_s, 0.2), 0.0)

    # Compact two-sided horizontal flanking offsets (5%..14% image width -> avoids hitting distant walls/trees!)
    pad_w = 24
    inv_pad = np.pad(inv_d, ((0, 0), (pad_w, pad_w)), mode="edge")
    offs = (8, 12, 16, 22)
    bg_left = np.median(np.stack([inv_pad[:, pad_w - o : pad_w - o + w] for o in offs], axis=0), axis=0)
    bg_right = np.median(np.stack([inv_pad[:, pad_w + o : pad_w + o + w] for o in offs], axis=0), axis=0)
    bg_close = np.maximum(bg_left, bg_right)
    bg_far = np.minimum(bg_left, bg_right)

    rel_prot = (inv_d - bg_close) / np.maximum(inv_d, 1e-4)
    one_side_prot = (inv_d - bg_far) / np.maximum(inv_d, 1e-4)

    # Isolated vertical-normal-on-flat-ground cue: non-ground pixel flanked on BOTH sides by flat walkable ground!
    # Cleanly catches an avatar standing on a hill or near a fence even when depth protrusion is small,
    # while staying identically False on flat floors, wide walls, and empty 1st-person rooms!
    gnd_s = (mk & (n_up > 0.76)).astype(np.float32)
    gnd_pad = np.pad(gnd_s, ((0, 0), (pad_w, pad_w)), mode="edge")
    gnd_left = np.mean(np.stack([gnd_pad[:, pad_w - o : pad_w - o + w] for o in (9, 13, 17)], axis=0), axis=0)
    gnd_right = np.mean(np.stack([gnd_pad[:, pad_w + o : pad_w + o + w] for o in (9, 13, 17)], axis=0), axis=0)
    on_ground_island = (n_up < 0.62) & (gnd_left > 0.65) & (gnd_right > 0.65)

    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    # Allow high jump peaks up to Y=0.05 in the central band (excluding top-left/top-right HUD corners!)
    in_frustum = (Y >= 0.05) & (Y <= 0.98) & (X >= 0.16) & (X <= 0.84) & ~((Y < 0.14) & ((X < 0.28) | (X > 0.72)))

    # Camera-attached / over-the-shoulder 1st-person guard (e.g. SM64 C_UP):
    # Check lower-center frustum box (u in [0.30,0.70], v in [0.68,0.98]): in 3rd-person this is flat
    # walkable ground (n_up > 0.72), whereas an over-the-shoulder close-up fills it with a close
    # non-ground solid touching the bottom edge!
    bot_box = (Y >= 0.68) & (Y <= 0.98) & (X >= 0.30) & (X <= 0.70)
    bot_solid = mk & bot_box & (n_up < 0.62) & (d_s < 5.5)
    bot_edge_solid = mk & (Y >= 0.91) & (X >= 0.32) & (X <= 0.68) & (n_up < 0.62) & (d_s < 5.5)
    if (bot_solid.sum() / max(float(bot_box.sum()), 1.0)) > 0.30 and bot_edge_solid.sum() >= 12:
        # Full bottom-center camera-attached foreground -> clean 1st-person mode!
        m_ca = F.interpolate(
            torch.from_numpy((mk & (Y >= 0.35) & (X >= 0.20) & (X <= 0.80) & (n_up < 0.65) & (d_s < 5.5)).astype(np.float32))[None, None],
            size=(H, W), mode="nearest",
        )[0, 0].numpy() > 0.5
        return dict(
            has_avatar=False,
            is_first_person=True,
            is_camera_attached=True,
            mask_full=m_ca,
        )

    # Primary candidates: two-sided depth protrusion OR compact vertical body surrounded by flat ground
    cand = mk & in_frustum & ((rel_prot > 0.11) | on_ground_island) & (n_up < 0.76) & (d_s > 0.35) & (d_s < 45.0)

    # Local tracking assist strictly inside tight cone around predicted pred_uv when already locked
    if had_avatar and pred_uv is not None:
        near_prev = ((X - pred_uv[0]) ** 2 / (0.11 ** 2) + (Y - pred_uv[1]) ** 2 / (0.34 ** 2)) <= 1.0
        d_near = (np.abs(d_s - pred_z_m) < max(0.35 * pred_z_m, 1.8)) if (pred_z_m is not None) else False
        cand = cand | (mk & in_frustum & near_prev & ((one_side_prot > 0.14) | d_near) & (n_up < 0.66) & (d_s > 0.4) & (d_s < 45.0))

    comps = _extract_components(cand, log_d, d_s, min_px=16, max_dlog=0.14)
    if not comps:
        return dict(has_avatar=False, is_first_person=True, mask_full=np.zeros((H, W), dtype=bool))

    best_score = -1.0
    best_data = None
    for cy_arr, cx_arr in comps:
        u_med = float(np.median(cx_arr) + 0.5) / w
        v_med = float(np.median(cy_arr) + 0.5) / h
        px_w = float(cx_arr.max() - cx_arr.min() + 1) / w
        px_h = float(cy_arr.max() - cy_arr.min() + 1) / h
        px_frac = len(cy_arr) / float(h * w)

        # Reject wide horizontal slabs (walls/fences) unless bottom-center close-up camera-locked shoulders
        if px_w > 0.48 or px_h < 0.035:
            continue
        pts_c = p_c[cy_arr, cx_arr]
        d_med = float(np.median(pts_c[:, 2]))
        d_eff = min(d_med, pred_z_m * 1.4) if (pred_z_m is not None and pred_z_m > 0.5) else d_med
        width_m = px_w * d_eff / max(float(K_norm[0, 0]), 0.3)
        if width_m > 3.2 and px_frac < 0.055:
            continue

        prot_med = float(np.median(np.maximum(rel_prot[cy_arr, cx_arr], 0.0)))
        isl_frac = float(on_ground_island[cy_arr, cx_arr].mean())
        cue = max(prot_med, 0.45 * isl_frac)

        center_prior = float(np.exp(-((u_med - 0.50) / 0.24) ** 2 - ((v_med - 0.52) / 0.44) ** 2))

        if had_avatar and pred_uv is not None:
            du = abs(u_med - float(pred_uv[0]))
            dv = abs(v_med - float(pred_uv[1]))
            # Wide vertical gate (0.42) so sudden jump takeoff/landing is never penalized; tight lateral gate (0.13)
            temp_prior = 0.08 + 0.92 * float(np.exp(-(du / 0.13) ** 2 - (dv / 0.42) ** 2))
        else:
            temp_prior = 1.0

        # Compact avatar size prior (does NOT favor giant trees over compact avatar)
        if px_frac <= 0.030:
            size_prior = float(np.clip(px_frac / 0.0035, 0.35, 1.0))
        else:
            size_prior = 0.85 if v_med > 0.62 else 0.40

        score = (0.14 + cue) * center_prior * temp_prior * size_prior
        if score > best_score:
            best_score = score
            best_data = (cy_arr, cx_arr, d_med, u_med, v_med, px_frac)

    if best_data is None or best_score < 0.09:
        return dict(has_avatar=False, is_first_person=True, mask_full=np.zeros((H, W), dtype=bool))

    cy_arr, cx_arr, d_med, u_med, v_med, px_frac = best_data

    # Anti-merge crop: if already locked on a compact 3rd-person avatar and a background tree/wall
    # touched the silhouette at identical depth (making px_w suddenly > 2.2x tracked width), keep the
    # sub-region tightly around pred_uv!
    px_w_cur = float(cx_arr.max() - cx_arr.min() + 1) / w
    if (
        had_avatar
        and not prev_cam_attached
        and pred_uv is not None
        and body_w_px is not None
        and px_w_cur > max(2.2 * body_w_px, 0.16)
        and v_med < 0.65
    ):
        u_pts = (cx_arr + 0.5) / w
        v_pts = (cy_arr + 0.5) / h
        keep = (np.abs(u_pts - float(pred_uv[0])) <= max(1.3 * body_w_px, 0.08)) & (
            np.abs(v_pts - float(pred_uv[1])) <= 0.24
        )
        if keep.sum() >= 14:
            cy_arr, cx_arr = cy_arr[keep], cx_arr[keep]
            d_med = float(np.median(d_s[cy_arr, cx_arr]))
            u_med = float(np.median(cx_arr) + 0.5) / w
            v_med = float(np.median(cy_arr) + 0.5) / h

    # --- Downward Leg/Body Extension to True Ground or Bottom-Border Contact! ---
    x_lo_s = max(0, int(np.percentile(cx_arr, 10)) - 2)
    x_hi_s = min(w, int(np.percentile(cx_arr, 90)) + 3)
    y_mid_s = int(np.percentile(cy_arr, 50))
    y_bot_s = int(cy_arr.max())
    blob_h_s = max(8, int(cy_arr.max() - cy_arr.min() + 1))
    max_ext_y = min(h, y_bot_s + max(blob_h_s, 14))

    mask_s = np.zeros((h, w), dtype=bool)
    mask_s[cy_arr, cx_arr] = True
    gap_rows = 0
    for row in range(y_mid_s, max_ext_y):
        if row <= y_bot_s and mask_s[row, x_lo_s:x_hi_s].any():
            gap_rows = 0
            continue
        row_d = d_s[row, x_lo_s:x_hi_s]
        row_nu = n_up[row, x_lo_s:x_hi_s]
        row_mk = mk[row, x_lo_s:x_hi_s]
        match = row_mk & (np.abs(row_d - d_med) < max(0.32 * d_med, 0.70)) & (row_nu < 0.68)
        if match.sum() >= 2:
            mask_s[row, x_lo_s:x_hi_s] |= match
            gap_rows = 0
        else:
            gap_rows += 1
            if gap_rows >= 3:
                break

    ey, ex = np.nonzero(mask_s)
    v_max_ext = float(ey.max() + 1) / h
    v_min_ext = float(ey.min()) / h
    v_med_ext = float(np.median(ey) + 0.5) / h
    px_frac_ext = len(ey) / float(h * w)
    h_px_norm = max(v_max_ext - v_min_ext, 0.04)
    w_px_norm = float(ex.max() - ex.min() + 1) / w

    # Detect camera-locked / over-the-shoulder 1st-person mode (like SM64 C_UP):
    # Large close foreground silhouette filling the lower screen (normal 3rd-person avatar is 0.5%..2.5%!)
    touches_bottom = v_max_ext >= 0.88
    is_camera_attached = (
        (touches_bottom and px_frac_ext >= 0.038)
        or (v_med_ext >= 0.58 and d_med < 2.6 and px_frac_ext >= 0.038)
        or (prev_cam_attached and v_med_ext >= 0.55 and px_frac_ext >= 0.028)
    )

    # Upsample extended mask cleanly to full HxW
    mask_up = (
        F.interpolate(
            torch.from_numpy(mask_s.astype(np.float32))[None, None], size=(H, W), mode="bilinear", align_corners=False
        )[0, 0].numpy()
        > 0.40
    )
    mask_full = mask_up & valid_mask
    if mask_full.sum() < 40:
        mask_full = mask_up

    fy_all, fx_all = np.nonzero(mask_full)
    # Feet: bottom 12% of extended silhouette
    v_cut = np.percentile(fy_all, 88)
    feet_sel = fy_all >= v_cut
    feet_u = float(np.median(fx_all[feet_sel])) / W
    feet_v = float(np.median(fy_all[feet_sel])) / H
    # Torso: middle 20..65% of extended silhouette (stable vertical center)
    v_lo, v_hi = np.percentile(fy_all, 18), np.percentile(fy_all, 68)
    torso_sel = (fy_all >= v_lo) & (fy_all <= v_hi)
    if torso_sel.sum() < 20:
        torso_sel = np.ones_like(fy_all, dtype=bool)
    torso_u = float(np.median(fx_all[torso_sel])) / W
    torso_v = float(np.median(fy_all[torso_sel])) / H

    d_torso_meas = float(np.median(depth_m[fy_all[torso_sel], fx_all[torso_sel]]))

    # --- Ground Contact Check + Physically-Continuous 3D Depth (Fixes Mid-Air Depth Teleport!) ---
    # Sample walkable ground directly below feet (in full HxW)
    u_px = int(np.clip(round(feet_u * W), 0, W - 1))
    v_px = int(np.clip(round(feet_v * H), 0, H - 1))

    # Immediate foot-contact patch: 2..14 px directly below feet
    y_c0, y_c1 = min(H - 1, v_px + 2), min(H, v_px + 16)
    x_c0, x_c1 = max(0, u_px - 16), min(W, u_px + 17)
    foot_patch_walk = (
        (normals_grav[y_c0:y_c1, x_c0:x_c1, 1] > 0.70)
        & valid_mask[y_c0:y_c1, x_c0:x_c1]
        & (~mask_full[y_c0:y_c1, x_c0:x_c1])
    )
    if foot_patch_walk.sum() >= 10:
        d_below_feet = float(np.median(depth_m[y_c0:y_c1, x_c0:x_c1][foot_patch_walk]))
        # Grounded if floor right below feet matches measured body depth (within 32%)
        # AND hasn't jumped unphysically far compared to pred_z_m!
        depth_matches_floor = abs(d_below_feet - d_torso_meas) < max(0.32 * d_below_feet, 1.3)
        not_teleported = (pred_z_m is None) or (d_torso_meas < 1.45 * pred_z_m)
        is_grounded_contact = depth_matches_floor and not_teleported
    else:
        d_below_feet = float("inf")
        is_grounded_contact = False

    # Choose physically-continuous metric depth z_eff:
    # - When grounded: trust MoGe-2 depth directly (mildly anchored to floor depth)
    # - When airborne / mid-air: monocular depth loses ground contact and pulls toward background sky/wall!
    #   Use continuous DA3-propagated pred_z_m blended with invariant-body-height size depth!
    z_size = (body_h_m * float(K_norm[1, 1]) / h_px_norm) if (body_h_m is not None and h_px_norm > 0.05) else None
    if is_grounded_contact:
        z_eff = d_torso_meas
    elif pred_z_m is not None and pred_z_m > 0.8:
        # Clamp wild upward monocular jumps (airborne avatar against far castle/sky!)
        if d_torso_meas > 1.30 * pred_z_m or not np.isfinite(d_below_feet):
            z_eff = (0.70 * pred_z_m + 0.30 * float(np.clip(z_size, 0.7 * pred_z_m, 1.3 * pred_z_m))) if z_size else pred_z_m
        else:
            z_eff = 0.55 * d_torso_meas + 0.45 * pred_z_m
    else:
        z_eff = d_torso_meas

    # Reconstruct 3D torso & feet points using continuous depth z_eff!
    pos_cam = _unproject_uv_depth(torso_u, torso_v, z_eff, K_norm)
    feet_cam = _unproject_uv_depth(feet_u, feet_v, z_eff, K_norm)
    feet_pos_grav = R_level @ feet_cam

    # Estimate local ground plane Y directly beneath avatar at horizontal depth Z ≈ feet_pos_grav[2]!
    # Search the FULL vertical column below feet (down to bottom of frame!) for walkable ground at matching Z_grav!
    av_z_grav = float(feet_pos_grav[2])
    gx0, gx1 = max(0, u_px - 44), min(W, u_px + 45)
    gy0 = max(0, v_px - 4)
    col_walk = (normals_grav[gy0:H, gx0:gx1, 1] > 0.72) & valid_mask[gy0:H, gx0:gx1] & (~mask_full[gy0:H, gx0:gx1])
    col_pg = points_grav[gy0:H, gx0:gx1]
    near_gnd = col_walk & (np.abs(col_pg[..., 2] - av_z_grav) < max(2.2, 0.32 * abs(av_z_grav)))
    if near_gnd.sum() >= 15:
        y_ground_below = float(np.median(col_pg[near_gnd, 1]))
    elif col_walk.sum() >= 15:
        w_pts = col_pg[col_walk]
        idx_c = np.argsort(np.abs(w_pts[:, 2] - av_z_grav))[:40]
        y_ground_below = float(np.median(w_pts[idx_c, 1]))
    else:
        # High-jump camera looking up at sky: fall back to any walkable ground visible in frame
        any_walk = (normals_grav[..., 1] > 0.72) & valid_mask & (~mask_full)
        if any_walk.sum() >= 30:
            w_pts = points_grav[any_walk]
            idx_c = np.argsort(np.abs(w_pts[:, 2] - av_z_grav))[:50]
            y_ground_below = float(np.median(w_pts[idx_c, 1]))
        else:
            y_ground_below = -1.5 if not is_grounded_contact else float(feet_pos_grav[1])

    height_above_ground = float(max(0.0, feet_pos_grav[1] - y_ground_below))
    # Estimate physical body height on grounded frames (for invariant scale during jumps)
    est_body_h_m = float(h_px_norm * z_eff / max(float(K_norm[1, 1]), 0.3)) if is_grounded_contact else None

    return dict(
        has_avatar=not is_camera_attached,
        is_first_person=bool(is_camera_attached),
        mask_full=mask_full,
        torso_uv=np.array([torso_u, torso_v], dtype=np.float32),
        feet_uv=np.array([feet_u, feet_v], dtype=np.float32),
        pos_cam=pos_cam,
        feet_pos_grav=feet_pos_grav,
        y_ground_below=y_ground_below,
        height_above_ground=height_above_ground,
        depth_med=float(z_eff),
        depth_meas=d_torso_meas,
        is_grounded_contact=bool(is_grounded_contact),
        est_body_h_m=est_body_h_m,
        w_px_norm=float(w_px_norm),
        is_camera_attached=bool(is_camera_attached),
    )


def _classify_scene_3d(
    depth_m: np.ndarray,
    points_grav: np.ndarray,
    normals_grav: np.ndarray,
    valid_mask: np.ndarray,
    avatar_mask: np.ndarray,
    y_ego_ground: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Universal 3D geometry classification: walkable, wall, ledge, cliff edge, doorway opening."""
    H, W = depth_m.shape
    n_up = normals_grav[..., 1]
    env = valid_mask & (~avatar_mask)

    walkable = env & (n_up > 0.72)
    wall = env & (np.abs(n_up) < 0.48)
    ledge = walkable & (points_grav[..., 1] > (y_ego_ground + 0.35))

    log_d = np.log(np.maximum(depth_m, 0.2))
    gx = np.abs(np.diff(log_d, axis=1, prepend=log_d[:, :1]))
    gy = np.abs(np.diff(log_d, axis=0, prepend=log_d[:1, :]))
    grad_d = gx + gy
    dy_far = np.zeros_like(depth_m)
    dy_far[3:, :] = points_grav[:-3, :, 1] - points_grav[3:, :, 1]
    w_t = torch.from_numpy(walkable.astype(np.float32))[None, None]
    near_walk = F.max_pool2d(w_t, kernel_size=9, stride=1, padding=4)[0, 0].numpy() > 0.5
    cliff = env & near_walk & ((grad_d > 0.14) | (dy_far < -0.55))

    w_s = walkable[2::4, 2::4]
    wl_s = wall[2::4, 2::4]
    d_s = depth_m[2::4, 2::4]
    has_left_wall = np.zeros_like(w_s)
    has_right_wall = np.zeros_like(w_s)
    for shift in range(4, 26, 2):
        wl_l = np.zeros_like(wl_s)
        d_l = np.zeros_like(d_s)
        wl_l[:, shift:] = wl_s[:, :-shift]
        d_l[:, shift:] = d_s[:, :-shift]
        has_left_wall |= wl_l & (np.abs(d_l - d_s) < np.maximum(2.5, 0.4 * d_s))
        wl_r = np.zeros_like(wl_s)
        d_r = np.zeros_like(d_s)
        wl_r[:, :-shift] = wl_s[:, shift:]
        d_r[:, :-shift] = d_s[:, shift:]
        has_right_wall |= wl_r & (np.abs(d_r - d_s) < np.maximum(2.5, 0.4 * d_s))
    door_s = (w_s & has_left_wall & has_right_wall).astype(np.float32)
    doorway = (
        F.interpolate(torch.from_numpy(door_s)[None, None], size=(H, W), mode="nearest")[0, 0].numpy() > 0.5
    ) & walkable

    return walkable, wall, ledge, cliff, doorway


class SpatialEye3D:
    """Real-time pure-pixel 3D spatial eye combining DA3 (6-DoF pose) + MoGe-2 (metric 3D + normals)."""

    def __init__(
        self,
        profile: str = "rt",
        device: str | torch.device = "cuda:0",
        motion_mode: str = "da3",  # "da3" (best separation!), "moge", or "hybrid"
    ):
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile!r}; choose from {list(PROFILES)}")
        self.profile = profile
        self.cfg = PROFILES[profile]
        self.device = torch.device(device)
        self.motion_mode = motion_mode

        # Silence verbose DA3 reference-view info spam
        from depth_anything_3.utils.logger import logger as da3_logger
        da3_logger.level = 0

        # 1. Load Depth Anything 3 (direct net, zero moviepy/export/torchvision bloat)
        from omegaconf import OmegaConf
        from depth_anything_3.cfg import create_object

        cfg_p = hf_hub_download(self.cfg["da3_repo"], "config.json", local_files_only=True)
        da3_cfg = json.loads(Path(cfg_p).read_text())["config"]
        self.da3 = create_object(OmegaConf.create(da3_cfg))
        sf = load_file(hf_hub_download(self.cfg["da3_repo"], "model.safetensors", local_files_only=True))
        sf = {k[6:] if k.startswith("model.") else k: v for k, v in sf.items()}
        self.da3.load_state_dict(sf, strict=False)
        self.da3 = self.da3.to(self.device).eval()

        # 2. Load MoGe-2 (metric point cloud + neural 3D normals + sky mask)
        from moge.model.v2 import MoGeModel

        self.moge = MoGeModel.from_pretrained(self.cfg["moge_repo"]).to(self.device).eval()

        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        self.reset()

    def reset(self):
        """Reset all temporal sliding-window and integrated 3D pose state."""
        self._da3_buf: list[torch.Tensor] = []
        self._t: int = 0
        self._metric_scale: Optional[float] = None
        self._g_up_cam: Optional[np.ndarray] = None
        self._cam_R_world: np.ndarray = np.eye(3, dtype=np.float64)
        self._cam_pos_world: np.ndarray = np.zeros(3, dtype=np.float64)
        self._ego_pos_world: np.ndarray = np.zeros(3, dtype=np.float64)
        self._prev_av: Optional[dict] = None
        self._prev_av_t: int = -10
        self._prev_K_moge: Optional[np.ndarray] = None
        self._prev_R_level: Optional[np.ndarray] = None
        self._body_h_m: Optional[float] = None
        self._body_w_px: Optional[float] = None
        self._grounded_z_ema: Optional[float] = None
        self._prev_cam_attached: bool = False
        self._prev_ego_vel_grav: np.ndarray = np.zeros(3, dtype=np.float64)
        self._missed_av_ticks: int = 0
        self._speed_ema: float = 0.0

    @torch.inference_mode()
    def _infer_backbones(self, fr_u8: np.ndarray):
        H_in, W_in = self.cfg["da3_hw"]
        win_n = self.cfg["da3_window"]

        fr_gpu = torch.from_numpy(np.ascontiguousarray(fr_u8)).to(self.device, non_blocking=True)
        fr_f = fr_gpu.permute(2, 0, 1).float().mul_(1.0 / 255.0)

        da3_im = F.interpolate(fr_f.unsqueeze(0), size=(H_in, W_in), mode="bilinear", align_corners=False)
        da3_im = (da3_im - self._mean) / self._std
        self._da3_buf.append(da3_im)
        if len(self._da3_buf) > win_n:
            self._da3_buf.pop(0)
        if len(self._da3_buf) < win_n:
            pad = [self._da3_buf[0]] * (win_n - len(self._da3_buf))
            x_win = torch.stack(pad + self._da3_buf, dim=1)
        else:
            x_win = torch.stack(self._da3_buf, dim=1)

        mo = self.moge.infer(fr_f, num_tokens=self.cfg["moge_tokens"], use_fp16=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            da = self.da3(x_win)
        return mo, da

    def step(self, frame_rgb_u8: np.ndarray, time_gpu: bool = False) -> SpatialState3D:
        """Process one raw RGB frame (H, W, 3) uint8 -> full metric 3D SpatialState3D."""
        H, W = frame_rgb_u8.shape[:2]
        H_in, W_in = self.cfg["da3_hw"]

        if time_gpu:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
        mo, da = self._infer_backbones(frame_rgb_u8)
        if time_gpu:
            e1.record()
            torch.cuda.synchronize()
            step_ms = float(e0.elapsed_time(e1))
        else:
            step_ms = 0.0

        # 1. Unpack MoGe-2 metric 3D geometry
        d_moge = mo["depth"].float().cpu().numpy()
        pts_cam = mo["points"].float().cpu().numpy()
        n_cam = mo["normal"].float().cpu().numpy()
        m_valid = mo["mask"].bool().cpu().numpy() & np.isfinite(d_moge) & np.isfinite(pts_cam[..., 2])
        fin_d = d_moge[m_valid]
        max_d = float(np.percentile(fin_d, 99)) if len(fin_d) > 20 else 50.0
        d_moge = np.where(m_valid, d_moge, max_d).astype(np.float32)
        pts_cam = np.where(m_valid[..., None], pts_cam, 0.0).astype(np.float32)
        n_cam = np.where(np.isfinite(n_cam), n_cam, 0.0).astype(np.float32)
        K_moge = mo["intrinsics"].float().cpu().numpy().astype(np.float64)
        vfov_deg = float(np.degrees(2.0 * np.arctan(0.5 / max(float(K_moge[1, 1]), 1e-4))))

        # 2. Unpack DA3 sliding-window 6-DoF pose & jointly consistent depths (curr = -1, prev = -2)
        E_prev = da["extrinsics"][0, -2].float().cpu().numpy().astype(np.float64)
        E_curr = da["extrinsics"][0, -1].float().cpu().numpy().astype(np.float64)
        K_prev = da["intrinsics"][0, -2].float().cpu().numpy().astype(np.float64)
        K_curr = da["intrinsics"][0, -1].float().cpu().numpy().astype(np.float64)
        K_prev[0] *= W / W_in
        K_prev[1] *= H / H_in
        K_curr[0] *= W / W_in
        K_curr[1] *= H / H_in

        d_da3_pair = F.interpolate(
            da["depth"][0, -2:].float().unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
        )[:, 0].cpu().numpy()
        d_da3_prev, d_da3_curr = d_da3_pair[0], d_da3_pair[1]

        # 3. Relative 6-DoF camera motion + MoGe-anchored metric scale!
        if self._t == 0:
            R_rel = np.eye(3, dtype=np.float64)
            dC_win = np.zeros(3, dtype=np.float64)
        else:
            R0, t0 = E_prev[:3, :3], E_prev[:3, 3]
            R1, t1 = E_curr[:3, :3], E_curr[:3, 3]
            R_rel = R1 @ R0.T
            C0 = -R0.T @ t0
            C1 = -R1.T @ t1
            dC_win = R0 @ (C1 - C0)

        good = m_valid & (d_da3_curr > 1e-3) & (d_moge > 0.3) & (d_moge < max_d * 0.95)
        if good.sum() > 100:
            s_raw = float(np.median(d_moge[good] / d_da3_curr[good]))
            if self._metric_scale is None:
                s_metric = s_raw
            else:
                s_clip = float(np.clip(s_raw, 0.45 * self._metric_scale, 2.2 * self._metric_scale))
                s_metric = 0.65 * s_clip + 0.35 * self._metric_scale
        else:
            s_metric = self._metric_scale if self._metric_scale is not None else 1.0
        self._metric_scale = s_metric
        dC_metric_cam = s_metric * dC_win

        cam_dyaw_deg, cam_dpitch_deg = _rel_yaw_pitch_deg(R_rel)

        # 4. Visual Gravity Horizon (DA3 gyro + MoGe-2 flat ground normals)
        g_obs, g_conf = _estimate_gravity_up_cam(n_cam, m_valid)
        if self._g_up_cam is None:
            g_up = g_obs if g_obs is not None else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        else:
            g_pred = R_rel @ self._g_up_cam
            g_pred /= max(float(np.linalg.norm(g_pred)), 1e-6)
            if g_obs is not None and float(np.dot(g_obs, g_pred)) > 0.5:
                alpha = 0.35 * g_conf
                g_up = (1.0 - alpha) * g_pred + alpha * g_obs
                g_up /= max(float(np.linalg.norm(g_up)), 1e-6)
            else:
                g_up = g_pred
        self._g_up_cam = g_up
        R_level = _gravity_level_matrix(g_up)

        R_lvl_f = R_level.T.astype(np.float32)
        pts_grav = pts_cam @ R_lvl_f
        n_grav = n_cam @ R_lvl_f
        n_grav /= np.maximum(np.linalg.norm(n_grav, axis=-1, keepdims=True), 1e-6)

        if self._t == 0:
            self._cam_R_world = R_level.copy()
            self._cam_pos_world = np.zeros(3, dtype=np.float64)
            cam_dtrans_grav = np.zeros(3, dtype=np.float64)
        else:
            R_lvl_prev = self._prev_R_level
            cam_dtrans_grav = R_lvl_prev @ dC_metric_cam
            dC_world = self._cam_R_world.T @ dC_metric_cam
            self._cam_pos_world = self._cam_pos_world + dC_world
            self._cam_R_world = R_rel @ self._cam_R_world

        # 5. Predict avatar's expected camera-frame (u, v, z) via horizontal constant-velocity kinematics!
        #    Horizontal XZ velocity is smooth; vertical Y velocity reverses abruptly on jump takeoff/landing
        #    so we keep vy=0 in pred_uv!
        had_av = self._prev_av is not None and self._prev_av["has_avatar"] and self._missed_av_ticks <= 3
        pred_uv, pred_z = None, None
        if had_av:
            p_prev_cam = self._prev_av["pos_cam"]
            vel_h = np.array([self._prev_ego_vel_grav[0], 0.0, self._prev_ego_vel_grav[2]], dtype=np.float64)
            vel_prev_cam = self._prev_R_level.T @ vel_h
            p_pred = R_rel @ (p_prev_cam + vel_prev_cam - dC_metric_cam)
            if p_pred[2] > 1.5:
                pred_z = float(p_pred[2])
                pu = float(K_moge[0, 2] + K_moge[0, 0] * (p_pred[0] / p_pred[2]))
                pv = float(K_moge[1, 2] + K_moge[1, 1] * (p_pred[1] / p_pred[2]))
                pred_uv = np.array([np.clip(pu, 0.1, 0.9), np.clip(pv, 0.08, 0.9)], dtype=np.float32)
            else:
                pred_uv = self._prev_av["torso_uv"]
                pred_z = float(self._prev_av["depth_med"])
        elif self._grounded_z_ema is not None:
            pred_z = self._grounded_z_ema

        av = _detect_avatar_3d(
            d_moge,
            pts_cam,
            pts_grav,
            n_grav,
            m_valid,
            K_moge,
            R_level,
            pred_uv=pred_uv,
            pred_z_m=pred_z,
            body_h_m=self._body_h_m,
            body_w_px=self._body_w_px,
            had_avatar=had_av,
            prev_cam_attached=self._prev_cam_attached,
        )

        self._prev_cam_attached = bool(av.get("is_camera_attached", False))
        if av["has_avatar"]:
            self._missed_av_ticks = 0
            if av.get("est_body_h_m") is not None:
                eh = float(av["est_body_h_m"])
                if 0.4 < eh < 3.0:
                    self._body_h_m = eh if self._body_h_m is None else (0.25 * eh + 0.75 * self._body_h_m)
            if av.get("w_px_norm") is not None and av.get("is_grounded_contact", False):
                ew = float(av["w_px_norm"])
                if 0.02 < ew < 0.20:
                    self._body_w_px = ew if self._body_w_px is None else (0.25 * ew + 0.75 * self._body_w_px)
                ez = float(av["depth_med"])
                if 2.0 < ez < 15.0:
                    self._grounded_z_ema = ez if self._grounded_z_ema is None else (0.30 * ez + 0.70 * self._grounded_z_ema)
        else:
            self._missed_av_ticks += 1

        has_av = bool(av["has_avatar"])
        is_fp = bool(av["is_first_person"])
        av_mask = av["mask_full"]

        # 6. Unified Camera-Invariant 3D Ego World Displacement!
        #    When has_avatar=True:  dP_ego = R_level_prev @ (R_rel^T @ X_av(t) + dC_metric - X_av(t-1))
        #    When has_avatar=False: X_av = 0  ==>  dP_ego = R_level_prev @ dC_metric  (exact 1st-person!)
        consec_av = has_av and self._prev_av is not None and self._prev_av["has_avatar"] and (self._prev_av_t == self._t - 1)
        if self._t == 0:
            ego_dpos_grav = np.zeros(3, dtype=np.float64)
        elif consec_av:
            R_lvl_prev = self._prev_R_level
            # Continuous-depth MoGe/ray 3D displacement
            x_prev_moge = self._prev_av["pos_cam"]
            x_curr_moge = av["pos_cam"]
            dpos_moge_cam = (R_rel.T @ x_curr_moge) + dC_metric_cam - x_prev_moge
            dpos_moge_grav = R_lvl_prev @ dpos_moge_cam

            # Unit-ray vertical 3D displacement (immune to monocular depth jitter -> exact jump arc dY!)
            r_prev_cam = _unproject_uv_depth(
                float(self._prev_av["torso_uv"][0]), float(self._prev_av["torso_uv"][1]), 1.0, self._prev_K_moge
            )
            r_prev_cam /= max(float(np.linalg.norm(r_prev_cam)), 1e-6)
            r_curr_cam = _unproject_uv_depth(
                float(av["torso_uv"][0]), float(av["torso_uv"][1]), 1.0, K_moge
            )
            r_curr_cam /= max(float(np.linalg.norm(r_curr_cam)), 1e-6)
            r_prev_g = R_lvl_prev @ r_prev_cam
            r_curr_g = R_lvl_prev @ (R_rel.T @ r_curr_cam)
            z_mid = 0.5 * (float(np.linalg.norm(x_prev_moge)) + float(np.linalg.norm(x_curr_moge)))
            dy_ray = z_mid * float(r_curr_g[1] - r_prev_g[1]) + float(cam_dtrans_grav[1])

            # DA3 jointly-consistent multi-view unprojection (exact camera-pan cancellation!)
            dpos_da3_grav = None
            pm_prev = self._prev_av["mask_full"]
            if pm_prev.sum() >= 30 and av_mask.sum() >= 30:
                py0, px0 = np.nonzero(pm_prev)
                py1, px1 = np.nonzero(av_mask)
                t0 = (py0 >= np.percentile(py0, 18)) & (py0 <= np.percentile(py0, 68))
                t1 = (py1 >= np.percentile(py1, 18)) & (py1 <= np.percentile(py1, 68))
                if t0.sum() >= 15 and t1.sum() >= 15:
                    u0, v0 = float(np.median(px0[t0])), float(np.median(py0[t0]))
                    u1, v1 = float(np.median(px1[t1])), float(np.median(py1[t1]))
                    z0 = float(np.median(d_da3_prev[py0[t0], px0[t0]]))
                    z1 = float(np.median(d_da3_curr[py1[t1], px1[t1]]))
                    r0 = self._prev_av["depth_med"] / max(z0 * s_metric, 1e-3)
                    r1 = av["depth_med"] / max(z1 * s_metric, 1e-3)
                    if 0.60 < r0 < 1.65 and 0.60 < r1 < 1.65:
                        x0_da3 = np.array(
                            [(u0 - K_prev[0, 2]) * z0 / K_prev[0, 0], (v0 - K_prev[1, 2]) * z0 / K_prev[1, 1], z0],
                            dtype=np.float64,
                        )
                        x1_da3 = np.array(
                            [(u1 - K_curr[0, 2]) * z1 / K_curr[0, 0], (v1 - K_curr[1, 2]) * z1 / K_curr[1, 1], z1],
                            dtype=np.float64,
                        )
                        dpos_da3_cam = s_metric * ((R_rel.T @ x1_da3) + dC_win - x0_da3)
                        dpos_da3_grav = R_lvl_prev @ dpos_da3_cam

            if self.motion_mode == "moge" or dpos_da3_grav is None:
                ego_dpos_grav = np.array([dpos_moge_grav[0], dy_ray, dpos_moge_grav[2]], dtype=np.float64)
            elif self.motion_mode == "da3":
                ego_dpos_grav = np.array([dpos_da3_grav[0], dy_ray, dpos_da3_grav[2]], dtype=np.float64)
            else:
                ego_dpos_grav = np.array(
                    [
                        0.70 * dpos_da3_grav[0] + 0.30 * dpos_moge_grav[0],
                        dy_ray,
                        0.70 * dpos_da3_grav[2] + 0.30 * dpos_moge_grav[2],
                    ],
                    dtype=np.float64,
                )
        elif not has_av:
            # Algebraic 1st-person reduction: body IS the camera!
            ego_dpos_grav = cam_dtrans_grav.copy()
        else:
            ego_dpos_grav = np.zeros(3, dtype=np.float64)

        norm_step = float(np.linalg.norm(ego_dpos_grav))
        if norm_step > 4.5:
            ego_dpos_grav = ego_dpos_grav * (4.5 / norm_step)

        if self._t > 0:
            dpos_world = self._cam_R_world.T @ (R_level.T @ ego_dpos_grav)
            self._ego_pos_world = self._ego_pos_world + dpos_world

        ego_speed_xz = float(np.hypot(ego_dpos_grav[0], ego_dpos_grav[2]))
        ego_dy_world = float(ego_dpos_grav[1])

        # 7. Reference ego ground height & dense 3D scene classification
        if has_av:
            y_ego_ground = float(av["y_ground_below"])
            height_above_gnd = float(av["height_above_ground"])
            av_uv = av["torso_uv"]
            feet_uv = av["feet_uv"]
            av_pos_cam = av["pos_cam"].astype(np.float32)
        else:
            low_walk = (n_grav[int(H * 0.6) :, :, 1] > 0.72) & m_valid[int(H * 0.6) :, :]
            if low_walk.sum() >= 30:
                y_ego_ground = float(np.percentile(pts_grav[int(H * 0.6) :, :, 1][low_walk], 25))
            else:
                y_ego_ground = -1.2
            height_above_gnd = 0.0
            av_uv = np.array([0.5, 0.5], dtype=np.float32)
            feet_uv = np.array([0.5, 0.95], dtype=np.float32)
            av_pos_cam = np.zeros(3, dtype=np.float32)

        walkable, wall, ledge, cliff, doorway = _classify_scene_3d(
            d_moge, pts_grav, n_grav, m_valid, av_mask, y_ego_ground
        )

        air_prob = float(1.0 / (1.0 + np.exp(-(height_above_gnd - 0.35) / 0.18))) if has_av else 0.0

        if has_av:
            ahead_band = wall & (pts_grav[..., 2] > float(av["feet_pos_grav"][2]) - 0.2)
            ahead_cone = ahead_band & (np.abs(pts_grav[..., 0] - float(av["feet_pos_grav"][0])) < 1.2)
            ahead_cone &= (pts_grav[..., 1] > y_ego_ground + 0.15) & (pts_grav[..., 1] < y_ego_ground + 2.5)
            if ahead_cone.sum() >= 10:
                wall_ahead = max(0.0, float(np.percentile(pts_grav[ahead_cone, 2] - float(av["feet_pos_grav"][2]), 10)))
            else:
                wall_ahead = float("inf")
        else:
            ahead_cone = wall & (np.abs(pts_grav[..., 0]) < 1.0) & (pts_grav[..., 2] > 0.2)
            wall_ahead = float(np.percentile(pts_grav[ahead_cone, 2], 10)) if ahead_cone.sum() >= 10 else float("inf")

        self._speed_ema = ego_speed_xz if self._t <= 1 else (0.55 * ego_speed_xz + 0.45 * self._speed_ema)
        blocked_score = float(np.exp(-self._speed_ema / 0.18))

        # 8. Compact 12-channel 15x20 spatial 3D tensor for fast 10 Hz neural MotorBrain
        full_12 = np.stack(
            [
                np.clip(np.log1p(d_moge) / 4.0, 0.0, 1.5),
                n_grav[..., 1],
                n_grav[..., 0],
                n_grav[..., 2],
                np.clip((pts_grav[..., 1] - y_ego_ground) / 3.0, -1.0, 1.0),
                walkable.astype(np.float32),
                wall.astype(np.float32),
                ledge.astype(np.float32),
                cliff.astype(np.float32),
                doorway.astype(np.float32),
                av_mask.astype(np.float32),
                m_valid.astype(np.float32),
            ],
            axis=0,
        )
        grid_15x20 = F.adaptive_avg_pool2d(torch.from_numpy(full_12)[None], (15, 20))[0].numpy().astype(np.float32)

        # Update smooth constant-velocity horizontal prior (vertical damped so jump peak doesn't overshoot)
        if consec_av:
            vel_obs = np.array([ego_dpos_grav[0], 0.35 * ego_dpos_grav[1], ego_dpos_grav[2]], dtype=np.float64)
            self._prev_ego_vel_grav = 0.55 * vel_obs + 0.45 * self._prev_ego_vel_grav
        elif not has_av:
            self._prev_ego_vel_grav = np.zeros(3, dtype=np.float64)

        # Keep last confirmed avatar for 3-tick temporal memory across brief jump/occlusion
        if has_av:
            self._prev_av = av
            self._prev_av_t = self._t
        elif self._missed_av_ticks > 3:
            self._prev_av = av
            self._prev_av_t = -10
        self._prev_K_moge = K_moge.copy()
        self._prev_R_level = R_level.copy()
        self._t += 1

        return SpatialState3D(
            depth_m=d_moge,
            points_grav=pts_grav,
            normals_grav=n_grav,
            valid_mask=m_valid,
            walkable_mask=walkable,
            wall_mask=wall,
            ledge_mask=ledge,
            cliff_mask=cliff,
            doorway_mask=doorway,
            avatar_mask=av_mask,
            vfov_deg=vfov_deg,
            metric_scale=float(s_metric),
            gravity_up_cam=g_up.astype(np.float32),
            R_level=R_level.astype(np.float32),
            R_rel=R_rel.astype(np.float32),
            cam_dyaw_deg=cam_dyaw_deg,
            cam_dpitch_deg=cam_dpitch_deg,
            cam_dtrans_grav=cam_dtrans_grav.astype(np.float32),
            cam_R_world=self._cam_R_world.astype(np.float32),
            cam_pos_world=self._cam_pos_world.astype(np.float32),
            has_avatar=has_av,
            is_first_person=is_fp,
            avatar_uv=av_uv,
            avatar_feet_uv=feet_uv,
            avatar_pos_cam=av_pos_cam,
            ego_dpos_grav=ego_dpos_grav.astype(np.float32),
            ego_speed_xz=ego_speed_xz,
            ego_dy_world=ego_dy_world,
            ego_height_above_ground=height_above_gnd,
            ego_pos_world=self._ego_pos_world.astype(np.float32),
            ego_airborne_prob=air_prob,
            wall_ahead_dist_m=wall_ahead,
            blocked_score=blocked_score,
            grid_15x20=grid_15x20,
            step_ms=step_ms,
        )
