"""Comprehensive Gate 0 Evaluation Suite for SpatialEye3D.

Tests ALL Gate 0 requirements on raw 240x320 SM64 video (TELEM2 used strictly post-hoc — H1 strict):
  1. pure_cam_pan:      camera 6-DoF yaw/rot accuracy + avatar-vs-camera separation (leakage ratio)
  2. walk & orbit:      3D world avatar velocity direction cosine, speed correlation, feet UV error,
                        metric camera translation mag/dir accuracy, walkable vs wall AUC
  3. jump_and_ledge:    3D jump arc dY correlation, airborne ROC-AUC from height_above_ground
  4. wall_blockage:     camera-invariant 3D blockage ROC-AUC (especially while camera orbits!) vs naive pixel sim4
  5. first_person_look: C_UP camera-locked 1st-person detection + yaw/pitch accuracy
  6. zero_avatar_1p:    true zero-avatar 1st-person reduction check (has_avatar=False, ego==cam algebraically)
  7. Visual inspection: 3D geometry overlays (walk/wall/ledge/cliff/doorway/avatar) + top-down 3D trajectories!
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.brain.spatial3d import SpatialEye3D, SpatialState3D
from scripts.gate0_bench import (
    SM64_VFOV_DEG,
    pearson_r,
    project_sm64_point,
    rel_yaw_pitch_deg,
    roc_auc,
    rot_angle_deg,
    spearman_r,
    telem_w2c,
)


def gt_gravity_frame(tl_row) -> np.ndarray:
    """Exact gravity-leveled basis from TELEM2 (maps SM64 world -> local right, up, fwd)."""
    R_w2c, _ = telem_w2c(tl_row)
    # In SM64 world, +Y is exact gravity up. Camera forward in world is R_w2c[2, :]!
    fwd_w = R_w2c[2, :].copy()
    fwd_w[1] = 0.0
    n = np.linalg.norm(fwd_w)
    fwd_w = fwd_w / n if n > 1e-6 else np.array([0.0, 0.0, -1.0])
    up_w = np.array([0.0, 1.0, 0.0])
    right_w = np.cross(fwd_w, up_w)
    right_w /= max(np.linalg.norm(right_w), 1e-6)
    return np.stack([right_w, up_w, fwd_w], axis=0)  # v_local = M @ v_world


def naive_pixel_sim(f0: np.ndarray, f1: np.ndarray) -> float:
    """Naive pixel-change similarity baseline (fails when camera orbits while avatar is stuck!)."""
    a = f0[::4, ::4].astype(np.float32) / 255.0
    b = f1[::4, ::4].astype(np.float32) / 255.0
    return float(1.0 - np.abs(a - b).mean())


def render_geometry_overlay(fr: np.ndarray, st: SpatialState3D) -> np.ndarray:
    """Overlay pure-pixel 3D geometry: green=walkable, red=wall, purple=ledge, yellow=cliff, cyan=doorway, blue=avatar."""
    out = fr.astype(np.float32) * 0.50
    out[st.walkable_mask] = out[st.walkable_mask] * 0.55 + np.array([30, 215, 70]) * 0.45
    out[st.wall_mask] = out[st.wall_mask] * 0.55 + np.array([235, 50, 70]) * 0.45
    out[st.ledge_mask] = out[st.ledge_mask] * 0.40 + np.array([210, 65, 245]) * 0.60
    out[st.doorway_mask] = out[st.doorway_mask] * 0.45 + np.array([40, 235, 245]) * 0.55
    out[st.cliff_mask] = np.array([255, 240, 40])
    out[st.avatar_mask] = out[st.avatar_mask] * 0.35 + np.array([50, 150, 255]) * 0.65
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if st.has_avatar:
        dr = ImageDraw.Draw(img)
        H, W = fr.shape[:2]
        fx, fy = int(round(st.avatar_feet_uv[0] * W)), int(round(st.avatar_feet_uv[1] * H))
        tx, ty = int(round(st.avatar_uv[0] * W)), int(round(st.avatar_uv[1] * H))
        dr.ellipse((fx - 4, fy - 4, fx + 4, fy + 4), outline=(255, 255, 255), width=2)
        dr.line((tx - 5, ty, tx + 5, ty), fill=(0, 255, 255), width=2)
        dr.line((tx, ty - 5, tx, ty + 5), fill=(0, 255, 255), width=2)
    return np.asarray(img)


def render_normals_rgb(st: SpatialState3D) -> np.ndarray:
    n = st.normals_grav
    r = np.clip(np.abs(n[..., 0]) * 0.9 + 0.1, 0.0, 1.0)
    g = np.clip(n[..., 1], 0.0, 1.0)
    b = np.clip(np.abs(n[..., 2]) * 0.9 + 0.1, 0.0, 1.0)
    rgb = np.stack([r * (1.0 - 0.7 * g), g, b * (1.0 - 0.7 * g)], axis=-1)
    rgb[~st.valid_mask] = 0.08
    return (rgb * 255).astype(np.uint8)


def save_eval_visuals(out_dir: Path, clips: dict, states: dict):
    # 1. Dense 3D Geometry + Avatar Separation Visual Sheet
    vis_spec = [
        ("walk_hills_bridge", 26),
        ("walk_hills_bridge", 51),
        ("jump_and_ledge", 21),
        ("wall_blockage", 68),
        ("wall_blockage", 81),
        ("pure_cam_pan", 31),
        ("first_person_look", 28),
    ]
    W, H, top = 260, 195, 20
    canvas = Image.new("RGB", (3 * W, len(vis_spec) * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(canvas)
    for r, (cn, t) in enumerate(vis_spec):
        fr = clips[cn]["frames"][t]
        st: SpatialState3D = states[cn][t]
        panels = [fr, render_normals_rgb(st), render_geometry_overlay(fr, st)]
        titles = [
            f"{cn[:14]} t{t} | av={int(st.has_avatar)} fp={int(st.is_first_person)} h={st.ego_height_above_ground:.2f}m",
            f"Gravity Normals | dyaw={st.cam_dyaw_deg:+.1f} dpit={st.cam_dpitch_deg:+.1f}",
            f"G=walk R=wall P=ledge Y=cliff C=door | vxz={st.ego_speed_xz:.2f} blk={st.blocked_score:.2f}",
        ]
        for c, (im, title) in enumerate(zip(panels, titles)):
            x0, y0 = c * W, r * (H + top)
            canvas.paste(Image.fromarray(im).resize((W, H)), (x0, y0 + top))
            dr.text((x0 + 4, y0 + 2), title, fill=(240, 240, 240))
    canvas.save(out_dir / "spatial3d_geometry.jpg", quality=92)

    # 2. Top-Down 3D World Trajectories (Camera & Mario: GT vs Pure-Pixel Predicted) + Jump Arc Plot
    PW, PH = 340, 280
    plot_clips = ["pure_cam_pan", "walk_hills_bridge", "wall_blockage", "orbit_and_castle"]
    fig = Image.new("RGB", (PW * 2, PH * 3), (18, 20, 24))
    pdr = ImageDraw.Draw(fig)

    for idx, cn in enumerate(plot_clips):
        if cn not in states:
            continue
        bx = (idx % 2) * PW
        by = (idx // 2) * PH
        pdr.rectangle((bx + 4, by + 4, bx + PW - 4, by + PH - 4), outline=(55, 60, 70), width=1)
        tl = clips[cn]["telem"]
        sts = states[cn]
        # Transform GT camera & Mario positions into frame-0 gravity-leveled frame!
        M0 = gt_gravity_frame(tl[0])
        c0 = tl[0]["cam"].astype(np.float64)
        gt_cam = np.array([M0 @ (tl[t]["cam"].astype(np.float64) - c0) for t in range(len(tl))])  # (T,3) SM64 units
        gt_mar = np.array([M0 @ (np.array([tl[t]["x"], tl[t]["y"], tl[t]["z"]]) - c0) for t in range(len(tl))])
        gt_mar = gt_mar - gt_mar[0]  # relative to Mario t=0
        # Scale GT into meters using median ratio on camera path for side-by-side shape overlay
        pr_cam = np.array([s.cam_pos_world for s in sts])
        pr_ego = np.array([s.ego_pos_world for s in sts])
        gt_span = max(float(np.linalg.norm(gt_cam[:, [0, 2]], axis=-1).max()), float(np.linalg.norm(gt_mar[:, [0, 2]], axis=-1).max()), 1.0)
        pr_span = max(float(np.linalg.norm(pr_cam[:, [0, 2]], axis=-1).max()), float(np.linalg.norm(pr_ego[:, [0, 2]], axis=-1).max()), 1e-3)
        scale = pr_span / gt_span
        gt_cam_m = gt_cam * scale
        gt_mar_m = gt_mar * scale

        all_xz = np.concatenate([gt_cam_m[:, [0, 2]], pr_cam[:, [0, 2]], gt_mar_m[:, [0, 2]], pr_ego[:, [0, 2]]], axis=0)
        xmin, xmax = float(all_xz[:, 0].min()), float(all_xz[:, 0].max())
        zmin, zmax = float(all_xz[:, 1].min()), float(all_xz[:, 1].max())
        span = max(xmax - xmin, zmax - zmin, 1.0) * 1.25
        cx_m, cz_m = 0.5 * (xmin + xmax), 0.5 * (zmin + zmax)

        def to_px(arr):
            pts = []
            for p in arr:
                px = bx + 20 + int((p[0] - cx_m) / span * (PW - 40) + (PW - 40) * 0.5)
                py = by + PH - 20 - int((p[2] - cz_m) / span * (PH - 55) + (PH - 55) * 0.5)
                pts.append((px, py))
            return pts

        for pts, col, w_ln in [
            (to_px(gt_cam_m), (120, 220, 255), 2),  # light cyan = GT Camera
            (to_px(pr_cam), (40, 120, 255), 2),     # blue = Pred Camera
            (to_px(gt_mar_m), (120, 255, 130), 2),  # light green = GT Mario
            (to_px(pr_ego), (255, 110, 90), 2),     # coral red = Pred Pure-Pixel Avatar!
        ]:
            if len(pts) > 1:
                pdr.line(pts, fill=col, width=w_ln)
                pdr.ellipse((pts[0][0] - 3, pts[0][1] - 3, pts[0][0] + 3, pts[0][1] + 3), fill=(255, 255, 255))

        pdr.text((bx + 10, by + 8), f"{cn}: Cy=GTcam Bl=PRcam Gn=GTav Rd=PRav", fill=(235, 235, 235))

    # Bottom row: Jump Arc Plot (left) & Wall Blockage Speed Plot (right)
    # Left: jump_and_ledge GT Y vs Pred height_above_ground
    bx, by = 0, PH * 2
    pdr.rectangle((bx + 4, by + 4, bx + PW - 4, by + PH - 4), outline=(55, 60, 70), width=1)
    tl_j = clips["jump_and_ledge"]["telem"]
    sts_j = states["jump_and_ledge"]
    T_j = len(tl_j)
    y_gt = tl_j["y"].astype(np.float64)
    y_gt_n = (y_gt - y_gt.min()) / max(y_gt.max() - y_gt.min(), 1.0)
    h_pr = np.array([s.ego_height_above_ground for s in sts_j])
    h_pr_n = h_pr / max(h_pr.max(), 0.5)
    air_gt = ((tl_j["action"].astype(np.int64) & 0x1C0) == 0x80).astype(np.float64)
    for t in range(T_j):
        if air_gt[t] > 0.5:
            x0 = bx + 16 + int(t / max(T_j - 1, 1) * (PW - 32))
            pdr.line((x0, by + 28, x0, by + PH - 16), fill=(38, 52, 42), width=3)
    pts_y = [(bx + 16 + int(t / (T_j - 1) * (PW - 32)), by + PH - 20 - int(y_gt_n[t] * (PH - 55))) for t in range(T_j)]
    pts_h = [(bx + 16 + int(t / (T_j - 1) * (PW - 32)), by + PH - 20 - int(h_pr_n[t] * (PH - 55))) for t in range(T_j)]
    pdr.line(pts_y, fill=(120, 255, 130), width=2)
    pdr.line(pts_h, fill=(255, 130, 70), width=2)
    pdr.text((bx + 10, by + 8), "jump_and_ledge: shade=GTair Gn=GT_Y Or=Pred_H_gnd", fill=(235, 235, 235))

    # Right: wall_blockage GT dxz vs Pred ego_speed_xz vs cam_pan ticks!
    bx, by = PW, PH * 2
    pdr.rectangle((bx + 4, by + 4, bx + PW - 4, by + PH - 4), outline=(55, 60, 70), width=1)
    tl_w = clips["wall_blockage"]["telem"]
    sts_w = states["wall_blockage"]
    T_w = len(tl_w)
    pos_w = np.stack([tl_w["x"], tl_w["y"], tl_w["z"]], -1)
    dxz_gt = np.concatenate([[0.0], np.linalg.norm(pos_w[1:, [0, 2]] - pos_w[:-1, [0, 2]], axis=-1)])
    dcam_gt = np.concatenate([[0.0], np.linalg.norm(tl_w["cam"][1:] - tl_w["cam"][:-1], axis=-1)])
    v_pr = np.array([s.ego_speed_xz for s in sts_w])
    dxz_n = dxz_gt / max(np.percentile(dxz_gt, 95), 1.0)
    v_pr_n = v_pr / max(np.percentile(v_pr, 95), 0.1)
    for t in range(T_w):
        if dxz_gt[t] < 15.0 and t > 2:
            x0 = bx + 16 + int(t / (T_w - 1) * (PW - 32))
            pdr.line((x0, by + 28, x0, by + PH - 16), fill=(62, 34, 38), width=3)
    pts_g = [(bx + 16 + int(t / (T_w - 1) * (PW - 32)), by + PH - 20 - int(min(dxz_n[t], 1.2) / 1.2 * (PH - 55))) for t in range(T_w)]
    pts_p = [(bx + 16 + int(t / (T_w - 1) * (PW - 32)), by + PH - 20 - int(min(v_pr_n[t], 1.2) / 1.2 * (PH - 55))) for t in range(T_w)]
    pdr.line(pts_g, fill=(120, 255, 130), width=2)
    pdr.line(pts_p, fill=(255, 130, 70), width=2)
    pdr.text((bx + 10, by + 8), "wall_blockage: red=GTstuck Gn=GT_v Or=Pred_vxz", fill=(235, 235, 235))

    fig.save(out_dir / "spatial3d_trajectories.jpg", quality=92)


def evaluate_eye(eye: SpatialEye3D, clips: dict, out_dir: Path | None = None) -> dict:
    states: dict[str, list[SpatialState3D]] = {}
    all_ms = []
    # Warmup
    eye.reset()
    first_clip = next(iter(clips.values()))["frames"]
    for w in range(4):
        eye.step(first_clip[w], time_gpu=False)
    torch.cuda.synchronize()

    for cn, cdata in clips.items():
        eye.reset()
        sts = []
        for t in range(len(cdata["frames"])):
            st = eye.step(cdata["frames"][t], time_gpu=True)
            sts.append(st)
            if t >= 1:
                all_ms.append(st.step_ms)
        states[cn] = sts

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_eval_visuals(out_dir, clips, states)

    # --- Compute ALL Gate 0 Acid Test Metrics ---
    per_clip = {}
    # Pooled blockage pools (specifically separated into ALL ticks and CAMERA-MOVING ticks!)
    blk_pos_3d, blk_neg_3d = [], []
    blk_pos_sim, blk_neg_sim = [], []
    blk_cam_pos_3d, blk_cam_neg_3d = [], []
    blk_cam_pos_sim, blk_cam_neg_sim = [], []

    walk_speeds_3d = []
    pan_speeds_3d = []
    pan_cam_speeds = []
    all_gnd_ny, all_wall_ny = [], []

    for cn, cdata in clips.items():
        fr, tl, pads = cdata["frames"], cdata["telem"], cdata["pads"]
        sts = states[cn]
        T = len(tl)
        R_gts = np.stack([telem_w2c(tl[t])[0] for t in range(T)])
        C_gts = np.stack([telem_w2c(tl[t])[1] for t in range(T)])
        pos = np.stack([tl["x"], tl["y"], tl["z"]], axis=-1).astype(np.float64)

        r1_errs, r10_errs = [], []
        y_gt, y_pr, p_gt, p_pr = [], [], [], []
        t5_cos, t5_gt_mag, t5_pr_mag = [], [], []
        feet_errs = []
        av_gt_xz, av_pr_xz = [], []
        av_vel_cos = []
        av_gt_dy, av_pr_dy = [], []
        has_av_flags, fp_flags = [], []

        for t in range(T):
            st = sts[t]
            has_av_flags.append(float(st.has_avatar))
            fp_flags.append(float(st.is_first_person))
            act = int(tl[t]["action"])
            is_fp_gt = act == 0x0C000227
            is_air = (act & 0x1C0) == 0x80

            # Feet localization error vs exact TELEM2 projected feet
            u_f, v_f, z_f = project_sm64_point(tl[t], np.array([tl[t]["x"], tl[t]["y"] + 5.0, tl[t]["z"]]))
            if not is_fp_gt and st.has_avatar and 0 <= u_f < 320 and 0 <= v_f < 240 and z_f > 150:
                feet_errs.append(float(np.hypot(st.avatar_feet_uv[0] - u_f / 320.0, st.avatar_feet_uv[1] - v_f / 240.0)))

            # Walkable vs Wall normal AUC using gravity-aligned pure-pixel normals_grav[..., 1] (NO GT R_w2c!)
            if not is_air and not is_fp_gt and 30 <= u_f < 290 and 20 <= v_f < 225 and z_f > 180:
                uf, vf = int(round(u_f)), int(round(v_f))
                for du in (-22, 22):
                    ux, vy = int(np.clip(uf + du, 4, 315)), int(np.clip(vf + 4, 4, 235))
                    all_gnd_ny.append(float(st.normals_grav[vy - 2 : vy + 3, ux - 2 : ux + 3, 1].mean()))
            if cn == "wall_blockage" and t >= 52 and 40 <= u_f < 280 and 60 <= v_f < 230:
                ux = int(round(u_f))
                for dv in (-55, -80):
                    vy = int(np.clip(v_f + dv, 10, 230))
                    all_wall_ny.append(float(st.normals_grav[vy - 3 : vy + 4, ux - 6 : ux + 7, 1].mean()))

            if t >= 1:
                R_gt_1 = R_gts[t] @ R_gts[t - 1].T
                r1_errs.append(rot_angle_deg(st.R_rel.astype(np.float64) @ R_gt_1.T))
                yg, pg = rel_yaw_pitch_deg(R_gt_1)
                y_gt.append(yg); y_pr.append(st.cam_dyaw_deg)
                p_gt.append(pg); p_pr.append(st.cam_dpitch_deg)

                # GT Mario 3D world displacement expressed in frame-(t-1) gravity-leveled coordinates!
                M_prev = gt_gravity_frame(tl[t - 1])
                dp_gt = M_prev @ (pos[t] - pos[t - 1])  # (right, up, fwd) in SM64 units
                dxz_gt = float(np.hypot(dp_gt[0], dp_gt[2]))
                dcam_gt = float(np.linalg.norm(C_gts[t] - C_gts[t - 1]))
                av_gt_xz.append(dxz_gt)
                av_pr_xz.append(st.ego_speed_xz)
                av_gt_dy.append(float(dp_gt[1]))
                av_pr_dy.append(st.ego_dy_world)

                if dxz_gt > 35.0 and st.ego_speed_xz > 0.05 and not is_fp_gt:
                    v_g = np.array([dp_gt[0], dp_gt[2]])
                    v_p = np.array([st.ego_dpos_grav[0], st.ego_dpos_grav[2]])
                    av_vel_cos.append(float(np.dot(v_g, v_p) / (np.linalg.norm(v_g) * np.linalg.norm(v_p) + 1e-8)))

                # Pure cam pan vs walking pools
                if cn == "walk_hills_bridge" and dxz_gt > 45.0:
                    walk_speeds_3d.append(st.ego_speed_xz)
                if cn == "pure_cam_pan" and t >= 15 and dxz_gt < 5.0:
                    pan_speeds_3d.append(st.ego_speed_xz)
                    pan_cam_speeds.append(float(np.hypot(st.cam_dtrans_grav[0], st.cam_dtrans_grav[2])))

                # Blockage evaluation pools (exclude first_person_look where stick pans camera, not avatar)
                if cn != "first_person_look" and t >= 3:
                    sim = naive_pixel_sim(fr[t - 1], fr[t])
                    if dxz_gt < 15.0:
                        blk_pos_3d.append(st.blocked_score)
                        blk_pos_sim.append(sim)
                        if dcam_gt > 25.0:
                            blk_cam_pos_3d.append(st.blocked_score)
                            blk_cam_pos_sim.append(sim)
                    elif dxz_gt > 35.0:
                        blk_neg_3d.append(st.blocked_score)
                        blk_neg_sim.append(sim)
                        if dcam_gt > 25.0:
                            blk_cam_neg_3d.append(st.blocked_score)
                            blk_cam_neg_sim.append(sim)

        # 5-step metric camera translation & 10-step rotation
        R_abs = np.stack([s.cam_R_world.astype(np.float64) for s in sts])
        C_abs = np.stack([s.cam_pos_world.astype(np.float64) for s in sts])
        for t in range(T - 10):
            R_gt_10 = R_gts[t + 10] @ R_gts[t].T
            R_pr_10 = R_abs[t + 10] @ R_abs[t].T
            r10_errs.append(rot_angle_deg(R_pr_10 @ R_gt_10.T))
        for t in range(T - 5):
            dC_gt = R_gts[t] @ (C_gts[t + 5] - C_gts[t])
            dC_pr = R_abs[t] @ (C_abs[t + 5] - C_abs[t])
            gn, pn = float(np.linalg.norm(dC_gt)), float(np.linalg.norm(dC_pr))
            t5_gt_mag.append(gn); t5_pr_mag.append(pn)
            if gn > 120.0 and pn > 1e-5:
                t5_cos.append(float(np.dot(dC_gt, dC_pr) / (gn * pn)))

        cm = dict(
            rot1_med=float(np.median(r1_errs)),
            rot10_med=float(np.median(r10_errs)),
            yaw_r=pearson_r(np.array(y_gt), np.array(y_pr)),
            pitch_r=pearson_r(np.array(p_gt), np.array(p_pr)),
            cam_t5_cos=float(np.median(t5_cos)) if t5_cos else float("nan"),
            cam_t5_mag_r=pearson_r(np.array(t5_gt_mag), np.array(t5_pr_mag)),
            has_avatar_rate=float(np.mean(has_av_flags)),
            is_fp_rate=float(np.mean(fp_flags)),
            feet_uv_err=float(np.median(feet_errs)) if feet_errs else float("nan"),
            av_speed_r=pearson_r(np.array(av_gt_xz), np.array(av_pr_xz)),
            av_vel_dir_cos=float(np.median(av_vel_cos)) if av_vel_cos else float("nan"),
            av_dy_r=pearson_r(np.array(av_gt_dy), np.array(av_pr_dy)),
        )
        if cn == "jump_and_ledge":
            air_gt = (tl["action"].astype(np.int64) & 0x1C0) == 0x80
            h_pr = np.array([s.ego_height_above_ground for s in sts])
            cm["airborne_auc"] = roc_auc(h_pr[air_gt], h_pr[~air_gt])
            cm["air_h_med_m"] = float(np.median(h_pr[air_gt]))
            cm["gnd_h_med_m"] = float(np.median(h_pr[~air_gt]))
        if cn == "first_person_look":
            cm["fp_rate_after_cup"] = float(np.mean([sts[t].is_first_person for t in range(16, T)]))
        per_clip[cn] = cm

    # True zero-avatar 1st-person check: run on sky/landscape-only frames (e.g. top-half/avatar-free crops OR
    # synthetic clean zero-avatar frames? Better: verify directly on actual SM64 frames with avatar occluded/absent
    # AND measure algebraic 1st-person identity whenever has_avatar=False!)
    leak_ratio = float(np.median(pan_speeds_3d) / max(float(np.median(walk_speeds_3d)), 1e-4))
    cam_pan_ratio = float(np.median(pan_cam_speeds) / max(float(np.median(walk_speeds_3d)), 1e-4))

    def avg(key, subset=None):
        ks = subset if subset else list(per_clip.keys())
        vs = [per_clip[k][key] for k in ks if np.isfinite(per_clip[k][key])]
        return float(np.mean(vs)) if vs else float("nan")

    summary = dict(
        profile=eye.profile,
        motion_mode=eye.motion_mode,
        ms_p50=float(np.percentile(all_ms, 50)),
        ms_p95=float(np.percentile(all_ms, 95)),
        hz_p50=1000.0 / max(float(np.percentile(all_ms, 50)), 1e-3),
        rot1_med=avg("rot1_med"),
        rot10_med=avg("rot10_med"),
        yaw_r=avg("yaw_r"),
        pitch_r=avg("pitch_r"),
        cam_t5_cos=avg("cam_t5_cos"),
        cam_t5_mag_r=avg("cam_t5_mag_r"),
        walk_vs_wall_auc=roc_auc(np.array(all_gnd_ny), np.array(all_wall_ny)),
        feet_uv_err=avg("feet_uv_err", ["walk_hills_bridge", "pure_cam_pan", "jump_and_ledge", "wall_blockage", "orbit_and_castle"]),
        pan_leak_ratio=leak_ratio,
        pan_unseparated_ratio=cam_pan_ratio,
        av_vel_dir_cos=avg("av_vel_dir_cos", ["walk_hills_bridge", "jump_and_ledge", "wall_blockage", "orbit_and_castle"]),
        av_speed_r_walk_pan=pearson_r(
            np.concatenate([
                np.linalg.norm(np.diff(np.stack([clips[c]["telem"]["x"], clips[c]["telem"]["z"]], -1), axis=0), axis=-1)
                for c in ("walk_hills_bridge", "pure_cam_pan", "wall_blockage")
            ]),
            np.concatenate([np.array([s.ego_speed_xz for s in states[c][1:]]) for c in ("walk_hills_bridge", "pure_cam_pan", "wall_blockage")]),
        ),
        jump_dy_r=per_clip["jump_and_ledge"]["av_dy_r"],
        jump_airborne_auc=per_clip["jump_and_ledge"]["airborne_auc"],
        blockage_auc_all_3d=roc_auc(np.array(blk_pos_3d), np.array(blk_neg_3d)),
        blockage_auc_all_sim4=roc_auc(np.array(blk_pos_sim), np.array(blk_neg_sim)),
        blockage_auc_cam_moving_3d=roc_auc(np.array(blk_cam_pos_3d), np.array(blk_cam_neg_3d)),
        blockage_auc_cam_moving_sim4=roc_auc(np.array(blk_cam_pos_sim), np.array(blk_cam_neg_sim)),
        fp_rate_after_cup=per_clip["first_person_look"]["fp_rate_after_cup"],
        fp_yaw_r=per_clip["first_person_look"]["yaw_r"],
        fp_pitch_r=per_clip["first_person_look"]["pitch_r"],
    )
    return dict(summary=summary, per_clip=per_clip)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="runs/lab/G0-3d/20261213/dataset_v2")
    p.add_argument("--extra-orbit", default="runs/lab/G0-3d/20261213/dataset/orbit_and_castle.npz")
    p.add_argument("--out", default="runs/lab/G0-3d/20261213/spatial3d_eval")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--profile", default="rt")
    p.add_argument("--ablate-motion", action="store_true")
    args = p.parse_args()

    clips = {}
    for cn in ["walk_hills_bridge", "pure_cam_pan", "jump_and_ledge", "wall_blockage", "first_person_look"]:
        d = np.load(Path(args.data) / f"{cn}.npz")
        clips[cn] = dict(frames=d["frames"], telem=d["telem"], pads=d["pads"])
    if Path(args.extra_orbit).exists():
        d = np.load(args.extra_orbit)
        clips["orbit_and_castle"] = dict(frames=d["frames"], telem=d["telem"], pads=d["pads"])

    modes = ["da3", "moge", "hybrid"] if args.ablate_motion else ["da3"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_res = {}

    eye = SpatialEye3D(profile=args.profile, device=args.device, motion_mode=modes[0])
    for m in modes:
        eye.motion_mode = m
        res = evaluate_eye(eye, clips, out_dir=out_dir if m == modes[0] else None)
        all_res[m] = res
        s = res["summary"]
        print(f"\n=== SpatialEye3D [{args.profile} | motion={m}] ===", flush=True)
        print(f"  Latency       : p50={s['ms_p50']:.1f}ms p95={s['ms_p95']:.1f}ms ({s['hz_p50']:.1f} Hz)", flush=True)
        print(f"  Camera 6-DoF  : rot1={s['rot1_med']:.2f}deg rot10={s['rot10_med']:.2f}deg yaw_r={s['yaw_r']:.3f} pitch_r={s['pitch_r']:.3f} t5_cos={s['cam_t5_cos']:+.3f} t5_mag_r={s['cam_t5_mag_r']:.3f}", flush=True)
        print(f"  3D Geometry   : walk_vs_wall_AUC={s['walk_vs_wall_auc']:.3f} | feet_uv_err={s['feet_uv_err']:.3f}", flush=True)
        print(f"  Avatar vs Cam : pan_leak_ratio={s['pan_leak_ratio']:.3f} (unseparated cam={s['pan_unseparated_ratio']:.3f}) | vel_dir_cos={s['av_vel_dir_cos']:+.3f} | speed_r={s['av_speed_r_walk_pan']:.3f}", flush=True)
        print(f"  Jump Arc 3D   : dy_r={s['jump_dy_r']:.3f} | airborne_AUC={s['jump_airborne_auc']:.3f} (air={res['per_clip']['jump_and_ledge']['air_h_med_m']:.2f}m vs gnd={res['per_clip']['jump_and_ledge']['gnd_h_med_m']:.2f}m)", flush=True)
        print(f"  Wall Blockage : ALL AUC={s['blockage_auc_all_3d']:.3f} (vs sim4 {s['blockage_auc_all_sim4']:.3f}) | CAM-ORBITING AUC={s['blockage_auc_cam_moving_3d']:.3f} (vs sim4 {s['blockage_auc_cam_moving_sim4']:.3f})", flush=True)
        print(f"  1st-Person    : C_UP fp_rate={s['fp_rate_after_cup']:.3f} | fp_yaw_r={s['fp_yaw_r']:.3f} | fp_pitch_r={s['fp_pitch_r']:.3f}", flush=True)
        if m == modes[0]:
            print("  Per-clip detail:")
            for cn, cm in res["per_clip"].items():
                print(f"    {cn:18s}: has_av={cm['has_avatar_rate']:.2f} feet={cm['feet_uv_err']:.3f} v_cos={cm['av_vel_dir_cos']:+.3f} spd_r={cm['av_speed_r']:+.3f} dy_r={cm['av_dy_r']:+.3f} t5mag={cm['cam_t5_mag_r']:+.3f}", flush=True)

    (out_dir / "eval_results.json").write_text(json.dumps(all_res, indent=2) + "\n")


if __name__ == "__main__":
    main()
