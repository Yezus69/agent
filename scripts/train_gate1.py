"""Gate 1 Self-Supervised 3D Motor Collector & Trainer (Phase 1 Babble + Phase 2 Active Self-Practice).

Strictly H1-H7 compliant:
  - Zero telemetry read, saved, or touched anywhere during collection, discovery, or training.
  - Zero human gameplay data, zero savestates, zero WARP/SETPOS, zero LLM calls, zero SM64 button names.
  - Runs 4 parallel SpatialEye3D workers across GPUs 0 & 1 for fast ~75-90 fps 3D encoding.

Pipeline:
  Phase 1 (Unguided Motor Babbling):
    1. Collect diverse unguided motor-babbling episodes from blank SM64 boot (equal exploration of
       360-deg stick arcs, stationary button probes, moving+button bursts, turning arcs, wall probes).
    2. Run SensorimotorAvatarDiscovery + discover_control_effects purely on own play.
    3. Fit orthogonal DINOv3 PCA basis purely on own play.
    4. Train ActionEffect3DNet (1-15 tick forward 3D dynamics + inverse dynamics) & verify
       held-out switch-boundary accuracy + counterfactual action sensitivity.
    5. Train MotorPolicy3D via 360-deg balanced 3D gravity-aligned hindsight relabeling (GOTO/ledge,
       LOOK, ORBIT, RECOVER).

  Phase 2 (Active Self-Supervised Motor Practice -> Compiled Weights):
    1. Load Phase 1 checkpoint; let the agent propose its OWN visible 3D targets (ground spots,
       elevated ledges, doorways, camera looks, foreground orbits, wall recoveries) purely from
       SpatialEye3D and practice them closed-loop using its own learned ActionEffect3DNet + Policy!
    2. Pool Phase 1 + Phase 2 own-play datasets and retrain BOTH ActionEffect3DNet and MotorPolicy3D
       (compiling improved obstacle-avoiding, ledge-climbing, orbiting, camera-looking trajectories
       back into fast 10 Hz weights).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.adapter.fleet import make as make_sharded_fleet
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, META_MASK
from couch.brain.motor.arm import Gate1MotorArm, load_gate1_checkpoint, save_gate1_checkpoint
from couch.brain.motor.body_schema import (
    SensorimotorAvatarDiscovery,
    discover_control_effects,
    extract_foreground_objects,
    stick_vec,
    stick_vecs_batch,
)
from couch.brain.motor.dynamics import HORIZON, ActionEffect3DNet, angle_to_stick_cell
from couch.brain.motor.policy import MotorPolicy3D
from couch.brain.motor.tracker3d import (
    EGO_DIM,
    GRID_H,
    GRID_W,
    TARGET_CH,
    build_goal_tensors,
    extract_ego_vec,
)
from couch.brain.spatial3d import SpatialEye3D

OUTER_CELLS = np.array([c for c in range(CELLS) if stick_dir(c)[2] == 2], dtype=np.int64)
HALF_CELLS = np.array([c for c in range(25) if stick_dir(c)[2] == 1], dtype=np.int64)
ALL_MOVE_CELLS = np.concatenate([OUTER_CELLS, HALF_CELLS])


# ---------------------------------------------------------------------------
# Phase 1: Structured Game-Agnostic Motor Babbling Generator (zero button names!)
# ---------------------------------------------------------------------------


def generate_babble_pads(
    n_episodes: int,
    ep_ticks: int,
    nb: int,
    allow_mask: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Generate (n_episodes, ep_ticks, 1 + nb) uint8 structured unguided motor-babbling pads.

    Every allowed non-meta button receives strictly equal exploration probability (zero SM64 hints).
    Mixes 5 universal physical exploration regimes across episodes.
    """
    rng = np.random.default_rng(seed)
    allow_idxs = np.flatnonzero(allow_mask)
    pads = np.zeros((n_episodes, ep_ticks, 1 + nb), dtype=np.uint8)
    pads[:, :, 0] = STICK["center"]

    for ep in range(n_episodes):
        regime = ep % 5
        t = 0
        # Brief 10-tick opening walk in a random direction so every episode moves off spawn before probing
        init_c = int(rng.choice(OUTER_CELLS))
        pads[ep, :10, 0] = init_c
        t = 10

        while t < ep_ticks:
            if regime == 0:
                # Smooth 360-deg locomotion with sharp switches, half-speed walks, and neutral pauses
                dur = int(rng.integers(5, 16))
                c = STICK["center"] if rng.random() < 0.12 else int(rng.choice(ALL_MOVE_CELLS))
                pads[ep, t : min(ep_ticks, t + dur), 0] = c
                # Occasional single allowed button tap mid-motion
                if len(allow_idxs) > 0 and rng.random() < 0.30 and dur >= 6:
                    bi = int(rng.choice(allow_idxs))
                    b_len = int(rng.integers(1, 4))
                    b0 = t + int(rng.integers(1, max(2, dur - b_len)))
                    pads[ep, b0 : min(ep_ticks, b0 + b_len), 1 + bi] = 1
                t += dur
            elif regime == 1:
                # Stationary isolated button probes (discovers camera yaw/pitch, standing jump, etc. cleanly!)
                if rng.random() < 0.65 and len(allow_idxs) > 0:
                    # Short walk to vary scene, then stand still + press ONE button for 1..8 ticks, then pause
                    bi = int(rng.choice(allow_idxs))
                    b_len = int(rng.integers(2, 9))
                    gap_pre = int(rng.integers(3, 6))
                    gap_post = int(rng.integers(4, 8))
                    pads[ep, t : min(ep_ticks, t + gap_pre), 0] = STICK["center"]
                    t += gap_pre
                    pads[ep, t : min(ep_ticks, t + b_len), 0] = STICK["center"]
                    pads[ep, t : min(ep_ticks, t + b_len), 1 + bi] = 1
                    t += b_len
                    pads[ep, t : min(ep_ticks, t + gap_post), 0] = STICK["center"]
                    t += gap_post
                else:
                    dur = int(rng.integers(8, 16))
                    pads[ep, t : min(ep_ticks, t + dur), 0] = int(rng.choice(OUTER_CELLS))
                    t += dur
            elif regime == 2:
                # Moving + button bursts (discovers running jumps onto ledges/hills, moving pans, combos)
                dur = int(rng.integers(8, 18))
                c = int(rng.choice(OUTER_CELLS))
                pads[ep, t : min(ep_ticks, t + dur), 0] = c
                if len(allow_idxs) > 0:
                    bi = int(rng.choice(allow_idxs))
                    b_len = int(rng.integers(2, 5))
                    # Press once or twice during this movement segment
                    for k0 in (t + 2, t + 9):
                        if k0 + b_len <= min(ep_ticks, t + dur):
                            pads[ep, k0 : k0 + b_len, 1 + bi] = 1
                t += dur
            elif regime == 3:
                # Smoothly curved turning / circling arcs (CW or CCW) + occasional button
                dur = int(rng.integers(14, 28))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                omega = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.14, 0.30))
                bi = int(rng.choice(allow_idxs)) if (len(allow_idxs) > 0 and rng.random() < 0.35) else -1
                for j in range(dur):
                    if t + j >= ep_ticks:
                        break
                    pads[ep, t + j, 0] = angle_to_stick_cell(ang + omega * j)
                    if bi >= 0 and (j % 10 in (2, 3)):
                        pads[ep, t + j, 1 + bi] = 1
                t += dur
            else:
                # Long straight runs into walls/hills/obstacles followed by sharp escape direction switches
                dur = int(rng.integers(18, 30))
                c = int(rng.choice(OUTER_CELLS))
                pads[ep, t : min(ep_ticks, t + dur), 0] = c
                if len(allow_idxs) > 0 and rng.random() < 0.40:
                    bi = int(rng.choice(allow_idxs))
                    b0 = t + int(rng.integers(6, max(7, dur - 4)))
                    pads[ep, b0 : min(ep_ticks, b0 + 3), 1 + bi] = 1
                t += dur

    return pads


def collect_raw_babble_frames(
    pads: np.ndarray,
    sim_dir: Path,
    seed: int,
    gpus: tuple[int, ...],
    batch_bodies: int = 16,
) -> np.ndarray:
    """Execute babble pads on blank SM64 saves in fast lockstep (H1/H4 strict: telemetry never read!)."""
    n_ep, T, _ = pads.shape
    all_frames = np.empty((n_ep, T + 1, 240, 320, 3), dtype=np.uint8)
    for start in range(0, n_ep, batch_bodies):
        end = min(n_ep, start + batch_bodies)
        nb_cur = end - start
        env = make_sharded_fleet(
            nb_cur,
            sim_dir / f"b{start}",
            seed + 1009 * start,
            shards=min(8, nb_cur),
            gpus=gpus,
            prefix=(0, 0),
            buttons=BUTTONS,
        )
        try:
            all_frames[start:end, 0] = env.initial_frames()
            for t in range(T):
                all_frames[start:end, t + 1] = env.step(pads[start:end, t])
        finally:
            env.close()
    return all_frames


# ---------------------------------------------------------------------------
# Parallel Multi-GPU SpatialEye3D Encoder for Own-Play Episodes
# ---------------------------------------------------------------------------


def _encode_worker(
    worker_id: int,
    ep_indices: list[int],
    raw_dir: str,
    out_dir: str,
    device: str,
    profile: str,
    pca_path: str,
    run_discovery: bool,
    q: mp.Queue,
):
    eye = SpatialEye3D(profile=profile, device=device)
    pca_d = np.load(pca_path)
    pca_mean = torch.from_numpy(pca_d["pca_mean"]).to(device)
    pca_proj = torch.from_numpy(pca_d["pca_proj"]).to(device)
    c32_proj = torch.from_numpy(pca_d["c32_proj"]).to(device)

    disc = SensorimotorAvatarDiscovery(horizon_k=4) if run_discovery else None
    t0 = time.perf_counter()
    n_frames = 0

    for k_i, ep in enumerate(ep_indices):
        raw = np.load(Path(raw_dir) / f"ep_{ep:04d}.npz")
        frs = raw["frames"]  # (T+1, 240, 320, 3)
        pads = raw["pads"]  # (T, 1+nb)
        L = len(frs)

        eye.reset()
        if disc is not None and k_i > 0:
            disc.new_episode()

        grid_arr = np.zeros((L, 12, GRID_H, GRID_W), dtype=np.float16)
        pts_arr = np.zeros((L, 3, GRID_H, GRID_W), dtype=np.float16)
        dino_pca = np.zeros((L, 12, GRID_H, GRID_W), dtype=np.float16)
        dino_c32 = np.zeros((L, GRID_H, GRID_W, 32), dtype=np.float16)
        ego_vec = np.zeros((L, EGO_DIM), dtype=np.float32)
        ego_pos_w = np.zeros((L, 3), dtype=np.float32)
        ego_feet_g = np.zeros((L, 3), dtype=np.float32)
        ego_dpos_g = np.zeros((L, 3), dtype=np.float32)
        R_level = np.zeros((L, 3, 3), dtype=np.float32)
        cam_R_w = np.zeros((L, 3, 3), dtype=np.float32)
        K_norm = np.zeros((L, 3, 3), dtype=np.float32)
        cam_dyaw = np.zeros(L, dtype=np.float32)
        cam_dpit = np.zeros(L, dtype=np.float32)
        ego_h = np.zeros(L, dtype=np.float32)
        ego_spd = np.zeros(L, dtype=np.float32)
        blk = np.zeros(L, dtype=np.float32)
        is_fp = np.zeros(L, dtype=np.float32)
        is_fade = np.zeros(L, dtype=bool)
        scene_cut = np.zeros(L, dtype=bool)

        for t in range(L):
            st = eye.step(frs[t], time_gpu=False)
            if disc is not None and k_i < 6:
                disc.update(st, pads[t - 1] if t > 0 else None)
            grid_arr[t] = st.grid_15x20.astype(np.float16)
            p15 = F.adaptive_avg_pool2d(
                torch.from_numpy(st.points_grav.transpose(2, 0, 1)[None].astype(np.float32)), (GRID_H, GRID_W)
            )[0].numpy()
            pts_arr[t] = p15.astype(np.float16)

            if st.dino_patches is not None:
                dp = torch.from_numpy(st.dino_patches).to(device).float()  # (15, 20, 768)
                z12 = torch.matmul(dp - pca_mean, pca_proj).clamp(-4.0, 4.0).permute(2, 0, 1)
                dino_pca[t] = z12.half().cpu().numpy()
                dc = dp - dp.mean(dim=(0, 1), keepdim=True)
                dc = F.normalize(dc, dim=-1)
                zc = F.normalize(torch.matmul(dc, c32_proj), dim=-1)
                dino_c32[t] = zc.half().cpu().numpy()

            ego_vec[t] = extract_ego_vec(st)
            ego_pos_w[t] = st.ego_pos_world
            ego_feet_g[t] = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, np.float32)
            ego_dpos_g[t] = st.ego_dpos_grav
            R_level[t] = st.R_level
            cam_R_w[t] = st.cam_R_world
            K_norm[t] = st.K_norm if st.K_norm is not None else np.eye(3, dtype=np.float32)
            cam_dyaw[t] = st.cam_dyaw_deg
            cam_dpit[t] = st.cam_dpitch_deg
            ego_h[t] = st.ego_height_above_ground
            ego_spd[t] = st.ego_speed_xz
            blk[t] = st.blocked_score
            is_fp[t] = float(st.is_first_person)
            is_fade[t] = st.is_fade
            scene_cut[t] = st.scene_cut
            n_frames += 1

        np.savez(
            Path(out_dir) / f"enc_{ep:04d}.npz",
            pads=pads.astype(np.uint8),
            grid=grid_arr,
            pts=pts_arr,
            dino_pca=dino_pca,
            dino_c32=dino_c32,
            ego_vec=ego_vec,
            ego_pos_w=ego_pos_w,
            ego_feet_g=ego_feet_g,
            ego_dpos_g=ego_dpos_g,
            R_level=R_level,
            cam_R_w=cam_R_w,
            K_norm=K_norm,
            cam_dyaw=cam_dyaw,
            cam_dpit=cam_dpit,
            ego_h=ego_h,
            ego_spd=ego_spd,
            blk=blk,
            is_fp=is_fp,
            is_fade=is_fade,
            scene_cut=scene_cut,
        )

    disc_res = disc.infer_body() if disc is not None else None
    dt = time.perf_counter() - t0
    q.put((worker_id, n_frames, dt, disc_res))


def fit_own_play_pca(raw_dir: Path, n_ep: int, device: str, out_path: Path) -> dict:
    """Fit orthogonal DINOv3 PCA (12-d context + 32-d centered similarity basis) strictly on own play."""
    from couch.perception.encoder import Eyes

    eyes = Eyes(torch.device(device), hw=(240, 320), batch_size=1)
    rng = np.random.default_rng(17)
    raw_list, cen_list = [], []
    ep_pick = np.linspace(0, n_ep - 1, min(n_ep, 24)).round().astype(int)
    for ep in ep_pick:
        frs = np.load(raw_dir / f"ep_{ep:04d}.npz")["frames"]
        ts = rng.choice(len(frs), size=min(12, len(frs)), replace=False)
        for t in ts:
            p, _ = eyes(frs[int(t)])
            pf = p[0].float().view(GRID_H, GRID_W, 768)
            raw_list.append(pf.reshape(-1, 768)[::5].cpu())
            pc = F.normalize(pf - pf.mean(dim=(0, 1), keepdim=True), dim=-1)
            cen_list.append(pc.reshape(-1, 768)[::5].cpu())
    del eyes
    torch.cuda.empty_cache()

    X = torch.cat(raw_list, dim=0).to(device)
    mu = X.mean(dim=0)
    xc = X - mu
    cov = (xc.T @ xc) / len(X)
    val, vec = torch.linalg.eigh(cov)
    top_val = val.flip(0)[:12].clamp_min(1e-6)
    top_vec = vec.flip(1)[:, :12]
    pca_proj = (top_vec / top_val.sqrt()).cpu().numpy().astype(np.float32)
    pca_mean = mu.cpu().numpy().astype(np.float32)

    Xc = torch.cat(cen_list, dim=0).to(device)
    cov_c = (Xc.T @ Xc) / len(Xc)
    _, vec_c = torch.linalg.eigh(cov_c)
    c32_proj = vec_c.flip(1)[:, :32].cpu().numpy().astype(np.float32)

    np.savez(out_path, pca_mean=pca_mean, pca_proj=pca_proj, c32_proj=c32_proj)
    return dict(pca_mean=pca_mean, pca_proj=pca_proj, c32_proj=c32_proj)


def encode_episodes_parallel(
    raw_dir: Path,
    enc_dir: Path,
    n_ep: int,
    pca_path: Path,
    devices: list[str],
    profile: str,
) -> dict | None:
    enc_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    shards = [list(range(w, n_ep, len(devices))) for w in range(len(devices))]
    procs = []
    for w, (dev, eps) in enumerate(zip(devices, shards, strict=True)):
        if not eps:
            continue
        p = ctx.Process(
            target=_encode_worker,
            args=(w, eps, str(raw_dir), str(enc_dir), dev, profile, str(pca_path), w == 0, q),
        )
        p.start()
        procs.append(p)
    disc_res = None
    tot_f = 0
    t_wall = time.perf_counter()
    for _ in procs:
        wid, nf, dt, dr = q.get()
        tot_f += nf
        if dr is not None:
            disc_res = dr
        print(f"  encode worker {wid}: {nf} frames in {dt:.1f}s ({nf/max(dt,1e-3):.1f} fps)", flush=True)
    for p in procs:
        p.join()
    wall = time.perf_counter() - t_wall
    print(f"Encoded {tot_f} frames across {len(procs)} workers in {wall:.1f}s ({tot_f/max(wall,1e-3):.1f} fps)", flush=True)
    return disc_res


# ---------------------------------------------------------------------------
# Phase 2: Active Self-Supervised Motor Practice (Zero Telemetry, Own Goals!)
# ---------------------------------------------------------------------------


def collect_active_practice_episodes(
    ckpt_path: Path,
    enc_dir: Path,
    pca_path: Path,
    n_ep: int,
    ep_ticks: int,
    sim_dir: Path,
    seed: int,
    gpus: tuple[int, ...],
    device: str,
    profile: str,
    planner_mode: str = "mpc",
):
    """Run closed-loop self-generated 3D motor practice using Phase 1's own models (zero telemetry!)
    and save compact SpatialState3D enc_XXXX.npz directly (zero redundant re-encoding!)."""
    enc_dir.mkdir(parents=True, exist_ok=True)
    pca_d = np.load(pca_path)
    pca_mean = torch.from_numpy(pca_d["pca_mean"]).to(device)
    pca_proj = torch.from_numpy(pca_d["pca_proj"]).to(device)
    c32_proj = torch.from_numpy(pca_d["c32_proj"]).to(device)

    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    arm = Gate1MotorArm(
        ckpt=str(ckpt_path),
        buttons=BUTTONS,
        allowed=keep,
        device=device,
        seed=seed,
        profile=profile,
        planner_mode=planner_mode,
        prior_weight=0.25,
    )
    rng = np.random.default_rng(seed + 888)
    batch = min(8, n_ep)
    ep_out = 0
    t_start = time.perf_counter()

    def _record_tick(buf: dict, b: int, t_i: int, st):
        buf["grid"][b, t_i] = st.grid_15x20.astype(np.float16)
        p15 = F.adaptive_avg_pool2d(
            torch.from_numpy(st.points_grav.transpose(2, 0, 1)[None].astype(np.float32)), (GRID_H, GRID_W)
        )[0].numpy()
        buf["pts"][b, t_i] = p15.astype(np.float16)
        if st.dino_patches is not None:
            dp = torch.from_numpy(st.dino_patches).to(device).float()
            z12 = torch.matmul(dp - pca_mean, pca_proj).clamp(-4.0, 4.0).permute(2, 0, 1)
            buf["dino_pca"][b, t_i] = z12.half().cpu().numpy()
            dc = F.normalize(dp - dp.mean(dim=(0, 1), keepdim=True), dim=-1)
            buf["dino_c32"][b, t_i] = F.normalize(torch.matmul(dc, c32_proj), dim=-1).half().cpu().numpy()
        buf["ego_vec"][b, t_i] = extract_ego_vec(st)
        buf["ego_pos_w"][b, t_i] = st.ego_pos_world
        buf["ego_feet_g"][b, t_i] = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, np.float32)
        buf["ego_dpos_g"][b, t_i] = st.ego_dpos_grav
        buf["R_level"][b, t_i] = st.R_level
        buf["cam_R_w"][b, t_i] = st.cam_R_world
        buf["K_norm"][b, t_i] = st.K_norm if st.K_norm is not None else np.eye(3, dtype=np.float32)
        buf["cam_dyaw"][b, t_i] = st.cam_dyaw_deg
        buf["cam_dpit"][b, t_i] = st.cam_dpitch_deg
        buf["ego_h"][b, t_i] = st.ego_height_above_ground
        buf["ego_spd"][b, t_i] = st.ego_speed_xz
        buf["blk"][b, t_i] = st.blocked_score
        buf["is_fp"][b, t_i] = float(st.is_first_person)
        buf["is_fade"][b, t_i] = st.is_fade
        buf["scene_cut"][b, t_i] = st.scene_cut

    try:
        for start in range(0, n_ep, batch):
            nb_cur = min(batch, n_ep - start)
            env = make_sharded_fleet(
                nb_cur,
                sim_dir / f"p2_b{start}",
                seed + 2027 * start,
                shards=min(4, nb_cur),
                gpus=gpus,
                prefix=(0, 0),
                buttons=BUTTONS,
            )
            try:
                arm.reset(nb_cur)
                frames = env.initial_frames().copy()
                still = np.zeros((nb_cur, 1 + len(BUTTONS)), dtype=np.uint8)
                still[:, 0] = STICK["center"]
                w_dirs = rng.choice([STICK["forward"], STICK["forward_left"], STICK["forward_right"], STICK["left"], STICK["right"]], size=nb_cur)
                for _ in range(16):
                    aw = still.copy()
                    aw[:, 0] = w_dirs
                    frames = env.step(aw).copy()
                for _ in range(3):
                    arm.warm(frames)
                    frames = env.step(still).copy()

                L = ep_ticks + 1
                buf = dict(
                    grid=np.zeros((nb_cur, L, 12, GRID_H, GRID_W), dtype=np.float16),
                    pts=np.zeros((nb_cur, L, 3, GRID_H, GRID_W), dtype=np.float16),
                    dino_pca=np.zeros((nb_cur, L, 12, GRID_H, GRID_W), dtype=np.float16),
                    dino_c32=np.zeros((nb_cur, L, GRID_H, GRID_W, 32), dtype=np.float16),
                    ego_vec=np.zeros((nb_cur, L, EGO_DIM), dtype=np.float32),
                    ego_pos_w=np.zeros((nb_cur, L, 3), dtype=np.float32),
                    ego_feet_g=np.zeros((nb_cur, L, 3), dtype=np.float32),
                    ego_dpos_g=np.zeros((nb_cur, L, 3), dtype=np.float32),
                    R_level=np.zeros((nb_cur, L, 3, 3), dtype=np.float32),
                    cam_R_w=np.zeros((nb_cur, L, 3, 3), dtype=np.float32),
                    K_norm=np.zeros((nb_cur, L, 3, 3), dtype=np.float32),
                    cam_dyaw=np.zeros((nb_cur, L), dtype=np.float32),
                    cam_dpit=np.zeros((nb_cur, L), dtype=np.float32),
                    ego_h=np.zeros((nb_cur, L), dtype=np.float32),
                    ego_spd=np.zeros((nb_cur, L), dtype=np.float32),
                    blk=np.zeros((nb_cur, L), dtype=np.float32),
                    is_fp=np.zeros((nb_cur, L), dtype=np.float32),
                    is_fade=np.zeros((nb_cur, L), dtype=bool),
                    scene_cut=np.zeros((nb_cur, L), dtype=bool),
                )
                ep_pads = np.empty((nb_cur, ep_ticks, 1 + len(BUTTONS)), dtype=np.uint8)
                next_goal_t = np.zeros(nb_cur, dtype=np.int64)

                for t in range(ep_ticks):
                    for b in range(nb_cur):
                        st_b = arm._last_states[b]
                        arrived = bool(arm._last_intents[b] and arm._last_intents[b].get("arrived", False))
                        if t >= next_goal_t[b] or (arrived and t > 4):
                            if st_b is not None and not st_b.is_fade:
                                _assign_self_proposed_goal(arm, b, st_b, rng)
                            next_goal_t[b] = t + int(rng.integers(38, 62))

                    pad = arm.act(frames, first=np.zeros(nb_cur, dtype=bool))
                    for b in range(nb_cur):
                        _record_tick(buf, b, t, arm._last_states[b])
                        if rng.random() < 0.06:
                            pad[b, 0] = int(rng.choice(OUTER_CELLS))
                    pad[:, 1:] &= keep.astype(np.uint8)[None, :]
                    ep_pads[:, t] = pad
                    arm.observe(pad)
                    frames = env.step(pad).copy()

                # Final frame t = ep_ticks
                arm.warm(frames)
                for b in range(nb_cur):
                    _record_tick(buf, b, ep_ticks, arm._last_states[b])
                    np.savez(
                        enc_dir / f"enc_{ep_out:04d}.npz",
                        pads=ep_pads[b].astype(np.uint8),
                        **{k: v[b] for k, v in buf.items()},
                    )
                    ep_out += 1
                print(f"  Phase 2 practice batch {start+nb_cur}/{n_ep} ({time.perf_counter()-t_start:.1f}s)", flush=True)
            finally:
                env.close()
    finally:
        arm.close()
    print(f"Collected & encoded {ep_out} active self-practice episodes ({ep_out * ep_ticks} ticks) in {time.perf_counter()-t_start:.1f}s", flush=True)


def _assign_self_proposed_goal(arm: Gate1MotorArm, b: int, st, rng: np.random.Generator):
    """Agent proposes its OWN 3D goal strictly from SpatialState3D (zero telemetry!)."""
    H, W = st.depth_m.shape
    feet = st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
    rel = st.points_grav - feet[None, None, :]
    dist_xz = np.hypot(rel[..., 0], rel[..., 2])
    ys = (np.arange(H, dtype=np.float32) + 0.5) / H
    xs = (np.arange(W, dtype=np.float32) + 0.5) / W
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    in_box = (Y >= 0.16) & (Y <= 0.84) & (X >= 0.10) & (X <= 0.90) & st.valid_mask & (~st.avatar_mask)

    if st.blocked_score > 0.68:
        arm._trackers[b].set_intent("recover", st=st)
        arm._h[:, b, :].zero_()
        return

    roll = float(rng.random())
    if roll < 0.14:
        deg = float(rng.choice([-110.0, -85.0, 85.0, 110.0]))
        arm._trackers[b].set_intent("look", param=deg, st=st)
    elif roll < 0.30:
        objs = extract_foreground_objects(st, max_objects=6)
        av_uv = st.avatar_uv if st.has_avatar else np.array([-1.0, -1.0])
        cands = [o for o in objs if float(np.hypot(o["uv"][0] - av_uv[0], o["uv"][1] - av_uv[1])) >= 0.12 and 2.5 <= o["depth_m"] <= 11.0]
        side = float(rng.choice([-1.0, 1.0]))
        if cands:
            o = cands[int(rng.integers(0, len(cands)))]
            arm._trackers[b].set_intent("orbit", uv=o["uv"], param=side, st=st)
        else:
            arm._trackers[b].set_intent("orbit", rel_3d=np.array([0.0, 0.0, 5.0], np.float32), param=side, st=st)
    elif roll < 0.60:
        # Elevated ledge / doorway self-target!
        cand = in_box & (st.ledge_mask | st.doorway_mask) & (dist_xz >= 3.5) & (dist_xz <= 12.0) & (rel[..., 1] >= 0.35)
        if cand.sum() < 20:
            cand = in_box & st.walkable_mask & (dist_xz >= 4.0) & (dist_xz <= 12.0)
        if cand.sum() >= 10:
            cy, cx = np.nonzero(cand)
            k = int(rng.integers(0, len(cy)))
            arm._trackers[b].set_intent("goto", uv=np.array([(cx[k] + 0.5) / W, (cy[k] + 0.5) / H], np.float32), st=st)
        else:
            arm._trackers[b].set_intent("goto", rel_3d=np.array([0.0, 0.5, 5.0], np.float32), st=st)
    else:
        # Arbitrary 360-deg visible walkable spot (or off-screen relative 3D point 20% of the time!)
        if rng.random() < 0.20:
            ang = float(rng.uniform(-math.pi, math.pi))
            r = float(rng.uniform(3.5, 9.0))
            arm._trackers[b].set_intent("goto", rel_3d=np.array([r * math.sin(ang), 0.0, r * math.cos(ang)], np.float32), st=st)
        else:
            cand = in_box & st.walkable_mask & (~st.cliff_mask) & (dist_xz >= 3.5) & (dist_xz <= 12.0)
            if cand.sum() >= 10:
                cy, cx = np.nonzero(cand)
                k = int(rng.integers(0, len(cy)))
                arm._trackers[b].set_intent("goto", uv=np.array([(cx[k] + 0.5) / W, (cy[k] + 0.5) / H], np.float32), st=st)
            else:
                arm._trackers[b].set_intent("goto", rel_3d=np.array([0.0, 0.0, 5.0], np.float32), st=st)
    arm._h[:, b, :].zero_()


# ---------------------------------------------------------------------------
# Dataset Loader + Self-Supervised 3D Dynamics Trainer + 3D Hindsight Policy Trainer
# ---------------------------------------------------------------------------


def load_encoded_episodes(enc_dirs: list[Path]) -> list[dict]:
    eps = []
    for d in enc_dirs:
        for p in sorted(d.glob("enc_*.npz")):
            z = np.load(p)
            eps.append({k: z[k] for k in z.files})
    return eps


def build_dynamics_windows(eps: list[dict], ep_indices: list[int], H: int = HORIZON) -> dict:
    """Pre-index all valid H-tick windows (no fade/cut crossings) in anchor-t gravity-aligned frame."""
    idx_list = []
    cum_dpos_list = []
    cum_dyaw_list = []
    cum_dpit_list = []
    ego_h_list = []
    blk_list = []
    spd_list = []
    act_seq_list = []
    first_stick_list = []
    first_btn_list = []
    is_switch_list = []

    for ei in ep_indices:
        ep = eps[ei]
        pads = ep["pads"]  # (T, 1+nb)
        T = len(pads)
        pos_w = ep["ego_pos_w"]  # (T+1, 3)
        R_lvl = ep["R_level"]  # (T+1, 3, 3)
        R_cw = ep["cam_R_w"]  # (T+1, 3, 3)
        dyaw = ep["cam_dyaw"]  # (T+1,)
        dpit = ep["cam_dpit"]  # (T+1,)
        eh = ep["ego_h"]  # (T+1,)
        spd = ep["ego_spd"]  # (T+1,)
        blk = ep["blk"]  # (T+1,)
        bad = ep["is_fade"] | ep["scene_cut"]

        s_cont = stick_vecs_batch(pads[:, 0])  # (T, 3)
        b_cont = (pads[:, 1:] > 0).astype(np.float32)  # (T, nb)
        a_all = np.concatenate([s_cont, b_cont], axis=-1)  # (T, 3+nb)

        for t in range(1, T - H):
            if bad[t : t + H + 1].any():
                continue
            M = R_lvl[t].astype(np.float64) @ R_cw[t].astype(np.float64)
            dp_w = (pos_w[t + 1 : t + H + 1] - pos_w[t : t + 1]).astype(np.float64)
            dp_g = (dp_w @ M.T).astype(np.float32)  # (H, 3) meters
            if not np.isfinite(dp_g).all() or float(np.abs(dp_g).max()) > 25.0:
                continue

            cdy = np.cumsum(dyaw[t + 1 : t + H + 1], axis=0).astype(np.float32) / 45.0
            cdp = np.cumsum(dpit[t + 1 : t + H + 1], axis=0).astype(np.float32) / 30.0
            sw = bool(pads[t, 0] != pads[t - 1, 0] or not np.array_equal(pads[t, 1:], pads[t - 1, 1:]))

            idx_list.append((ei, t))
            cum_dpos_list.append(dp_g)
            cum_dyaw_list.append(cdy)
            cum_dpit_list.append(cdp)
            ego_h_list.append(eh[t + 1 : t + H + 1].astype(np.float32))
            blk_list.append((blk[t + 1 : t + H + 1] > 0.65).astype(np.float32))
            spd_list.append(spd[t + 1 : t + H + 1].astype(np.float32))
            act_seq_list.append(a_all[t : t + H])
            first_stick_list.append(int(pads[t, 0]))
            first_btn_list.append(b_cont[t])
            is_switch_list.append(sw)

    return dict(
        idx=np.array(idx_list, dtype=np.int32),
        cum_dpos=np.stack(cum_dpos_list, axis=0),
        cum_dyaw=np.stack(cum_dyaw_list, axis=0),
        cum_dpit=np.stack(cum_dpit_list, axis=0),
        ego_h=np.stack(ego_h_list, axis=0),
        blk=np.stack(blk_list, axis=0),
        spd=np.stack(spd_list, axis=0),
        act_seq=np.stack(act_seq_list, axis=0),
        first_stick=np.array(first_stick_list, dtype=np.int64),
        first_btn=np.stack(first_btn_list, axis=0),
        is_switch=np.array(is_switch_list, dtype=bool),
    )


def train_dynamics_model(
    dyn: ActionEffect3DNet,
    eps: list[dict],
    tr_win: dict,
    va_win: dict,
    allow_mask: np.ndarray,
    device: torch.device,
    steps: int = 1800,
    batch_size: int = 128,
    lr: float = 1.2e-3,
) -> dict:
    opt = torch.optim.AdamW(dyn.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    allow_t = torch.from_numpy(allow_mask.astype(np.float32)).to(device)
    rng = np.random.default_rng(101)
    N_tr = len(tr_win["idx"])
    # Upweight action-switch boundaries (2.5x) so dynamics NEVER learns a prev-velocity shortcut!
    probs = np.where(tr_win["is_switch"], 2.5, 1.0)
    probs = probs / probs.sum()

    def fetch_batch(win: dict, ids: np.ndarray):
        g = np.stack([eps[int(win["idx"][i, 0])]["grid"][int(win["idx"][i, 1])] for i in ids], axis=0).astype(np.float32)
        d = np.stack([eps[int(win["idx"][i, 0])]["dino_pca"][int(win["idx"][i, 1])] for i in ids], axis=0).astype(np.float32)
        e = np.stack([eps[int(win["idx"][i, 0])]["ego_vec"][int(win["idx"][i, 1])] for i in ids], axis=0).astype(np.float32)
        return (
            torch.from_numpy(g).to(device),
            torch.from_numpy(d).to(device),
            torch.from_numpy(e).to(device),
            torch.from_numpy(win["act_seq"][ids]).to(device),
            torch.from_numpy(win["cum_dpos"][ids]).to(device),
            torch.from_numpy(win["cum_dyaw"][ids]).to(device),
            torch.from_numpy(win["cum_dpit"][ids]).to(device),
            torch.from_numpy(win["ego_h"][ids]).to(device),
            torch.from_numpy(win["blk"][ids]).to(device),
            torch.from_numpy(win["spd"][ids]).to(device),
            torch.from_numpy(win["first_stick"][ids]).to(device),
            torch.from_numpy(win["first_btn"][ids]).to(device),
        )

    dyn.train()
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        ids = rng.choice(N_tr, size=batch_size, replace=True, p=probs)
        g, d, e, a_seq, y_dp, y_dy, y_dpit, y_h, y_blk, y_spd, y_st, y_bt = fetch_batch(tr_win, ids)

        h_sc = dyn.encode_scene(g, d, e)
        pred = dyn.rollout(h_sc, a_seq)

        # Multi-horizon cumulative + per-step losses
        y_step_dp = torch.cat([y_dp[:, :1], y_dp[:, 1:] - y_dp[:, :-1]], dim=1)
        l_dpos = F.smooth_l1_loss(pred["cum_dpos"], y_dp, beta=0.5) + 0.5 * F.smooth_l1_loss(pred["step_dpos"], y_step_dp, beta=0.25)
        l_dyaw = F.smooth_l1_loss(pred["cum_dyaw"], y_dy, beta=0.2)
        l_dpit = F.smooth_l1_loss(pred["cum_dpitch"], y_dpit, beta=0.2)
        l_h = F.smooth_l1_loss(pred["ego_height"], y_h, beta=0.2)
        l_blk = F.binary_cross_entropy_with_logits(pred["blocked_logit"], y_blk)
        l_spd = F.smooth_l1_loss(pred["speed_xz"], y_spd, beta=0.2)

        # Auxiliary inverse 3D dynamics head (5-tick effect -> first action)
        eff5 = torch.cat([y_dp[:, 4, :], y_dy[:, 4:5], y_h[:, :5].max(dim=1, keepdim=True).values], dim=-1)
        inv_s, inv_b = dyn.predict_inverse(h_sc, eff5)
        l_inv = F.cross_entropy(inv_s, y_st, label_smoothing=0.04) + (
            F.binary_cross_entropy_with_logits(inv_b, y_bt, reduction="none") * allow_t[None, :]
        ).sum(dim=-1).mean()

        loss = 2.0 * l_dpos + 1.5 * l_dyaw + 0.6 * l_dpit + 1.2 * l_h + 0.8 * l_blk + 0.4 * l_spd + 0.25 * l_inv

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dyn.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 450 == 0 or step == steps:
            print(
                f"  [Dyn step {step:4d}/{steps}] loss={loss.item():.4f} dpos={l_dpos.item():.4f} "
                f"dyaw={l_dyaw.item():.4f} h={l_h.item():.4f} blk={l_blk.item():.4f} inv={l_inv.item():.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    # Rigorous held-out validation + Counterfactual Action-Sensitivity Acid Test
    dyn.eval()
    N_va = len(va_win["idx"])
    eval_ids = np.arange(N_va)
    p_dp_all, y_dp_all, p_dy_all, y_dy_all, p_h_all, y_h_all, p_blk_all, y_blk_all = [], [], [], [], [], [], [], []
    with torch.inference_mode():
        for s0 in range(0, N_va, 256):
            ids = eval_ids[s0 : s0 + 256]
            g, d, e, a_seq, y_dp, y_dy, _, y_h, y_blk, _, _, _ = fetch_batch(va_win, ids)
            pred = dyn.rollout(dyn.encode_scene(g, d, e), a_seq)
            p_dp_all.append(pred["cum_dpos"].cpu().numpy())
            y_dp_all.append(y_dp.cpu().numpy())
            p_dy_all.append(pred["cum_dyaw"].cpu().numpy())
            y_dy_all.append(y_dy.cpu().numpy())
            p_h_all.append(pred["ego_height"].cpu().numpy())
            y_h_all.append(y_h.cpu().numpy())
            p_blk_all.append(torch.sigmoid(pred["blocked_logit"]).cpu().numpy())
            y_blk_all.append(y_blk.cpu().numpy())

    p_dp = np.concatenate(p_dp_all, axis=0)
    y_dp = np.concatenate(y_dp_all, axis=0)
    p_dy = np.concatenate(p_dy_all, axis=0) * 45.0
    y_dy = np.concatenate(y_dy_all, axis=0) * 45.0
    p_h = np.concatenate(p_h_all, axis=0)
    y_h = np.concatenate(y_h_all, axis=0)
    p_blk = np.concatenate(p_blk_all, axis=0)
    y_blk = np.concatenate(y_blk_all, axis=0)
    sw_m = va_win["is_switch"]

    def _dir_cos(a, b):
        axz, bxz = a[:, [0, 2]], b[:, [0, 2]]
        na, nb_ = np.linalg.norm(axz, axis=-1), np.linalg.norm(bxz, axis=-1)
        m = (na > 0.25) & (nb_ > 0.25)
        return float(np.mean(np.sum(axz[m] * bxz[m], axis=-1) / (na[m] * nb_[m]))) if m.any() else 0.0

    def _auc(pos, neg):
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        s = np.concatenate([pos, neg])
        order = np.argsort(s)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(s) + 1)
        return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))

    # Counterfactual sensitivity on 64 held-out scenes: hold scene fixed, vary candidate action!
    cf_ids = eval_ids[: min(64, N_va)]
    g_cf, d_cf, e_cf, *_ = fetch_batch(va_win, cf_ids)
    with torch.inference_mode():
        h_cf = dyn.encode_scene(g_cf, d_cf, e_cf)
        cf_res = {}
        for name, cell, bi in [
            ("fwd", STICK["forward"], -1),
            ("back", STICK["back"], -1),
            ("right", STICK["right"], -1),
            ("left", STICK["left"], -1),
            ("jump", STICK["forward"], int(dyn.disc_jump_btn.item())),
            ("cam_r", STICK["center"], int(dyn.disc_cam_right_btn.item())),
            ("cam_l", STICK["center"], int(dyn.disc_cam_left_btn.item())),
        ]:
            aseq = np.zeros((len(cf_ids), dyn.horizon, dyn.act_dim), dtype=np.float32)
            aseq[:, :, :3] = stick_vec(cell)[None, None, :]
            if 0 <= bi < dyn.nb:
                aseq[:, :4, 3 + bi] = 1.0
            pr = dyn.rollout(h_cf, torch.from_numpy(aseq).to(device))
            dp10 = pr["cum_dpos"][:, 9, :].mean(dim=0).cpu().numpy()
            cf_res[name] = dict(
                dx10=round(float(dp10[0]), 2),
                dy10=round(float(dp10[1]), 2),
                dz10=round(float(dp10[2]), 2),
                dyaw10=round(float(pr["cum_dyaw"][:, 9].mean().item() * 45.0), 1),
                max_h=round(float(pr["ego_height"].max(dim=1).values.mean().item()), 2),
            )

    val_metrics = dict(
        val_windows=int(N_va),
        val_switch_windows=int(sw_m.sum()),
        dpos5_rmse=round(float(np.sqrt(np.mean((p_dp[:, 4] - y_dp[:, 4]) ** 2))), 3),
        dpos15_rmse=round(float(np.sqrt(np.mean((p_dp[:, 14] - y_dp[:, 14]) ** 2))), 3),
        dpos5_cos=round(_dir_cos(p_dp[:, 4], y_dp[:, 4]), 3),
        dpos5_switch_cos=round(_dir_cos(p_dp[sw_m, 4], y_dp[sw_m, 4]), 3),
        dpos15_cos=round(_dir_cos(p_dp[:, 14], y_dp[:, 14]), 3),
        dyaw5_r=round(float(np.corrcoef(p_dy[:, 4], y_dy[:, 4])[0, 1]), 3),
        dyaw15_r=round(float(np.corrcoef(p_dy[:, 14], y_dy[:, 14])[0, 1]), 3),
        height_r=round(float(np.corrcoef(p_h.ravel(), y_h.ravel())[0, 1]), 3),
        blocked_auc=round(_auc(p_blk[y_blk > 0.5], p_blk[y_blk <= 0.5]), 3),
        counterfactual=cf_res,
    )
    print(f"Dynamics HELD-OUT VAL: {json.dumps(val_metrics)}", flush=True)
    return val_metrics


# ---------------------------------------------------------------------------
# 3D Gravity-Aligned Hindsight Relabeling Policy Trainer
# ---------------------------------------------------------------------------


def build_hindsight_index(eps: list[dict], ep_indices: list[int], seq_len: int = 12) -> dict:
    """Index diverse hindsight training tuples across GOTO (8 azimuth sectors + ledges), LOOK, ORBIT, RECOVER."""
    goto_sectors: list[list[tuple]] = [[] for _ in range(8)]
    ledge_pool: list[tuple] = []
    look_pool: list[tuple] = []
    orbit_pool: list[tuple] = []
    recover_pool: list[tuple] = []

    for ei in ep_indices:
        ep = eps[ei]
        T = len(ep["pads"])
        pos_w = ep["ego_pos_w"]
        R_lvl = ep["R_level"]
        R_cw = ep["cam_R_w"]
        dyaw = ep["cam_dyaw"]
        eh = ep["ego_h"]
        blk = ep["blk"]
        bad = ep["is_fade"] | ep["scene_cut"]

        for t0 in range(1, T - seq_len - 4):
            if bad[t0 : t0 + seq_len + 1].any():
                continue

            # 1. LOOK hindsight: significant camera yaw with low ego XZ drift
            for K in (8, 14, 20):
                t_end = t0 + K
                if t_end >= T or bad[t0 : t_end + 1].any():
                    continue
                net_yaw = float(dyaw[t0 + 1 : t_end + 1].sum())
                drift_xz = float(np.hypot(pos_w[t_end, 0] - pos_w[t0, 0], pos_w[t_end, 2] - pos_w[t0, 2]))
                if abs(net_yaw) >= 14.0 and drift_xz < 1.35:
                    look_pool.append((ei, t0, t_end, net_yaw))
                    break

            # 2. RECOVER hindsight: starts blocked, escapes cleanly with low end blockage
            if blk[t0] > 0.52:
                for K in (12, 18, 24):
                    t_end = t0 + K
                    if t_end >= T or bad[t0 : t_end + 1].any():
                        continue
                    disp = float(np.hypot(pos_w[t_end, 0] - pos_w[t0, 0], pos_w[t_end, 2] - pos_w[t0, 2]))
                    if disp >= 1.4 and blk[t_end] < 0.42:
                        recover_pool.append((ei, t0, t_end, disp))
                        break

            # 3. GOTO & LEDGE & ORBIT hindsight across multiple horizons
            for K in (6, 12, 20, 28):
                t_end = t0 + K
                if t_end >= T or bad[t0 : t_end + 1].any():
                    continue
                dp_w = pos_w[t_end] - pos_w[t0]
                M0 = R_lvl[t0].astype(np.float64) @ R_cw[t0].astype(np.float64)
                rel0 = (M0 @ dp_w.astype(np.float64)).astype(np.float32)
                dist_xz = math.hypot(float(rel0[0]), float(rel0[2]))
                dy_g = float(rel0[1])

                # Path directness filter: never imitate wandering loops or wall-slamming segments!
                step_d = np.linalg.norm(np.diff(pos_w[t0 : t_end + 1][:, [0, 2]], axis=0), axis=-1)
                path_len = float(step_d.sum())
                direct = dist_xz / max(path_len, 0.25)
                mean_blk = float(blk[t0 + 1 : min(t0 + seq_len + 1, t_end + 1)].mean())

                if dy_g >= 0.30 and (dist_xz >= 0.6 or float(eh[t0 + 1 : t_end + 1].max()) > 0.45) and mean_blk < 0.55:
                    ledge_pool.append((ei, t0, t_end, direct))

                if dist_xz >= 0.9 and direct >= 0.52 and mean_blk < 0.52:
                    ang = math.atan2(float(rel0[0]), float(rel0[2]))
                    sec = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
                    goto_sectors[sec].append((ei, t0, t_end, direct))

                # Curved arc -> synthetic ORBIT training example!
                if K in (12, 20) and dist_xz >= 1.8 and 0.48 <= direct <= 0.90 and mean_blk < 0.48:
                    mid = (t0 + t_end) // 2
                    p0_xz = pos_w[t0, [0, 2]]
                    pm_xz = pos_w[mid, [0, 2]]
                    p1_xz = pos_w[t_end, [0, 2]]
                    v1 = pm_xz - p0_xz
                    v2 = p1_xz - pm_xz
                    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
                    if abs(cross) > 0.45:
                        orbit_pool.append((ei, t0, t_end, 1.0 if cross < 0 else -1.0))

    return dict(
        goto_sectors=goto_sectors,
        ledge=ledge_pool,
        look=look_pool,
        orbit=orbit_pool,
        recover=recover_pool,
    )


def _sample_policy_batch(
    eps: list[dict],
    pools: dict,
    batch_size: int,
    seq_len: int,
    nb: int,
    rng: np.random.Generator,
    training: bool = True,
) -> dict[str, np.ndarray]:
    """Assemble one 360-deg balanced multi-intent 3D hindsight batch using EXACT live build_goal_tensors()."""
    grid_b = np.zeros((batch_size, seq_len, 12, GRID_H, GRID_W), dtype=np.float32)
    canv_b = np.zeros((batch_size, seq_len, TARGET_CH, GRID_H, GRID_W), dtype=np.float32)
    dino_b = np.zeros((batch_size, seq_len, 12, GRID_H, GRID_W), dtype=np.float32)
    prop_b = np.zeros((batch_size, seq_len, EGO_DIM + 16 + 3 + nb), dtype=np.float32)
    tgt_s = np.zeros((batch_size, seq_len), dtype=np.int64)
    tgt_b = np.zeros((batch_size, seq_len, nb), dtype=np.float32)
    tgt_arr = np.zeros((batch_size, seq_len), dtype=np.float32)
    mask_w = np.zeros((batch_size, seq_len), dtype=np.float32)

    nonempty_secs = [s for s in range(8) if len(pools["goto_sectors"][s]) > 0]
    has_ledge = len(pools["ledge"]) > 0
    has_look = len(pools["look"]) > 0
    has_orbit = len(pools["orbit"]) > 0
    has_rec = len(pools["recover"]) > 0

    for bi in range(batch_size):
        roll = float(rng.random())
        if roll < 0.16 and has_look:
            mode = "look"
            ei, t0, t_end, _ = pools["look"][int(rng.integers(0, len(pools["look"])))]
        elif roll < 0.28 and has_rec:
            mode = "recover"
            ei, t0, t_end, _ = pools["recover"][int(rng.integers(0, len(pools["recover"])))]
        elif roll < 0.40 and has_orbit:
            mode = "orbit"
            ei, t0, t_end, _ = pools["orbit"][int(rng.integers(0, len(pools["orbit"])))]
        elif roll < 0.58 and has_ledge:
            mode = "goto"
            ei, t0, t_end, _ = pools["ledge"][int(rng.integers(0, len(pools["ledge"])))]
        else:
            mode = "goto"
            sec = nonempty_secs[int(rng.integers(0, len(nonempty_secs)))]
            pool_s = pools["goto_sectors"][sec]
            ei, t0, t_end, _ = pool_s[int(rng.integers(0, len(pool_s)))]

        ep = eps[ei]
        pos_w = ep["ego_pos_w"]
        feet_g = ep["ego_feet_g"]
        R_lvl = ep["R_level"]
        R_cw = ep["cam_R_w"]
        K_n = ep["K_norm"]
        dyaw = ep["cam_dyaw"]
        dpit = ep["cam_dpit"]
        pads = ep["pads"]
        blk = ep["blk"]

        P_tgt_w = pos_w[t_end].copy()
        # Extract target visual DINOv3 patch descriptor at t0 if target is visible in frame t0
        f_tgt = None
        if mode in ("goto", "orbit") and (not training or rng.random() > 0.25):
            M0 = R_lvl[t0].astype(np.float64) @ R_cw[t0].astype(np.float64)
            rel0 = (M0 @ (P_tgt_w - pos_w[t0]).astype(np.float64)).astype(np.float32)
            p_cam0 = R_lvl[t0].astype(np.float64).T @ (feet_g[t0] + rel0).astype(np.float64)
            if p_cam0[2] > 0.5:
                u0 = float(K_n[t0, 0, 2] + K_n[t0, 0, 0] * p_cam0[0] / p_cam0[2])
                v0 = float(K_n[t0, 1, 2] + K_n[t0, 1, 1] * p_cam0[1] / p_cam0[2])
                if 0.04 <= u0 <= 0.96 and 0.04 <= v0 <= 0.96:
                    gy0 = int(np.clip(round(v0 * GRID_H - 0.5), 0, GRID_H - 1))
                    gx0 = int(np.clip(round(u0 * GRID_W - 0.5), 0, GRID_W - 1))
                    f_tgt = ep["dino_c32"][t0, gy0, gx0].astype(np.float32)

        drop_prev = training and (rng.random() < 0.85)
        drop_vel = training and (rng.random() < 0.50)

        for j in range(seq_len):
            t = t0 + j
            if t >= len(pads):
                break
            grid_b[bi, j] = ep["grid"][t].astype(np.float32)
            dino_b[bi, j] = ep["dino_pca"][t].astype(np.float32)

            if mode == "look":
                rem_y = float(dyaw[t + 1 : t_end + 1].sum()) if t < t_end else 0.0
                rem_p = float(dpit[t + 1 : t_end + 1].sum()) if t < t_end else 0.0
                rel_g = np.zeros(3, dtype=np.float32)
                proj = None
                sim15 = None
                arr = 1.0 if abs(rem_y) < 10.0 else 0.0
            else:
                Mt = R_lvl[t].astype(np.float64) @ R_cw[t].astype(np.float64)
                rel_g = (Mt @ (P_tgt_w - pos_w[t]).astype(np.float64)).astype(np.float32)
                p_cam = R_lvl[t].astype(np.float64).T @ (feet_g[t] + rel_g).astype(np.float64)
                if p_cam[2] > 0.25:
                    u_p = float(K_n[t, 0, 2] + K_n[t, 0, 0] * p_cam[0] / p_cam[2])
                    v_p = float(K_n[t, 1, 2] + K_n[t, 1, 1] * p_cam[1] / p_cam[2])
                    proj = (u_p, v_p, float(p_cam[2]))
                else:
                    proj = (0.5, 0.5, float(p_cam[2]))
                sim15 = (
                    (ep["dino_c32"][t].astype(np.float32) * f_tgt[None, None, :]).sum(axis=-1)
                    if f_tgt is not None
                    else None
                )
                rem_y, rem_p = 0.0, 0.0
                arr = 1.0 if (t >= t_end - 1 or math.hypot(float(rel_g[0]), float(rel_g[2])) < 0.85) else 0.0

            canvas, gvec = build_goal_tensors(
                mode=mode,
                rel_grav=rel_g,
                rem_yaw_deg=rem_y,
                rem_pitch_deg=rem_p,
                proj_uvz=proj,
                pts_15x20=ep["pts"][t].astype(np.float32),
                ego_feet_grav=feet_g[t],
                dino_sim_15x20=sim15,
            )
            canv_b[bi, j] = canvas

            ego_t = ep["ego_vec"][t].copy()
            if drop_vel:
                ego_t[10:16] = 0.0
            if drop_prev or j == 0:
                ps = np.zeros(3, dtype=np.float32)
                pb = np.zeros(nb, dtype=np.float32)
            else:
                ps = stick_vec(int(pads[t - 1, 0]))
                pb = (pads[t - 1, 1:] > 0).astype(np.float32)
            prop_b[bi, j] = np.concatenate([ego_t, gvec, ps, pb], axis=0)

            tgt_s[bi, j] = int(pads[t, 0])
            tgt_b[bi, j] = (pads[t, 1:] > 0).astype(np.float32)
            tgt_arr[bi, j] = arr
            # Supervise strictly up to goal arrival (downweight wall-blocked ticks!)
            w_step = 1.0 if t <= t_end else 0.0
            if w_step > 0.0 and mode != "look" and blk[min(t + 1, len(blk) - 1)] > 0.72:
                w_step *= 0.25
            mask_w[bi, j] = w_step

    return dict(
        grid=grid_b, canvas=canv_b, dino=dino_b, prop=prop_b,
        stick=tgt_s, btn=tgt_b, arrive=tgt_arr, weight=mask_w,
    )


@torch.no_grad()
def _sample_imagination_batch(
    dyn: ActionEffect3DNet,
    eps: list[dict],
    ep_indices: list[int],
    allow_mask: np.ndarray,
    batch_size: int,
    device: torch.device,
    rng: np.random.Generator,
    cand_cache: dict,
) -> dict[str, torch.Tensor]:
    """Dyna / World-Model Imagination Distillation (H3 compliant: imagination inside own world model!).

    Samples remembered 3D scenes from own replay, assigns counterfactual 360-deg 3D goals (flat/ledge
    GOTO, LOOK ±deg, ORBIT ±side, RECOVER), evaluates all candidate 15-tick plans in ONE parallel GPU
    rollout inside ActionEffect3DNet, and returns exact (grid, canvas, dino, prop, tgt_stick, tgt_btn)
    for compiling world-model competence directly into the 0.61 ms MotorPolicy3D weights!
    """
    nb = dyn.nb
    if "act_seqs" not in cand_cache:
        fp, aseq = dyn.build_candidate_plans(allow_mask, policy_pad=None, mode="all")
        cand_cache["first_pads"] = fp  # (M, 1+nb) uint8
        cand_cache["act_seqs"] = torch.from_numpy(aseq).to(device)  # (M, H, 3+nb)
        cand_cache["btn_energy"] = cand_cache["act_seqs"][:, :, 3:].mean(dim=(1, 2))  # (M,)
        cr, cl = int(dyn.disc_cam_right_btn.item()), int(dyn.disc_cam_left_btn.item())
        cam_m = torch.zeros(len(fp), device=device, dtype=torch.bool)
        if 0 <= cr < nb:
            cam_m |= cand_cache["act_seqs"][:, :, 3 + cr].max(dim=1).values > 0.5
        if 0 <= cl < nb:
            cam_m |= cand_cache["act_seqs"][:, :, 3 + cl].max(dim=1).values > 0.5
        cand_cache["is_cam_plan"] = cam_m
    first_pads = cand_cache["first_pads"]
    act_seqs = cand_cache["act_seqs"]
    btn_energy = cand_cache["btn_energy"]
    is_cam_plan = cand_cache["is_cam_plan"]
    M, H, _ = act_seqs.shape

    grid_np = np.zeros((batch_size, 12, GRID_H, GRID_W), dtype=np.float32)
    dino_np = np.zeros((batch_size, 12, GRID_H, GRID_W), dtype=np.float32)
    ego_np = np.zeros((batch_size, EGO_DIM), dtype=np.float32)
    canv_np = np.zeros((batch_size, TARGET_CH, GRID_H, GRID_W), dtype=np.float32)
    prop_np = np.zeros((batch_size, EGO_DIM + 16 + 3 + nb), dtype=np.float32)

    modes = []
    rel_gs = np.zeros((batch_size, 3), dtype=np.float32)
    obj_gs = np.zeros((batch_size, 3), dtype=np.float32)
    rem_yaws = np.zeros(batch_size, dtype=np.float32)
    orb_sides = np.ones(batch_size, dtype=np.float32)
    orb_rads = np.full(batch_size, 3.0, dtype=np.float32)

    for bi in range(batch_size):
        ei = ep_indices[int(rng.integers(0, len(ep_indices)))]
        ep = eps[ei]
        T = len(ep["pads"])
        bad = ep["is_fade"] | ep["scene_cut"]
        t = int(rng.integers(2, max(3, T - 2)))
        for _ in range(5):
            if not bad[t]:
                break
            t = int(rng.integers(2, max(3, T - 2)))

        grid_np[bi] = ep["grid"][t].astype(np.float32)
        dino_np[bi] = ep["dino_pca"][t].astype(np.float32)
        ego_np[bi] = ep["ego_vec"][t].astype(np.float32)
        feet_t = ep["ego_feet_g"][t]
        R_lvl = ep["R_level"][t].astype(np.float64)
        K_n = ep["K_norm"][t].astype(np.float64)
        pts_15 = ep["pts"][t].astype(np.float32)

        roll = float(rng.random())
        if roll < 0.20:
            mode = "look"
            deg = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(25.0, 125.0))
            rem_yaws[bi] = deg
            rel_g = np.zeros(3, dtype=np.float32)
            proj = None
        elif roll < 0.34:
            mode = "recover"
            ang = float(rng.uniform(-math.pi, math.pi))
            r = float(rng.uniform(3.0, 6.0))
            rel_g = np.array([r * math.sin(ang), 0.0, r * math.cos(ang)], dtype=np.float32)
            proj = None
        elif roll < 0.50:
            mode = "orbit"
            side = float(rng.choice([-1.0, 1.0]))
            orb_sides[bi] = side
            ang_o = float(rng.uniform(-1.2, 1.2))
            d_o = float(rng.uniform(2.6, 7.0))
            r_des = float(np.clip(d_o * 0.75, 2.2, 4.2))
            orb_rads[bi] = r_des
            ox, oz = d_o * math.sin(ang_o), d_o * math.cos(ang_o)
            obj_gs[bi] = [ox, 0.0, oz]
            rhat_x, rhat_z = ox / d_o, oz / d_o
            tx, tz = side * rhat_z, -side * rhat_x
            rad_err = float(np.clip(d_o - r_des, -2.0, 2.5))
            rel_g = np.array([2.6 * tx + 0.85 * rad_err * rhat_x, 0.0, 2.6 * tz + 0.85 * rad_err * rhat_z], dtype=np.float32)
            p_cam = R_lvl.T @ (feet_t + rel_g).astype(np.float64)
            proj = (float(K_n[0, 2] + K_n[0, 0] * p_cam[0] / p_cam[2]), float(K_n[1, 2] + K_n[1, 1] * p_cam[1] / p_cam[2]), float(p_cam[2])) if p_cam[2] > 0.25 else (0.5, 0.5, -1.0)
        else:
            mode = "goto"
            ang = float(rng.uniform(-math.pi, math.pi))
            r = float(rng.uniform(1.5, 9.5))
            is_ledge = rng.random() < 0.35
            dy = float(rng.uniform(0.45, 2.0)) if is_ledge else float(rng.uniform(-0.2, 0.2))
            rel_g = np.array([r * math.sin(ang), dy, r * math.cos(ang)], dtype=np.float32)
            p_cam = R_lvl.T @ (feet_t + rel_g).astype(np.float64)
            proj = (float(K_n[0, 2] + K_n[0, 0] * p_cam[0] / p_cam[2]), float(K_n[1, 2] + K_n[1, 1] * p_cam[1] / p_cam[2]), float(p_cam[2])) if p_cam[2] > 0.25 else (0.5, 0.5, -1.0)

        modes.append(mode)
        rel_gs[bi] = rel_g
        canvas, gvec = build_goal_tensors(
            mode=mode,
            rel_grav=rel_g,
            rem_yaw_deg=float(rem_yaws[bi]),
            rem_pitch_deg=0.0,
            proj_uvz=proj,
            pts_15x20=pts_15,
            ego_feet_grav=feet_t,
            dino_sim_15x20=None,
        )
        canv_np[bi] = canvas
        ego_masked = ego_np[bi].copy()
        if rng.random() < 0.50:
            ego_masked[10:16] = 0.0
        # Zero prev_pad forces pure 3D geometry + goal conditioning with ZERO momentum shortcut!
        prop_np[bi] = np.concatenate([ego_masked, gvec, np.zeros(3 + nb, dtype=np.float32)], axis=0)

    grid_t = torch.from_numpy(grid_np).to(device)
    dino_t = torch.from_numpy(dino_np).to(device)
    ego_t = torch.from_numpy(ego_np).to(device)

    # Batched 15-tick rollout of all B * M trajectories in ONE GPU call (~4 ms)!
    h_sc = dyn.encode_scene(grid_t, dino_t, ego_t)  # (B, hidden)
    h_bm = h_sc.unsqueeze(1).expand(batch_size, M, -1).reshape(batch_size * M, -1)
    a_bm = act_seqs.unsqueeze(0).expand(batch_size, M, H, -1).reshape(batch_size * M, H, -1)
    pred = dyn.rollout(h_bm, a_bm)

    cum_dpos = pred["cum_dpos"].view(batch_size, M, H, 3)
    cum_dyaw = pred["cum_dyaw"].view(batch_size, M, H) * 45.0
    ego_h = pred["ego_height"].view(batch_size, M, H)
    mean_blk = torch.sigmoid(pred["blocked_logit"].view(batch_size, M, H)).mean(dim=2)  # (B, M)
    mean_haz = (
        torch.sigmoid(pred["hazard_logit"].view(batch_size, M, H)).mean(dim=2)
        if "hazard_logit" in pred
        else torch.zeros_like(mean_blk)
    )
    max_h = ego_h.max(dim=2).values  # (B, M)

    tgt_s = np.zeros(batch_size, dtype=np.int64)
    tgt_b = np.zeros((batch_size, nb), dtype=np.float32)

    for bi, mode in enumerate(modes):
        dp = cum_dpos[bi]  # (M, H, 3)
        dyw = cum_dyaw[bi]  # (M, H)
        mb = mean_blk[bi]  # (M,)
        mhaz = mean_haz[bi]  # (M,)
        mh = max_h[bi]  # (M,)

        if mode == "look":
            ry = float(rem_yaws[bi])
            err_end = (dyw[:, -1] - ry).abs()
            err_min = (dyw - ry).abs().min(dim=1).values
            drift = torch.hypot(dp[:, :, 0], dp[:, :, 2]).max(dim=1).values
            cost = 0.03 * err_end + 0.02 * err_min + 2.4 * drift + 0.10 * btn_energy
        elif mode == "recover":
            net_d = torch.hypot(dp[:, -1, 0], dp[:, -1, 2])
            mid_d = torch.hypot(dp[:, 7, 0], dp[:, 7, 2])
            cdrop = F.relu(-dp[:, :, 1] - 0.8).max(dim=1).values
            cost = -0.75 * net_d - 0.35 * mid_d + 2.4 * mb + 1.6 * cdrop + 3.5 * mhaz + 0.45 * F.relu(mh - 0.45) + 0.08 * btn_energy
            cost = cost.masked_fill(is_cam_plan, 1e6)
        elif mode == "orbit":
            ox, oz = float(obj_gs[bi, 0]), float(obj_gs[bi, 2])
            side, r_des = float(orb_sides[bi]), float(orb_rads[bi])
            px = torch.cat([torch.zeros((M, 1), device=device), dp[:, :, 0]], dim=1) - ox
            pz = torch.cat([torch.zeros((M, 1), device=device), dp[:, :, 2]], dim=1) - oz
            ang = torch.atan2(px, pz)
            dang = torch.remainder(ang[:, 1:] - ang[:, :-1] + math.pi, 2.0 * math.pi) - math.pi
            sweep = (-dang.sum(dim=1)) * side
            rad = torch.hypot(px[:, 1:], pz[:, 1:])
            rpen = 0.90 * (rad - r_des).abs().mean(dim=1) + 2.8 * F.relu(1.5 - rad).max(dim=1).values
            cdrop = F.relu(-dp[:, :, 1] - 0.8).max(dim=1).values
            cost = -3.4 * sweep + rpen + 2.0 * mb + 0.85 * F.relu(mh - 0.35) + 1.4 * cdrop + 3.5 * mhaz + 0.08 * btn_energy
            cost = cost.masked_fill(is_cam_plan, 1e6)
        else:
            gx, gy, gz = float(rel_gs[bi, 0]), float(rel_gs[bi, 1]), float(rel_gs[bi, 2])
            dxz = torch.hypot(dp[:, :, 0] - gx, dp[:, :, 2] - gz)
            dist_now = math.hypot(gx, gz)
            if gy > 0.32 and dist_now < 3.6:
                dy_err = (dp[:, -1, 1] - gy).abs()
                climb = torch.maximum(dp[:, :, 1].max(dim=1).values, 0.55 * mh)
                ecost = 0.85 * dy_err - 0.65 * torch.clamp(climb, 0.0, gy + 0.5)
            else:
                ecost = 2.0 * F.relu(mh - 0.30)
            cdrop = F.relu(-dp[:, :, 1] - max(0.9, -gy + 0.5)).max(dim=1).values
            cost = 0.65 * dxz[:, -1] + 0.35 * dxz.min(dim=1).values + ecost + 2.0 * mb + 1.3 * cdrop + 4.5 * mhaz + 0.08 * btn_energy
            cost = cost.masked_fill(is_cam_plan, 1e6)

        best_i = int(torch.argmin(cost).item())
        tgt_s[bi] = int(first_pads[best_i, 0])
        tgt_b[bi] = first_pads[best_i, 1:].astype(np.float32)

    return dict(
        grid=grid_t,
        canvas=torch.from_numpy(canv_np).to(device),
        dino=dino_t,
        prop=torch.from_numpy(prop_np).to(device),
        stick=torch.from_numpy(tgt_s).to(device),
        btn=torch.from_numpy(tgt_b).to(device),
    )


def train_policy_model(
    pol: MotorPolicy3D,
    dyn: ActionEffect3DNet,
    eps: list[dict],
    tr_idx: list[int],
    tr_pools: dict,
    va_pools: dict,
    allow_mask: np.ndarray,
    device: torch.device,
    steps: int = 2400,
    batch_size: int = 64,
    seq_len: int = 12,
    lr: float = 1.0e-3,
    imag_weight: float = 1.0,
) -> dict:
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    allow_t = torch.from_numpy(allow_mask.astype(np.float32)).to(device)
    s_vec_t = torch.from_numpy(np.asarray([stick_vec(c) for c in range(CELLS)], dtype=np.float32)).to(device)
    rng = np.random.default_rng(202)
    nb = pol.nb
    cand_cache: dict = {}

    dyn.eval()
    pol.train()
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        b = _sample_policy_batch(eps, tr_pools, batch_size, seq_len, nb, rng, training=True)
        grid = torch.from_numpy(b["grid"]).to(device)
        canv = torch.from_numpy(b["canvas"]).to(device)
        dino = torch.from_numpy(b["dino"]).to(device)
        prop = torch.from_numpy(b["prop"]).to(device)
        y_s = torch.from_numpy(b["stick"]).to(device)
        y_b = torch.from_numpy(b["btn"]).to(device)
        y_a = torch.from_numpy(b["arrive"]).to(device)
        w = torch.from_numpy(b["weight"]).to(device)
        w_sum = w.sum().clamp_min(1.0)

        out = pol(grid, canv, dino, prop, stick_for_btn=y_s)
        l_s = (F.cross_entropy(out["stick_logits"].reshape(-1, CELLS), y_s.reshape(-1), reduction="none", label_smoothing=0.05).view_as(w) * w).sum() / w_sum
        l_b_raw = F.binary_cross_entropy_with_logits(out["btn_logits"], y_b, reduction="none") * allow_t[None, None, :]
        l_b = (l_b_raw.sum(dim=-1) * w).sum() / w_sum
        l_a = (F.binary_cross_entropy_with_logits(out["arrive_logit"], y_a, reduction="none") * w).sum() / w_sum
        loss = l_s + 1.5 * l_b + 0.3 * l_a

        l_im_val = 0.0
        if imag_weight > 0.0:
            im = _sample_imagination_batch(dyn, eps, tr_idx, allow_mask, 64, device, rng, cand_cache)
            out_im = pol(im["grid"], im["canvas"], im["dino"], im["prop"], stick_for_btn=im["stick"])
            # Smooth directional KL over 41 stick cells so nearby outer/fine cells (11 deg apart) share probability cleanly
            tgt_sv = s_vec_t[im["stick"]]  # (B, 3)
            d2_s = ((s_vec_t[None, :, :] - tgt_sv[:, None, :]) ** 2).sum(dim=-1)  # (B, 41)
            soft_tgt = F.softmax(-d2_s / 0.08, dim=-1)
            l_ims = -(soft_tgt * F.log_softmax(out_im["stick_logits"], dim=-1)).sum(dim=-1).mean()
            l_imb = (F.binary_cross_entropy_with_logits(out_im["btn_logits"], im["btn"], reduction="none") * allow_t[None, :]).sum(dim=-1).mean()
            l_im = l_ims + 2.0 * l_imb
            loss = loss + imag_weight * l_im
            l_im_val = float(l_im.item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 600 == 0 or step == steps:
            print(
                f"  [Pol step {step:4d}/{steps}] loss={loss.item():.4f} stick={l_s.item():.4f} "
                f"btn={l_b.item():.4f} imag={l_im_val:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    # Held-out validation + Goal-Swap Sensitivity Check (with zero prev_pad to measure TRUE goal reading!)
    pol.eval()
    va_rng = np.random.default_rng(999)
    s_acc, s_cos, swap_cos, b_f1_num, b_f1_den = [], [], [], 0.0, 0.0
    unit_t = torch.tensor([stick_dir(c)[:2] for c in range(CELLS)], device=device, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(16):
            b = _sample_policy_batch(eps, va_pools, 64, seq_len, nb, va_rng, training=False)
            grid = torch.from_numpy(b["grid"]).to(device)
            canv = torch.from_numpy(b["canvas"]).to(device)
            dino = torch.from_numpy(b["dino"]).to(device)
            prop = torch.from_numpy(b["prop"]).to(device)
            # Zero prev_pad during goal-swap sensitivity test so shortcut cannot masquerade as goal reading!
            prop[:, :, EGO_DIM + 16 :] = 0.0
            y_s = torch.from_numpy(b["stick"]).to(device)
            y_b = torch.from_numpy(b["btn"]).to(device)
            w = torch.from_numpy(b["weight"]).to(device) > 0.5

            out = pol(grid, canv, dino, prop)
            pred_s = out["stick_logits"].argmax(dim=-1)
            s_acc.append(float((pred_s[w] == y_s[w]).float().mean().item()))
            u_pr = unit_t[pred_s[w]]
            u_gt = unit_t[y_s[w]]
            s_cos.append(float((u_pr * u_gt).sum(dim=-1).mean().item()))

            canv_sw = torch.roll(canv, 1, dims=0)
            prop_sw = prop.clone()
            prop_sw[:, :, EGO_DIM : EGO_DIM + 16] = torch.roll(prop[:, :, EGO_DIM : EGO_DIM + 16], 1, dims=0)
            out_sw = pol(grid, canv_sw, dino, prop_sw)
            pred_sw = out_sw["stick_logits"].argmax(dim=-1)
            u_sw = unit_t[pred_sw[w]]
            swap_cos.append(float((u_sw * u_gt).sum(dim=-1).mean().item()))

            pb = (torch.sigmoid(out["btn_logits"]) > 0.45).float() * allow_t[None, None, :]
            b_f1_num += float((2.0 * (pb * y_b)[w]).sum().item())
            b_f1_den += float((pb[w] + y_b[w]).sum().item())

    val = dict(
        val_stick_acc=round(float(np.mean(s_acc)), 4),
        val_stick_cos=round(float(np.mean(s_cos)), 4),
        val_swapped_goal_cos=round(float(np.mean(swap_cos)), 4),
        val_goal_sensitivity=round(float(np.mean(s_cos) - np.mean(swap_cos)), 4),
        val_btn_f1=round(float(b_f1_num / max(b_f1_den, 1.0)), 4),
    )
    print(f"Policy HELD-OUT VAL (zero prev_pad): {json.dumps(val)}", flush=True)
    return val


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--phase", type=int, choices=(1, 2), default=1)
    p.add_argument("--init-ckpt", default=None, help="Phase 1 checkpoint (required for --phase 2)")
    p.add_argument("--extra-enc-dirs", default="", help="Comma-separated existing enc/ dirs to pool (for --phase 2)")
    p.add_argument("--episodes", type=int, default=48)
    p.add_argument("--ep-ticks", type=int, default=240)
    p.add_argument("--seed", type=int, default=6101)
    p.add_argument("--profile", default="rt")
    p.add_argument("--encode-devices", default="cuda:0,cuda:0,cuda:1,cuda:1")
    p.add_argument("--train-device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--dyn-steps", type=int, default=1800)
    p.add_argument("--pol-steps", type=int, default=2400)
    p.add_argument("--skip-collect", action="store_true")
    p.add_argument("--practice-planner", default="mpc", choices=("policy", "mpc", "hybrid"))
    p.add_argument("--imag-weight", type=float, default=1.2)
    args = p.parse_args()

    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    enc_dir = out_dir / "enc"
    out_dir.mkdir(parents=True, exist_ok=True)

    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    nb = len(BUTTONS)
    gpus = tuple(int(g) for g in args.gpus.split(","))
    enc_devs = [d.strip() for d in args.encode_devices.split(",") if d.strip()]
    train_dev = torch.device(args.train_device)

    # 1. Reuse Phase 1 PCA for Phase 2 before active practice encoding
    pca_path = out_dir / "pca.npz"
    if args.phase == 2 and args.extra_enc_dirs:
        p1_pca = Path(args.extra_enc_dirs.split(",")[0]).parent / "pca.npz"
        if p1_pca.is_file():
            pca_path.write_bytes(p1_pca.read_bytes())

    # 2. Collect own-play episodes (Phase 1 = pure unguided babbling; Phase 2 = active closed-loop self-practice)
    if not args.skip_collect:
        if args.phase == 1:
            raw_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            pads = generate_babble_pads(args.episodes, args.ep_ticks, nb, keep, args.seed)
            frs = collect_raw_babble_frames(pads, out_dir / "sims", args.seed, gpus)
            for ep in range(args.episodes):
                np.savez(raw_dir / f"ep_{ep:04d}.npz", frames=frs[ep], pads=pads[ep])
            print(f"Collected {args.episodes} Phase-1 babble episodes ({args.episodes * args.ep_ticks} ticks) in {time.perf_counter()-t0:.1f}s", flush=True)
        else:
            if not args.init_ckpt:
                raise SystemExit("--phase 2 requires --init-ckpt")
            collect_active_practice_episodes(
                Path(args.init_ckpt), enc_dir, pca_path, args.episodes, args.ep_ticks, out_dir / "sims",
                args.seed, gpus, args.train_device, args.profile, planner_mode=args.practice_planner,
            )

    if not pca_path.is_file():
        fit_own_play_pca(raw_dir, args.episodes, args.train_device, pca_path)
        print(f"Fitted own-play DINOv3 PCA basis -> {pca_path}", flush=True)

    # 3. Encode all newly collected episodes with SpatialEye3D in parallel across GPUs
    disc_res = None
    if len(list(enc_dir.glob("enc_*.npz"))) < args.episodes:
        disc_res = encode_episodes_parallel(raw_dir, enc_dir, args.episodes, pca_path, enc_devs, args.profile)
        if disc_res is not None:
            print(
                f"Sensorimotor Avatar Discovery: embodiment={disc_res['embodiment']} "
                f"cont={disc_res['best_contingency']} clusters={disc_res['clusters'][:3]}",
                flush=True,
            )

    # 4. Load encoded own-play pool (Phase 1 alone or Phase 1 + Phase 2 pooled!)
    enc_dirs = [Path(d.strip()) for d in args.extra_enc_dirs.split(",") if d.strip()] + [enc_dir]
    eps = load_encoded_episodes(enc_dirs)
    print(f"Loaded {len(eps)} encoded own-play episodes ({sum(len(e['pads']) for e in eps)} total ticks)", flush=True)

    # 5. Self-supervised Control Effect Discovery (purely from own play, zero button names!)
    all_p = np.concatenate([e["pads"] for e in eps], axis=0)
    all_dp = np.concatenate([e["ego_dpos_g"][1:] for e in eps], axis=0)
    all_dy = np.concatenate([e["cam_dyaw"][1:] for e in eps], axis=0)
    all_dpit = np.concatenate([e["cam_dpit"][1:] for e in eps], axis=0)
    all_h = np.concatenate([e["ego_h"][1:] for e in eps], axis=0)
    all_fp = np.concatenate([e["is_fp"][1:] for e in eps], axis=0)
    all_ok = np.concatenate([~(e["is_fade"][1:] | e["scene_cut"][1:]) for e in eps], axis=0)
    ctrl_eff = discover_control_effects(all_p, all_dp, all_dy, all_dpit, all_h, all_fp, all_ok, BUTTONS)
    print(
        f"Discovered Controls (zero names): stick_r2={ctrl_eff['stick_cv_r2']} stick_gain={ctrl_eff['stick_gain_m']} "
        f"jump={ctrl_eff['jump_btn']}({BUTTONS[ctrl_eff['jump_btn']] if ctrl_eff['jump_btn'] is not None else None}) "
        f"cam_R={ctrl_eff['cam_right_btn']}({BUTTONS[ctrl_eff['cam_right_btn']] if ctrl_eff['cam_right_btn'] is not None else None}) "
        f"cam_L={ctrl_eff['cam_left_btn']}({BUTTONS[ctrl_eff['cam_left_btn']] if ctrl_eff['cam_left_btn'] is not None else None})",
        flush=True,
    )

    # 6. Episode-level train/val split (15% whole episodes held out!)
    n_tot = len(eps)
    val_mask = np.zeros(n_tot, dtype=bool)
    val_mask[np.linspace(2, n_tot - 1, max(3, int(round(0.15 * n_tot)))).round().astype(int)] = True
    tr_idx = np.flatnonzero(~val_mask).tolist()
    va_idx = np.flatnonzero(val_mask).tolist()

    # 7. Instantiate & load PCA into ActionEffect3DNet and MotorPolicy3D
    pca_d = np.load(pca_path)
    prev_meta = {}
    if args.phase == 2 and args.init_ckpt:
        _, _, p1_ckpt = load_gate1_checkpoint(args.init_ckpt, device="cpu")
        prev_meta = p1_ckpt.get("meta", {})
    dyn = ActionEffect3DNet(nb=nb, dino_dim=12, hidden=192, horizon=HORIZON).to(train_dev)
    pol = MotorPolicy3D(nb=nb, dino_dim=12, hidden=256).to(train_dev)

    dyn.pca_mean.copy_(torch.from_numpy(pca_d["pca_mean"]).to(train_dev))
    dyn.pca_proj.copy_(torch.from_numpy(pca_d["pca_proj"]).to(train_dev))
    dyn.pca_ready.fill_(True)
    pol.copy_pca_from(dyn.pca_mean, dyn.pca_proj)
    dyn.set_discovered_buttons(ctrl_eff["jump_btn"], ctrl_eff["cam_right_btn"], ctrl_eff["cam_left_btn"])

    # 8. Train Self-Supervised 3D Action-Effect World Model (1-15 ticks)
    tr_win = build_dynamics_windows(eps, tr_idx, H=HORIZON)
    va_win = build_dynamics_windows(eps, va_idx, H=HORIZON)
    print(f"Dynamics windows: train={len(tr_win['idx'])} (switches={int(tr_win['is_switch'].sum())}), val={len(va_win['idx'])}", flush=True)
    dyn_val = train_dynamics_model(dyn, eps, tr_win, va_win, keep, train_dev, steps=args.dyn_steps)

    # 9. Train Goal-Conditioned 10 Hz MotorPolicy3D via 3D Hindsight Relabeling
    tr_pools = build_hindsight_index(eps, tr_idx, seq_len=12)
    va_pools = build_hindsight_index(eps, va_idx, seq_len=12)
    print(
        f"Hindsight pools (train): goto={[len(s) for s in tr_pools['goto_sectors']]} "
        f"ledge={len(tr_pools['ledge'])} look={len(tr_pools['look'])} orbit={len(tr_pools['orbit'])} rec={len(tr_pools['recover'])}",
        flush=True,
    )
    pol_val = train_policy_model(pol, dyn, eps, tr_idx, tr_pools, va_pools, keep, train_dev, steps=args.pol_steps, imag_weight=args.imag_weight)

    # 10. Save frozen checkpoint + full training diagnostic report
    meta = dict(
        phase=args.phase,
        episodes=n_tot,
        total_ticks=int(sum(len(e["pads"]) for e in eps)),
        control_discovery=ctrl_eff,
        dynamics_val=dyn_val,
        policy_val=pol_val,
    )
    if disc_res is not None and disc_res.get("avatar_dino") is not None:
        meta["avatar_discovery"] = {k: v for k, v in disc_res.items() if k not in ("avatar_dino", "bg_dino")}
        meta["avatar_dino"] = disc_res["avatar_dino"].tolist()
        meta["bg_dino"] = disc_res["bg_dino"].tolist()
    elif "avatar_dino" in prev_meta:
        meta["avatar_discovery"] = prev_meta.get("avatar_discovery")
        meta["avatar_dino"] = prev_meta["avatar_dino"]
        meta["bg_dino"] = prev_meta["bg_dino"]

    ckpt_path = out_dir / f"gate1_phase{args.phase}.pt"
    save_gate1_checkpoint(ckpt_path, dyn, pol, BUTTONS, meta=meta)
    report = {k: v for k, v in meta.items() if k not in ("avatar_dino", "bg_dino")}
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved Gate 1 Phase {args.phase} checkpoint -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
