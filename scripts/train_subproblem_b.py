"""Subproblem B Continual Explorer & Two-Level Neural Compiler (H1-H7 strict).

Runs multi-worker own-play SM64 exploration (zero savestates, zero telemetry in agent, zero paid API
calls — local GPU-2 Qwen4-35B at $0 cost, paced <= 12 Hz so async System-2 latency stays < 10 ticks),
collects BOTH:
  1. Causally-verified 3D subgoal transition logs -> compiles into `< 1 ms` `SubgoalBrainNet`
     (K=5 Osband randomized-prior ensemble + BALD epistemic gating + room-depth stratified replay).
  2. Compact multi-room `SpatialState3D` motor episodes -> optionally compiles upgraded edge-aware
     Gate 1.5 (`ActionEffect3DNet(edge_aware=True)` + `MotorPolicy3D`) pooled with Gate 1 Courtyard data.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK  # noqa: E402
from couch.adapter.fleet import make as make_fleet  # noqa: E402
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, META_MASK  # noqa: E402
from couch.brain.motor.arm import load_gate1_checkpoint, save_gate1_checkpoint  # noqa: E402
from couch.brain.motor.body_schema import discover_control_effects, stick_vecs_batch  # noqa: E402
from couch.brain.motor.dynamics import HORIZON, ActionEffect3DNet  # noqa: E402
from couch.brain.motor.policy import MotorPolicy3D  # noqa: E402
from couch.brain.motor.tracker3d import EGO_DIM, GRID_H, GRID_W, extract_ego_vec  # noqa: E402
from couch.brain.subgoal_brain import (  # noqa: E402
    CAND_DIM,
    EXEC_MODE_IDX,
    EmbodiedBrainArm,
    SubgoalBrainNet,
    load_subgoal_brain,
    save_subgoal_brain,
)
from scripts.train_gate1 import (  # noqa: E402
    build_hindsight_index,
    load_encoded_episodes,
    train_policy_model,
)

_REASON_REWARD_CANON = dict(
    objective_gain=4.0,
    room_deeper=3.0,
    backtrack=-1.8,
    modal_cleared=0.9,
    resource_gain=0.8,
    hazard=-1.2,
    looked=0.15,
    look_incomplete=-0.2,
    no_modal_effect=-0.35,
    slid_back=-0.8,
    frontier_advance=0.45,
    arrived=0.25,
    blocked=-0.8,
    moved=0.15,
    stalled=-0.4,
)


def _compute_episode_returns(exps: list[dict], gamma: float = 0.78) -> list[dict]:
    """Backpropagate discounted causal subgoal returns G_t strictly within an episode (canonical scale)."""
    G = 0.0
    out = []
    for e in reversed(exps):
        rsn = str(e.get("reason", ""))
        r = float(_REASON_REWARD_CANON.get(rsn, e["reward"]))
        # Truncate return propagation on backtrack or severe hazard so negative exits don't borrow later luck
        if rsn in ("backtrack", "hazard"):
            G = r
        else:
            G = r + gamma * G
        e = dict(e)
        e["reward"] = r
        e["mc_return"] = float(np.clip(G, -2.5, 5.0))
        out.append(e)
    out.reverse()
    return out


def _collect_worker(
    worker_id: int,
    ep_ids: list[int],
    args_d: dict,
    q: mp.Queue,
):
    """Run B=1 paced own-play episodes on assigned GPU, saving both subgoal logs & encoded 3D motor traces."""
    device = args_d["devices"][worker_id]
    gpu_id = int(device.split(":")[-1])
    out_dir = Path(args_d["out"])
    sg_dir = out_dir / "subgoals"
    enc_dir = out_dir / "enc"
    sg_dir.mkdir(parents=True, exist_ok=True)
    enc_dir.mkdir(parents=True, exist_ok=True)

    pca_d = np.load(args_d["pca_path"])
    pca_mean = torch.from_numpy(pca_d["pca_mean"]).to(device)
    pca_proj = torch.from_numpy(pca_d["pca_proj"]).to(device)
    c32_proj = torch.from_numpy(pca_d["c32_proj"]).to(device)

    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    arm = EmbodiedBrainArm(
        motor_ckpt=args_d["motor_ckpt"],
        brain_ckpt=args_d["brain_ckpt"],
        trav_ckpt=args_d.get("trav_ckpt"),
        buttons=BUTTONS,
        allowed=keep,
        device=device,
        seed=args_d["seed"] + 97 * worker_id,
        game="sm64",
        profile=args_d["profile"],
        planner_mode=args_d["planner_mode"],
        s2_mode=args_d["s2_mode"],
        s2_url=args_d["s2_url"],
        s2_model=args_d["s2_model"],
        record_experience=True,
    )

    T = int(args_d["ep_ticks"])
    min_tick_s = 1.0 / float(args_d["pace_hz"]) if args_d["pace_hz"] > 0 else 0.0
    ep_reports = []
    still = np.zeros((1, 1 + len(BUTTONS)), dtype=np.uint8)
    still[0, 0] = STICK["center"]

    try:
        for ep in ep_ids:
            ep_seed = int(args_d["seed"] + 131 * ep)
            env = make_fleet(
                1,
                out_dir / "sims" / f"ep_{ep:04d}",
                ep_seed,
                shards=1,
                gpus=(gpu_id,),
                prefix=tuple(int(x) for x in args_d["prefix"].split(",")),
                buttons=BUTTONS,
            )
            try:
                arm.reset(1)
                arm.experience_log.clear()
                frames = env.initial_frames().copy()
                for _ in range(4):
                    arm.warm(frames)
                    frames = env.step(still).copy()

                # Allocate compact Gate-1.5 motor trace buffer
                save_motor = bool(args_d["save_motor_enc"])
                if save_motor:
                    L = T + 1
                    mbuf = dict(
                        grid=np.zeros((L, 12, GRID_H, GRID_W), dtype=np.float16),
                        pts=np.zeros((L, 3, GRID_H, GRID_W), dtype=np.float16),
                        dino_pca=np.zeros((L, 12, GRID_H, GRID_W), dtype=np.float16),
                        dino_c32=np.zeros((L, GRID_H, GRID_W, 32), dtype=np.float16),
                        ego_vec=np.zeros((L, EGO_DIM), dtype=np.float32),
                        ego_pos_w=np.zeros((L, 3), dtype=np.float32),
                        ego_feet_g=np.zeros((L, 3), dtype=np.float32),
                        ego_dpos_g=np.zeros((L, 3), dtype=np.float32),
                        R_level=np.zeros((L, 3, 3), dtype=np.float32),
                        cam_R_w=np.zeros((L, 3, 3), dtype=np.float32),
                        K_norm=np.zeros((L, 3, 3), dtype=np.float32),
                        cam_dyaw=np.zeros(L, dtype=np.float32),
                        cam_dpit=np.zeros(L, dtype=np.float32),
                        ego_h=np.zeros(L, dtype=np.float32),
                        ego_spd=np.zeros(L, dtype=np.float32),
                        blk=np.zeros(L, dtype=np.float32),
                        haz=np.zeros(L, dtype=np.float32),
                        is_fp=np.zeros(L, dtype=np.float32),
                        is_fade=np.zeros(L, dtype=bool),
                        scene_cut=np.zeros(L, dtype=bool),
                    )
                    ep_pads = np.zeros((T, 1 + len(BUTTONS)), dtype=np.uint8)

                levels_seen = set()
                max_y_bob = -9999.0
                min_z_l16 = 9999.0
                water_ticks = 0
                stars_max = 0
                sheet_frames = []
                t_ep0 = time.perf_counter()

                for t in range(T):
                    t_step = time.perf_counter()
                    if t % max(1, T // 16) == 0 and len(sheet_frames) < 16:
                        sheet_frames.append((t, frames[0].copy()))
                    first = np.array([t == 0], dtype=bool)
                    pad = arm.act(frames, first=first)
                    pad[:, 1:] &= keep.astype(np.uint8)[None, :]

                    if save_motor and arm._last_st[0] is not None:
                        st = arm._last_st[0]
                        mbuf["grid"][t] = st.grid_15x20.astype(np.float16)
                        p15 = F.adaptive_avg_pool2d(
                            torch.from_numpy(st.points_grav.transpose(2, 0, 1)[None].astype(np.float32)),
                            (GRID_H, GRID_W),
                        )[0].numpy()
                        mbuf["pts"][t] = p15.astype(np.float16)
                        if st.dino_patches is not None:
                            dp = torch.from_numpy(st.dino_patches).to(device).float()
                            z12 = torch.matmul(dp - pca_mean, pca_proj).clamp(-4.0, 4.0).permute(2, 0, 1)
                            mbuf["dino_pca"][t] = z12.half().cpu().numpy()
                            dc = F.normalize(dp - dp.mean(dim=(0, 1), keepdim=True), dim=-1)
                            mbuf["dino_c32"][t] = F.normalize(torch.matmul(dc, c32_proj), dim=-1).half().cpu().numpy()
                        mbuf["ego_vec"][t] = extract_ego_vec(st)
                        mbuf["ego_pos_w"][t] = st.ego_pos_world
                        mbuf["ego_feet_g"][t] = (
                            st.ego_feet_grav if st.ego_feet_grav is not None else np.zeros(3, np.float32)
                        )
                        mbuf["ego_dpos_g"][t] = st.ego_dpos_grav
                        mbuf["R_level"][t] = st.R_level
                        mbuf["cam_R_w"][t] = st.cam_R_world
                        mbuf["K_norm"][t] = st.K_norm if st.K_norm is not None else np.eye(3, dtype=np.float32)
                        mbuf["cam_dyaw"][t] = st.cam_dyaw_deg
                        mbuf["cam_dpit"][t] = st.cam_dpitch_deg
                        mbuf["ego_h"][t] = st.ego_height_above_ground
                        mbuf["ego_spd"][t] = st.ego_speed_xz
                        mbuf["blk"][t] = st.blocked_score
                        mod0 = arm._last_mod[0]
                        mbuf["haz"][t] = float(bool(mod0.get("health_alert", False) or mod0.get("in_fluid", False)))
                        mbuf["is_fp"][t] = float(st.is_first_person)
                        mbuf["is_fade"][t] = st.is_fade
                        mbuf["scene_cut"][t] = st.scene_cut
                        ep_pads[t] = pad[0]

                    arm.observe(pad)
                    frames = env.step(pad).copy()

                    # Evaluation-only post-hoc telemetry summary (NEVER read by agent!)
                    tl = env.telem()[0]
                    lv = int(tl["level"])
                    levels_seen.add(lv)
                    if lv == 16 and int(tl["action"]) != 0:
                        min_z_l16 = min(min_z_l16, float(tl["z"]))
                    if (int(tl["action"]) & 0x1C0) == 0xC0:
                        water_ticks += 1
                    if lv == 9 and int(tl["action"]) != 0:
                        max_y_bob = max(max_y_bob, float(tl["y"]))
                    stars_max = max(stars_max, int(tl["stars"]))

                    if min_tick_s > 0:
                        left = min_tick_s - (time.perf_counter() - t_step)
                        if left > 0:
                            time.sleep(left)

                # Save compact 16-frame contact sheet for visual inspection
                if sheet_frames:
                    from PIL import Image, ImageDraw

                    c_sh = min(8, len(sheet_frames))
                    r_sh = (len(sheet_frames) + c_sh - 1) // c_sh
                    sh_im = Image.new("RGB", (c_sh * 160, r_sh * 134), (16, 16, 16))
                    dr = ImageDraw.Draw(sh_im)
                    for k_s, (ts_i, fr_s) in enumerate(sheet_frames):
                        rr, cc = divmod(k_s, c_sh)
                        sh_im.paste(Image.fromarray(fr_s).resize((160, 120)), (cc * 160, rr * 134 + 14))
                        dr.text((cc * 160 + 2, rr * 134 + 1), f"ep{ep} t{ts_i}", fill=(230, 230, 230))
                    sh_im.save(out_dir / f"sheet_ep{ep:04d}.jpg", quality=88)

                # Close out final subgoal cleanly
                if arm._active_sg[0] is not None and arm.motor._last_states[0] is not None:
                    arm._finish_subgoal(0, arm.motor._last_states[0], {"transition": ""}, arrived=False)

                exps = _compute_episode_returns(arm.experience_log, gamma=0.88)
                torch.save(exps, sg_dir / f"sg_{ep:04d}.pt")
                if save_motor:
                    # Copy last state to slot T
                    for k in mbuf:
                        mbuf[k][T] = mbuf[k][T - 1]
                    np.savez(enc_dir / f"enc_{ep:04d}.npz", pads=ep_pads, **mbuf)

                st_arm = arm.stats()
                rep = dict(
                    ep=ep,
                    seed=ep_seed,
                    wall_s=round(time.perf_counter() - t_ep0, 1),
                    n_subgoals=len(exps),
                    n_prog=sum(1 for e in exps if e["is_progress"]),
                    n_fail=sum(1 for e in exps if e["is_fail"]),
                    rooms=st_arm["rooms_discovered"][0],
                    max_depth=st_arm["max_room_depth"][0],
                    s1_dec=st_arm["s1_decisions"],
                    s2_dec=st_arm["s2_decisions"],
                    s2_calls=st_arm["s2_vlm_calls"],
                    # Eval-only summary
                    eval_levels=sorted(levels_seen),
                    eval_min_z_l16=round(min_z_l16, 1) if min_z_l16 < 9000 else None,
                    eval_water_share=round(water_ticks / max(T, 1), 3),
                    eval_bob_max_y=round(max_y_bob, 1) if max_y_bob > -999 else None,
                    eval_stars=stars_max,
                )
                ep_reports.append(rep)
                print(
                    f"  [w{worker_id} ep {ep:03d}] {rep['wall_s']:5.1f}s sg={rep['n_subgoals']:2d} "
                    f"prog={rep['n_prog']:2d} rooms={rep['rooms']} d={rep['max_depth']} "
                    f"s2={rep['s2_calls']} | eval_lv={rep['eval_levels']} minZ={rep['eval_min_z_l16']} "
                    f"water={rep['eval_water_share']:.3f} bob_y={rep['eval_bob_max_y']} stars={stars_max}",
                    flush=True,
                )
            finally:
                env.close()
    finally:
        arm.close()
    q.put((worker_id, ep_reports))


def build_edge_aware_dynamics_windows(eps: list[dict], ep_indices: list[int], H: int = HORIZON) -> dict:
    """Pre-index H-tick windows with rising-edge button features `btn_t * (1 - btn_{t-1})` and pure-pixel hazard."""
    idx_list, cum_dpos_list, cum_dyaw_list, cum_dpit_list = [], [], [], []
    ego_h_list, blk_list, spd_list, haz_list, haz_valid_list, is_haz_trans_list, act_seq_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    first_stick_list, first_btn_list, is_switch_list = [], [], []

    for ei in ep_indices:
        ep = eps[ei]
        pads = ep["pads"]
        T = len(pads)
        pos_w = ep["ego_pos_w"]
        R_lvl = ep["R_level"]
        R_cw = ep["cam_R_w"]
        dyaw = ep["cam_dyaw"]
        dpit = ep["cam_dpit"]
        eh = ep["ego_h"]
        spd = ep["ego_spd"]
        blk = ep["blk"]
        has_haz = "haz" in ep
        haz = ep["haz"].astype(np.float32) if has_haz else np.zeros(len(blk), dtype=np.float32)
        bad = ep["is_fade"] | ep["scene_cut"]

        s_cont = stick_vecs_batch(pads[:, 0])
        b_on = (pads[:, 1:] > 0).astype(np.float32)
        b_prev = np.concatenate([np.zeros((1, b_on.shape[1]), dtype=np.float32), b_on[:-1]], axis=0)
        b_rise = b_on * (1.0 - b_prev)
        a_all = np.concatenate([s_cont, b_on, b_rise], axis=-1)  # (T, 3 + 2*nb)

        for t in range(1, T - H):
            if bad[t : t + H + 1].any():
                continue
            M = R_lvl[t].astype(np.float64) @ R_cw[t].astype(np.float64)
            dp_w = (pos_w[t + 1 : t + H + 1] - pos_w[t : t + 1]).astype(np.float64)
            dp_g = (dp_w @ M.T).astype(np.float32)
            if not np.isfinite(dp_g).all() or float(np.abs(dp_g).max()) > 25.0:
                continue
            cdy = np.cumsum(dyaw[t + 1 : t + H + 1], axis=0).astype(np.float32) / 45.0
            cdp = np.cumsum(dpit[t + 1 : t + H + 1], axis=0).astype(np.float32) / 30.0
            sw = bool(pads[t, 0] != pads[t - 1, 0] or not np.array_equal(pads[t, 1:], pads[t - 1, 1:]))
            hz_seq = (haz[t + 1 : t + H + 1] > 0.5).astype(np.float32)
            hz_tr = bool(has_haz and (hz_seq.max() > 0.5) and (haz[t] < 0.5))

            idx_list.append((ei, t))
            cum_dpos_list.append(dp_g)
            cum_dyaw_list.append(cdy)
            cum_dpit_list.append(cdp)
            ego_h_list.append(eh[t + 1 : t + H + 1].astype(np.float32))
            blk_list.append((blk[t + 1 : t + H + 1] > 0.65).astype(np.float32))
            spd_list.append(spd[t + 1 : t + H + 1].astype(np.float32))
            haz_list.append(hz_seq)
            haz_valid_list.append(has_haz)
            is_haz_trans_list.append(hz_tr)
            act_seq_list.append(a_all[t : t + H])
            first_stick_list.append(int(pads[t, 0]))
            first_btn_list.append(b_on[t])
            is_switch_list.append(sw)

    return dict(
        idx=np.array(idx_list, dtype=np.int32),
        cum_dpos=np.stack(cum_dpos_list, axis=0),
        cum_dyaw=np.stack(cum_dyaw_list, axis=0),
        cum_dpit=np.stack(cum_dpit_list, axis=0),
        ego_h=np.stack(ego_h_list, axis=0),
        blk=np.stack(blk_list, axis=0),
        spd=np.stack(spd_list, axis=0),
        haz=np.stack(haz_list, axis=0),
        haz_valid=np.array(haz_valid_list, dtype=bool),
        is_haz_trans=np.array(is_haz_trans_list, dtype=bool),
        act_seq=np.stack(act_seq_list, axis=0),
        first_stick=np.array(first_stick_list, dtype=np.int64),
        first_btn=np.stack(first_btn_list, axis=0),
        is_switch=np.array(is_switch_list, dtype=bool),
    )


def train_subgoal_brain(
    sg_dirs: list[Path],
    pca_path: Path,
    motor_ckpt: str,
    out_ckpt: Path,
    device: torch.device,
    steps: int = 1600,
    batch_size: int = 48,
    lr: float = 1.2e-3,
    init_brain_ckpt: str | None = None,
) -> dict:
    """Compile causally verified multi-room subgoal experience into Osband-ensemble SubgoalBrainNet."""
    ep_files = []
    for d in sg_dirs:
        ep_files.extend(sorted(d.glob("sg_*.pt")))
    if not ep_files:
        raise ValueError(f"No subgoal episodes found in {sg_dirs}")

    all_eps = [_compute_episode_returns(torch.load(p, map_location="cpu", weights_only=False)) for p in ep_files]
    # Episode-level train/val split (15% whole episodes held out!)
    n_ep = len(all_eps)
    val_mask = np.zeros(n_ep, dtype=bool)
    if n_ep >= 4:
        val_mask[np.linspace(1, n_ep - 1, max(1, int(round(0.15 * n_ep)))).round().astype(int)] = True
    tr_exps = [
        e
        for i, ep in enumerate(all_eps)
        if not val_mask[i]
        for e in ep
        if len(e["cand_feats"]) >= 2 and e.get("chosen_kind") != "confirm"
    ]
    va_exps = [
        e
        for i, ep in enumerate(all_eps)
        if val_mask[i]
        for e in ep
        if len(e["cand_feats"]) >= 2 and e.get("chosen_kind") != "confirm"
    ]
    if not va_exps:
        va_exps = tr_exps[-max(1, len(tr_exps) // 6) :]

    # Room-depth x outcome stratified buckets (prevents catastrophic forgetting of early rooms!)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, e in enumerate(tr_exps):
        key = (min(int(e["room_depth"]), 3), 1 if e["is_progress"] else 0)
        buckets.setdefault(key, []).append(idx)
    bucket_keys = sorted(buckets.keys())
    print(
        f"SubgoalBrain dataset: {len(tr_exps)} train / {len(va_exps)} val across {n_ep} eps | "
        f"buckets={ {str(k): len(v) for k, v in buckets.items()} }",
        flush=True,
    )

    if init_brain_ckpt and Path(init_brain_ckpt).is_file():
        net, _ = load_subgoal_brain(init_brain_ckpt, device=device)
        if net.cand_dim != CAND_DIM:
            net = SubgoalBrainNet(dino_dim=12, k_ens=5, prior_scale=0.45, hidden=128, cand_dim=CAND_DIM).to(device)
            pca_d = np.load(pca_path)
            net.copy_pca_from(torch.from_numpy(pca_d["pca_mean"]), torch.from_numpy(pca_d["pca_proj"]))
    else:
        net = SubgoalBrainNet(dino_dim=12, k_ens=5, prior_scale=0.45, hidden=128, cand_dim=CAND_DIM).to(device)
        pca_d = np.load(pca_path)
        net.copy_pca_from(torch.from_numpy(pca_d["pca_mean"]), torch.from_numpy(pca_d["pca_proj"]))

    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    rng = np.random.default_rng(303)
    K_ens = net.k_ens
    best_val_loss = float("inf")
    best_state = None
    best_step = 0

    def collate(samples: list[dict]):
        B = len(samples)
        N_max = max(len(s["cand_feats"]) for s in samples)
        grid = np.stack([s["grid"].astype(np.float32) for s in samples], axis=0)
        dino = np.stack([s["dino_pca"].astype(np.float32) for s in samples], axis=0)
        ctx = np.stack([s["ego_ctx"].astype(np.float32) for s in samples], axis=0)
        cf = np.zeros((B, N_max, CAND_DIM), dtype=np.float32)
        uv = np.full((B, N_max, 2), 0.5, dtype=np.float32)
        valid_c = np.zeros((B, N_max), dtype=bool)
        chosen = np.zeros(B, dtype=np.int64)
        y_prog = np.zeros(B, dtype=np.float32)
        y_fail = np.zeros(B, dtype=np.float32)
        y_q = np.zeros(B, dtype=np.float32)
        y_mode = np.zeros(B, dtype=np.int64)
        for bi, s in enumerate(samples):
            c_arr = np.asarray(s["cand_feats"], dtype=np.float32)
            nc = len(c_arr)
            if c_arr.shape[-1] == 40 and CAND_DIM == 44:
                pad4 = np.broadcast_to(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (nc, 4))
                c_arr = np.concatenate([c_arr[:, :18], pad4, c_arr[:, 18:]], axis=-1)
            cf[bi, :nc, : c_arr.shape[-1]] = c_arr[:, :CAND_DIM]
            uv[bi, :nc] = s["cand_uv"]
            valid_c[bi, :nc] = True
            chosen[bi] = min(int(s["chosen_idx"]), nc - 1)
            y_prog[bi] = 1.0 if s["is_progress"] else 0.0
            y_fail[bi] = 1.0 if s["is_fail"] else 0.0
            y_q[bi] = float(s["mc_return"])
            y_mode[bi] = EXEC_MODE_IDX.get(s["chosen_mode"], 0)
        return (
            torch.from_numpy(grid).to(device),
            torch.from_numpy(dino).to(device),
            torch.from_numpy(ctx).to(device),
            torch.from_numpy(cf).to(device),
            torch.from_numpy(uv).to(device),
            torch.from_numpy(valid_c).to(device),
            torch.from_numpy(chosen).to(device),
            torch.from_numpy(y_prog).to(device),
            torch.from_numpy(y_fail).to(device),
            torch.from_numpy(y_q).to(device),
            torch.from_numpy(y_mode).to(device),
        )

    net.train()
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        # Balanced sampling across (room_depth, outcome) buckets so early rooms are never evicted!
        picks = []
        for _ in range(batch_size):
            bk = bucket_keys[int(rng.integers(0, len(bucket_keys)))]
            pool = buckets[bk]
            picks.append(tr_exps[pool[int(rng.integers(0, len(pool)))]])
        grid, dino, ctx, cf, uv, valid_c, chosen, y_prog, y_fail, y_q, y_mode = collate(picks)
        B = len(picks)
        b_idx = torch.arange(B, device=device)

        out = net(grid, dino, ctx, cf, uv)
        # Gather predictions at chosen candidate index for all K ensemble heads -> (B, K)
        p_log_ch = out["prog_logits"][b_idx, :, chosen]
        f_log_ch = out["fail_logits"][b_idx, :, chosen]
        q_ch = out["q_vals"][b_idx, :, chosen]
        m_log_ch = out["mode_logits"][b_idx, chosen]

        # Independent Osband bootstrap masks per ensemble head (B, K) so epistemic variance stays calibrated!
        boot_m = (torch.rand((B, K_ens), device=device) < 0.78).float()
        boot_den = boot_m.sum().clamp_min(1.0)

        y_prog_s = y_prog * 0.92 + 0.04
        y_fail_s = y_fail * 0.92 + 0.04
        l_prog = (
            F.binary_cross_entropy_with_logits(p_log_ch, y_prog_s[:, None].expand(-1, K_ens), reduction="none") * boot_m
        ).sum() / boot_den
        l_fail = (
            F.binary_cross_entropy_with_logits(f_log_ch, y_fail_s[:, None].expand(-1, K_ens), reduction="none") * boot_m
        ).sum() / boot_den
        l_q = (
            F.smooth_l1_loss(q_ch, y_q[:, None].expand(-1, K_ens), beta=0.5, reduction="none") * boot_m
        ).sum() / boot_den

        # Pairwise ranking contrast strictly on VERIFIED wins (prevents uniform-high-Q collapse!)
        win_m = (y_prog > 0.5) & (y_q > 0.35)
        if win_m.any():
            q_all = out["q_vals"][win_m]  # (Bw, K, N)
            ch_w = chosen[win_m]
            vc_w = valid_c[win_m]
            bw_idx = torch.arange(q_all.shape[0], device=device)
            q_win = q_all[bw_idx, :, ch_w].unsqueeze(-1)  # (Bw, K, 1)
            not_ch = vc_w.clone()
            not_ch[bw_idx, ch_w] = False
            margin = F.relu(0.45 - (q_win - q_all)) * not_ch[:, None, :].float()
            l_rank = margin.sum() / not_ch.float().sum().clamp_min(1.0) / K_ens
            l_mode = F.cross_entropy(m_log_ch[win_m], y_mode[win_m])
        else:
            l_rank = torch.tensor(0.0, device=device)
            l_mode = torch.tensor(0.0, device=device)

        loss = 1.0 * l_q + 1.2 * l_prog + 1.2 * l_fail + 0.65 * l_rank + 0.35 * l_mode
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        # Held-out validation early-selection every 100 steps (prevents memorizing small multi-room pools!)
        if step % 100 == 0 or step == steps:
            net.eval()
            with torch.inference_mode():
                vg, vd, vc, vcf, vuv, _, vch, vp, vf, vq, _ = collate(va_exps[:256])
                vb = torch.arange(len(vq), device=device)
                vout = net(vg, vd, vc, vcf, vuv)
                v_loss = (
                    F.smooth_l1_loss(vout["q_vals"].mean(dim=1)[vb, vch], vq, beta=0.5)
                    + 1.2 * F.binary_cross_entropy_with_logits(vout["prog_logits"].mean(dim=1)[vb, vch], vp)
                    + 1.2 * F.binary_cross_entropy_with_logits(vout["fail_logits"].mean(dim=1)[vb, vch], vf)
                ).item()
            net.train()
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if step % 400 == 0 or step == steps:
            dt_s = time.perf_counter() - t0
            print(
                f"  [Brain step {step:4d}/{steps}] loss={loss.item():.4f} val={best_val_loss:.4f}@{best_step} "
                f"q={l_q.item():.4f} prog={l_prog.item():.4f} fail={l_fail.item():.4f} "
                f"rank={l_rank.item():.4f} ({dt_s:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        net.load_state_dict(best_state)
    net.trained_updates.add_(best_step if best_step > 0 else steps)
    net.eval()

    # Held-out validation: progress AUC, Q RMSE, verified-win top-1 ranking accuracy, and OOD vs ID Q-std!
    with torch.inference_mode():
        grid, dino, ctx, cf, uv, valid_c, chosen, y_prog, y_fail, y_q, _ = collate(va_exps[:256])
        B = len(y_q)
        b_idx = torch.arange(B, device=device)
        out = net(grid, dino, ctx, cf, uv)
        q_m = out["q_vals"].mean(dim=1)  # (B, N)
        q_std = out["q_vals"].std(dim=1, unbiased=False)
        p_prog = torch.sigmoid(out["prog_logits"]).mean(dim=1)[b_idx, chosen]
        q_ch = q_m[b_idx, chosen]
        q_rmse = float(torch.sqrt(F.mse_loss(q_ch, y_q)).item())
        prog_acc = float(((p_prog > 0.5).float() == y_prog).float().mean().item())
        # Ranking accuracy on verified wins
        q_masked = q_m.masked_fill(~valid_c, -1e9)
        top1 = (q_masked.argmax(dim=-1) == chosen).float()
        win_m = (y_prog > 0.5) & (y_q > 0.35)
        win_top1 = float(top1[win_m].mean().item()) if win_m.any() else 0.0
        id_std_vec = q_std[b_idx, chosen]
        id_std = float(id_std_vec.mean().item())
        p_k = torch.sigmoid(out["prog_logits"])[b_idx, :, chosen].clamp(1e-5, 1.0 - 1e-5)
        p_m = p_k.mean(dim=1).clamp(1e-5, 1.0 - 1e-5)
        h_m = -(p_m * p_m.log() + (1.0 - p_m) * (1.0 - p_m).log())
        h_k = -(p_k * p_k.log() + (1.0 - p_k) * (1.0 - p_k).log()).mean(dim=1)
        id_bald_vec = (h_m - h_k).clamp_min(0.0)
        # Conformal Empirical-Bayes calibration: wake System 2 when uncertainty exceeds 65th pct of ID val!
        calib_q = float(torch.quantile(id_std_vec, 0.65).item()) if len(id_std_vec) >= 4 else max(id_std, 0.08)
        calib_b = float(torch.quantile(id_bald_vec, 0.65).item()) if len(id_bald_vec) >= 4 else 0.02
        net.calib_q_std.fill_(float(np.clip(calib_q, 0.04, 0.45)))
        net.calib_bald.fill_(float(np.clip(calib_b, 0.005, 0.08)))
        ood_out = net(
            torch.randn_like(grid) * 2.0,
            torch.randn_like(dino) * 2.0,
            torch.randn_like(ctx) * 2.0,
            torch.randn_like(cf) * 2.0,
            uv,
        )
        ood_std = float(ood_out["q_vals"].std(dim=1, unbiased=False)[b_idx, chosen].mean().item())

    val_metrics = dict(
        val_samples=int(B),
        val_q_rmse=round(q_rmse, 3),
        val_prog_acc=round(prog_acc, 3),
        val_win_top1=round(win_top1, 3),
        id_q_std=round(id_std, 4),
        ood_q_std=round(ood_std, 4),
        ood_to_id_std_ratio=round(ood_std / max(id_std, 1e-4), 2),
        calib_q_std=round(float(net.calib_q_std.item()), 4),
        calib_bald=round(float(net.calib_bald.item()), 4),
    )
    print(f"SubgoalBrain HELD-OUT VAL: {json.dumps(val_metrics)}", flush=True)
    save_subgoal_brain(
        out_ckpt,
        net,
        meta=dict(
            motor_ckpt=str(motor_ckpt),
            n_train_subgoals=len(tr_exps),
            n_episodes=n_ep,
            val=val_metrics,
        ),
    )
    return val_metrics


def train_edge_aware_motor_upgrade(
    enc_dirs: list[Path],
    pca_path: Path,
    base_motor_ckpt: str,
    out_ckpt: Path,
    device: torch.device,
    dyn_steps: int = 1600,
    pol_steps: int = 1800,
) -> dict:
    """Upgrade Gate 1 -> Gate 1.5: edge-aware ActionEffect3DNet(edge_aware=True) + multi-room MotorPolicy3D."""
    eps = load_encoded_episodes(enc_dirs)
    print(f"Gate 1.5 Multi-Room Motor Pool: {len(eps)} episodes ({sum(len(e['pads']) for e in eps)} ticks)", flush=True)
    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    nb = len(BUTTONS)

    all_p = np.concatenate([e["pads"] for e in eps], axis=0)
    all_dp = np.concatenate([e["ego_dpos_g"][1:] for e in eps], axis=0)
    all_dy = np.concatenate([e["cam_dyaw"][1:] for e in eps], axis=0)
    all_dpit = np.concatenate([e["cam_dpit"][1:] for e in eps], axis=0)
    all_h = np.concatenate([e["ego_h"][1:] for e in eps], axis=0)
    all_fp = np.concatenate([e["is_fp"][1:] for e in eps], axis=0)
    all_ok = np.concatenate(
        [
            ~(
                e["is_fade"][1:]
                | e["scene_cut"][1:]
                | ((e["haz"][1:] > 0.5) if "haz" in e else np.zeros(len(e["pads"]), dtype=bool))
            )
            for e in eps
        ],
        axis=0,
    )
    ctrl_eff = discover_control_effects(all_p, all_dp, all_dy, all_dpit, all_h, all_fp, all_ok, BUTTONS)

    n_tot = len(eps)
    val_mask = np.zeros(n_tot, dtype=bool)
    val_mask[np.linspace(2, n_tot - 1, max(3, int(round(0.15 * n_tot)))).round().astype(int)] = True
    tr_idx = np.flatnonzero(~val_mask).tolist()
    va_idx = np.flatnonzero(val_mask).tolist()

    prev_dyn, _, prev_ckpt = load_gate1_checkpoint(base_motor_ckpt, device="cpu")
    prev_meta = prev_ckpt.get("meta", {})
    pca_d = np.load(pca_path)

    # Preserve previously discovered dry-land button roles if pooled multi-context data dilutes raw mean effect
    j_btn = ctrl_eff["jump_btn"]
    if j_btn is None and int(prev_dyn.disc_jump_btn.item()) >= 0:
        j_btn = int(prev_dyn.disc_jump_btn.item())
        ctrl_eff["jump_btn"] = j_btn
    cr_btn = ctrl_eff["cam_right_btn"]
    if cr_btn is None and int(prev_dyn.disc_cam_right_btn.item()) >= 0:
        cr_btn = int(prev_dyn.disc_cam_right_btn.item())
        ctrl_eff["cam_right_btn"] = cr_btn
    cl_btn = ctrl_eff["cam_left_btn"]
    if cl_btn is None and int(prev_dyn.disc_cam_left_btn.item()) >= 0:
        cl_btn = int(prev_dyn.disc_cam_left_btn.item())
        ctrl_eff["cam_left_btn"] = cl_btn

    dyn = ActionEffect3DNet(nb=nb, dino_dim=12, hidden=192, horizon=HORIZON, edge_aware=True).to(device)
    pol = MotorPolicy3D(nb=nb, dino_dim=12, hidden=256).to(device)
    dyn.pca_mean.copy_(torch.from_numpy(pca_d["pca_mean"]).to(device))
    dyn.pca_proj.copy_(torch.from_numpy(pca_d["pca_proj"]).to(device))
    dyn.pca_ready.fill_(True)
    pol.copy_pca_from(dyn.pca_mean, dyn.pca_proj)
    dyn.set_discovered_buttons(j_btn, cr_btn, cl_btn)
    print(f"Gate 1.5 Discovered Buttons: jump={j_btn} cam_R={cr_btn} cam_L={cl_btn}", flush=True)

    tr_win = build_edge_aware_dynamics_windows(eps, tr_idx, H=HORIZON)
    va_win = build_edge_aware_dynamics_windows(eps, va_idx, H=HORIZON)
    print(f"Edge-Aware Dynamics windows: train={len(tr_win['idx'])}, val={len(va_win['idx'])}", flush=True)

    # Train edge-aware ActionEffect3DNet
    opt = torch.optim.AdamW(dyn.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=dyn_steps, eta_min=1e-4)
    allow_t = torch.from_numpy(keep.astype(np.float32)).to(device)
    rng = np.random.default_rng(404)
    N_tr = len(tr_win["idx"])
    probs = np.where(tr_win["is_switch"], 2.5, 1.0)
    # Upweight actual hazard states & dry->hazard entry transitions without starving Gate 1's 360-deg babble diversity!
    if tr_win["haz_valid"].any():
        has_pos = tr_win["haz_valid"] & (tr_win["haz"].max(axis=1) > 0.5)
        probs = np.where(has_pos, probs * 2.5, probs)
        probs = np.where(tr_win["is_haz_trans"], probs * 6.0, probs)
    probs = probs / probs.sum()
    print(
        f"Hazard-labeled windows: train={int(tr_win['haz_valid'].sum())} "
        f"(entry_trans={int(tr_win['is_haz_trans'].sum())}), val={int(va_win['haz_valid'].sum())}",
        flush=True,
    )

    def fetch(win, ids):
        g = np.stack([eps[int(win["idx"][i, 0])]["grid"][int(win["idx"][i, 1])] for i in ids], axis=0).astype(
            np.float32
        )
        d = np.stack([eps[int(win["idx"][i, 0])]["dino_pca"][int(win["idx"][i, 1])] for i in ids], axis=0).astype(
            np.float32
        )
        e = np.stack([eps[int(win["idx"][i, 0])]["ego_vec"][int(win["idx"][i, 1])] for i in ids], axis=0).astype(
            np.float32
        )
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
            torch.from_numpy(win["haz"][ids]).to(device),
            torch.from_numpy(win["haz_valid"][ids].astype(np.float32)).to(device),
            torch.from_numpy(win["first_stick"][ids]).to(device),
            torch.from_numpy(win["first_btn"][ids]).to(device),
        )

    haz_pw = torch.tensor(4.0, device=device)
    dyn.train()
    t0 = time.perf_counter()
    for step in range(1, dyn_steps + 1):
        ids = rng.choice(N_tr, size=128, replace=True, p=probs)
        g, d, e, a_seq, y_dp, y_dy, y_dpit, y_h, y_blk, y_spd, y_haz, m_haz, y_st, y_bt = fetch(tr_win, ids)
        h_sc = dyn.encode_scene(g, d, e)
        pred = dyn.rollout(h_sc, a_seq)
        y_step_dp = torch.cat([y_dp[:, :1], y_dp[:, 1:] - y_dp[:, :-1]], dim=1)
        l_dpos = F.smooth_l1_loss(pred["cum_dpos"], y_dp, beta=0.5) + 0.5 * F.smooth_l1_loss(
            pred["step_dpos"], y_step_dp, beta=0.25
        )
        l_dyaw = F.smooth_l1_loss(pred["cum_dyaw"], y_dy, beta=0.2)
        l_dpit = F.smooth_l1_loss(pred["cum_dpitch"], y_dpit, beta=0.2)
        l_h = F.smooth_l1_loss(pred["ego_height"], y_h, beta=0.2)
        l_blk = F.binary_cross_entropy_with_logits(pred["blocked_logit"], y_blk)
        l_spd = F.smooth_l1_loss(pred["speed_xz"], y_spd, beta=0.2)
        if "hazard_logit" in pred and m_haz.sum() > 0:
            l_haz_raw = F.binary_cross_entropy_with_logits(
                pred["hazard_logit"], y_haz, pos_weight=haz_pw, reduction="none"
            )
            l_haz = (l_haz_raw * m_haz[:, None]).sum() / (m_haz.sum() * y_haz.shape[1]).clamp_min(1.0)
        else:
            l_haz = torch.tensor(0.0, device=device)
        eff5 = torch.cat([y_dp[:, 4, :], y_dy[:, 4:5], y_h[:, :5].max(dim=1, keepdim=True).values], dim=-1)
        inv_s, inv_b = dyn.predict_inverse(h_sc, eff5)
        l_inv = (
            F.cross_entropy(inv_s, y_st, label_smoothing=0.04)
            + (F.binary_cross_entropy_with_logits(inv_b, y_bt, reduction="none") * allow_t[None, :]).sum(dim=-1).mean()
        )
        loss = (
            2.0 * l_dpos
            + 1.6 * l_dyaw
            + 0.6 * l_dpit
            + 1.2 * l_h
            + 0.8 * l_blk
            + 0.4 * l_spd
            + 1.2 * l_haz
            + 0.25 * l_inv
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dyn.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % 400 == 0 or step == dyn_steps:
            print(
                f"  [EdgeDyn {step:4d}/{dyn_steps}] loss={loss.item():.4f} dpos={l_dpos.item():.4f} "
                f"dyaw={l_dyaw.item():.4f} haz={l_haz.item():.4f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    # Validate edge-aware tap vs hold counterfactual camera yaw + held-out hazard prediction!
    dyn.eval()
    cr = int(dyn.disc_cam_right_btn.item())
    edge_cf = {}
    with torch.inference_mode():
        g_cf, d_cf, e_cf, *_ = fetch(va_win, np.arange(min(64, len(va_win["idx"]))))
        h_cf = dyn.encode_scene(g_cf, d_cf, e_cf)
        if 0 <= cr < nb:
            # Compare continuous hold vs rising-edge tap (1 on / 2 off) inside the learned world model!
            a_hold = np.zeros((len(g_cf), HORIZON, 3 + nb), dtype=np.float32)
            a_hold[:, :, 3 + cr] = 1.0
            a_tap = np.zeros((len(g_cf), HORIZON, 3 + nb), dtype=np.float32)
            a_tap[:, ::3, 3 + cr] = 1.0
            p_hold = dyn.rollout(h_cf, torch.from_numpy(a_hold).to(device), prev_btn=torch.ones(nb, device=device))
            p_tap = dyn.rollout(h_cf, torch.from_numpy(a_tap).to(device), prev_btn=torch.zeros(nb, device=device))
            edge_cf = dict(
                cam_r_cont_hold_dyaw15=round(float(p_hold["cum_dyaw"][:, -1].mean().item() * 45.0), 1),
                cam_r_pulsed_tap_dyaw15=round(float(p_tap["cum_dyaw"][:, -1].mean().item() * 45.0), 1),
            )
            print(f"Edge-Aware Counterfactual Camera Check: {edge_cf}", flush=True)

        hv_ids = np.flatnonzero(va_win["haz_valid"])
        if len(hv_ids) > 0:
            sub_ids = hv_ids[: min(512, len(hv_ids))]
            g_h, d_h, e_h, a_h, _, _, _, _, _, _, y_h, *_ = fetch(va_win, sub_ids)
            p_h = torch.sigmoid(dyn.rollout(dyn.encode_scene(g_h, d_h, e_h), a_h)["hazard_logit"])
            pos_m = y_h > 0.5
            neg_m = ~pos_m
            edge_cf["haz_val_pos_rate"] = round(float(pos_m.float().mean().item()), 4)
            if pos_m.any():
                edge_cf["haz_val_mean_p_pos"] = round(float(p_h[pos_m].mean().item()), 3)
            if neg_m.any():
                edge_cf["haz_val_mean_p_neg"] = round(float(p_h[neg_m].mean().item()), 3)
            print(f"Held-out Hazard Imagination Check: {edge_cf}", flush=True)

    tr_pools = build_hindsight_index(eps, tr_idx, seq_len=12)
    va_pools = build_hindsight_index(eps, va_idx, seq_len=12)
    pol_val = train_policy_model(
        pol, dyn, eps, tr_idx, tr_pools, va_pools, keep, device, steps=pol_steps, imag_weight=1.0
    )

    meta = dict(
        phase=3,
        edge_aware=True,
        episodes=n_tot,
        control_discovery=ctrl_eff,
        edge_counterfactual=edge_cf,
        policy_val=pol_val,
    )
    if "avatar_dino" in prev_meta:
        meta["avatar_dino"] = prev_meta["avatar_dino"]
        meta["bg_dino"] = prev_meta["bg_dino"]
    save_gate1_checkpoint(out_ckpt, dyn, pol, BUTTONS, meta=meta)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--motor-ckpt", required=True)
    p.add_argument("--pca-path", required=True)
    p.add_argument("--brain-ckpt", default=None)
    p.add_argument("--trav-ckpt", default=None)
    p.add_argument("--extra-sg-dirs", default="")
    p.add_argument("--extra-enc-dirs", default="")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--ep-ticks", type=int, default=900)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--prefix", default="0,0")
    p.add_argument("--profile", default="rt")
    p.add_argument("--planner-mode", default="hybrid")
    p.add_argument("--s2-mode", default="explore", choices=("explore", "epistemic", "solo"))
    p.add_argument("--s2-url", default="http://127.0.0.1:8792")
    p.add_argument("--s2-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--train-device", default="cuda:0")
    p.add_argument("--pace-hz", type=float, default=11.0)
    p.add_argument("--save-motor-enc", action="store_true")
    p.add_argument("--skip-collect", action="store_true")
    p.add_argument("--brain-steps", type=int, default=1600)
    p.add_argument("--upgrade-motor", action="store_true")
    p.add_argument("--dyn-steps", type=int, default=1600)
    p.add_argument("--pol-steps", type=int, default=1800)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    train_dev = torch.device(args.train_device)

    ep_reports = []
    if not args.skip_collect and args.episodes > 0:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        shards = [list(range(w, args.episodes, len(devices))) for w in range(len(devices))]
        args_d = vars(args) | {"devices": devices}
        procs = []
        t0 = time.perf_counter()
        for w, eps in enumerate(shards):
            if not eps:
                continue
            pr = ctx.Process(target=_collect_worker, args=(w, eps, args_d, q))
            pr.start()
            procs.append(pr)
        for _ in procs:
            _, reps = q.get()
            ep_reports.extend(reps)
        for pr in procs:
            pr.join()
        ep_reports.sort(key=lambda r: r["ep"])
        (out_dir / "collect_report.json").write_text(json.dumps(ep_reports, indent=2) + "\n")
        print(f"Collected {len(ep_reports)} episodes in {time.perf_counter() - t0:.1f}s", flush=True)

    active_motor = args.motor_ckpt
    if args.upgrade_motor:
        enc_dirs = [Path(d.strip()) for d in args.extra_enc_dirs.split(",") if d.strip()]
        if (out_dir / "enc").is_dir() and any((out_dir / "enc").glob("enc_*.npz")):
            enc_dirs.append(out_dir / "enc")
        motor_out = out_dir / "gate15_motor.pt"
        train_edge_aware_motor_upgrade(
            enc_dirs,
            Path(args.pca_path),
            args.motor_ckpt,
            motor_out,
            train_dev,
            dyn_steps=args.dyn_steps,
            pol_steps=args.pol_steps,
        )
        active_motor = str(motor_out)

    sg_dirs = [Path(d.strip()) for d in args.extra_sg_dirs.split(",") if d.strip()]
    if (out_dir / "subgoals").is_dir() and any((out_dir / "subgoals").glob("sg_*.pt")):
        sg_dirs.append(out_dir / "subgoals")

    brain_out = out_dir / "subgoal_brain.pt"
    val = train_subgoal_brain(
        sg_dirs,
        Path(args.pca_path),
        active_motor,
        brain_out,
        train_dev,
        steps=args.brain_steps,
        init_brain_ckpt=args.brain_ckpt,
    )
    (out_dir / "train_summary.json").write_text(
        json.dumps(dict(motor_ckpt=active_motor, brain_ckpt=str(brain_out), val=val, episodes=ep_reports), indent=2)
        + "\n"
    )
    print(f"Saved compiled SubgoalBrain -> {brain_out}", flush=True)


if __name__ == "__main__":
    main()
