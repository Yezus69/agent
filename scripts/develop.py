import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK
from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory, N_SENSE, cross_mnn_sim
from couch.brain.eye import DualEye
from couch.sim.proc3d import Proc3DEnv
from couch.sim.proc3d_world import IDX, PARAMS, Draws, default_params

STILL = STICK["center"]
EP_LO, EP_HI = PARAMS[IDX["ep_len"]][1:3]
QUARTER = ((90.0, 0.0), (180.0, 0.0), (-90.0, 0.0), (0.0, 1.0), (90.0, 1.0), (180.0, 1.0), (-90.0, 1.0))


def _set_ep_len(p, ticks):
    p[:, IDX["ep_len"]] = math.log(ticks / EP_LO) / math.log(EP_HI / EP_LO)


def make_stage_sampler(stage, ep_len, seed_base, dev):
    count = torch.zeros(1024, dtype=torch.long, device=dev)
    q_tab = torch.tensor(QUARTER, device=dev)

    def sample(ii):
        seeds = seed_base * 4294967296 + ii * 1048576 + count[ii]
        count[ii] += 1
        m = len(ii)
        p = default_params(seeds)
        u = Draws(seeds, stream=0xD301)(9)
        stagger = (ep_len * (0.80 + 0.40 * u[:, 7])).clamp(EP_LO, EP_HI)
        p[:, IDX["ep_len"]] = (stagger.double() / EP_LO).log().float() / math.log(EP_HI / EP_LO)

        if stage == "stage1":
            st = torch.ones(m, dtype=torch.long, device=dev)
        elif stage == "stage2":
            st = torch.where(u[:, 0] < 0.35, 1, 2)
        elif stage == "stage3":
            st = torch.where(u[:, 0] < 0.20, 1, torch.where(u[:, 0] < 0.45, 2, 3))
        else:
            raise ValueError(f"unknown stage: {stage}")

        # --- Stage 1: Ages 1-3 — Smooth control, outdoor+indoor, water/bridge/portal, dialog/pause, canonical controls ---
        m1 = st == 1
        if bool(m1.any()):
            for ab in ("can_walk", "can_jump", "can_interact", "can_dash", "can_strafe"):
                p[m1, IDX[ab]] = 0.9
            p[m1, IDX["latency"]] = 0.0
            p[m1, IDX["stick_rot"]] = 0.5  # 0 deg
            p[m1, IDX["mirror"]] = 0.0
            p[m1, IDX["accel"]] = 0.25
            p[m1, IDX["ice"]] = 0.12
            p[m1, IDX["turn_lag"]] = 0.0
            p[m1, IDX["face_v"]] = 0.85
            # 45% first-person tank (Doom-like), 55% third-person (mostly 3P orbit SM64/Elden-like, some follow)
            fp = u[m1, 1] < 0.45
            cam_3p = torch.where(u[m1, 2] < 0.75, 0.78 + (u[m1, 2] / 0.75) * 0.20, 0.48 + ((u[m1, 2] - 0.75) / 0.25) * 0.24)
            p[m1, IDX["cam"]] = torch.where(fp, u[m1, 2] * 0.35, cam_3p)
            p[m1, IDX["tank"]] = torch.where(fp, 0.9, 0.1)
            # On 3P worlds, disable camera-turn buttons 70% of the time (forces true 360-deg stick steering!)
            p[m1, IDX["can_turn"]] = torch.where((~fp) & (u[m1, 8] < 0.70), 0.05, 0.9)
            # Gentle obstacles: mix of flat, chasm+bridge (water/dry), and light ledges/ramps
            p[m1, IDX["band1"]] = torch.where(u[m1, 3] < 0.45, 0.05, torch.where(u[m1, 3] < 0.80, 0.28, 0.48))
            p[m1, IDX["band2"]] = torch.where(u[m1, 4] < 0.50, 0.05, 0.28)
            p[m1, IDX["gap"]] = 0.0
            p[m1, IDX["ledge"]] = torch.where(u[m1, 3] >= 0.80, 0.45 * u[m1, 5], 0.0)
            p[m1, IDX["bridge"]] = 0.35 + 0.5 * u[m1, 5]
            p[m1, IDX["entities"]] = 0.0
            p[m1, IDX["balls"]] = 0.0
            p[m1, IDX["lives"]] = 0.55  # 3-4 persistent lives in the same world!
            p[m1, IDX["switch_far"]] = 0.1 + 0.5 * u[m1, 6]
            p[m1, IDX["bright"]] = 0.55 + 0.4 * u[m1, 4]
            p[m1, IDX["fog"]] = 0.2 * u[m1, 5]

        # --- Stage 2: Ages 3-6 — In-context control/physics calibration + gaps, ledges, slippery slopes & detours ---
        m2 = st == 2
        if bool(m2.any()):
            for ab in ("can_walk", "can_jump", "can_interact", "can_dash", "can_strafe"):
                p[m2, IDX[ab]] = 0.9
            fp2 = u[m2, 1] < 0.45
            cam2_3p = torch.where(u[m2, 5] < 0.75, 0.78 + (u[m2, 5] / 0.75) * 0.20, 0.48 + ((u[m2, 5] - 0.75) / 0.25) * 0.24)
            p[m2, IDX["cam"]] = torch.where(fp2, u[m2, 5] * 0.35, cam2_3p)
            p[m2, IDX["tank"]] = torch.where(fp2, 0.9, 0.1)
            p[m2, IDX["can_turn"]] = torch.where((~fp2) & (u[m2, 4] < 0.65), 0.05, 0.9)
            # 55% canonical (keep sharp zero-shot transfer!), 25% quarter rotations, 20% continuous [-180, 180]
            c2 = u[m2, 2]
            qi = (u[m2, 3] * len(QUARTER)).long().clamp(max=len(QUARTER) - 1)
            q_rot, q_mir = q_tab[qi, 0], q_tab[qi, 1]
            rot = torch.where(c2 < 0.55, 0.0, torch.where(c2 < 0.80, q_rot, p[m2, IDX["stick_rot"]] * 360.0 - 180.0))
            mir = torch.where(c2 < 0.55, 0.0, torch.where(c2 < 0.80, q_mir, p[m2, IDX["mirror"]]))
            p[m2, IDX["stick_rot"]] = (rot + 180.0) / 360.0
            p[m2, IDX["mirror"]] = mir
            p[m2, IDX["latency"]] = torch.where(u[m2, 4] < 0.75, 0.0, p[m2, IDX["latency"]] * 0.45)
            p[m2, IDX["entities"]] = 0.0
            p[m2, IDX["lives"]] = 0.60  # persistent multi-life worlds!

        # --- Stage 3: Ages 6-8 — Full 3D physical mastery + directional creatures/boss flanking + balls + multi-life ---
        m3 = st == 3
        if bool(m3.any()):
            for ab in ("can_walk", "can_jump", "can_interact"):
                p[m3, IDX[ab]] = 0.9
            fp3 = u[m3, 3] < 0.45
            cam3_3p = torch.where(u[m3, 4] < 0.75, 0.78 + (u[m3, 4] / 0.75) * 0.20, 0.48 + ((u[m3, 4] - 0.75) / 0.25) * 0.24)
            p[m3, IDX["cam"]] = torch.where(fp3, u[m3, 4] * 0.35, cam3_3p)
            p[m3, IDX["tank"]] = torch.where(fp3, 0.9, 0.1)
            p[m3, IDX["can_turn"]] = torch.where((~fp3) & (u[m3, 2] < 0.65), 0.05, 0.9)
            canon3 = u[m3, 1] < 0.55
            p[m3, IDX["stick_rot"]] = torch.where(canon3, 0.5, p[m3, IDX["stick_rot"]])
            p[m3, IDX["mirror"]] = torch.where(canon3, 0.0, p[m3, IDX["mirror"]])
            p[m3, IDX["latency"]] = torch.where(u[m3, 2] < 0.75, 0.0, p[m3, IDX["latency"]] * 0.45)
            p[m3, IDX["entities"]] = torch.where(u[m3, 5] < 0.75, 0.75, 0.0)  # 1-2 active telegraphed creatures!
            p[m3, IDX["balls"]] = torch.where(u[m3, 6] < 0.60, 0.75, 0.0)
            p[m3, IDX["lives"]] = 0.65  # 3-5 lives per world -> trains Try #1 -> Try #2 adaptation!

        return p, seeds

    return sample


def save_contact_sheet(frames_hist, goal_hist, has_goal_hist, pad_hist, prox_hist, out_path, n_worlds=4, cols=12):
    T = len(frames_hist)
    H, W = frames_hist[0].shape[1:3]
    ticks = np.unique(np.linspace(0, T - 1, cols).round().astype(int))
    top = 14
    img = Image.new("RGB", (len(ticks) * W, n_worlds * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for r in range(n_worlds):
        for c, t in enumerate(ticks):
            fr = frames_hist[t][r].copy()
            if has_goal_hist[t][r] > 0.5 and goal_hist[t][r] is not None:
                g = np.asarray(Image.fromarray(goal_hist[t][r]).resize((W // 3, H // 3)))
                fr[2:2 + H // 3, W - 2 - W // 3:W - 2] = g
                fr[1:2, W - 3 - W // 3:W - 1] = [0, 255, 128]
                fr[2 + H // 3:3 + H // 3, W - 3 - W // 3:W - 1] = [0, 255, 128]
                fr[1:3 + H // 3, W - 3 - W // 3:W - 2 - W // 3] = [0, 255, 128]
                fr[1:3 + H // 3, W - 2:W - 1] = [0, 255, 128]
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(fr), (x0, y0 + top))
            mode = f"G:{prox_hist[t][r]:.2f}" if has_goal_hist[t][r] > 0.5 else "EXP"
            btns = "".join(str(b) for b in range(pad_hist[t].shape[1] - 1) if pad_hist[t][r, 1 + b] > 0)
            dr.text((x0 + 2, y0 + 1), f"t{t} s{int(pad_hist[t][r, 0])} b{btns} {mode}", fill=(220, 220, 220))
    img.save(out_path, quality=88)


def worker(rank, world_size, args):
    gpus = [int(x) for x in args.gpus.split(",")]
    gpu_id = gpus[rank]
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed + rank * 1000)
    np.random.seed(args.seed + rank * 1000)

    if world_size > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(args.port)
        dist.init_process_group("nccl", rank=rank, world_size=world_size)

    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    B, T = args.envs, args.rollout
    nb = 9
    sampler = make_stage_sampler(args.stage, args.ep_len, args.seed + rank * 10007, dev)
    env = Proc3DEnv(
        n_envs=B, hw=(128, 128), device=str(dev), n_buttons=nb, seed=args.seed + rank * 97,
        sampler=sampler, canonical_buttons=(args.stage == "stage1"),
        allow_pause=(args.stage != "stage1"), v3_features=True, allow_dialog=True,
        open_gate_frac=0.75 if args.stage == "stage1" else 0.55,
    )
    eye = DualEye(dev, n_streams=B, hw=128, clip_t=4, d=128, seed=args.eye_seed, graph=False, chunk=B)
    brain_raw = EmbodiedBrain(d_vis=128, d=args.d, layers=args.layers, heads=args.heads, L=args.L, n_buttons=nb).to(dev)
    opt = torch.optim.AdamW(brain_raw.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    start_upd = 0
    total_steps = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        brain_raw.load_state_dict(ck["brain"])
        if "eye" in ck:
            eye.load_state_dict(ck["eye"])
        if args.resume_opt and "opt" in ck:
            opt.load_state_dict(ck["opt"])
            for g in opt.param_groups:
                g["lr"] = args.lr
        start_upd = int(ck.get("update", 0)) if args.resume_opt else 0
        total_steps = int(ck.get("total_steps", 0))
        if rank == 0:
            print(f"[rank0] resumed from {args.resume} (prev_upd={ck.get('update', 0)}, prev_steps={total_steps})", flush=True)

    if world_size > 1:
        for p in brain_raw.parameters():
            dist.broadcast(p.data, src=0)
    mod = brain = brain_raw

    mem = EpisodicViewMemory(B, cap=192, d=128, device=dev)
    mem_rgb = np.zeros((4, 192, 128, 128, 3), dtype=np.uint8) if rank == 0 else None
    goal_rgb = [None] * 4 if rank == 0 else None
    # Eval-only true coordinates (NEVER fed to model or reward!)
    mem_pos_eval = torch.zeros(B, 192, 3, device=dev)
    goal_pos_eval = torch.zeros(B, 3, device=dev)
    goal_start_dist_eval = torch.zeros(B, device=dev)
    ep_tick = torch.zeros(B, dtype=torch.long, device=dev)

    st = mod.new_stream(B, device=dev, dtype=torch.bfloat16)
    frames, first = env.reset()
    prev_pad = torch.zeros(B, 1 + nb, dtype=torch.long, device=dev)
    prev_pad[:, 0] = STILL
    prev_xy = torch.zeros(B, 2, dtype=torch.float32, device=dev)
    prev_mean_rgb = frames.float().mean(dim=(1, 2)) / 255.0  # pure pixel RGB mean for flash/dark sensing
    was_dark = torch.zeros(B, dtype=torch.bool, device=dev)
    seg_id = torch.ones(B, dtype=torch.long, device=dev)
    next_seg = B + 1

    has_goal = torch.zeros(B, dtype=torch.float32, device=dev)
    g_s = torch.zeros(B, 64, 128, dtype=torch.float32, device=dev)
    g_v = torch.zeros(B, 64, 128, dtype=torch.float32, device=dev)
    prev_pblend = torch.zeros(B, dtype=torch.float32, device=dev)
    mode_t = torch.zeros(B, dtype=torch.long, device=dev)
    mode_dur = torch.randint(36, 64, (B,), device=dev)

    b_S = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_M = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_V = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_Gs = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_Gv = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_hg = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_ppad = torch.empty(B, T, 1 + nb, dtype=torch.long, device=dev)
    b_pad = torch.empty(B, T, 1 + nb, dtype=torch.long, device=dev)
    b_u = torch.empty(B, T, 2, dtype=torch.float32, device=dev)
    b_xy = torch.empty(B, T, 2, dtype=torch.float32, device=dev)
    b_keep = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_sense = torch.empty(B, T, N_SENSE, dtype=torch.float32, device=dev)
    b_seg = torch.empty(B, T, dtype=torch.long, device=dev)
    b_logp = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_val = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_rew = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_done = torch.empty(B, T, dtype=torch.bool, device=dev)
    b_dstep = torch.empty(B, T, dtype=torch.float32, device=dev)

    t_start = time.time()
    max_s = args.minutes * 60.0 if args.minutes > 0 else 1e12
    upd = start_upd

    ep_max_room = torch.zeros(B, dtype=torch.long, device=dev)
    ep_dist = torch.zeros(B, dtype=torch.float32, device=dev)
    last_prox_acc = 0.9 if args.resume else 0.0

    while (args.updates <= 0 or upd - start_upd < args.updates) and (time.time() - t_start < max_s):
        t_u0 = time.perf_counter()
        mod.eval()
        use_prox = (last_prox_acc >= 0.80)

        n_hits, n_trials = 0, 0
        hit_end_dists, hit_start_dists = [], []
        blk_ticks, tot_ticks, pause_ticks, dlg_ticks, water_ticks = 0, 0, 0, 0, 0
        room1_eps, room2_eps, fin_eps, dist_sum = 0, 0, 0, 0.0
        sw_events, col_events, death_events, jump_events, port_events, dis_events = 0, 0, 0, 0, 0, 0
        rew_exp_sum, rew_exp_n, rew_goal_sum, rew_goal_n = 0.0, 0, 0.0, 0
        stick_sw_sum, stick_jerk_sum, stick_sw_n = 0.0, 0.0, 0
        want_sheet = (rank == 0 and args.sheet_every > 0 and ((upd - start_upd) % args.sheet_every == 0))
        sh_frames, sh_goals, sh_hg, sh_pads, sh_prox = [], [], [], [], []

        with torch.no_grad():
            for t in range(T):
                if bool(first.any()):
                    fi = first.nonzero().squeeze(1)
                    if upd > start_upd or t > 0:
                        fin_eps += len(fi)
                        room1_eps += int((ep_max_room[fi] >= 1).sum())
                        room2_eps += int((ep_max_room[fi] >= 2).sum())
                        dist_sum += float(ep_dist[fi].sum())
                    ep_max_room[fi] = 0
                    ep_dist[fi] = 0.0
                    ep_tick[fi] = 0
                    mem.reset(first)
                    has_goal[fi] = 0.0
                    prev_pblend[fi] = 0.0
                    mode_t[fi] = 0
                    mode_dur[fi] = torch.randint(28, 52, (len(fi),), device=dev)
                    prev_pad[fi] = 0
                    prev_pad[fi, 0] = STILL
                    prev_xy[fi] = 0.0
                    was_dark[fi] = False
                    seg_id[fi] = torch.arange(next_seg, next_seg + len(fi), device=dev)
                    next_seg += len(fi)
                    if rank == 0:
                        for j in range(4):
                            if bool(first[j]):
                                goal_rgb[j] = None

                # Pure pixel-derived universal bodily senses (H1-strict: dark fade & sudden hurt color flash!)
                mean_rgb = frames.float().mean(dim=(1, 2)) / 255.0  # (B, 3)
                bright = mean_rgb.mean(dim=-1)
                is_dark = bright < 0.08
                emerged = (~first) & was_dark & (~is_dark)
                rgb_jump = (mean_rgb - prev_mean_rgb).abs().max(dim=-1).values
                is_flash = (~first) & (~is_dark) & (~was_dark) & (rgb_jump > 0.22)
                pain_sig = (is_dark | is_flash).float()
                new_life = (first | emerged).float()
                prev_mean_rgb = mean_rgb
                was_dark = is_dark

                S, M, V = eye.step(frames, new=first)
                store_now = (ep_tick % 4 == 0) & (~is_dark) & (~is_flash)
                old_ptr, old_cnt = mem.ptr.clone(), mem.count.clone()
                d_step, d_novel = mem.step(S, V, store=store_now, add_thresh=0.14)
                ep_tick += 1
                wrote = (mem.ptr != old_ptr) | (mem.count != old_cnt)
                tel = env.telem()
                if bool(wrote.any()):
                    wi = wrote.nonzero().squeeze(1)
                    sl_idx = old_ptr[wi]
                    mem_pos_eval[wi, sl_idx] = tel["pos"][wi]
                    if rank == 0:
                        for j in range(4):
                            if bool(wrote[j]):
                                mem_rgb[j, int(old_ptr[j])] = frames[j].cpu().numpy()

                # 1. Evaluate visual goal proximity & arrival at state t
                mode_t += 1
                hg_b = has_goal > 0.5
                cmnn = torch.where(hg_b, cross_mnn_sim(V, g_v), torch.zeros(B, device=dev))
                prox_p = torch.where(hg_b, torch.sigmoid(mod.prox(S, V, g_s, g_v)), torch.zeros(B, device=dev))
                p_blend = (0.65 * prox_p + 0.35 * cmnn) if use_prox else cmnn
                d_pb = torch.where(hg_b, p_blend - prev_pblend, torch.zeros(B, device=dev))
                # Double-gated arrival calibrated from real SM64/Doom ProxHead percentiles (far p90=0.05, near p50=0.85 -> 0.72 & 0.82!)
                if use_prox:
                    reached = (~first) & (~is_dark) & (d_step >= 0.008) & hg_b & (mode_t >= 5) & (prox_p >= args.prox_thresh) & (cmnn >= 0.82)
                else:
                    reached = (~first) & (~is_dark) & (d_step >= 0.008) & hg_b & (mode_t >= 5) & (cmnn >= 0.90)

                if t > 0:
                    hg_prev = b_hg[:, t - 1]
                    btn_cost = args.btn_cost * (b_pad[:, t - 1, 1:] > 0).float().sum(-1)
                    # NO jerk_cost (pi_hold already gives smooth trajectories without inducing half-speed crawling!)
                    freeze_pen = torch.where((~is_dark) & (d_step < 0.012), torch.full_like(d_step, 0.04), torch.zeros_like(d_step))
                    flash_pen = torch.where(is_flash, torch.full_like(d_step, 0.55), torch.zeros_like(d_step))
                    r_exp = torch.where(wrote & (~first), (d_novel - 0.08).clamp(0.0, 0.6) * 4.5, torch.zeros_like(d_novel))
                    r_exp = r_exp - btn_cost - freeze_pen - flash_pen
                    r_goal = (8.0 * d_pb).clamp(-1.2, 1.2) - 0.02 - btn_cost - freeze_pen - flash_pen + torch.where(reached, 6.0, 0.0)
                    r_step = torch.where(first, torch.zeros_like(r_exp), (1.0 - hg_prev) * r_exp + hg_prev * r_goal)
                    b_rew[:, t - 1] = r_step
                    rew_exp_sum += float(r_step[(~first) & (hg_prev < 0.5)].sum())
                    rew_exp_n += int(((~first) & (hg_prev < 0.5)).sum())
                    rew_goal_sum += float(r_step[(~first) & (hg_prev > 0.5)].sum())
                    rew_goal_n += int(((~first) & (hg_prev > 0.5)).sum())

                if bool(reached.any()):
                    ri = reached.nonzero().squeeze(1)
                    n_hits += len(ri)
                    n_trials += len(ri)
                    d_end = (tel["pos"][ri, ::2] - goal_pos_eval[ri, ::2]).norm(dim=-1)
                    hit_end_dists.extend(d_end.cpu().tolist())
                    hit_start_dists.extend(goal_start_dist_eval[ri].cpu().tolist())

                # 2. Mode transitions (Explore <-> Return-to-Past Goal)
                switched = torch.zeros(B, dtype=torch.bool, device=dev)
                switch_to_exp = (~first) & hg_b & (reached | (mode_t >= mode_dur))
                if bool(switch_to_exp.any()):
                    si = switch_to_exp.nonzero().squeeze(1)
                    n_trials += int((~reached[si]).sum())
                    has_goal[si] = 0.0
                    prev_pblend[si] = 0.0
                    mode_t[si] = 0
                    mode_dur[si] = torch.randint(28, 52, (len(si),), device=dev)
                    switched[si] = True
                    if rank == 0:
                        for j in range(4):
                            if bool(switch_to_exp[j]):
                                goal_rgb[j] = None

                want_goal = (~first) & (~switch_to_exp) & (~hg_b) & (mode_t >= mode_dur) & (args.goal_frac > 0) & (~is_dark)
                if bool(want_goal.any()):
                    wi_all = want_goal.nonzero().squeeze(1)
                    ok = mem.count[wi_all] >= 4
                    wi = wi_all[ok]
                    if len(wi) > 0:
                        cnt = mem.count[wi]
                        hi = torch.minimum(cnt - 1, torch.full_like(cnt, args.goal_max_age))
                        age = 2 + (torch.rand(len(wi), device=dev) * (hi - 2 + 1).float()).long().clamp(max=args.goal_max_age)
                        slot = (mem.ptr[wi] - 1 - age) % mem.cap
                        g_s[wi] = mem.raw[wi, slot].float()
                        g_v[wi] = mem.buf[wi, slot].float()
                        c0 = cross_mnn_sim(V[wi], g_v[wi])
                        p0 = torch.sigmoid(mod.prox(S[wi], V[wi], g_s[wi], g_v[wi]))
                        # Only accept genuinely distant past goals (never trivial already-there goals!)
                        far_enough = (p0 < 0.78) if use_prox else (c0 < 0.86)
                        wi_ok = wi[far_enough]
                        if len(wi_ok) > 0:
                            c0_ok, p0_ok = c0[far_enough], p0[far_enough]
                            slot_ok = slot[far_enough]
                            has_goal[wi_ok] = 1.0
                            prev_pblend[wi_ok] = (0.65 * p0_ok + 0.35 * c0_ok) if use_prox else c0_ok
                            mode_t[wi_ok] = 0
                            mode_dur[wi_ok] = torch.randint(56, 92, (len(wi_ok),), device=dev)
                            switched[wi_ok] = True
                            prev_pad[wi_ok, 0] = STILL  # force fresh directional choice upon receiving new goal!
                            goal_pos_eval[wi_ok] = mem_pos_eval[wi_ok, slot_ok]
                            goal_start_dist_eval[wi_ok] = (tel["pos"][wi_ok, ::2] - goal_pos_eval[wi_ok, ::2]).norm(dim=-1)
                            if rank == 0:
                                for idx_k, env_i in enumerate(wi_ok.cpu().tolist()):
                                    if env_i < 4:
                                        goal_rgb[env_i] = mem_rgb[env_i, int(slot_ok[idx_k])].copy()
                        wi_bad = wi[~far_enough]
                        if len(wi_bad) > 0:
                            mode_t[wi_bad] = 0
                    not_ok = wi_all[~ok]
                    if len(not_ok) > 0:
                        mode_t[not_ok] = 0

                if t > 0:
                    b_done[:, t - 1] = first | switched

                # Refresh exact state-t goal senses after switches
                hg_b = has_goal > 0.5
                cmnn = torch.where(hg_b, cross_mnn_sim(V, g_v), torch.zeros(B, device=dev))
                prox_p = torch.where(hg_b, torch.sigmoid(mod.prox(S, V, g_s, g_v)), torch.zeros(B, device=dev))
                p_blend = (0.65 * prox_p + 0.35 * cmnn) if use_prox else cmnn
                d_pb = torch.where(hg_b & (~switched) & (~first), p_blend - prev_pblend, torch.zeros(B, device=dev))
                prev_pblend = torch.where(hg_b, p_blend, torch.zeros(B, device=dev))
                sense = torch.stack([d_step, d_novel, cmnn, prox_p, d_pb, has_goal, pain_sig, new_life], -1)

                # 3. Act at state t (NOTE: stream resets ONLY on `first` = brand new world, NEVER on respawn!)
                with torch.autocast("cuda", torch.bfloat16):
                    _, hl, mu, logstd, bl, val = mod.step(st, S, M, V, g_s, g_v, has_goal, prev_pad, sense, new=first)
                pad, u_act, xy_act, keep_act, logp = mod.sample_pad(hl, mu, logstd, bl, prev_stick=prev_pad[:, 0])

                if t > 0:
                    stick_sw_sum += float((pad[:, 0] != prev_pad[:, 0]).float().sum())
                    stick_jerk_sum += float((xy_act - prev_xy).norm(dim=-1).sum())
                    stick_sw_n += B

                b_S[:, t] = S.half(); b_M[:, t] = M.half(); b_V[:, t] = V.half()
                b_Gs[:, t] = g_s.half(); b_Gv[:, t] = g_v.half(); b_hg[:, t] = has_goal
                b_ppad[:, t] = prev_pad; b_pad[:, t] = pad
                b_u[:, t] = u_act; b_xy[:, t] = xy_act; b_keep[:, t] = keep_act
                b_sense[:, t] = sense; b_seg[:, t] = seg_id
                b_logp[:, t] = logp; b_val[:, t] = val; b_dstep[:, t] = d_step

                if want_sheet:
                    sh_frames.append(frames[:4].cpu().numpy())
                    sh_goals.append([None if g is None else g.copy() for g in goal_rgb])
                    sh_hg.append(has_goal[:4].cpu().numpy())
                    sh_pads.append(pad[:4].cpu().numpy())
                    sh_prox.append(prox_p[:4].cpu().numpy())

                # 4. Step simulator
                prev_pos_eval = tel["pos"].clone()
                frames_next, first_next = env.step(pad)
                tel_next = env.telem()

                alive_cont = ~first_next
                step_m = (tel_next["pos"][:, ::2] - prev_pos_eval[:, ::2]).norm(dim=-1)
                ep_dist += torch.where(alive_cont, step_m, torch.zeros_like(step_m))
                ep_max_room = torch.maximum(ep_max_room, torch.where(alive_cont, tel_next["room"], ep_max_room))
                blk_ticks += int(tel_next["blocked"].sum())
                tot_ticks += B
                sw_events += int(tel_next["events"]["switch"].sum())
                col_events += int(tel_next["events"]["pickup"].sum())
                death_events += int(tel_next["events"]["death"].sum())
                jump_events += int(tel_next["events"]["jump"].sum())
                port_events += int(tel_next["events"]["portal"].sum())
                dis_events += int(tel_next["events"]["disable"].sum())
                pause_ticks += int(tel_next["paused"].sum())
                dlg_ticks += int(tel_next["dialog"].sum())
                water_ticks += int(tel_next["in_water"].sum())

                prev_pad = pad
                prev_xy = xy_act
                frames, first = frames_next, first_next

            # Bootstrap last tick
            b_rew[:, T - 1] = 0.0
            b_done[:, T - 1] = first
            next_val = torch.where(b_done[:, T - 1], torch.zeros(B, device=dev), b_val[:, T - 1])
            adv = torch.zeros(B, T, device=dev)
            last_gae = torch.zeros(B, device=dev)
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else b_val[:, t + 1]
                nt = (~b_done[:, t]).float()
                delta = b_rew[:, t] + args.gamma * nv * nt - b_val[:, t]
                last_gae = delta + args.gamma * args.gae_lambda * nt * last_gae
                adv[:, t] = last_gae
            ret = adv + b_val

        adv_mean = adv.mean()
        adv_var = (adv - adv_mean).pow(2).mean()
        if world_size > 1:
            dist.all_reduce(adv_mean, op=dist.ReduceOp.AVG)
            dist.all_reduce(adv_var, op=dist.ReduceOp.AVG)
        adv_n = (adv - adv_mean) / (adv_var.sqrt() + 1e-8)

        # --- Unified Update: PPO + Sensorimotor Aux + ProximityHead + Contrastive Q_crl + AWR Hindsight ---
        brain.train()
        pg_l, vf_l, ent_s_l, ent_b_l, inv_c, prox_a, crl_a, hs_c, kl_v = [], [], [], [], [], [], [], [], []
        mb = args.minibatch
        for _ in range(args.epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                idx = perm[i0:i0 + mb]
                m_len = len(idx)
                with torch.autocast("cuda", torch.bfloat16):
                    hs_Gs, hs_Gv, hs_hg, hs_pp, hs_sn, hs_moved = mod.hindsight_inputs(
                        b_S[idx], b_M[idx], b_V[idx], b_pad[idx], b_ppad[idx], b_sense[idx], b_seg[idx], b_dstep[idx]
                    )
                    h_all, vis_all, hl_all, mu_all, ls_all, bl_all, val_all = brain(
                        torch.cat([b_S[idx], b_S[idx]], 0),
                        torch.cat([b_M[idx], b_M[idx]], 0),
                        torch.cat([b_V[idx], b_V[idx]], 0),
                        torch.cat([b_Gs[idx], hs_Gs], 0),
                        torch.cat([b_Gv[idx], hs_Gv], 0),
                        torch.cat([b_hg[idx], hs_hg], 0),
                        torch.cat([b_ppad[idx], hs_pp], 0),
                        torch.cat([b_sense[idx], hs_sn], 0),
                        torch.cat([b_seg[idx], b_seg[idx]], 0),
                    )
                    h, vis = h_all[:m_len], vis_all[:m_len]
                    hl, mu, ls, bl, val = hl_all[:m_len], mu_all[:m_len], ls_all[:m_len], bl_all[:m_len], val_all[:m_len]
                    hl_hs, mu_hs, ls_hs, bl_hs = hl_all[m_len:], mu_all[m_len:], ls_all[m_len:], bl_all[m_len:]

                    new_lp, ent_s, ent_b = mod.eval_pad(hl, mu, ls, bl, b_u[idx], b_keep[idx], b_pad[idx], prev_stick=b_ppad[idx, :, 0])
                    ratio = (new_lp - b_logp[idx]).exp()
                    a_mb = adv_n[idx]
                    l_pg = -torch.minimum(ratio * a_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * a_mb).mean()
                    l_vf = 0.5 * F.smooth_l1_loss(val, ret[idx])
                    l_ent = -(args.ent_coef * ent_s.mean() + args.btn_ent_coef * ent_b.mean())
                    l_inv, l_fwd, icos = mod.aux_losses(h, vis, b_pad[idx], b_M[idx], b_dstep[idx], b_seg[idx])
                    l_prox, pacc = mod.prox_loss(b_S[idx], b_V[idx], b_seg[idx], b_dstep[idx])
                    l_crl, cacc = mod.crl_loss(h, b_S[idx], b_pad[idx], b_seg[idx], b_dstep[idx])
                    l_awr, hcos = mod.hindsight_awr_loss(hl_hs, mu_hs, ls_hs, bl_hs, b_u[idx], b_keep[idx], b_pad[idx], b_ppad[idx], h.detach(), hs_Gs, hs_moved)
                    # Differentiable Q_crl actor steering ONLY when explicitly enabled (--crl-act-coef > 0)
                    l_act_crl = mu.new_zeros((), dtype=torch.float32)
                    if args.crl_act_coef > 0.0:
                        l_act_crl = mod.crl_actor_loss(h.detach(), mu_hs, bl_hs, hs_Gs, hs_moved)
                        hg_act = b_hg[idx] > 0.5
                        if bool(hg_act.any()):
                            l_act_crl = l_act_crl + mod.crl_actor_loss(h.detach(), mu, bl, b_Gs[idx], hg_act)
                    loss = (l_pg + args.vf_coef * l_vf + l_ent
                            + args.aux_coef * (l_inv + l_fwd)
                            + args.prox_coef * l_prox
                            + args.crl_coef * l_crl
                            + args.hs_coef * l_awr
                            + args.crl_act_coef * l_act_crl)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if world_size > 1:
                    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in mod.parameters()]
                    flat = torch.cat([g.reshape(-1) for g in grads])
                    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                    off = 0
                    for p in mod.parameters():
                        n_el = p.numel()
                        if p.grad is not None:
                            p.grad.copy_(flat[off:off + n_el].view_as(p))
                        off += n_el
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                pg_l.append(float(l_pg.detach())); vf_l.append(float(l_vf.detach()))
                ent_s_l.append(float(ent_s.detach().mean())); ent_b_l.append(float(ent_b.detach().mean()))
                inv_c.append(float(icos.detach())); prox_a.append(float(pacc.detach()))
                crl_a.append(float(cacc.detach())); hs_c.append(float(hcos.detach()))
                kl_v.append(float((b_logp[idx] - new_lp).detach().mean()))

        upd += 1
        total_steps += B * T * world_size
        last_prox_acc = float(np.mean(prox_a)) if prox_a else 0.0
        dt_u = time.perf_counter() - t_u0
        fps = (B * T * world_size) / max(dt_u, 1e-6)

        if want_sheet:
            save_contact_sheet(sh_frames, sh_goals, sh_hg, sh_pads, sh_prox, out / f"sheet_u{upd:04d}.jpg")

        if rank == 0 and (upd % args.log_every == 0 or upd == start_upd + 1):
            gm = b_hg > 0.5
            my_g = float(b_xy[gm, 1].mean()) if bool(gm.any()) else 0.0
            dn_g = float((b_xy[gm, 1] < -0.25).float().mean()) if bool(gm.any()) else 0.0
            row = {
                "upd": upd, "steps": total_steps, "min": round((time.time() - t_start) / 60, 2),
                "fps": round(fps, 0), "stage": args.stage,
                "r_exp": round(rew_exp_sum / max(rew_exp_n, 1), 4),
                "r_goal": round(rew_goal_sum / max(rew_goal_n, 1), 4),
                "hits": n_hits, "trials": n_trials,
                "hit_rate": round(n_hits / max(n_trials, 1), 3),
                "hit_d_start": round(float(np.mean(hit_start_dists)), 2) if hit_start_dists else None,
                "hit_d_end": round(float(np.mean(hit_end_dists)), 2) if hit_end_dists else None,
                "my_g": round(my_g, 2), "dn_g": round(dn_g, 2),
                "blk": round(blk_ticks / max(tot_ticks, 1), 3),
                "sw_rate": round(stick_sw_sum / max(stick_sw_n, 1), 3),
                "jerk": round(stick_jerk_sum / max(stick_sw_n, 1), 3),
                "pause": round(pause_ticks / max(tot_ticks, 1), 3),
                "dlg": round(dlg_ticks / max(tot_ticks, 1), 3),
                "wat": round(water_ticks / max(tot_ticks, 1), 3),
                "r1_pct": round(100 * room1_eps / max(fin_eps, 1), 1),
                "r2_pct": round(100 * room2_eps / max(fin_eps, 1), 1),
                "dist_m": round(dist_sum / max(fin_eps, 1), 1),
                "fin": fin_eps,
                "port": port_events, "dis": dis_events, "deaths": death_events, "jumps": jump_events,
                "prox_acc": round(float(np.mean(prox_a)), 3),
                "crl_acc": round(float(np.mean(crl_a)), 3),
                "inv_cos": round(float(np.mean(inv_c)), 3),
                "hs_cos": round(float(np.mean(hs_c)), 3),
                "ent_s": round(float(np.mean(ent_s_l)), 3),
                "ent_b": round(float(np.mean(ent_b_l)), 3),
                "kl": round(float(np.mean(kl_v)), 4),
            }
            line = json.dumps(row)
            print(line, flush=True)
            with open(out / "log.jsonl", "a") as fh:
                fh.write(line + "\n")

        if rank == 0 and (upd % args.save_every == 0):
            ck = {"brain": mod.state_dict(), "brain_cfg": mod.cfg, "eye": eye.state_dict(),
                  "opt": opt.state_dict(), "update": upd, "total_steps": total_steps, "stage": args.stage}
            torch.save(ck, out / "latest.pt")
            torch.save(ck, out / f"ckpt_u{upd:04d}.pt")

    if rank == 0:
        ck = {"brain": mod.state_dict(), "brain_cfg": mod.cfg, "eye": eye.state_dict(),
              "opt": opt.state_dict(), "update": upd, "total_steps": total_steps, "stage": args.stage}
        torch.save(ck, out / "latest.pt")
        torch.save(ck, out / "final.pt")
        print(f"[done] saved {out / 'final.pt'} at upd={upd}, steps={total_steps}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--stage", default="stage1", choices=("stage1", "stage2", "stage3"))
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--port", type=int, default=29621)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--ep-len", type=int, default=512)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--minutes", type=float, default=12.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--L", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=16)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--btn-ent-coef", type=float, default=0.0005)
    p.add_argument("--btn-cost", type=float, default=0.008)
    p.add_argument("--jerk-coef", type=float, default=0.0)
    p.add_argument("--aux-coef", type=float, default=0.25)
    p.add_argument("--prox-coef", type=float, default=0.35)
    p.add_argument("--crl-coef", type=float, default=0.25)
    p.add_argument("--hs-coef", type=float, default=0.18)
    p.add_argument("--crl-act-coef", type=float, default=0.0)
    p.add_argument("--goal-frac", type=float, default=1.0)
    p.add_argument("--prox-thresh", type=float, default=0.72)
    p.add_argument("--goal-max-age", type=int, default=14)
    p.add_argument("--seed", type=int, default=2001)
    p.add_argument("--eye-seed", type=int, default=0)
    p.add_argument("--resume", default="")
    p.add_argument("--resume-opt", action="store_true")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--sheet-every", type=int, default=20)
    args = p.parse_args()
    world_size = len(args.gpus.split(","))
    if world_size == 1:
        worker(0, 1, args)
    else:
        mp.spawn(worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
