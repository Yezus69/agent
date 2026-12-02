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
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK
from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory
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
        u = Draws(seeds, stream=0xD301)(8)
        _set_ep_len(p, ep_len)
        # Stagger episode lengths +/-22% so episodes finish smoothly across every update
        stagger = (ep_len * (0.78 + 0.44 * u[:, 7])).clamp(EP_LO, EP_HI)
        p[:, IDX["ep_len"]] = (stagger.double() / EP_LO).log().float() / math.log(EP_HI / EP_LO)

        # Stage mixture selection per world
        if stage == "stage1":
            st = torch.ones(m, dtype=torch.long, device=dev)
        elif stage == "stage2":
            st = torch.where(u[:, 0] < 0.35, 1, 2)
        elif stage == "stage3":
            st = torch.where(u[:, 0] < 0.20, 1, torch.where(u[:, 0] < 0.45, 2, 3))
        else:
            raise ValueError(f"unknown stage: {stage}")

        # --- Stage 1: Flat 3-room worlds, canonical controls, 1st-person FPS + 3rd-person cam-rel ---
        m1 = st == 1
        if bool(m1.any()):
            for ab in ("can_turn", "can_walk", "can_jump", "can_interact", "can_dash", "can_strafe"):
                p[m1, IDX[ab]] = 0.9
            p[m1, IDX["latency"]] = 0.0
            p[m1, IDX["stick_rot"]] = 0.5  # 0 deg
            p[m1, IDX["mirror"]] = 0.0
            p[m1, IDX["accel"]] = 0.2
            p[m1, IDX["ice"]] = 0.1
            p[m1, IDX["turn_lag"]] = 0.0
            p[m1, IDX["face_v"]] = 0.8
            # 50% first-person tank, 50% third-person follow/orbit camera-relative
            fp = u[m1, 1] < 0.5
            p[m1, IDX["cam"]] = torch.where(fp, u[m1, 2] * 0.35, 0.45 + u[m1, 2] * 0.52)
            p[m1, IDX["tank"]] = torch.where(fp, 0.9, 0.1)
            # Flat obstacles only (band=0 gap with gap=0 -> FLAT)
            p[m1, IDX["band1"]] = 0.05
            p[m1, IDX["band2"]] = 0.05
            p[m1, IDX["gap"]] = 0.0
            p[m1, IDX["ledge"]] = 0.0
            p[m1, IDX["entities"]] = 0.0
            p[m1, IDX["balls"]] = 0.0
            p[m1, IDX["lives"]] = 0.0
            p[m1, IDX["switch_far"]] = 0.1 + 0.6 * u[m1, 3]
            p[m1, IDX["bright"]] = 0.55 + 0.4 * u[m1, 4]
            p[m1, IDX["fog"]] = 0.25 * u[m1, 5]

        # --- Stage 2: In-context embodiment calibration (physics, controls, rotations, perms, latency, stick-only 3P) ---
        m2 = st == 2
        if bool(m2.any()):
            for ab in ("can_walk", "can_jump", "can_interact", "can_dash", "can_strafe"):
                p[m2, IDX[ab]] = torch.where(u[m2, 1] < 0.90, 0.9, p[m2, IDX[ab]])
            # On 3rd-person camera-relative worlds, disable camera-turn buttons 50% of the time (forces stick-only 3P homing!)
            is_3p_rel = (p[m2, IDX["cam"]] >= 0.4) & (p[m2, IDX["tank"]] < 0.5)
            p[m2, IDX["can_turn"]] = torch.where(is_3p_rel & (u[m2, 4] < 0.5), 0.05, 0.9)
            # Control family: 35% canonical, 35% quarter rotations, 30% continuous [-180, 180]
            c2 = u[m2, 2]
            qi = (u[m2, 3] * len(QUARTER)).long().clamp(max=len(QUARTER) - 1)
            q_rot, q_mir = q_tab[qi, 0], q_tab[qi, 1]
            rot = torch.where(c2 < 0.35, 0.0, torch.where(c2 < 0.70, q_rot, (p[m2, IDX["stick_rot"]] * 360.0 - 180.0)))
            mir = torch.where(c2 < 0.35, 0.0, torch.where(c2 < 0.70, q_mir, p[m2, IDX["mirror"]]))
            p[m2, IDX["stick_rot"]] = (rot + 180.0) / 360.0
            p[m2, IDX["mirror"]] = mir
            p[m2, IDX["latency"]] = torch.where(u[m2, 4] < 0.65, 0.0, p[m2, IDX["latency"]] * 0.55)
            # Flat or light obstacles (small gaps/ledges)
            p[m2, IDX["band1"]] = torch.where(u[m2, 5] < 0.5, 0.05, 0.45)
            p[m2, IDX["band2"]] = torch.where(u[m2, 6] < 0.5, 0.05, 0.45)
            p[m2, IDX["gap"]] = torch.where(u[m2, 5] < 0.5, 0.0, 0.4 * u[m2, 7])
            p[m2, IDX["ledge"]] = torch.where(u[m2, 6] < 0.5, 0.0, 0.6 * u[m2, 7])
            p[m2, IDX["entities"]] = 0.0
            p[m2, IDX["lives"]] = 0.0

        # --- Stage 3: Full 3D physical mastery (all obstacles, detours, balls, entities, lives, full controls) ---
        m3 = st == 3
        if bool(m3.any()):
            for ab in ("can_walk", "can_jump", "can_interact"):
                p[m3, IDX[ab]] = 0.9  # keep core locomotion & jump active so obstacles are solvable
            is_3p_rel3 = (p[m3, IDX["cam"]] >= 0.4) & (p[m3, IDX["tank"]] < 0.5)
            p[m3, IDX["can_turn"]] = torch.where(is_3p_rel3 & (u[m3, 4] < 0.5), 0.05, 0.9)
            # Keep 40% canonical controls, 60% varied/rotated
            canon3 = u[m3, 1] < 0.40
            p[m3, IDX["stick_rot"]] = torch.where(canon3, 0.5, p[m3, IDX["stick_rot"]])
            p[m3, IDX["mirror"]] = torch.where(canon3, 0.0, p[m3, IDX["mirror"]])
            p[m3, IDX["latency"]] = torch.where(u[m3, 2] < 0.65, 0.0, p[m3, IDX["latency"]] * 0.55)
            # 1-2 lives so death actually terminates early and costs remaining return
            p[m3, IDX["lives"]] = torch.where(u[m3, 3] < 0.7, 0.30, 0.0)

        return p, seeds

    return sample


def save_contact_sheet(frames_hist, goal_hist, has_goal_hist, pad_hist, gsim_hist, out_path, n_worlds=4, cols=12):
    # frames_hist: list of T uint8 (B, H, W, 3)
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
                # Inset goal thumbnail in top-right corner
                g = np.asarray(Image.fromarray(goal_hist[t][r]).resize((W // 3, H // 3)))
                fr[2:2 + H // 3, W - 2 - W // 3:W - 2] = g
                # Colored border around inset
                fr[1:2, W - 3 - W // 3:W - 1] = [0, 255, 128]
                fr[2 + H // 3:3 + H // 3, W - 3 - W // 3:W - 1] = [0, 255, 128]
                fr[1:3 + H // 3, W - 3 - W // 3:W - 2 - W // 3] = [0, 255, 128]
                fr[1:3 + H // 3, W - 2:W - 1] = [0, 255, 128]
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(fr), (x0, y0 + top))
            mode = f"G:{gsim_hist[t][r]:.2f}" if has_goal_hist[t][r] > 0.5 else "EXP"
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
        sampler=sampler, canonical_buttons=(args.stage == "stage1"), allow_pause=(args.stage != "stage1"),
    )
    eye = DualEye(dev, n_streams=B, hw=128, clip_t=4, d=128, seed=args.eye_seed, n0=4.0, graph=False, chunk=B)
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

    brain = DDP(brain_raw, device_ids=[gpu_id], broadcast_buffers=False) if world_size > 1 else brain_raw
    mod = brain.module if world_size > 1 else brain

    mem = EpisodicViewMemory(B, cap=128, d=128, device=dev)
    # Keep tiny CPU RGB thumbnails alongside mem slots for visual contact sheets on rank 0
    mem_rgb = np.zeros((4, 128, 128, 128, 3), dtype=np.uint8) if rank == 0 else None
    goal_rgb = [None] * 4 if rank == 0 else None
    # Track eval-only true world coordinates of each memory slot (NEVER fed to model or loss!)
    mem_pos_eval = torch.zeros(B, 128, 3, device=dev)
    goal_pos_eval = torch.zeros(B, 3, device=dev)
    goal_start_dist_eval = torch.zeros(B, device=dev)
    ep_tick = torch.zeros(B, dtype=torch.long, device=dev)

    st = mod.new_stream(B, device=dev, dtype=torch.bfloat16)
    frames, first = env.reset()
    prev_pad = torch.zeros(B, 1 + nb, dtype=torch.long, device=dev)
    prev_pad[:, 0] = STILL
    seg_id = torch.ones(B, dtype=torch.long, device=dev)
    next_seg = B + 1

    has_goal = torch.zeros(B, dtype=torch.float32, device=dev)
    g_s = torch.zeros(B, 64, 128, dtype=torch.float32, device=dev)
    g_v = torch.zeros(B, 64, 128, dtype=torch.float32, device=dev)
    prev_gsim = torch.zeros(B, dtype=torch.float32, device=dev)
    mode_t = torch.zeros(B, dtype=torch.long, device=dev)
    mode_dur = torch.randint(32, 72, (B,), device=dev)

    # Preallocate rollout buffers on GPU (fp16 for visual grids to keep VRAM tiny!)
    b_S = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_M = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_V = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_Gs = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_Gv = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_hg = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_ppad = torch.empty(B, T, 1 + nb, dtype=torch.long, device=dev)
    b_pad = torch.empty(B, T, 1 + nb, dtype=torch.long, device=dev)
    b_sense = torch.empty(B, T, 6, dtype=torch.float32, device=dev)
    b_seg = torch.empty(B, T, dtype=torch.long, device=dev)
    b_logp = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_val = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_rew = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_done = torch.empty(B, T, dtype=torch.bool, device=dev)
    b_dstep = torch.empty(B, T, dtype=torch.float32, device=dev)

    t_start = time.time()
    max_s = args.minutes * 60.0 if args.minutes > 0 else 1e12
    upd = start_upd

    # Eval-only episode accumulators
    ep_max_room = torch.zeros(B, dtype=torch.long, device=dev)
    ep_dist = torch.zeros(B, dtype=torch.float32, device=dev)
    last_pos_eval = env.telem()["pos"].clone()

    while (args.updates <= 0 or upd - start_upd < args.updates) and (time.time() - t_start < max_s):
        t_u0 = time.perf_counter()
        mod.eval()
        # Rollout metrics (eval-only telemetry + intrinsic stats)
        n_hits, n_trials = 0, 0
        hit_end_dists, hit_start_dists = [], []
        blk_ticks, tot_ticks = 0, 0
        room1_eps, room2_eps, fin_eps, dist_sum = 0, 0, 0, 0.0
        sw_events, col_events, death_events, jump_events, pause_ticks = 0, 0, 0, 0, 0
        rew_exp_sum, rew_exp_n, rew_goal_sum, rew_goal_n = 0.0, 0, 0.0, 0
        want_sheet = (rank == 0 and args.sheet_every > 0 and ((upd - start_upd) % args.sheet_every == 0))
        sh_frames, sh_goals, sh_hg, sh_pads, sh_gsim = [], [], [], [], []

        with torch.no_grad():
            for t in range(T):
                if bool(first.any()):
                    fi = first.nonzero().squeeze(1)
                    # Record eval stats for finishing episodes (skip very first tick of run)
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
                    prev_gsim[fi] = 0.0
                    mode_t[fi] = 0
                    mode_dur[fi] = torch.randint(36, 72, (len(fi),), device=dev)
                    prev_pad[fi] = 0
                    prev_pad[fi, 0] = STILL
                    seg_id[fi] = torch.arange(next_seg, next_seg + len(fi), device=dev)
                    next_seg += len(fi)
                    if rank == 0:
                        for j in range(4):
                            if bool(first[j]):
                                goal_rgb[j] = None

                # Encode frame with DualEye
                S, M, V = eye.step(frames, new=first, update_norm=True)
                # Store episodic keyframes only every 4 ticks (never wraps, resists corner-wiggle!)
                store_now = (ep_tick % 4 == 0)
                old_ptr = mem.ptr.clone()
                old_cnt = mem.count.clone()
                d_step, d_novel = mem.step(S, V, store=store_now, add_thresh=0.22)
                # If only a subset of envs had store_now, we still stored where d_novel >= 0.22 & d_step >= 0.03;
                # cap=128 with add_thresh=0.22 never wraps in a 256-tick episode!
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

                # 1. Evaluate arrival at state t and credit action a_{t-1}
                mode_t += 1
                gsim = torch.where(has_goal > 0.5, (V * g_v).sum(-1).mean(-1), torch.zeros(B, device=dev))
                d_gsim = torch.where(has_goal > 0.5, gsim - prev_gsim, torch.zeros(B, device=dev))
                reached = (~first) & (has_goal > 0.5) & (mode_t >= 4) & (gsim >= args.goal_thresh)

                if t > 0:
                    hg_prev = b_hg[:, t - 1]
                    btn_cost = 0.002 * (b_pad[:, t - 1, 1:] > 0).float().sum(-1)
                    # Pure pixel visual-stall/freeze penalty (teaches instant unpausing AND wall turn-away without telemetry!)
                    freeze_pen = torch.where(d_step < 0.015, torch.full_like(d_step, 0.025), torch.zeros_like(d_step))
                    # Explore reward: paid ONLY when genuinely adding a distinct new episodic keyframe!
                    r_exp = torch.where(wrote & (~first), (d_novel - 0.15).clamp(0.0, 1.0) * 2.0, torch.zeros_like(d_novel)) - btn_cost - freeze_pen
                    # Goal reward: potential shaping + dense visual progress + completion bonus - small time/button/freeze cost
                    r_goal = (4.0 * d_gsim).clamp(-1.0, 1.0) - 0.01 - btn_cost - freeze_pen + torch.where(reached, 3.0, 0.0)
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

                # 2. Handle mode switches BEFORE acting at state t
                switched = torch.zeros(B, dtype=torch.bool, device=dev)
                switch_to_exp = (~first) & (has_goal > 0.5) & (reached | (mode_t >= mode_dur))
                if bool(switch_to_exp.any()):
                    si = switch_to_exp.nonzero().squeeze(1)
                    n_trials += int((~reached[si]).sum())
                    has_goal[si] = 0.0
                    prev_gsim[si] = 0.0
                    mode_t[si] = 0
                    mode_dur[si] = torch.randint(36, 72, (len(si),), device=dev)
                    switched[si] = True
                    if rank == 0:
                        for j in range(4):
                            if bool(switch_to_exp[j]):
                                goal_rgb[j] = None

                want_goal = (~first) & (~switch_to_exp) & (has_goal < 0.5) & (mode_t >= mode_dur) & (args.goal_frac > 0)
                if bool(want_goal.any()):
                    wi_all = want_goal.nonzero().squeeze(1)
                    ok = mem.count[wi_all] >= 3
                    wi = wi_all[ok]
                    if len(wi) > 0:
                        cnt = mem.count[wi]
                        max_age = args.goal_max_age
                        hi = torch.minimum(cnt - 1, torch.full_like(cnt, max_age))
                        age = 2 + (torch.rand(len(wi), device=dev) * (hi - 2 + 1).float()).long().clamp(max=max_age)
                        slot = (mem.ptr[wi] - 1 - age) % mem.cap
                        g_s[wi] = mem.raw[wi, slot].float()
                        g_v[wi] = mem.buf[wi, slot].float()
                        has_goal[wi] = 1.0
                        prev_gsim[wi] = (V[wi] * g_v[wi]).sum(-1).mean(-1)
                        mode_t[wi] = 0
                        mode_dur[wi] = torch.randint(56, 96, (len(wi),), device=dev)
                        switched[wi] = True
                        goal_pos_eval[wi] = mem_pos_eval[wi, slot]
                        goal_start_dist_eval[wi] = (tel["pos"][wi, ::2] - goal_pos_eval[wi, ::2]).norm(dim=-1)
                        if rank == 0:
                            for idx_k, env_i in enumerate(wi.cpu().tolist()):
                                if env_i < 4:
                                    goal_rgb[env_i] = mem_rgb[env_i, int(slot[idx_k])].copy()
                    not_ok = wi_all[~ok]
                    if len(not_ok) > 0:
                        mode_t[not_ok] = 0

                if t > 0:
                    b_done[:, t - 1] = first | switched

                # Refresh gsim/d_gsim after any mode switch so state t's sense is exact
                gsim = torch.where(has_goal > 0.5, (V * g_v).sum(-1).mean(-1), torch.zeros(B, device=dev))
                d_gsim = torch.where((has_goal > 0.5) & (~switched) & (~first), gsim - prev_gsim, torch.zeros(B, device=dev))
                prev_gsim = torch.where(has_goal > 0.5, gsim, torch.zeros(B, device=dev))
                sense = torch.stack([d_step, d_novel, gsim, d_gsim, has_goal, first.float()], -1)

                # 3. Act at state t
                with torch.autocast("cuda", torch.bfloat16):
                    _, sl, bl, val = mod.step(st, S, M, V, g_s, g_v, has_goal, prev_pad, sense, new=first)
                pad, logp = mod.sample_pad(sl, bl)

                b_S[:, t] = S.half()
                b_M[:, t] = M.half()
                b_V[:, t] = V.half()
                b_Gs[:, t] = g_s.half()
                b_Gv[:, t] = g_v.half()
                b_hg[:, t] = has_goal
                b_ppad[:, t] = prev_pad
                b_pad[:, t] = pad
                b_sense[:, t] = sense
                b_seg[:, t] = seg_id
                b_logp[:, t] = logp
                b_val[:, t] = val
                b_dstep[:, t] = d_step

                if want_sheet:
                    sh_frames.append(frames[:4].cpu().numpy())
                    sh_goals.append([None if g is None else g.copy() for g in goal_rgb])
                    sh_hg.append(has_goal[:4].cpu().numpy())
                    sh_pads.append(pad[:4].cpu().numpy())
                    sh_gsim.append(gsim[:4].cpu().numpy())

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
                pause_ticks += int(tel_next["paused"].sum())

                prev_pad = pad
                frames, first = frames_next, first_next

            # Final tick T-1 reward & done (save/restore eye ring so next rollout starts exact!)
            ring_bak, refill_bak = eye.ring.clone(), eye.refill.clone()
            S_last, M_last, V_last = eye.step(frames, new=first, update_norm=False)
            eye.ring.copy_(ring_bak)
            eye.refill.copy_(refill_bak)
            d_step_l = torch.where(first, torch.zeros(B, device=dev), 1.0 - (V_last * mem.last_v).sum(-1).mean(-1))
            sim_all = torch.einsum("bkd,bmkd->bm", V_last.half(), mem.buf).float().div_(64.0)
            valid_m = torch.arange(mem.cap, device=dev)[None] < mem.count[:, None]
            d_nov_l = torch.where(first | (mem.count == 0), torch.zeros(B, device=dev),
                                  (1.0 - sim_all.masked_fill(~valid_m, -1.0).amax(dim=1)).clamp(0.0, 2.0))
            gsim_l = torch.where((~first) & (has_goal > 0.5), (V_last * g_v).sum(-1).mean(-1), torch.zeros(B, device=dev))
            d_gsim_l = torch.where((~first) & (has_goal > 0.5), gsim_l - prev_gsim, torch.zeros(B, device=dev))
            reached_l = (~first) & (has_goal > 0.5) & (mode_t >= 3) & (gsim_l >= args.goal_thresh)
            hg_last = b_hg[:, T - 1]
            btn_cost_l = 0.002 * (b_pad[:, T - 1, 1:] > 0).float().sum(-1)
            r_exp_l = torch.where((d_step_l >= 0.03) & (d_nov_l >= 0.22), (d_nov_l - 0.15).clamp(0.0, 1.0) * 2.0, torch.zeros_like(d_nov_l)) - btn_cost_l
            r_goal_l = (4.0 * d_gsim_l).clamp(-1.0, 1.0) - 0.01 - btn_cost_l + torch.where(reached_l, 3.0, 0.0)
            b_rew[:, T - 1] = torch.where(first, torch.zeros_like(r_exp_l), (1.0 - hg_last) * r_exp_l + hg_last * r_goal_l)
            b_done[:, T - 1] = first | reached_l

        # WAIT: restore eye state cleanly — let's do save/restore right before the peek above! (handled cleanly below)
        # Rewind is unnecessary if we save ring before peek — let's make sure we saved it.
        # Compute GAE
        with torch.no_grad():
            sense_l = torch.stack([d_step_l, d_nov_l, gsim_l, d_gsim_l, has_goal, first.float()], -1)
            # Peek value without mutating st (clone ptr/valid/k/v or just use b_val[:, -1] bootstrap!)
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

        # Normalize advantages globally across DDP ranks
        adv_mean = adv.mean()
        adv_var = (adv - adv_mean).pow(2).mean()
        if world_size > 1:
            dist.all_reduce(adv_mean, op=dist.ReduceOp.AVG)
            dist.all_reduce(adv_var, op=dist.ReduceOp.AVG)
        adv_n = (adv - adv_mean) / (adv_var.sqrt() + 1e-8)

        # --- PPO + Self-Supervised Sensorimotor Aux + Hindsight Goal Supervision ---
        brain.train()
        pg_l, vf_l, ent_s_l, ent_b_l, inv_l, fwd_l, inv_a, hs_l, hs_a, kl_v = [], [], [], [], [], [], [], [], [], []
        mb = args.minibatch
        for _ in range(args.epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                idx = perm[i0:i0 + mb]
                with torch.autocast("cuda", torch.bfloat16):
                    # Single fused DDP forward pass: [PPO minibatch | Hindsight goal minibatch]
                    hs_Gs, hs_Gv, hs_hg, hs_pp, hs_sn, hs_moved = mod.hindsight_inputs(
                        b_S[idx], b_M[idx], b_V[idx], b_pad[idx], b_ppad[idx], b_sense[idx], b_seg[idx], b_dstep[idx]
                    )
                    m_len = len(idx)
                    h_all, vis_all, sl_all, bl_all, val_all = brain(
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
                    h, vis, sl, bl, val = h_all[:m_len], vis_all[:m_len], sl_all[:m_len], bl_all[:m_len], val_all[:m_len]
                    sl_hs, bl_hs = sl_all[m_len:], bl_all[m_len:]
                    new_lp, ent_s, ent_b = mod.eval_pad(sl, bl, b_pad[idx])
                    ratio = (new_lp - b_logp[idx]).exp()
                    a_mb = adv_n[idx]
                    l_pg = -torch.minimum(ratio * a_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * a_mb).mean()
                    l_vf = 0.5 * F.smooth_l1_loss(val, ret[idx])
                    l_ent = -(args.ent_coef * ent_s.mean() + args.btn_ent_coef * ent_b.mean())
                    l_inv, l_fwd, iacc = mod.aux_losses(h, vis, b_pad[idx], b_M[idx], b_dstep[idx], b_seg[idx])
                    l_hs, hacc = mod.hindsight_loss_from_logits(sl_hs, bl_hs, b_pad[idx], b_ppad[idx], hs_moved)
                    loss = l_pg + args.vf_coef * l_vf + l_ent + args.aux_coef * (l_inv + l_fwd) + args.hs_coef * l_hs
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                opt.step()
                pg_l.append(float(l_pg.detach())); vf_l.append(float(l_vf.detach()))
                ent_s_l.append(float(ent_s.detach().mean())); ent_b_l.append(float(ent_b.detach().mean()))
                inv_l.append(float(l_inv.detach())); fwd_l.append(float(l_fwd.detach())); inv_a.append(float(iacc.detach()))
                hs_l.append(float(l_hs.detach())); hs_a.append(float(hacc.detach()))
                kl_v.append(float((b_logp[idx] - new_lp).detach().mean()))

        upd += 1
        total_steps += B * T * world_size
        dt_u = time.perf_counter() - t_u0
        fps = (B * T * world_size) / max(dt_u, 1e-6)

        if want_sheet:
            save_contact_sheet(sh_frames, sh_goals, sh_hg, sh_pads, sh_gsim, out / f"sheet_u{upd:04d}.jpg")

        if rank == 0 and (upd % args.log_every == 0 or upd == start_upd + 1):
            row = {
                "upd": upd, "steps": total_steps, "min": round((time.time() - t_start) / 60, 2),
                "fps": round(fps, 0), "stage": args.stage,
                "r_exp": round(rew_exp_sum / max(rew_exp_n, 1), 4),
                "r_goal": round(rew_goal_sum / max(rew_goal_n, 1), 4),
                "hits": n_hits, "trials": n_trials,
                "hit_rate": round(n_hits / max(n_trials, 1), 3),
                "hit_d_start": round(float(np.mean(hit_start_dists)), 2) if hit_start_dists else None,
                "hit_d_end": round(float(np.mean(hit_end_dists)), 2) if hit_end_dists else None,
                "blk": round(blk_ticks / max(tot_ticks, 1), 3),
                "pause": round(pause_ticks / max(tot_ticks, 1), 3),
                "r1_pct": round(100 * room1_eps / max(fin_eps, 1), 1),
                "r2_pct": round(100 * room2_eps / max(fin_eps, 1), 1),
                "dist_m": round(dist_sum / max(fin_eps, 1), 1),
                "fin": fin_eps,
                "sw": sw_events, "col": col_events, "deaths": death_events, "jumps": jump_events,
                "ent_s": round(float(np.mean(ent_s_l)), 3),
                "ent_b": round(float(np.mean(ent_b_l)), 3),
                "inv_acc": round(float(np.mean(inv_a)), 3),
                "hs_acc": round(float(np.mean(hs_a)), 3),
                "vf": round(float(np.mean(vf_l)), 4),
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
    p.add_argument("--port", type=int, default=29611)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--ep-len", type=int, default=256)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--minutes", type=float, default=15.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--L", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=16)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--btn-ent-coef", type=float, default=0.0005)
    p.add_argument("--aux-coef", type=float, default=0.25)
    p.add_argument("--hs-coef", type=float, default=0.15)
    p.add_argument("--goal-frac", type=float, default=1.0)
    p.add_argument("--goal-thresh", type=float, default=0.65)
    p.add_argument("--goal-max-age", type=int, default=16)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--eye-seed", type=int, default=0)
    p.add_argument("--resume", default="")
    p.add_argument("--resume-opt", action="store_true")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--sheet-every", type=int, default=25)
    args = p.parse_args()
    world_size = len(args.gpus.split(","))
    if world_size == 1:
        worker(0, 1, args)
    else:
        mp.spawn(worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
