import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK
from couch.brain.embodied import cell_to_xy
from couch.brain.geosem_brain import SpatialEpisodicMemory
from couch.brain.geosem_eye import AFF_IDX, TriStreamEye
from couch.brain.jepa_arm import CausalPlaceMemory
from couch.brain.lmpc import ACT_DIM, N_WM_TGT, LatentMPCBrain, dense_affordance_prior, pad_to_act, wm_target_summary
from couch.brain.lmpc_arm import PurePixelMotionSense
from couch.brain.progress_teacher import FrontierBank, ProgressTeacher
from scripts.real_play import PixelSenses, make_env

STILL = STICK["center"]


class MacroReplayBuffer:
    """Fast CPU ring buffer of 4-tick macro-step sequences for multi-step off-policy TD-MPC2 learning."""

    def __init__(self, cap=24000, H=4):
        self.cap = int(cap)
        self.H = int(H)
        self.size = 0
        self.ptr = 0
        # Pre-allocate compact fp16/bf16 CPU tensors for zero GC churn!
        self.geo = torch.zeros(cap, 14, 14, 4, dtype=torch.bfloat16)
        self.aff = torch.zeros(cap, 14, 14, 10, dtype=torch.bfloat16)
        self.vis = torch.zeros(cap, 14, 14, 32, dtype=torch.bfloat16)
        self.mot = torch.zeros(cap, 8, 8, 64, dtype=torch.bfloat16)
        self.vjl = torch.zeros(cap, 8, 8, 64, dtype=torch.bfloat16)
        self.nov = torch.zeros(cap, 14, 14, dtype=torch.bfloat16)
        self.c_ctx = torch.zeros(cap, 256, dtype=torch.bfloat16)
        self.wmt = torch.zeros(cap, N_WM_TGT, dtype=torch.bfloat16)
        self.act = torch.zeros(cap, ACT_DIM, dtype=torch.float32)
        self.rew = torch.zeros(cap, dtype=torch.float32)
        self.fail = torch.zeros(cap, 3, dtype=torch.float32)  # [stall, haz, hurt]
        self.done = torch.zeros(cap, dtype=torch.bool)
        self.body_id = torch.full((cap,), -1, dtype=torch.long)
        self.step_seq = torch.zeros(cap, dtype=torch.long)
        self.pri = np.zeros(cap, dtype=np.float32)

    def add_batch(self, geo, aff, vis, mot, vjl, nov, c_ctx, wmt, act, rew, fail, done, body_ids, step_seqs, pri):
        B = geo.shape[0]
        idx = (np.arange(B) + self.ptr) % self.cap
        idx_t = torch.from_numpy(idx)
        self.geo[idx_t] = geo.detach().cpu().to(torch.bfloat16)
        self.aff[idx_t] = aff.detach().cpu().to(torch.bfloat16)
        self.vis[idx_t] = vis.detach().cpu().to(torch.bfloat16)
        self.mot[idx_t] = mot.detach().cpu().to(torch.bfloat16)
        self.vjl[idx_t] = vjl.detach().cpu().to(torch.bfloat16)
        self.nov[idx_t] = nov.detach().cpu().to(torch.bfloat16)
        self.c_ctx[idx_t] = c_ctx.detach().cpu().to(torch.bfloat16)
        self.wmt[idx_t] = wmt.detach().cpu().to(torch.bfloat16)
        self.act[idx_t] = act.detach().cpu().float()
        self.rew[idx_t] = rew.detach().cpu().float()
        self.fail[idx_t] = fail.detach().cpu().float()
        self.done[idx_t] = done.detach().cpu().bool()
        self.body_id[idx_t] = body_ids.detach().cpu()
        self.step_seq[idx_t] = step_seqs.detach().cpu()
        self.pri[idx] = np.clip(pri.detach().cpu().numpy(), 0.2, 20.0)
        self.ptr = (self.ptr + B) % self.cap
        self.size = min(self.size + B, self.cap)

    def sample_sequences(self, batch_size, stride_B, dev):
        """Sample (batch_size, H+1) contiguous same-body macro-step sequences cleanly (zero cross-boundary leaks!)."""
        H = self.H
        max_start = self.size - H * stride_B - 1
        if max_start < batch_size:
            return None
        # Priority-weighted start sampling (boosts high-reward / scene-entry / high-U breakthroughs!)
        p_valid = self.pri[:max_start]
        probs = p_valid / max(float(p_valid.sum()), 1e-6)
        starts = np.random.choice(max_start, size=batch_size, replace=True, p=probs)
        # Build (batch_size, H+1) index grid separated by stride_B (exact consecutive macro-steps of same body!)
        offs = np.arange(H + 1)[None, :] * stride_B
        grid = (starts[:, None] + offs) % self.cap
        gt = torch.from_numpy(grid)

        # Verify contiguous same-body sequence & no wrap-over across ring pointer
        b0 = self.body_id[gt[:, :1]]
        same_b = (self.body_id[gt] == b0)
        seq0 = self.step_seq[gt[:, :1]]
        exp_seq = seq0 + torch.arange(H + 1)[None, :]
        ok_step = same_b & (self.step_seq[gt] == exp_seq)
        # Mask out transitions AFTER a done flag
        alive = torch.ones(batch_size, H, dtype=torch.bool)
        for k in range(H):
            prev_ok = alive[:, k - 1] if k > 0 else torch.ones(batch_size, dtype=torch.bool)
            prev_nd = (~self.done[gt[:, k - 1]]) if k > 0 else torch.ones(batch_size, dtype=torch.bool)
            alive[:, k] = prev_ok & prev_nd & ok_step[:, k] & ok_step[:, k + 1]

        return {
            "geo": self.geo[gt].to(dev, non_blocking=True),
            "aff": self.aff[gt].to(dev, non_blocking=True),
            "vis": self.vis[gt].to(dev, non_blocking=True),
            "mot": self.mot[gt].to(dev, non_blocking=True),
            "vjl": self.vjl[gt].to(dev, non_blocking=True),
            "nov": self.nov[gt].to(dev, non_blocking=True),
            "c0": self.c_ctx[gt[:, 0]].to(dev, non_blocking=True),
            "wmt": self.wmt[gt].to(dev, non_blocking=True),
            "act": self.act[gt[:, :H]].to(dev, non_blocking=True),
            "rew": self.rew[gt[:, :H]].to(dev, non_blocking=True),
            "fail": self.fail[gt[:, :H]].to(dev, non_blocking=True),
            "done": self.done[gt[:, :H]].to(dev, non_blocking=True),
            "alive": alive.to(dev, non_blocking=True),
        }


def save_sheet(frames_hist, pads_hist, v_hist, out_path, n_bodies=4, cols=12):
    T = len(frames_hist)
    H, W = frames_hist[0].shape[1:3]
    ticks = np.unique(np.linspace(0, T - 1, cols).round().astype(int))
    top = 14
    img = Image.new("RGB", (len(ticks) * W, n_bodies * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for r in range(min(n_bodies, frames_hist[0].shape[0])):
        for c, t in enumerate(ticks):
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(frames_hist[t][r]), (x0, y0 + top))
            s = int(pads_hist[t][r, 0])
            bs = "".join(str(k) for k in range(pads_hist[t].shape[1] - 1) if pads_hist[t][r, 1 + k] > 0)
            dr.text((x0 + 2, y0 + 1), f"t{t} s{s} b{bs} v={float(v_hist[t][r]):+.2f}", fill=(220, 240, 180))
    img.save(out_path, quality=88)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=("sm64", "doom"))
    p.add_argument("--out", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--bodies", type=int, default=16)
    p.add_argument("--macro-h", type=int, default=4)
    p.add_argument("--burst", type=int, default=64, help="real ticks per collection burst before off-policy WM+TD updates")
    p.add_argument("--grad-steps", type=int, default=12, help="off-policy multi-step WM+TD+Prior updates per burst")
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--plan-H", type=int, default=4)
    p.add_argument("--plan-K", type=int, default=64)
    p.add_argument("--minutes", type=float, default=25.0)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.96)
    p.add_argument("--teacher-calls", type=int, default=5)
    p.add_argument("--teacher-schedule", default="3.0,7.0,12.0,17.5,22.0")
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--restart-every", type=int, default=3600)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--sheet-every", type=int, default=25)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    dev = torch.device(args.device)
    gpu_id = dev.index or 0
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    B, M, H = args.bodies, args.macro_h, args.plan_H
    assert args.burst % M == 0
    n_macro = args.burst // M

    env, buttons, allowed_np, warmup = make_env(args.game, B, out, args.seed, gpu_id, restart_every=args.restart_every)
    nb = len(buttons)
    allowed_9 = np.zeros(9, bool)
    allowed_9[:nb] = allowed_np
    allowed_t = torch.tensor(allowed_9, device=dev, dtype=torch.bool)

    eye = TriStreamEye(dev, n_streams=B, seed=0, graph=False, chunk=min(B, 32))
    brain = LatentMPCBrain(d_vis=eye.d_vis, d_mot=eye.d_mot, d=256, layers=2, heads=4, L=32, n_buttons=9, macro_h=M).to(dev)

    u_ids = {id(p) for p in brain.u_net.parameters()}
    ema_ids = {id(p) for p in list(brain.enc_ema.parameters()) + list(brain.q1_ema.parameters()) + list(brain.q2_ema.parameters())}
    main_p = [p for p in brain.parameters() if id(p) not in u_ids and id(p) not in ema_ids and p.requires_grad]
    opt = torch.optim.AdamW(main_p, lr=args.lr, weight_decay=1e-4, eps=1e-5)
    opt_u = torch.optim.AdamW(brain.u_net.parameters(), lr=5e-4, weight_decay=1e-3, eps=1e-5)

    upd, total_ticks = 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        brain.load_state_dict(ck["lmpc"])
        if "eye" in ck:
            eye.load_state_dict(ck["eye"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        upd = int(ck.get("update", 0))
        total_ticks = int(ck.get("total_ticks", 0))

    senses = PixelSenses(args.game, B, dev)
    mem = SpatialEpisodicMemory(B, cap=320, d_place=eye.d_place, device=dev)
    causal = CausalPlaceMemory(B, cap=192, d_place=eye.d_place, device=dev)
    msense = PurePixelMotionSense(B, K=5, device=dev)
    buf = MacroReplayBuffer(cap=24000, H=H)
    bank = FrontierBank(cap=512, sim_thresh=0.84)
    sched = [float(x) for x in args.teacher_schedule.split(",") if x.strip()]
    teacher = ProgressTeacher(args.game, out, max_calls=args.teacher_calls, schedule_min=sched)

    still_np = np.zeros((B, 1 + nb), np.uint8)
    still_np[:, 0] = STILL
    fr = env.initial_frames().copy()
    for _ in range(warmup):
        eye.step(fr, return_vj=True)
        fr = env.step(still_np).copy()

    st = brain.new_stream(B, device=dev, dtype=torch.bfloat16)
    prev_pad = torch.zeros(B, 10, dtype=torch.long, device=dev)
    prev_pad[:, 0] = STILL
    first_t = torch.ones(B, dtype=torch.bool, device=dev)
    prev_rgb = torch.from_numpy(fr).to(dev, torch.float32).mean(dim=(1, 2)) / 255.0
    was_dark = prev_rgb.mean(dim=-1) < 0.08
    life_age = torch.zeros(B, dtype=torch.long, device=dev)
    since_death = torch.full((B,), 999, dtype=torch.long, device=dev)
    scene_depth = torch.zeros(B, dtype=torch.long, device=dev)
    emerge_cd = torch.zeros(B, dtype=torch.long, device=dev)
    emerge_max_nov = torch.zeros(B, dtype=torch.float32, device=dev)
    body_ids = torch.arange(B, dtype=torch.long, device=dev)
    macro_seq = torch.zeros(B, dtype=torch.long, device=dev)

    with torch.no_grad():
        geo, aff, vis, mot, vj_last, vp = eye.step(fr, new=first_t, return_vj=True)
        lit = ~was_dark
        v_aff, haz_pk, haz_bot = dense_affordance_prior(aff)
        in_haz = ((haz_pk > 0.50) | (haz_bot > 0.17)) & lit
        _, d_novel, nov_map = mem.step(vp, store=lit & (~in_haz))
        bg_move, front_close, stalled, stall_frac = msense.step(geo, mot, vp, prev_pad, lit, brain.stick_xy_tab, reset_mask=first_t)
        sense = torch.stack([bg_move, d_novel, stall_frac, torch.zeros(B, device=dev), torch.ones(B, device=dev), front_close, haz_pk, haz_bot], dim=-1)
        with torch.autocast("cuda", torch.bfloat16):
            c_t, z_t = brain.step_context(st, geo, aff, vis, mot, vj_last, nov_map, prev_pad, sense, new=first_t)
            brain.u_net.eval()
            u_raw, _ = brain.u_net(geo, aff, vis)
        v_aff_ema = v_aff.clone()
        u_ema = u_raw.clone()
        u_ready, u_val_acc = False, 0.0

    # Eval-only telemetry counters
    t_start = time.time()
    prev_lv = np.full(B, -1, np.int32)
    tot_castle, tot_paint_t, tot_bob, tot_stars = 0, 0, 0, 0
    tot_frags, tot_hits, tot_dmg = 0, 0, 0
    prev_frags_d, prev_hits_d, prev_dmg_d = np.zeros(B), np.zeros(B), np.zeros(B)
    global_t = 0

    try:
        while True:
            elapsed_min = (time.time() - t_start) / 60.0
            if args.updates > 0 and upd >= args.updates:
                break
            if args.updates == 0 and elapsed_min >= args.minutes:
                break
            t_u0 = time.time()
            brain.eval()

            save_sheet_now = (args.sheet_every > 0 and ((upd + 1) % args.sheet_every == 0 or upd == 0))
            fr_hist, pad_hist, v_hist = [], [], []
            eval_cells = [set() for _ in range(B)]
            eval_pos_hist = []
            eval_wat_t, ep_scenes, ep_deaths = 0, 0, 0
            ep_rew_sum, ep_aff_sum, ep_pot_sum, ep_st_sum, ep_hz_sum = 0.0, 0.0, 0.0, 0.0, 0.0
            min_z_g, bob_max_y = 9999.0, None
            u_frags_w, u_hits_w = 0, 0
            live_geo_s, live_aff_s, live_vis_s, live_lit_s = [], [], [], []

            # 1. Collect n_macro macro-steps (each M=4 ticks = 0.4s) using REAL Multi-Step Latent MPC!
            # First 6 bursts (~20s of wall time): diverse exploratory babbling mixed with MPC to seed world model W rapidly!
            expl_std = 0.45 if upd < 6 else max(0.08, 0.25 * (0.985 ** upd))
            for m_i in range(n_macro):
                # Snapshot macro-step start state s_0
                g0, a0, v0, m0, j0, n0 = geo.clone(), aff.clone(), vis.clone(), mot.clone(), vj_last.clone(), nov_map.clone()
                c0 = c_t.clone()
                wmt0 = wm_target_summary(g0, a0, m0, j0)
                v_aff_0 = v_aff_ema.clone()
                u_ema_0 = u_ema.clone()

                # Choose macro-action via 2-iteration GPU CEM Latent MPC (ZERO PPO, ZERO hardcoded 48 plans!)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    if upd < 3:
                        # First 10 seconds: uniform multi-direction & button exploration to bind controller immediately!
                        ang = torch.rand(B, device=dev) * (2.0 * np.pi)
                        rad = torch.where(torch.rand(B, device=dev) < 0.85, torch.ones(B, device=dev), torch.full((B,), 0.45, device=dev))
                        xy = torch.stack([rad * ang.cos(), rad * ang.sin()], dim=-1)
                        bs = (torch.rand(B, 9, device=dev) < 0.22).float() * allowed_t.float()[None]
                        act_m = torch.cat([xy, bs], dim=-1)
                        from couch.brain.lmpc import act_to_pad
                        pad_m = act_to_pad(act_m, allowed_t, brain.stick_xy_tab)
                        plan_val = torch.zeros(B, device=dev)
                    else:
                        pad_m, act_m, plan_val = brain.plan(
                            z_t, c_t, allowed_t, causal_mem=causal, vp=vp,
                            H=H, K=args.plan_K, gamma=args.gamma, explore_std=expl_std,
                        )

                # Execute macro-action for M=4 real ticks (with instant early interrupt on scene emerge / flash / death)
                r_m = torch.zeros(B, device=dev)
                fail_st = torch.zeros(B, device=dev)
                fail_hz = torch.zeros(B, device=dev)
                fail_hr = torch.zeros(B, device=dev)
                done_m = torch.zeros(B, dtype=torch.bool, device=dev)
                any_scene_m = torch.zeros(B, dtype=torch.bool, device=dev)

                for sub in range(M):
                    if save_sheet_now:
                        fr_hist.append(fr[:4].copy())
                        pad_hist.append(pad_m[:4, :1 + nb].cpu().numpy())
                        v_hist.append(plan_val[:4].cpu().numpy())

                    fr_next = env.step(pad_m[:, :1 + nb].cpu().numpy().astype(np.uint8)).copy()
                    global_t += 1
                    total_ticks += B

                    rst_np = np.asarray(env.dones(), bool)
                    if rst_np.shape != (B,):
                        rst_np = np.zeros(B, bool)
                    r_ev_np, dth_np, lit_np, dark_np = senses.step(global_t, fr_next, rst_np)

                    dth_t = torch.from_numpy(dth_np).to(dev)
                    rst_t = torch.from_numpy(rst_np).to(dev)
                    first_next = rst_t
                    done_m |= (rst_t | dth_t)

                    fn_t = torch.from_numpy(fr_next).to(dev, torch.float32)
                    mean_rgb = fn_t.mean(dim=(1, 2)) / 255.0
                    is_dark_n = torch.from_numpy(dark_np).to(dev) | (mean_rgb.mean(dim=-1) < 0.08)
                    lit_n = (~is_dark_n) & torch.from_numpy(lit_np).to(dev)
                    emerged_n = (~first_next) & was_dark & lit_n
                    rgb_jump = (mean_rgb - prev_rgb).abs().max(dim=-1).values
                    is_flash_n = (~first_next) & lit_n & (~was_dark) & (rgb_jump > 0.22)
                    prev_rgb = mean_rgb
                    was_dark = is_dark_n

                    since_death = torch.where(dth_t | first_next, torch.zeros_like(since_death), (since_death + 1).clamp(max=999))
                    life_age = torch.where(first_next, torch.zeros_like(life_age), life_age + 1)
                    if bool(first_next.any()):
                        mem.reset(first_next)
                        causal.reset(first_next)
                        scene_depth[first_next] = 0
                        emerge_cd[first_next] = 0
                        emerge_max_nov[first_next] = 0.0
                    start_em = emerged_n & (since_death > 25) & (life_age > 30)
                    emerge_cd = torch.where(start_em, torch.full_like(emerge_cd, 3), (emerge_cd - 1).clamp(min=0))
                    emerge_max_nov = torch.where(start_em, torch.zeros_like(emerge_max_nov), emerge_max_nov)

                    with torch.no_grad():
                        geo_n, aff_n, vis_n, mot_n, vj_n, vp_n = eye.step(fr_next, new=first_next, return_vj=True)
                        v_aff_n, haz_pk_n, haz_bot_n = dense_affordance_prior(aff_n)
                        ui_n = aff_n[:, :, :, AFF_IDX["ui_dialog"]].mean(dim=(1, 2)).float()
                        in_haz_n = ((haz_pk_n > 0.50) | (haz_bot_n > 0.17)) & lit_n
                        d_step_n, d_novel_n, nov_map_n = mem.step(vp_n, store=lit_n & (~in_haz_n))
                        bg_move_n, front_close_n, stalled_n, stall_frac_n = msense.step(
                            geo_n, mot_n, vp_n, pad_m, lit_n, brain.stick_xy_tab, reset_mask=first_next | emerged_n
                        )
                        brain.u_net.eval()
                        with torch.autocast("cuda", torch.bfloat16):
                            u_raw_n, _ = brain.u_net(geo_n, aff_n, vis_n)

                    emerge_max_nov = torch.where((emerge_cd > 0) & lit_n, torch.maximum(emerge_max_nov, d_novel_n), emerge_max_nov)
                    v_aff_ema = torch.where(lit_n, 0.70 * v_aff_ema + 0.30 * v_aff_n, v_aff_ema)
                    v_aff_ema = torch.where(first_next | dth_t, v_aff_n, v_aff_ema)
                    u_ema = torch.where(lit_n, 0.80 * u_ema + 0.20 * u_raw_n, u_ema)
                    u_ema = torch.where(first_next | dth_t, u_raw_n, u_ema)

                    # 1-shot online episodic failure memory (Try #1 -> Try #2 in 0.4s!)
                    not_ui = ui_n < 0.14
                    st_real = stalled_n & lit_n & not_ui
                    fail_amt = torch.where(st_real, 1.4, 0.0) + torch.where(is_flash_n | dth_t, 1.8, 0.0) + torch.where(in_haz_n, 1.6, 0.0)
                    causal.record_failure(vp_n, cell_to_xy(pad_m[:, 0], brain.stick_xy_tab), fail_amt)

                    # Per-tick universal rewards accumulated cleanly into the macro-step reward r_m!
                    r_ev_t = torch.from_numpy(r_ev_np).to(dev, torch.float32)
                    new_scene = (emerge_cd == 1) & lit_n & (since_death > 25) & (emerge_max_nov > 0.22)
                    if bool(new_scene.any()):
                        scene_depth = scene_depth + new_scene.long()
                        ep_scenes += int(new_scene.sum())
                        any_scene_m |= new_scene

                    ok_mov = (lit_n & (~in_haz_n) & (~stalled_n)).float()
                    wrote_place = ((d_novel_n >= 0.14) & (d_step_n >= 0.015)).float()
                    r_tick = (
                        r_ev_t
                        + 3.0 * new_scene.float()
                        + (0.28 * wrote_place + 0.05 * bg_move_n) * ok_mov
                        - 0.12 * st_real.float()
                        - 0.14 * in_haz_n.float()
                    )
                    r_m = r_m + r_tick
                    fail_st = torch.maximum(fail_st, st_real.float())
                    fail_hz = torch.maximum(fail_hz, in_haz_n.float())
                    fail_hr = torch.maximum(fail_hr, (dth_t | is_flash_n | (r_ev_t < -0.2)).float())
                    ep_deaths += int(dth_t.sum())

                    # Update causal context stream st on EVERY real tick!
                    sense_n = torch.stack([
                        bg_move_n, d_novel_n, stall_frac_n, (is_dark_n | is_flash_n).float(),
                        (first_next | emerged_n).float(), front_close_n, haz_pk_n, haz_bot_n,
                    ], dim=-1)
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        c_t, z_t = brain.step_context(st, geo_n, aff_n, vis_n, mot_n, vj_n, nov_map_n, pad_m, sense_n, new=first_next)

                    # Collect live frames for U_task temporal smoothness & FrontierBank
                    if sub == M - 1:
                        live_geo_s.append(geo_n[:4].to(torch.float32))
                        live_aff_s.append(aff_n[:4].to(torch.float32))
                        live_vis_s.append(vis_n[:4].to(torch.float32))
                        live_lit_s.append(lit_n[:4])
                        if (m_i % 4 == 0) or bool(new_scene.any()):
                            for bi in range(B):
                                if bool(lit_n[bi]) and (m_i % 4 == 0 or bool(new_scene[bi])):
                                    bank.maybe_add(vp_n[bi], geo_n[bi], aff_n[bi], vis_n[bi], fr_next[bi], int(scene_depth[bi]))

                    # Evaluation-only telemetry audit (H1 strict: NEVER touches model, planner, reward, or replay!)
                    tel = env.telem()
                    if args.game == "sm64":
                        lv = np.asarray(tel["level"], np.int32)
                        x, y, z = np.asarray(tel["x"], np.float32), np.asarray(tel["y"], np.float32), np.asarray(tel["z"], np.float32)
                        act_s = np.asarray(tel["action"], np.int64)
                        for bi in range(B):
                            eval_cells[bi].add((int(lv[bi]), int(x[bi] // 250), int(z[bi] // 250)))
                            if prev_lv[bi] == 16 and lv[bi] == 6: tot_castle += 1
                            if prev_lv[bi] == 6 and lv[bi] == 9: tot_bob += 1
                        tot_paint_t += int(((lv == 6) & (x < -1200) & (z > -200)).sum())
                        if (lv == 9).any():
                            my = float(y[lv == 9].max())
                            bob_max_y = my if bob_max_y is None else max(bob_max_y, my)
                        if (lv == 16).any():
                            min_z_g = min(min_z_g, float(z[lv == 16].min()))
                        tot_stars = max(tot_stars, int(np.asarray(tel["stars"]).max()))
                        eval_wat_t += int(((act_s & 0xC0) == 0xC0).sum())
                        prev_lv = lv.copy()
                        eval_pos_hist.append(np.stack([x, z], -1))
                    else:
                        x, y = np.asarray(tel["x"], np.float32), np.asarray(tel["y"], np.float32)
                        for bi in range(B):
                            eval_cells[bi].add((int(x[bi] // 128), int(y[bi] // 128)))
                        f_now, h_now, d_now = np.asarray(tel["frags"], np.float32), np.asarray(tel["hits"], np.float32), np.asarray(tel["damage"], np.float32)
                        df, dh, dd = np.maximum(0.0, f_now - prev_frags_d), np.maximum(0.0, h_now - prev_hits_d), np.maximum(0.0, d_now - prev_dmg_d)
                        u_frags_w += int(df.sum()); u_hits_w += int(dh.sum())
                        tot_frags += int(df.sum()); tot_hits += int(dh.sum()); tot_dmg += int(dd.sum())
                        prev_frags_d, prev_hits_d, prev_dmg_d = f_now.copy(), h_now.copy(), d_now.copy()
                        eval_pos_hist.append(np.stack([x, y], -1))

                    geo, aff, vis, mot, vj_last, vp = geo_n, aff_n, vis_n, mot_n, vj_n, vp_n
                    lit, haz_pk, haz_bot, d_novel, nov_map = lit_n, haz_pk_n, haz_bot_n, d_novel_n, nov_map_n
                    bg_move, front_close, stalled, stall_frac = bg_move_n, front_close_n, stalled_n, stall_frac_n
                    prev_pad = pad_m.clone()
                    fr = fr_next

                # Macro-step cycle-invariant potential-based shaping (both zero-shot dense V_aff AND decaying teacher U_task!)
                valid_sh = (~done_m) & lit
                r_aff = torch.where(valid_sh, 1.8 * (args.gamma * v_aff_ema - v_aff_0), torch.zeros_like(r_m))
                r_pot = torch.where(valid_sh & u_ready, 2.5 * (args.gamma * u_ema - u_ema_0), torch.zeros_like(r_m))
                r_m = r_m + r_aff + r_pot

                ep_rew_sum += float(r_m.sum())
                ep_aff_sum += float(r_aff.sum())
                ep_pot_sum += float(r_pot.sum())
                ep_st_sum += float(fail_st.sum())
                ep_hz_sum += float(fail_hz.sum())

                # Priority weights breakthroughs (new scenes, HUD events, positive progress!)
                pri = 1.0 + 2.0 * r_m.abs() + 6.0 * any_scene_m.float() + 3.0 * (scene_depth > 0).float()
                buf.add_batch(
                    g0, a0, v0, m0, j0, n0, c0, wmt0,
                    pad_to_act(pad_m, brain.stick_xy_tab), r_m,
                    torch.stack([fail_st, fail_hz, fail_hr], dim=-1),
                    done_m, body_ids, macro_seq, pri,
                )
                macro_seq = torch.where(done_m, torch.zeros_like(macro_seq), macro_seq + 1)

            # 2. Async decaying VLM ProgressTeacher poll / submit (with fixed 4.0*MSE anti-saturation calibration!)
            t_rec = teacher.poll(bank)
            if t_rec is not None and t_rec["n_upd"] > 0 and len(live_geo_s) >= 2:
                sg = torch.stack(live_geo_s, 1); sa = torch.stack(live_aff_s, 1); sv = torch.stack(live_vis_s, 1)
                sl = torch.stack(live_lit_s, 1)
                sm = sl[:, 1:] & sl[:, :-1]
                u_val_acc, _ = bank.fit_potential(brain.u_net, opt_u, dev, steps=60, smooth_batch=(sg, sa, sv, sm))
                u_ready = (bank.n_labeled() >= 10) and (u_val_acc >= 0.72)
                print(f"[teacher c{t_rec['call']}] n={t_rec['n_upd']} lab={bank.n_labeled()} u_acc={u_val_acc:.3f} ready={u_ready} note={t_rec['note'][:100]}", flush=True)
            elif bank.n_labeled() >= 10 and (upd % 6 == 0) and len(live_geo_s) >= 2:
                sg = torch.stack(live_geo_s, 1); sa = torch.stack(live_aff_s, 1); sv = torch.stack(live_vis_s, 1)
                sl = torch.stack(live_lit_s, 1); sm = sl[:, 1:] & sl[:, :-1]
                u_val_acc, _ = bank.fit_potential(brain.u_net, opt_u, dev, steps=15, smooth_batch=(sg, sa, sv, sm))
                u_ready = (bank.n_labeled() >= 10) and (u_val_acc >= 0.72)
            if teacher.should_call(elapsed_min, len(bank)):
                teacher.submit(bank, elapsed_min, total_ticks / 36000.0)

            # 3. Off-Policy Multi-Step Latent World Model + Double-Q TD + Policy-Prior Distillation (ZERO PPO!)
            brain.train()
            lw_l, lr_l, lq_l, lpi_l, wcos_l, zstd_l = [], [], [], [], [], []
            for _ in range(args.grad_steps):
                batch = buf.sample_sequences(args.batch, stride_B=B, dev=dev)
                if batch is None:
                    break
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.bfloat16):
                    # Encode all H+1 target latents with stop-grad EMA encoder + online step-0 latent
                    with torch.no_grad():
                        z_tgt = brain.encode_z(
                            batch["geo"], batch["aff"], batch["vis"], batch["mot"], batch["vjl"], batch["nov"], ema=True
                        )  # (N, H+1, d)
                    z0 = brain.encode_z(
                        batch["geo"][:, 0], batch["aff"][:, 0], batch["vis"][:, 0],
                        batch["mot"][:, 0], batch["vjl"][:, 0], batch["nov"][:, 0], ema=False,
                    )
                    c0 = batch["c0"]
                    zk = z0
                    l_lat = z0.new_zeros((), dtype=torch.float32)
                    l_wmt = z0.new_zeros((), dtype=torch.float32)
                    l_rew = z0.new_zeros((), dtype=torch.float32)
                    l_fail = z0.new_zeros((), dtype=torch.float32)
                    l_q = z0.new_zeros((), dtype=torch.float32)
                    wcos_sum = z0.new_zeros((), dtype=torch.float32)

                    for k in range(H):
                        ak = batch["act"][:, k]
                        al = batch["alive"][:, k].float()
                        n_al = al.sum().clamp(min=1.0)
                        z_next, r_hat, f_hat, wmt_hat, _ = brain.step_world(zk, c0, ak)

                        # (a) Latent JEPA consistency + frozen TriStreamEye target prediction (zero collapse!)
                        zt_n = z_tgt[:, k + 1].detach()
                        cos_lat = F.cosine_similarity(z_next.float(), zt_n.float(), dim=-1)
                        l_lat = l_lat + ((1.0 - cos_lat + 0.5 * (z_next.float() - zt_n.float()).pow(2).mean(-1)) * al).sum() / n_al
                        wt_n = batch["wmt"][:, k + 1].float().detach()
                        wt_0 = batch["wmt"][:, k].float().detach()
                        l_wmt = l_wmt + (F.smooth_l1_loss(wmt_hat, wt_n, reduction="none").mean(-1) * al).sum() / n_al
                        wcos_sum = wcos_sum + (F.cosine_similarity(wmt_hat - wt_0, wt_n - wt_0, dim=-1) * al).sum() / n_al

                        # (b) Dense reward & failure prediction
                        l_rew = l_rew + (F.smooth_l1_loss(r_hat, batch["rew"][:, k], reduction="none") * al).sum() / n_al
                        l_fail = l_fail + (F.binary_cross_entropy_with_logits(f_hat, batch["fail"][:, k], reduction="none").mean(-1) * al).sum() / n_al

                        # (c) Off-policy Double-Q TD target at real state z_k -> z_{k+1}
                        q1_k, q2_k = brain.q_values(zk.detach() if k > 0 else zk, c0, ak, ema=False)
                        with torch.no_grad():
                            a_n, _ = brain.prior_action(zt_n, c0, allowed_t)
                            q1_n, q2_n = brain.q_values(zt_n, c0, a_n, ema=True)
                            q_next = torch.minimum(q1_n, q2_n)
                            nd = (~batch["done"][:, k]).float()
                            td_tgt = batch["rew"][:, k] + args.gamma * nd * q_next
                        l_q = l_q + ((F.smooth_l1_loss(q1_k, td_tgt, reduction="none") + F.smooth_l1_loss(q2_k, td_tgt, reduction="none")) * al).sum() / n_al
                        zk = z_next

                    # (d) VICReg std hinge on z0 so latent space never collapses
                    z_std = torch.sqrt(z0.float().var(dim=0, unbiased=False) + 1e-4)
                    l_var = F.relu(0.75 - z_std).mean()

                    # (e) Policy Prior optimization through strictly frozen target Q_ema (TD-MPC2 actor -> zero Q inflation!)
                    a_pi, b_log = brain.prior_action(z0.detach(), c0.detach(), allowed_t)
                    q1_pi, q2_pi = brain.q_values(z0.detach(), c0.detach(), a_pi, ema=True)
                    # Gentle button entropy regularization so buttons stay alive without spamming
                    p_b = torch.sigmoid(b_log)
                    b_ent = (-(p_b * F.logsigmoid(b_log) + (1.0 - p_b) * F.logsigmoid(-b_log)) * allowed_t.float()).sum(-1).mean() / allowed_t.float().sum().clamp(min=1.0)
                    l_pi = -torch.minimum(q1_pi, q2_pi).mean() - 0.02 * b_ent

                    loss = (l_lat + l_wmt + 2.0 * l_rew + 1.0 * l_fail + 0.5 * l_q) / H + 1.0 * l_var + 0.25 * l_pi

                loss.backward()
                torch.nn.utils.clip_grad_norm_(main_p, 5.0)
                opt.step()
                brain.update_ema(tau=0.02)

                lw_l.append(float((l_lat + l_wmt).detach() / H))
                lr_l.append(float(l_rew.detach() / H))
                lq_l.append(float(l_q.detach() / H))
                lpi_l.append(float(l_pi.detach()))
                wcos_l.append(float(wcos_sum.detach() / H))
                zstd_l.append(float(z_std.mean().detach()))

            upd += 1
            dt_u = time.time() - t_u0
            bh = total_ticks / 36000.0
            ep_pos = np.stack(eval_pos_hist, 0)
            dp5 = np.linalg.norm(ep_pos[5:] - ep_pos[:-5], axis=-1) if len(ep_pos) > 5 else np.zeros((1, B))
            blk_eval = float((dp5 < (25.0 if args.game == "sm64" else 20.0)).mean())

            row = {
                "upd": upd, "bh": round(bh, 3), "min": round((time.time() - t_start) / 60.0, 2),
                "fps": round((B * args.burst) / max(dt_u, 1e-3), 1),
                "rew": round(ep_rew_sum / (B * n_macro), 3),
                "r_aff": round(ep_aff_sum / (B * n_macro), 3),
                "r_pot": round(ep_pot_sum / (B * n_macro), 3),
                "cells": round(float(np.mean([len(s) for s in eval_cells])), 2),
                "blk": round(blk_eval, 4), "st_m": round(ep_st_sum / (B * n_macro), 3),
                "hz_m": round(ep_hz_sum / (B * n_macro), 3), "scn": ep_scenes, "dth": ep_deaths,
                "wm_c": round(float(np.mean(wcos_l)), 3) if wcos_l else 0.0,
                "l_wm": round(float(np.mean(lw_l)), 3) if lw_l else 0.0,
                "l_r": round(float(np.mean(lr_l)), 3) if lr_l else 0.0,
                "l_q": round(float(np.mean(lq_l)), 3) if lq_l else 0.0,
                "zstd": round(float(np.mean(zstd_l)), 3) if zstd_l else 0.0,
                "buf": buf.size, "bank": len(bank), "lab": bank.n_labeled(),
                "u_acc": round(u_val_acc, 3), "u_on": int(u_ready),
                "u_m": round(float(u_ema.mean()), 3), "u_s": round(float(u_ema.std()), 3),
                "llm": teacher.calls_made,
            }
            if args.game == "sm64":
                row.update({"castle": tot_castle, "paint_t": tot_paint_t, "bob": tot_bob, "stars": tot_stars,
                            "wat": round(eval_wat_t / (B * args.burst), 4), "min_z": round(min_z_g, 1),
                            "bob_y": round(bob_max_y, 1) if bob_max_y is not None else None})
            else:
                row.update({"u_frags": u_frags_w, "u_hits": u_hits_w, "tot_frags": tot_frags, "tot_hits": tot_hits, "tot_dmg": tot_dmg})

            line = json.dumps(row)
            print(line, flush=True)
            with open(out / "log.jsonl", "a") as fh:
                fh.write(line + "\n")

            if save_sheet_now and fr_hist:
                save_sheet(fr_hist, pad_hist, v_hist, out / f"sheet_u{upd:04d}.jpg")

            if upd % args.save_every == 0:
                ck = {"lmpc": brain.state_dict(), "lmpc_cfg": brain.cfg, "eye": eye.state_dict(),
                      "opt": opt.state_dict(), "opt_u": opt_u.state_dict(), "update": upd, "total_ticks": total_ticks}
                torch.save(ck, out / "latest.pt")
                torch.save(ck, out / f"ckpt_u{upd:04d}.pt")
    finally:
        ck = {"lmpc": brain.state_dict(), "lmpc_cfg": brain.cfg, "eye": eye.state_dict(),
              "opt": opt.state_dict(), "opt_u": opt_u.state_dict(), "update": upd, "total_ticks": total_ticks}
        torch.save(ck, out / "latest.pt")
        torch.save(ck, out / "final.pt")
        teacher.close()
        env.close()
        print(f"[done] saved {out / 'final.pt'} upd={upd} bh={total_ticks / 36000.0:.3f}", flush=True)


if __name__ == "__main__":
    main()
