import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK
from couch.brain.embodied import cell_to_xy
from couch.brain.geosem_brain import SpatialEpisodicMemory
from couch.brain.geosem_eye import AFF_IDX, TriStreamEye
from couch.brain.geosem_graph import GeoSemWaypointGraph
from couch.brain.jepa_arm import CausalPlaceMemory, ObjectPermanenceMemory, build_multistep_plans
from couch.brain.jepa_world import JepaWorld, N_SENSE_JEPA, prox_contrastive_loss as _prox_loss
from couch.brain.replay import FrontierReplayBuffer
from couch.brain.teacher import FrontierTeacher
from scripts.real_play import PixelSenses, make_env

STILL = STICK["center"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=("doom", "sm64"))
    p.add_argument("--out", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--bodies", type=int, default=16)
    p.add_argument("--rollout", type=int, default=96)
    p.add_argument("--minutes", type=float, default=16.0)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--val-lr", type=float, default=4.0e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=8)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--teacher-calls", type=int, default=3)
    p.add_argument("--seed", type=int, default=8401)
    p.add_argument("--save-every", type=int, default=20)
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

    B, T = args.bodies, args.rollout
    env, buttons, allowed_np, warmup = make_env(args.game, B, out, args.seed, gpu_id)
    nb = len(buttons)
    allowed_9 = np.zeros(9, bool); allowed_9[:nb] = allowed_np
    allow_idx = [i for i in range(9) if bool(allowed_9[i])]

    ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    cfg = ck["jw_cfg"] if ck else {}
    eye_sd = ck.get("eye") if ck else None
    eye = TriStreamEye(dev, n_streams=B, seed=int(eye_sd["seed"]) if eye_sd else 0, graph=False, chunk=B)
    if eye_sd:
        eye.load_state_dict(eye_sd)

    jw = JepaWorld(**cfg).to(dev)
    M = jw.macro_h
    if ck:
        jw.load_state_dict(ck["jw"])
        # Preserve calibrated 8-year-old 3D physics & visual odometry backbone (prevents H1-unsupervised coordinate drift!);
        # compile game-specific value (v_game), contact/danger adaptation (head_contact), and place recognition (prox)!
        adapt_mods = (jw.v_game, jw.head_contact, jw.prox)
        adapt_ids = {id(p_) for m_ in adapt_mods for p_ in m_.parameters()}
        for p_ in jw.parameters():
            if id(p_) not in adapt_ids:
                p_.requires_grad_(False)
        opt = torch.optim.AdamW([
            {"params": list(jw.v_game.parameters()), "lr": args.val_lr, "weight_decay": 1e-4},
            {"params": list(jw.head_contact.parameters()) + list(jw.prox.parameters()), "lr": args.lr, "weight_decay": 1e-4},
        ], eps=1e-5)
        print(f"[real_play_jepa] loaded Genesis JepaWorld from {args.resume} (physics backbone preserved, adapting v_game+contact+prox)", flush=True)
    else:
        opt = torch.optim.AdamW([p_ for p_ in jw.parameters() if p_.requires_grad], lr=args.val_lr, eps=1e-5, weight_decay=1e-4)
        print("[real_play_jepa] starting from Day-0 scratch JepaWorld", flush=True)

    S = 4
    plans = build_multistep_plans(allowed_9, jw.nb, S=S, device=dev)  # (48, S, 10)
    plan_xy0 = cell_to_xy(plans[:, 0, 0], jw.stick_xy_tab)
    plan_btn0 = (plans[:, 0, 1:] > 0).any(dim=-1).float()

    senses = PixelSenses(args.game, B, dev)
    mem = SpatialEpisodicMemory(B, cap=384, d_place=eye.d_place, device=dev)
    causal = CausalPlaceMemory(B, cap=192, d_place=eye.d_place, device=dev)
    obj_mem = ObjectPermanenceMemory(B, n_slots=16, device=dev)
    graph = GeoSemWaypointGraph(B, cap=1536, d_place=eye.d_place, device=dev)
    replay = FrontierReplayBuffer(cap=48)
    teacher = FrontierTeacher(args.game, out, max_calls=args.teacher_calls) if args.teacher_calls > 0 else None

    st = jw.new_stream(B, device=dev, dtype=torch.bfloat16)
    still_np = np.zeros((B, 1 + nb), np.uint8); still_np[:, 0] = STILL
    frames = env.initial_frames().copy()
    for _ in range(warmup):
        eye.step(frames, new=None)
        frames = env.step(still_np).copy()

    first = np.ones(B, bool)
    prev_pad = torch.zeros(B, 10, dtype=torch.long, device=dev); prev_pad[:, 0] = STILL
    cur_pad = prev_pad.clone()
    hold_left = torch.zeros(B, dtype=torch.long, device=dev)
    stuck_t = torch.zeros(B, dtype=torch.long, device=dev)
    seg_id = torch.ones(B, dtype=torch.long, device=dev)
    next_seg = B + 1
    was_dark = np.zeros(B, bool)
    z_prev = torch.zeros(B, jw.d, device=dev)
    has_z_prev = torch.zeros(B, dtype=torch.bool, device=dev)
    macro_z0 = torch.zeros(B, jw.d, device=dev)
    macro_c0 = torch.zeros(B, jw.d, device=dev)
    macro_a0 = prev_pad.clone()
    macro_age = torch.zeros(B, dtype=torch.long, device=dev)
    res_ema = torch.zeros(B, 4, device=dev)
    cf_pref_xy = torch.zeros(B, 2, device=dev)
    cf_pref_ttl = torch.zeros(B, dtype=torch.long, device=dev)

    b_geo = torch.empty(B, T, 14, 14, 4, dtype=torch.float16, device=dev)
    b_aff = torch.empty(B, T, 14, 14, 10, dtype=torch.float16, device=dev)
    b_mot = torch.empty(B, T, 8, 8, eye.d_mot, dtype=torch.float16, device=dev)
    b_nov = torch.empty(B, T, 14, 14, dtype=torch.float16, device=dev)
    b_vp = torch.empty(B, T, 49, eye.d_place, dtype=torch.float16, device=dev)
    b_ppad = torch.empty(B, T, 10, dtype=torch.long, device=dev)
    b_pad = torch.empty(B, T, 10, dtype=torch.long, device=dev)
    b_sense = torch.empty(B, T, N_SENSE_JEPA, dtype=torch.float32, device=dev)
    b_seg = torch.empty(B, T, dtype=torch.long, device=dev)
    b_dstep = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_rew = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_done = torch.empty(B, T, dtype=torch.bool, device=dev)
    b_pblk = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_phaz = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_phrt = torch.empty(B, T, dtype=torch.float32, device=dev)

    t_global, upd = 0, 0
    t_start = time.time()
    max_s = args.minutes * 60.0 if args.minutes > 0 else 1e12
    prev_tel = env.telem().copy()
    tot_frags = tot_hits = tot_dmg = 0
    tot_castle = tot_paint = tot_bob = tot_stars = 0

    try:
        while (args.updates <= 0 or upd < args.updates) and (time.time() - t_start < max_s):
            t_u0 = time.perf_counter()
            jw.eval()
            u_rew = u_ev = 0.0
            u_deaths = u_frags = u_hits = u_dmg = 0
            u_cells = [set() for _ in range(B)]
            u_min_z, u_max_y = 1e9, -1e9
            win_ev = np.zeros(B, np.float32)
            win_depth = np.zeros(B, np.float32)
            win_teacher = np.zeros(B, np.float32)
            win_haz = np.zeros(B, np.float32)

            with torch.no_grad():
                for t in range(T):
                    fst_t = torch.as_tensor(first, device=dev, dtype=torch.bool)
                    if bool(fst_t.any()):
                        fi = fst_t.nonzero().squeeze(1)
                        mem.reset(fst_t); causal.reset(fst_t); obj_mem.reset(fst_t)
                        prev_pad[fi] = 0; prev_pad[fi, 0] = STILL
                        cur_pad[fi] = 0; cur_pad[fi, 0] = STILL
                        hold_left[fi] = 0; stuck_t[fi] = 0
                        has_z_prev[fi] = False; macro_age[fi] = 0; res_ema[fi] = 0.0; cf_pref_ttl[fi] = 0
                        seg_id[fi] = torch.arange(next_seg, next_seg + len(fi), device=dev)
                        next_seg += len(fi)
                        for bi in fi.cpu().tolist():
                            was_dark[bi] = False

                    geo, aff, _, mot, vp = eye.step(frames, new=None if (t_global == 0) else fst_t)
                    r_ev_np, death_np, lit_np, dark_np = senses.step(t_global, frames, first)
                    emerged_np = (~first) & was_dark & (~dark_np)
                    was_dark = dark_np.copy()
                    em_t = torch.as_tensor(emerged_np, device=dev, dtype=torch.bool)
                    if bool(em_t.any()):
                        obj_mem.reset(em_t); res_ema[em_t] = 0.0

                    haz_bot = aff[:, 8:, :, AFF_IDX["hazard"]]
                    haz_foot = aff[:, 8:, 3:11, AFF_IDX["hazard"]].mean(dim=(1, 2))
                    haz_lcr = torch.stack([
                        haz_bot[:, :, :5].mean(dim=(1, 2)),
                        haz_bot[:, :, 4:10].mean(dim=(1, 2)),
                        haz_bot[:, :, 9:].mean(dim=(1, 2)),
                    ], dim=-1)
                    ui_frac = aff[:, :, :, AFF_IDX["ui_dialog"]].mean(dim=(1, 2))
                    ctr_ent = (aff[:, 4:11, 5:9, AFF_IDX["entity"]].amax(dim=(1, 2)) > 0.34) & torch.as_tensor(lit_np, device=dev)
                    in_haz = (haz_foot > 0.35) & torch.as_tensor(lit_np, device=dev)
                    win_haz += in_haz.float().cpu().numpy()

                    store_now = torch.full((B,), (t_global % 4 == 0), device=dev, dtype=torch.bool) & torch.as_tensor(lit_np, device=dev) & (~in_haz)
                    old_ptr, old_cnt = mem.ptr.clone(), mem.count.clone()
                    d_step, d_novel, nov_map = mem.step(vp, store=store_now, add_thresh=0.14)
                    wrote = (mem.ptr != old_ptr) | (mem.count != old_cnt)

                    prev_xy = cell_to_xy(prev_pad[:, 0], jw.stick_xy_tab)
                    stalled = (~fst_t) & torch.as_tensor(lit_np, device=dev) & (d_step < 0.014) & (prev_xy.norm(dim=-1) > 0.2)
                    stuck_t = torch.where(stalled, stuck_t + 1, torch.zeros_like(stuck_t))
                    hurt_t = torch.as_tensor((death_np | (r_ev_np < -0.1)).astype(np.float32), device=dev)
                    fail_amt = torch.where(stuck_t >= 3, 1.3, 0.0) + 1.8 * hurt_t + torch.where(in_haz, 1.6, 0.0)
                    causal.record_failure(vp, prev_xy, fail_amt)

                    r_graph = np.zeros(B, np.float32)
                    if t_global % 10 == 0 or bool(first.any()) or bool(emerged_np.any()):
                        cur_nodes, _, _, new_nids = graph.observe_batch(t_global, vp, frames, dark_np, first, jw.prox, allow_add=True)
                        for b in range(B):
                            nid = int(cur_nodes[b])
                            if nid >= 0:
                                win_depth[b] = max(win_depth[b], float(graph.scene_depth[nid]))
                                if graph.teacher_score[nid] > 0:
                                    win_teacher[b] = max(win_teacher[b], float(graph.teacher_score[nid]))
                                    r_graph[b] += 0.25 * float(graph.teacher_score[nid])
                            if new_nids and graph.last_node[b] in new_nids and not bool(in_haz[b]):
                                ln = int(graph.last_node[b])
                                r_graph[b] += 0.5 + 1.8 * float(graph.scene_depth[ln])

                    if t > 0:
                        r_nov = torch.where(wrote & (~fst_t) & (~in_haz), (d_novel - 0.08).clamp(0.0, 0.6) * 2.5, torch.zeros_like(d_novel))
                        r_ev = torch.as_tensor(r_ev_np + r_graph, device=dev, dtype=torch.float32)
                        r_tot = torch.where(fst_t, torch.zeros_like(r_nov), r_nov + r_ev - torch.where(in_haz, 0.05, 0.0))
                        b_rew[:, t - 1] = r_tot
                        b_done[:, t - 1] = fst_t | torch.as_tensor(death_np, device=dev)
                        u_rew += float(r_tot.sum()); u_ev += float(r_ev.sum()); u_deaths += int(death_np.sum())
                        win_ev += np.maximum(0.0, r_ev_np)

                    nl_t = torch.as_tensor((first | emerged_np).astype(np.float32), device=dev)
                    sense = torch.stack([d_step, d_novel, hurt_t, nl_t, haz_foot, ui_frac], dim=-1)
                    with torch.autocast("cuda", torch.bfloat16):
                        c_t, z_t = jw.step_context(st, geo, aff, mot, nov_map, prev_pad, sense, new=fst_t)
                        if bool(has_z_prev.any()):
                            vo1 = jw.visual_odometry(z_prev.to(z_t.dtype), z_t, macro=False)
                            vo1 = torch.where((has_z_prev & torch.as_tensor(lit_np, device=dev))[:, None], vo1, torch.zeros_like(vo1))
                            obj_mem.propagate_odometry(vo1)
                    z_prev.copy_(z_t.float()); has_z_prev.fill_(True)
                    if bool(lit_np.any()):
                        obj_mem.observe_frame(geo, aff)
                    goal_pos, _, has_goal = obj_mem.get_committed_goal(haz_ahead=haz_lcr[:, 1])

                    macro_age += 1
                    m_done = (macro_age >= M) & torch.as_tensor(lit_np, device=dev) & (~fst_t)
                    if bool(m_done.any()):
                        mi = m_done.nonzero().squeeze(1)
                        with torch.autocast("cuda", torch.bfloat16):
                            s_obs = jw.visual_odometry(macro_z0[mi].to(z_t.dtype), z_t[mi], macro=True)
                            s_cf, res, _, _ = jw.counterfactual_ego(macro_z0[mi], macro_c0[mi], macro_a0[mi], s_obs, plans[:8, 0][None].expand(len(mi), -1, -1))
                        smooth = (stuck_t[mi] == 0) & (~in_haz[mi]) & (hurt_t[mi] < 0.5)
                        res_ema[mi] = torch.where(smooth[:, None], 0.78 * res_ema[mi] + 0.22 * res.clamp(-1.2, 1.2), res_ema[mi] * 0.90)
                        surp = (res[:, :2].norm(dim=-1) > 0.45) & has_goal[mi] & smooth
                        if bool(surp.any()):
                            sl = surp.nonzero().squeeze(1); gi = mi[sl]
                            cf_d = torch.hypot(goal_pos[gi, None, 0] - s_cf[sl, :, 0], goal_pos[gi, None, 1] - s_cf[sl, :, 1])
                            cf_pref_xy[gi] = plan_xy0[cf_d.argmin(dim=-1)]; cf_pref_ttl[gi] = 8
                    cf_pref_ttl = (cf_pref_ttl - 1).clamp(min=0)

                    ui_frz = ((ui_frac > 0.14) & (stuck_t >= 3)) | ((stuck_t >= 6) & (d_step < 0.004))
                    replan = (hold_left <= 0) | (stuck_t >= 2) | ui_frz | (hurt_t > 0.5) | em_t | fst_t
                    if bool(replan.any()):
                        with torch.autocast("cuda", torch.bfloat16):
                            egos, _, conts, vgs = jw.rollout_plans(z_t, c_t, plans[None].expand(B, -1, -1, -1), ego_offset=res_ema)
                        px = torch.zeros(B, 48, device=dev); py = torch.zeros(B, 48, device=dev); yaw = torch.zeros(B, 48, device=dev)
                        td = torch.zeros(B, 48, device=dev); tb = torch.zeros(B, 48, device=dev)
                        thz = torch.zeros(B, 48, device=dev); thr = torch.zeros(B, 48, device=dev); tvg = torch.zeros(B, 48, device=dev)
                        for s_i in range(S):
                            df = egos[:, :, s_i, 0].clamp(-3.5, 3.5); dr = egos[:, :, s_i, 1].clamp(-3.5, 3.5); dy = egos[:, :, s_i, 3].clamp(-1.8, 1.8)
                            cy_s, sy_s = yaw.cos(), yaw.sin()
                            dx_w = df * cy_s - dr * sy_s; dy_w = df * sy_s + dr * cy_s
                            px = px + dx_w; py = py + dy_w; yaw = yaw + dy
                            td = td + torch.hypot(dx_w, dy_w)
                            dc = 0.92 ** s_i
                            tb = tb + dc * torch.sigmoid(conts[:, :, s_i, 0])
                            thz = thz + dc * torch.sigmoid(conts[:, :, s_i, 1])
                            thr = thr + dc * torch.sigmoid(conts[:, :, s_i, 2])
                            tvg = tvg + dc * vgs[:, :, s_i]
                        gx, gy = goal_pos[:, None, 0], goal_pos[:, None, 1]
                        gp = (torch.hypot(gx, gy).clamp(min=0.3) - torch.hypot(gx - px, gy - py)).clamp(-5.0, 6.0)
                        ga = torch.atan2(gy, gx)
                        ta = torch.cos(yaw - ga) - torch.cos(ga)
                        gt = torch.where(has_goal[:, None], 1.6 * gp + 1.1 * ta, 0.55 * td)
                        fpen = causal.query_penalties(vp, plan_xy0[None].expand(B, -1, -1))
                        haz_dir = (
                            (-plan_xy0[None, :, 0]).clamp(min=0.0) * (haz_lcr[:, 0:1] - 0.18).clamp(min=0.0)
                            + plan_xy0[None, :, 1].clamp(min=0.0) * (haz_lcr[:, 1:2] - 0.18).clamp(min=0.0)
                            + plan_xy0[None, :, 0].clamp(min=0.0) * (haz_lcr[:, 2:3] - 0.18).clamp(min=0.0)
                        )
                        sc = gt + 0.35 * td - 1.6 * tb - 2.8 * thz - 2.4 * thr - 4.5 * haz_dir - 0.30 * plan_btn0[None] + tvg - fpen
                        sc = sc + 0.16 * (plan_xy0[None] * prev_xy[:, None]).sum(-1) * (1.0 - torch.sigmoid(conts[:, :, 0, 0]))
                        if bool((cf_pref_ttl > 0).any()):
                            sc = torch.where((cf_pref_ttl > 0)[:, None], sc + 0.90 * (plan_xy0[None] * cf_pref_xy[:, None]).sum(-1), sc)
                        if bool(ctr_ent.any()) and len(allow_idx) > 0:
                            sc = torch.where(ctr_ent[:, None], sc + 1.4 * (plans[:, 0, 1 + allow_idx[0]] > 0).float()[None], sc)
                        pk = torch.multinomial(torch.softmax(sc * 5.0, dim=-1), 1).squeeze(-1)
                        expl = torch.rand(B, device=dev) < 0.10
                        pk = torch.where(expl, torch.randint(0, 48, (B,), device=dev), pk)
                        npad = plans[pk, 0].clone()
                        if bool(ui_frz.any()) and len(allow_idx) > 0:
                            prev_ab = (prev_pad[:, 1:] > 0).any(dim=-1)
                            tp = torch.zeros_like(npad); tp[:, 0] = STILL
                            tp[~prev_ab, 1 + allow_idx[0]] = 1
                            npad = torch.where(ui_frz[:, None], tp, npad)
                        cur_pad = torch.where(replan[:, None], npad, cur_pad)
                        next_hl = torch.where(ui_frz, torch.ones_like(hold_left), torch.full_like(hold_left, M))
                        hold_left = torch.where(replan, next_hl, hold_left)
                        macro_z0 = torch.where(replan[:, None], z_t.float(), macro_z0)
                        macro_c0 = torch.where(replan[:, None], c_t.float(), macro_c0)
                        macro_a0 = torch.where(replan[:, None], npad, macro_a0)
                        macro_age = torch.where(replan, torch.zeros_like(macro_age), macro_age)

                    hold_left = (hold_left - 1).clamp(min=0)
                    pad = cur_pad.clone()
                    b_geo[:, t] = geo.half(); b_aff[:, t] = aff.half(); b_mot[:, t] = mot.half()
                    b_nov[:, t] = nov_map.half(); b_vp[:, t] = vp.half()
                    b_ppad[:, t] = prev_pad; b_pad[:, t] = pad
                    b_sense[:, t] = sense; b_seg[:, t] = seg_id; b_dstep[:, t] = d_step
                    b_pblk[:, t] = stalled.float(); b_phaz[:, t] = in_haz.float(); b_phrt[:, t] = hurt_t

                    frames = env.step(pad[:, :1 + nb].cpu().numpy().astype(np.uint8)).copy()
                    first = env.dones().copy()
                    prev_pad = pad
                    t_global += 1

                    tel = env.telem()
                    if args.game == "doom":
                        df = np.maximum(0, tel["frags"] - prev_tel["frags"])
                        dh = np.maximum(0, tel["hits"] - prev_tel["hits"])
                        dd = np.maximum(0, tel["damage"] - prev_tel["damage"])
                        u_frags += int(df.sum()); u_hits += int(dh.sum()); u_dmg += int(dd.sum())
                        tot_frags += int(df.sum()); tot_hits += int(dh.sum()); tot_dmg += int(dd.sum())
                        for bi in range(B):
                            if tel["dead"][bi] == 0:
                                u_cells[bi].add((int(tel["x"][bi] // 128), int(tel["y"][bi] // 128)))
                    else:
                        for bi in range(B):
                            lv, plv = int(tel["level"][bi]), int(prev_tel["level"][bi])
                            if lv == 16: u_min_z = min(u_min_z, float(tel["z"][bi]))
                            if lv == 6 and plv != 6: tot_castle += 1
                            if lv == 6 and float(tel["x"][bi]) < -800 and float(tel["z"][bi]) < 1500: tot_paint += 1
                            if lv == 9 and plv != 9: tot_bob += 1
                            if lv == 9: u_max_y = max(u_max_y, float(tel["y"][bi]))
                            if lv != 1: u_cells[bi].add((lv, int(tel["x"][bi] // 250), int(tel["z"][bi] // 250)))
                        tot_stars = max(tot_stars, int(tel["stars"].max()))
                    prev_tel = tel.copy()

                b_rew[:, T - 1] = 0.0; b_done[:, T - 1] = torch.as_tensor(first, device=dev)
                ret = torch.zeros(B, T, device=dev); g_ret = torch.zeros(B, device=dev)
                for t in reversed(range(T)):
                    g_ret = b_rew[:, t] + args.gamma * (~b_done[:, t]).float() * g_ret
                    ret[:, t] = g_ret
                cont_true = torch.zeros(B, T, 3, device=dev)
                wm_true = cell_to_xy(b_pad[..., 0], jw.stick_xy_tab).norm(dim=-1) > 0.25
                for t in range(T - M):
                    cont_true[:, t, 0] = (b_pblk[:, t:t + M].mean(dim=1) > 0.45).float()
                    cont_true[:, t, 1] = (b_phaz[:, t + 1:t + M + 1].amax(dim=1) > 0.5).float()
                    cont_true[:, t, 2] = (b_phrt[:, t + 1:t + M + 1].amax(dim=1) > 0.5).float()

                for b in range(B):
                    if win_haz[b] > T * 0.25: continue
                    prio = float(win_ev[b] * 3.0 + win_depth[b] * 6.0 + win_teacher[b] * 4.0)
                    if prio >= 2.0:
                        replay.add(prio, {
                            "geo": b_geo[b], "aff": b_aff[b], "mot": b_mot[b], "nov": b_nov[b], "vp": b_vp[b],
                            "ppad": b_ppad[b], "pad": b_pad[b], "sense": b_sense[b], "seg": b_seg[b],
                            "dstep": b_dstep[b], "ret": ret[b].half(),
                        })

            elapsed_min = (time.time() - t_start) / 60.0
            bh = ((upd + 1) * B * T) / 36000.0
            if teacher is not None:
                rec = teacher.poll(graph)
                if rec: print(f"[teacher] {json.dumps(rec)}", flush=True)
                if teacher.should_call(elapsed_min, graph.n):
                    teacher.submit(graph, elapsed_min, bh)

            jw.train()
            llat_l, lval_l = [], []
            z_dummy4 = torch.zeros(args.minibatch, T, 4, device=dev)
            z_dummy2 = torch.zeros(args.minibatch, T, 2, device=dev)
            for _ in range(args.epochs):
                perm = torch.randperm(B, device=dev)
                for i0 in range(0, B, args.minibatch):
                    idx = perm[i0:i0 + args.minibatch]
                    with torch.autocast("cuda", torch.bfloat16):
                        c_seq, z_seq = jw.forward_context(b_geo[idx], b_aff[idx], b_mot[idx], b_nov[idx], b_ppad[idx], b_sense[idx], b_seg[idx])
                        with torch.no_grad():
                            z_tgt = jw.encode_state(b_geo[idx], b_aff[idx], b_mot[idx], b_nov[idx], ema=True)
                        _, l_lat, l_phys, _, _, _ = jw.jepa_losses(
                            c_seq, z_seq, z_tgt, b_pad[idx], b_ppad[idx], b_seg[idx],
                            z_dummy4[:len(idx)], z_dummy4[:len(idx)], z_dummy2[:len(idx)], cont_true[idx], wm_true[idx],
                            unroll_k=2, has_physics=False,
                        )
                        l_prox, _ = _prox_loss(jw.prox, b_vp[idx], b_seg[idx], b_dstep[idx])
                        _, _, _, _, v_hat = jw.step_latent(z_seq, c_seq, b_pad[idx])
                        l_val = F.smooth_l1_loss(v_hat, ret[idx].clamp(-5.0, 15.0))
                        loss = 0.5 * l_lat + 0.5 * l_phys + 0.2 * l_prox + 1.0 * l_val
                        if len(replay) >= 2:
                            rb = replay.sample(min(args.minibatch, len(replay)), dev)
                            cr, zr = jw.forward_context(rb["geo"], rb["aff"], rb["mot"], rb["nov"], rb["ppad"], rb["sense"], rb["seg"])
                            _, _, _, _, vr_hat = jw.step_latent(zr, cr, rb["pad"])
                            loss = loss + 0.8 * F.smooth_l1_loss(vr_hat, rb["ret"].float().clamp(-5.0, 15.0))

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p_ for p_ in jw.parameters() if p_.requires_grad], 1.0)
                    opt.step()
                    if ck is None:
                        jw.update_ema(0.995)
                    llat_l.append(float(l_lat.detach())); lval_l.append(float(l_val.detach()))

            upd += 1
            bh = (upd * B * T) / 36000.0
            fps = (B * T) / max(time.perf_counter() - t_u0, 1e-6)
            row = {
                "upd": upd, "bh": round(bh, 3), "min": round((time.time() - t_start) / 60, 2), "fps": round(fps, 1),
                "rew": round(u_rew / (B * T), 4), "r_ev": round(u_ev / (B * T), 4), "deaths": u_deaths,
                "cells": round(float(np.mean([len(c) for c in u_cells])), 2),
                "g_nodes": graph.n, "rep": len(replay), "llm_calls": teacher.calls_made if teacher else 0,
                "l_lat": round(float(np.mean(llat_l)), 3), "l_val": round(float(np.mean(lval_l)), 3),
            }
            if args.game == "doom":
                row.update(u_frags=u_frags, u_hits=u_hits, u_dmg=u_dmg, tot_frags=tot_frags, tot_hits=tot_hits, tot_dmg=tot_dmg)
            else:
                row.update(castle=tot_castle, paint_t=tot_paint, bob=tot_bob, stars=tot_stars,
                           min_z=round(u_min_z, 1) if u_min_z < 1e8 else None,
                           max_y=round(u_max_y, 1) if u_max_y > -1e8 else None)
            line = json.dumps(row)
            print(line, flush=True)
            with open(out / "log.jsonl", "a") as fh:
                fh.write(line + "\n")

            if upd % args.save_every == 0:
                ck_out = {"jw": jw.state_dict(), "jw_cfg": jw.cfg, "eye": eye.state_dict(),
                          "update": upd, "bh": bh, "game": args.game, "resume": args.resume,
                          "llm_calls": teacher.calls_made if teacher else 0}
                torch.save(ck_out, out / "latest.pt")
                torch.save(ck_out, out / f"ckpt_u{upd:04d}.pt")
    finally:
        if teacher is not None:
            teacher.close()
        env.close()

    ck_out = {"jw": jw.state_dict(), "jw_cfg": jw.cfg, "eye": eye.state_dict(),
              "update": upd, "bh": (upd * B * T) / 36000.0, "game": args.game, "resume": args.resume,
              "llm_calls": teacher.calls_made if teacher else 0}
    torch.save(ck_out, out / "latest.pt")
    torch.save(ck_out, out / "final.pt")
    print(f"[done] saved {out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
