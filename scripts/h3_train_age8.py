import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.age8_core import Age8Core
from couch.brain.backbone import VJEPA2Backbone
from couch.brain.world_model import build_stick_table, encode_pad
from couch.sim.proc3d import Proc3DEnv

STILL = STICK["center"]
OUTER_CELLS = [0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24]


def ray_clearance_8(env):
    """Compute 8-direction horizontal clearance around each agent inside Proc3D (for sim teacher only)."""
    B, dev = env.n, env.device
    angles = torch.linspace(0.0, 2 * math.pi * (7 / 8), 8, device=dev)  # world yaw angles
    # Sample points along each ray at distances 0.8 .. 6.0 m
    dists = torch.linspace(0.7, 6.0, 12, device=dev)  # (12,)
    px = env.pos[:, 0:1, None] + torch.sin(angles)[None, :, None] * dists[None, None, :]  # (B, 8, 12)
    pz = env.pos[:, 2:3, None] + torch.cos(angles)[None, :, None] * dists[None, None, :]
    # Check collision with boxes & arena bounds
    bmin = env.box_min[:, None, None, :, :]  # (B, 1, 1, K, 3)
    bmax = env.box_max[:, None, None, :, :]
    r = 0.52
    hit_box = (
        (px[..., None] + r > bmin[..., 0]) & (px[..., None] - r < bmax[..., 0]) &
        (pz[..., None] + r > bmin[..., 2]) & (pz[..., None] - r < bmax[..., 2])
    ).any(dim=-1)
    hit = hit_box | (px.abs() > env.arena - 0.6) | (pz.abs() > env.arena - 0.6)  # (B, 8, 12)
    # First hit distance per ray
    first_hit_idx = torch.where(hit, torch.arange(12, device=dev)[None, None, :], torch.full((1, 1, 12), 12, device=dev)).min(dim=-1).values
    clear = first_hit_idx.float() * (5.3 / 12.0) + 0.5  # (B, 8)
    return angles, clear


def invert_binding_to_pad(env, des_fwd, des_lat, des_yaw_rate, stick_xy_tab):
    """Given desired egocentric (fwd, lat, yaw_rate) in [-1, 1], find the pad under env's secret binding."""
    B, dev = env.n, env.device
    is_tank = env.ctrl_mode == 1

    # Desired rotated stick (rx, ry) BEFORE undoing stick_rot & stick_flip
    rx = torch.where(is_tank, des_yaw_rate.clamp(-1.0, 1.0), des_lat.clamp(-1.0, 1.0))
    ry = des_fwd.clamp(-1.0, 1.0)

    # Undo stick_rot (+theta -> -theta) and stick_flip
    c = torch.cos(-env.stick_rot)
    s = torch.sin(-env.stick_rot)
    sx = (rx * c - ry * s) * env.stick_flip
    sy = rx * s + ry * c

    # Snap (sx, sy) to nearest of the 41 stick cells!
    mag = torch.hypot(sx, sy).clamp(max=1.0)
    ux = sx / mag.clamp(min=1e-5)
    uy = sy / mag.clamp(min=1e-5)
    target_xy = torch.stack([ux * mag, uy * mag], dim=-1)  # (B, 2)
    d2 = ((target_xy[:, None, :] - stick_xy_tab[None, :, :]) ** 2).sum(dim=-1)  # (B, CELLS)
    stick_cell = d2.argmin(dim=-1)

    btns = torch.zeros(B, env.nb, dtype=torch.long, device=dev)
    # In tank mode, use strafe buttons if lateral motion requested; in cam-rel, use camL/camR if yaw turn requested
    cam_l_idx = env.btn_map[:, 1]
    cam_r_idx = env.btn_map[:, 2]
    str_l_idx = env.btn_map[:, 3]
    str_r_idx = env.btn_map[:, 4]
    b_arange = torch.arange(B, device=dev)

    want_cam_r = (~is_tank) & (des_yaw_rate > 0.35)
    want_cam_l = (~is_tank) & (des_yaw_rate < -0.35)
    want_str_r = is_tank & (des_lat > 0.35)
    want_str_l = is_tank & (des_lat < -0.35)
    btns[b_arange[want_cam_r], cam_r_idx[want_cam_r]] = 1
    btns[b_arange[want_cam_l], cam_l_idx[want_cam_l]] = 1
    btns[b_arange[want_str_r], str_r_idx[want_str_r]] = 1
    btns[b_arange[want_str_l], str_l_idx[want_str_l]] = 1

    return torch.cat([stick_cell[:, None], btns], dim=-1)


def teacher_pad(env, t, prev_world_dir, stick_xy_tab):
    """Bayes-optimal developmental teacher inside Proc3D:
    - t < 18: binding-independent active control-ID probe sequence (stick UP -> RIGHT -> LEFT -> buttons)
    - t >= 18: escape 3-sided alcoves/corners, navigate open 3D space & approach beacon using secret binding!
    """
    B, dev = env.n, env.device
    probe = torch.zeros(B, 1 + env.nb, dtype=torch.long, device=dev)
    probe[:, 0] = STILL
    if t < 6:
        probe[:, 0] = 22  # UP
    elif t < 12:
        probe[:, 0] = 14  # RIGHT
    elif t < 15:
        probe[:, 0] = 10  # LEFT
        probe[:, 1 + 0] = 1  # probe btn 0
    elif t < 18:
        probe[:, 0] = 2   # DOWN
        probe[:, 1 + 3] = 1  # probe btn 3
    if t < 18:
        return probe, prev_world_dir

    # Open-space + alcove-escape + beacon-approach geometric planner
    angles, clear = ray_clearance_8(env)  # (8,), (B, 8)
    # Direction toward moving beacon (entity 0)
    to_b = env.ent_pos[:, 0] - env.pos
    b_ang = torch.atan2(to_b[:, 0], to_b[:, 2])
    b_align = torch.cos(angles[None, :] - b_ang[:, None])  # (B, 8)
    # Momentum alignment with previous heading (prevents jitter!)
    m_align = torch.cos(angles[None, :] - prev_world_dir[:, None])

    # Score: heavily prioritize open clearance (> 2.5m escapes 3-sided alcoves immediately!), plus beacon + smoothness
    score = clear.clamp(max=4.5) * 1.4 + 0.9 * b_align * (clear > 2.0).float() + 0.65 * m_align
    best_a = angles[score.argmax(dim=-1)]  # (B,) desired world heading

    # Convert desired world heading into camera-egocentric (fwd, lat)
    rel = best_a - env.cam_yaw
    rel = torch.atan2(torch.sin(rel), torch.cos(rel))
    des_fwd = torch.cos(rel)
    des_lat = torch.sin(rel)
    # In tank/FPS mode (ctrl_mode==1), turn cleanly toward desired direction and move forward once roughly aligned!
    is_tank = env.ctrl_mode == 1
    des_yaw_rate = torch.where(is_tank, (rel * 1.8).clamp(-1.0, 1.0), (rel * 0.7).clamp(-1.0, 1.0))
    des_fwd_eff = torch.where(is_tank, torch.where(rel.abs() < 0.85, torch.ones_like(des_fwd), torch.where(rel.abs() > 2.3, -torch.ones_like(des_fwd), torch.zeros_like(des_fwd))), des_fwd)
    des_lat_eff = torch.where(is_tank, torch.zeros_like(des_lat), des_lat)

    pad = invert_binding_to_pad(env, des_fwd_eff, des_lat_eff, des_yaw_rate, stick_xy_tab)
    return pad, best_a


def compute_true_effect(env, cand_pad):
    """Exact binding-conditioned normalized egocentric effect (v_fwd, v_lat, dyaw) of cand_pad for control-ID training."""
    rx, ry, mb = env.decode_controller(cand_pad)
    _, b_camL, b_camR, b_strL, b_strR, _ = mb.unbind(dim=-1)
    is_tank = env.ctrl_mode == 1
    ef_fwd = ry
    ef_lat = torch.where(is_tank, (b_strR - b_strL) * 0.85, rx)
    ef_yaw = torch.where(is_tank, rx + 0.6 * (b_camR - b_camL), b_camR - b_camL)
    return torch.stack([ef_fwd, ef_lat, ef_yaw], dim=-1)


@torch.no_grad()
def collect_round(bb, model, n_episodes, ep_len, beta_expert, device, seed, round_idx):
    dev = torch.device(device)
    B = 32
    n_batches = max(1, n_episodes // B)
    env = Proc3DEnv(n_envs=B, hw=(112, 112), device=device, n_buttons=9, seed=seed + round_idx * 10000)
    stick_tab = build_stick_table(dev)

    vis_all, prev_act_all, tgt_pad_all = [], [], []
    blk_all, ego_all, q_act_all, q_eff_all = [], [], [], []
    esc_ok, esc_tot = 0, 0
    rng = np.random.default_rng(seed + round_idx * 99)

    t0 = time.time()
    for bi in range(n_batches):
        env.reset(randomize_controls=True)
        bb.reset()
        init_pos = env.pos.clone()
        # Track which envs spawned inside the 3-sided alcove (dist from initial wall-facing spot > 3.5m = escaped!)
        prev_dir = env.cam_yaw.clone()
        prev_pad = torch.zeros(B, 10, dtype=torch.long, device=dev)
        prev_pad[:, 0] = STILL

        vis_ep = torch.empty((B, ep_len, 10 * 1024), dtype=torch.float16)
        pact_ep = torch.empty((B, ep_len, 12), dtype=torch.float16)
        tpad_ep = torch.empty((B, ep_len, 10), dtype=torch.uint8)
        blk_ep = torch.empty((B, ep_len), dtype=torch.float16)
        ego_ep = torch.empty((B, ep_len, 4), dtype=torch.float16)
        qa_ep = torch.empty((B, ep_len, 12), dtype=torch.float16)
        qe_ep = torch.empty((B, ep_len, 3), dtype=torch.float16)

        # Streaming window for online student rollout (when model is provided and beta_expert < 1)
        ctx = model.ctx if model is not None else 48
        s_vis = torch.zeros(B, ctx, 10 * 1024, device=dev, dtype=torch.bfloat16)
        s_act = torch.zeros(B, ctx, 12, device=dev, dtype=torch.bfloat16)
        max_disp = torch.zeros(B, device=dev)

        for t in range(ep_len):
            imgs = env.render()
            first = np.ones(B, dtype=bool) if t == 0 else np.zeros(B, dtype=bool)
            l4, d4 = bb.step(imgs, first=first)
            v_feat = Age8Core.summarize_vjepa(l4, d4)  # (B, 10240)
            pa_vec = encode_pad(prev_pad, stick_tab)   # (B, 12)

            # Optimal developmental teacher target at this state
            t_pad, prev_dir = teacher_pad(env, t, prev_dir, env.stick_xy)

            # Sample a random query pad for the In-Context Control-ID head!
            q_pad = torch.zeros(B, 10, dtype=torch.long, device=dev)
            q_pad[:, 0] = torch.tensor(rng.choice(OUTER_CELLS + [STILL], size=B), device=dev)
            if rng.random() < 0.4:
                q_pad[torch.arange(B, device=dev), 1 + torch.randint(0, 9, (B,), device=dev)] = 1
            q_vec = encode_pad(q_pad, stick_tab)
            q_eff = compute_true_effect(env, q_pad)

            # Decide execution action: expert vs student rollout (DAgger)
            if model is not None and beta_expert < 1.0:
                if t < ctx:
                    s_vis[:, t] = v_feat.to(torch.bfloat16)
                    s_act[:, t] = pa_vec.to(torch.bfloat16)
                    cur_l = t + 1
                else:
                    s_vis[:, :-1] = s_vis[:, 1:].clone()
                    s_act[:, :-1] = s_act[:, 1:].clone()
                    s_vis[:, -1] = v_feat.to(torch.bfloat16)
                    s_act[:, -1] = pa_vec.to(torch.bfloat16)
                    cur_l = ctx
                with torch.autocast("cuda", torch.bfloat16):
                    out = model(s_vis[:, :cur_l], s_act[:, :cur_l])
                s_lg = out["stick"][:, -1].float()
                b_lg = out["btn"][:, -1].float()
                st_s = torch.multinomial((s_lg / 0.7).softmax(-1), 1).squeeze(-1)
                st_b = (torch.rand_like(b_lg) < torch.sigmoid(b_lg)).long()
                stu_pad = torch.cat([st_s[:, None], st_b], dim=-1)
                use_exp = torch.rand(B, device=dev) < beta_expert
                exec_pad = torch.where(use_exp[:, None], t_pad, stu_pad)
            else:
                exec_pad = t_pad

            info = env.step(exec_pad, auto_reset=False)
            disp = torch.hypot(env.pos[:, 0] - init_pos[:, 0], env.pos[:, 2] - init_pos[:, 2])
            max_disp = torch.maximum(max_disp, disp)

            vis_ep[:, t] = v_feat.half().cpu()
            pact_ep[:, t] = pa_vec.half().cpu()
            tpad_ep[:, t] = t_pad.to(torch.uint8).cpu()
            blk_ep[:, t] = info["blocked"].half().cpu()
            ego_ep[:, t] = torch.stack([info["actual_fwd"], info["actual_lat"], info["actual_dy"], info["actual_dyaw"]], dim=-1).half().cpu()
            qa_ep[:, t] = q_vec.half().cpu()
            qe_ep[:, t] = q_eff.half().cpu()
            prev_pad = exec_pad

        esc_ok += int((max_disp > 4.0).sum().item())
        esc_tot += B
        vis_all.append(vis_ep); prev_act_all.append(pact_ep); tgt_pad_all.append(tpad_ep)
        blk_all.append(blk_ep); ego_all.append(ego_ep); q_act_all.append(qa_ep); q_eff_all.append(qe_ep)

    print(f"  [Round {round_idx} collect] {n_batches*B} eps x {ep_len} ticks in {time.time()-t0:.1f}s | beta={beta_expert:.2f} | disp>4m={esc_ok}/{esc_tot} ({esc_ok/esc_tot:.1%})", flush=True)
    return {
        "vis": torch.cat(vis_all, 0),
        "pact": torch.cat(prev_act_all, 0),
        "tpad": torch.cat(tgt_pad_all, 0),
        "blk": torch.cat(blk_all, 0),
        "ego": torch.cat(ego_all, 0),
        "qa": torch.cat(q_act_all, 0),
        "qe": torch.cat(q_eff_all, 0),
    }


def train_epochs(model, data, dev, steps=1200, batch_size=48, ctx=48, lr=4e-4):
    N_ep, T = data["vis"].shape[:2]
    # Keep dataset on GPU (RTX PRO 5000 has 72 GB -> ~1.3 GB fp16 fits effortlessly for 10x faster training!)
    vis_g = data["vis"].to(dev)
    pact_g = data["pact"].to(dev)
    tpad_g = data["tpad"].to(dev)
    blk_g = data["blk"].to(dev)
    ego_g = data["ego"].to(dev)
    qa_g = data["qa"].to(dev)
    qe_g = data["qe"].to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(777 + steps)
    t_off = torch.arange(ctx, device=dev)
    model.train()
    t0 = time.time()

    for step in range(1, steps + 1):
        # Always include 40% windows starting at t=0 (mastering the 0..4.8s control-ID phase!) + 60% later windows!
        ep_i = torch.from_numpy(rng.integers(0, N_ep, size=batch_size)).to(dev)
        t0_np = np.where(rng.random(batch_size) < 0.40, 0, rng.integers(0, max(1, T - ctx), size=batch_size))
        t0_i = torch.from_numpy(t0_np).to(dev)
        ts = t0_i[:, None] + t_off[None, :]  # (B, ctx)

        v = vis_g[ep_i[:, None], ts].to(torch.bfloat16)
        pa = pact_g[ep_i[:, None], ts].to(torch.bfloat16)
        tp = tpad_g[ep_i[:, None], ts].long()
        blk = blk_g[ep_i[:, None], ts].float()
        ego = ego_g[ep_i[:, None], ts].float()
        qa = qa_g[ep_i[:, None], ts].to(torch.bfloat16)
        qe = qe_g[ep_i[:, None], ts].float()

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = model(v, pa, query_act_seq=qa)
            l_stick = F.cross_entropy(out["stick"].reshape(-1, model.stick_n), tp[..., 0].reshape(-1))
            l_btn = F.binary_cross_entropy_with_logits(out["btn"], (tp[..., 1:] > 0).float())
            l_blk = F.binary_cross_entropy_with_logits(out["blocked"], blk)
            l_ego = F.smooth_l1_loss(out["ego"], ego)
            # Train in-context control-ID head ONLY once enough probe context has elapsed (t >= 14)!
            cid_mask = (ts >= 14).float().unsqueeze(-1)
            l_cid = (F.smooth_l1_loss(out["pred_effect"], qe, reduction="none") * cid_mask).sum() / cid_mask.sum().clamp(min=1.0)
            loss = l_stick + 1.5 * l_btn + 0.5 * l_blk + 0.5 * l_ego + 1.5 * l_cid
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 300 == 0 or step == steps:
            s_acc = float((out["stick"].argmax(-1) == tp[..., 0]).float().mean())
            cid_r = float(F.cosine_similarity(out["pred_effect"][ts >= 14], qe[ts >= 14], dim=-1).mean()) if (ts >= 14).any() else 0.0
            print(f"    [Train] step {step}/{steps} ({time.time()-t0:.1f}s) stick_acc={s_acc:.3f} l_blk={float(l_blk):.3f} l_cid={float(l_cid):.3f} cid_cos={cid_r:.3f}", flush=True)
    model.eval()
    del vis_g, pact_g, tpad_g, blk_g, ego_g, qa_g, qe_g
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/lab/H3-sim2game/20261201/age8_core")
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--eps-per-round", type=int, default=128)
    p.add_argument("--ep-len", type=int, default=120)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    bb = VJEPA2Backbone(args.device, batch_size=32, clip_t=8, hw=(256, 256), use_graph=True)
    model = Age8Core(d=384, layers=6, heads=6, ctx=48, stick_n=CELLS, n_buttons=9, dropout=0.1).to(dev)

    all_data = None
    schedule = [(1, 1.0, 1200, 4e-4), (2, 0.25, 1400, 3e-4), (3, 0.0, 1600, 2e-4)]
    for r_idx, beta, steps, lr in schedule:
        print(f"\n=== DAgger Round {r_idx}/3 (beta={beta}) ===", flush=True)
        d_new = collect_round(bb, model if r_idx > 1 else None, args.eps_per_round, args.ep_len, beta, args.device, seed=30001, round_idx=r_idx)
        if all_data is None:
            all_data = d_new
        else:
            all_data = {k: torch.cat([all_data[k], d_new[k]], dim=0) for k in all_data}
        train_epochs(model, all_data, dev, steps=steps, batch_size=48, ctx=48, lr=lr)
        torch.save({"model": model.state_dict(), "round": r_idx, "cfg": {"d": 384, "layers": 6, "heads": 6, "ctx": 48, "nb": 9}}, out_dir / f"age8_r{r_idx}.pt")

    torch.save({"model": model.state_dict(), "round": 3, "cfg": {"d": 384, "layers": 6, "heads": 6, "ctx": 48, "nb": 9}}, out_dir / "age8_final.pt")
    print("\nSaved final Age8Core checkpoint to", out_dir / "age8_final.pt", flush=True)


if __name__ == "__main__":
    main()
