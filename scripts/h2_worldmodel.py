import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.adapter.base import CELLS, stick_dir
from couch.brain.backbone import FrozenProjector, VJEPA2Backbone
from couch.brain.world_model import (
    ActionWorldModel, ContrastiveGoalBrain, build_stick_table, encode_pad, wm_empowerment, wm_loss,
)


def decode_body(npz_path):
    z = np.load(npz_path)
    jpg, off = z["jpg"], z["off"]
    n = len(off) - 1
    frames = np.empty((n, 240, 320, 3), dtype=np.uint8)
    for i in range(n):
        bgr = cv2.imdecode(jpg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)
        frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = {"frames": frames, "pad": z["pad"], "first": z["first"]}
    for k in z.files:
        if k.startswith("t_"):
            out[k[2:]] = z[k]
    return out


def roc_auc(y_true, scores):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = (y == 1), (y == 0)
    np_, nn_ = int(pos.sum()), int(neg.sum())
    if np_ == 0 or nn_ == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    _, idx, counts = np.unique(s[order], return_index=True, return_counts=True)
    for i0, c in zip(idx, counts):
        if c > 1:
            ranks[order[i0:i0 + c]] = i0 + 1 + (c - 1) / 2.0
    return float((ranks[pos].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn_))


@torch.inference_mode()
def extract_or_load_latents(game, data_dir, cache_path, device, batch_size=24):
    cache_path = Path(cache_path)
    if cache_path.is_file():
        print(f"[{game}] Loading cached V-JEPA 2 latents from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    paths = sorted((Path(data_dir) / game).glob("body_*.npz"))
    bodies = [decode_body(p) for p in paths]
    N_b, T = len(bodies), len(bodies[0]["frames"])
    print(f"[{game}] Extracting dense 10 Hz V-JEPA 2 T=8 4x4 latents for {N_b}x{T} frames on {device}...", flush=True)
    t0 = time.time()
    bb = VJEPA2Backbone(device, batch_size=1, clip_t=8, hw=(256, 256), use_graph=False)
    dev = torch.device(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    offsets = np.arange(-7, 1, dtype=np.int64)

    last_all = torch.empty((N_b, T, 16, 1024), dtype=torch.float16)
    delta_all = torch.empty((N_b, T, 16, 1024), dtype=torch.float16)
    pads_all = np.stack([bd["pad"] for bd in bodies], axis=0)
    first_all = np.stack([bd["first"] for bd in bodies], axis=0)
    telem = {k: np.stack([bd[k] for bd in bodies], axis=0) for k in bodies[0] if k not in ("frames", "pad", "first")}

    for b_idx, bd in enumerate(bodies):
        fr = bd["frames"]
        pre = torch.empty((T, 3, 256, 256), device=dev, dtype=torch.bfloat16)
        for i in range(0, T, 128):
            x = torch.from_numpy(fr[i:i + 128]).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
            x = F.interpolate(x, (256, 256), mode="bilinear", align_corners=False)
            pre[i:i + 128] = ((x - mean) / std).to(torch.bfloat16)
        # Respect episode boundaries inside clips
        first_b = bd["first"]
        ep_start = np.zeros(T, dtype=np.int64)
        cur = 0
        for t in range(T):
            if first_b[t]:
                cur = t
            ep_start[t] = cur

        for s in range(0, T, batch_size):
            e = min(T, s + batch_size)
            ts = np.arange(s, e, dtype=np.int64)
            fids = np.maximum(ts[:, None] + offsets[None, :], ep_start[ts, None])
            clips = pre[torch.from_numpy(fids).to(dev)]
            l4, d4 = bb.encode_clip_batch(clips)
            last_all[b_idx, s:e] = l4.half().cpu()
            delta_all[b_idx, s:e] = d4.half().cpu()
        del pre
        if (b_idx + 1) % 4 == 0:
            print(f"  [{game}] body {b_idx+1}/{N_b} ({time.time()-t0:.1f}s)", flush=True)

    del bb
    torch.cuda.empty_cache()
    payload = {
        "game": game,
        "last": last_all,
        "delta": delta_all,
        "pad": torch.from_numpy(pads_all),
        "first": torch.from_numpy(first_all),
        "telem": telem,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"[{game}] Cached latents to {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return payload


def valid_starts(first_np, horizon, min_t=10):
    # first_np: (N_b, T) -> list of (b, t) where [t, t+horizon] has no episode cut
    N_b, T = first_np.shape
    out = []
    for b in range(N_b):
        for t in range(min_t, T - horizon - 1):
            if not first_np[b, t + 1:t + horizon + 1].any():
                out.append((b, t))
    return np.array(out, dtype=np.int64)


def make_candidate_actions(nb, device, stick_table):
    # Universal held-action prototypes: still + 8 compass runs + 4 runs with primary button (A/fire) + 2 camera/strafe (C_L/C_R) + 1 secondary button (B)
    compass = [12, 22, 24, 14, 4, 2, 0, 10, 20]  # still + 8 outer directions
    pads = []
    for s in compass:
        p = [s] + [0] * nb
        pads.append(p)
    # 4 cardinal directions + btn0 (A=jump/fire)
    for s in (22, 14, 2, 10):
        p = [s] + [0] * nb
        p[1 + 0] = 1
        pads.append(p)
    # C_LEFT (3) and C_RIGHT (4) camera/strafe (if present)
    if nb >= 5:
        for b_idx in (3, 4):
            p = [12] + [0] * nb
            p[1 + b_idx] = 1
            pads.append(p)
            p2 = [22] + [0] * nb
            p2[1 + b_idx] = 1
            pads.append(p2)
    # btn1 (B=punch/grab/use) with forward
    p = [22] + [0] * nb
    p[1 + 1] = 1
    pads.append(p)
    pads_t = torch.tensor(pads, dtype=torch.long, device=device)
    return pads_t, encode_pad(pads_t, stick_table)


def train_world_model(S, A, tr_pairs, dev, blind=False, steps=2000, batch_size=64, horizon=8, lr=4e-4):
    act_dim = A.shape[-1]
    wm = ActionWorldModel(d_token=S.shape[-1], n_tokens=S.shape[-2], act_dim=act_dim, layers=4, heads=8, dropout=0.1).to(dev)
    opt = torch.optim.AdamW(wm.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(42 if not blind else 142)
    n_tr = len(tr_pairs)
    t_off = torch.arange(horizon + 1, device=dev)
    a_off = torch.arange(horizon, device=dev)

    t0 = time.time()
    wm.train()
    for step in range(1, steps + 1):
        idx = rng.integers(0, n_tr, size=batch_size)
        b_idx = torch.from_numpy(tr_pairs[idx, 0]).to(dev)
        t_idx = torch.from_numpy(tr_pairs[idx, 1]).to(dev)
        s_seq = S[b_idx[:, None], t_idx[:, None] + t_off[None, :]]
        a_seq = A[b_idx[:, None], t_idx[:, None] + a_off[None, :]]
        if blind:
            a_seq = torch.zeros_like(a_seq)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss, info = wm_loss(wm, s_seq, a_seq, n_cf=7, tau=0.15, nce_w=0.0 if blind else 0.15)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            tag = "WM_blind" if blind else "WM_act"
            print(f"    [{tag}] step {step}/{steps} ({time.time()-t0:.1f}s) state={info['l_state']:.4f} cos_d={info['cos_d_last']:.3f} nce_acc={info['nce_acc']:.3f}", flush=True)
    wm.eval()
    return wm


@torch.no_grad()
def eval_world_model(game, wm_act, wm_blind, S, A, pads_all, telem, te_pairs, dev, horizon=8):
    """Comprehensive held-out odd-body falsifier for Hazard 2A."""
    rng = np.random.default_rng(999)
    # Sample up to 2,400 held-out windows evenly across odd bodies
    sel = rng.choice(len(te_pairs), size=min(2400, len(te_pairs)), replace=False)
    pairs = te_pairs[sel]
    B_all = len(pairs)
    t_off = torch.arange(horizon + 1, device=dev)
    a_off = torch.arange(horizon, device=dev)

    # Compute telemetry displacement for moving vs blocked split (eval-only!)
    pos = telem["pos"]
    dists = np.zeros(B_all, dtype=np.float32)
    yaw_chg = np.zeros(B_all, dtype=np.float32)
    pushing = np.zeros(B_all, dtype=bool)
    held_stick = np.zeros(B_all, dtype=bool)
    btn_held = np.zeros(B_all, dtype=bool)
    act_switch = np.zeros(B_all, dtype=bool)
    valid_play = np.ones(B_all, dtype=bool)

    for i, (b, t) in enumerate(pairs):
        act_switch[i] = bool((pads_all[b, t] != pads_all[b, max(0, t - 2)]).any())
        if game == "sm64":
            dp = pos[b, t + horizon] - pos[b, t]
            dists[i] = float(np.hypot(dp[0], dp[2]))
            ya = float(telem["cam_yaw"][b, t]) * (360.0 / 65536.0)
            yb = float(telem["cam_yaw"][b, t + horizon]) * (360.0 / 65536.0)
            yaw_chg[i] = abs((yb - ya + 180.0) % 360.0 - 180.0)
            valid_play[i] = int(telem["level"][b, t]) in (9, 16, 6)
            rings = [stick_dir(int(pads_all[b, t + k, 0]))[2] for k in range(horizon)]
            pushing[i] = all(r >= 1 for r in rings)
            held_stick[i] = bool((pads_all[b, t:t + horizon, 0] == pads_all[b, t, 0]).all() and rings[0] >= 1)
            btn_held[i] = bool((pads_all[b, t:t + horizon, 1:] > 0).any(axis=-1).sum() >= 3)
        else:
            dp = pos[b, t + horizon] - pos[b, t]
            dists[i] = float(np.hypot(dp[0], dp[1]))
            ya = float(telem["angle"][b, t])
            yb = float(telem["angle"][b, t + horizon])
            yaw_chg[i] = abs((yb - ya + 180.0) % 360.0 - 180.0)
            valid_play[i] = not bool(telem["dead"][b, t:t + horizon + 1].any())
            uy_r = [stick_dir(int(pads_all[b, t + k, 0])) for k in range(horizon)]
            pushing[i] = all(abs(u[1]) > 0.3 and u[2] >= 1 for u in uy_r) or bool((pads_all[b, t:t + horizon, 1 + 3] > 0).all()) or bool((pads_all[b, t:t + horizon, 1 + 4] > 0).all())
            held_stick[i] = bool((pads_all[b, t:t + horizon, 0] == pads_all[b, t, 0]).all() and uy_r[0][2] >= 1)
            btn_held[i] = bool((pads_all[b, t:t + horizon, 1:] > 0).any(axis=-1).sum() >= 3)

    # Batched rollout predictions
    mse_copy, mse_blind, mse_act = [], [], []
    cosd_blind, cosd_act = [], []
    act_nce8_hits = []
    stick4_hits = []
    btn2_hits = []
    emp_scores = []

    nb = pads_all.shape[-1] - 1
    stick_tab = build_stick_table(dev)
    _, cand_vecs = make_candidate_actions(nb, dev, stick_tab)

    bs = 128
    for s0_i in range(0, B_all, bs):
        e0_i = min(B_all, s0_i + bs)
        p_sub = pairs[s0_i:e0_i]
        b_idx = torch.from_numpy(p_sub[:, 0]).to(dev)
        t_idx = torch.from_numpy(p_sub[:, 1]).to(dev)
        s_seq = S[b_idx[:, None], t_idx[:, None] + t_off[None, :]]  # (B, H+1, 16, D)
        a_seq = A[b_idx[:, None], t_idx[:, None] + a_off[None, :]]  # (B, H, A)
        s0 = s_seq[:, 0]
        tgt = s_seq[:, 1:]

        with torch.autocast("cuda", torch.bfloat16):
            p_act = wm_act.rollout(s0, a_seq).float()
            p_blind = wm_blind.rollout(s0, torch.zeros_like(a_seq)).float()
            emp = wm_empowerment(wm_act, s0, cand_vecs, horizon=6).float()
        emp_scores.append(emp.cpu().numpy())

        s0_exp = s0[:, None].expand_as(tgt)
        mse_copy.append(((s0_exp - tgt) ** 2).mean(dim=(2, 3)).cpu().numpy())
        mse_blind.append(((p_blind - tgt) ** 2).mean(dim=(2, 3)).cpu().numpy())
        mse_act.append(((p_act - tgt) ** 2).mean(dim=(2, 3)).cpu().numpy())

        dt = (tgt - s0_exp).flatten(2)
        cosd_blind.append(F.cosine_similarity((p_blind - s0_exp).flatten(2), dt, dim=-1).cpu().numpy())
        cosd_act.append(F.cosine_similarity((p_act - s0_exp).flatten(2), dt, dim=-1).cpu().numpy())

        # Action-contrastive 8-way retrieval at horizon h = 5 (0.5 s) and h = 7 (0.8 s)
        B = len(p_sub)
        h_eval = horizon - 1
        cf_list = []
        for k in range(7):
            perm = (torch.arange(B, device=dev) + (k * 13 + 3)) % B
            cf_list.append(a_seq[perm])
        cf_a = torch.stack(cf_list, dim=1)  # (B, 7, H, A)
        with torch.autocast("cuda", torch.bfloat16):
            cf_p = wm_act.rollout(s0[:, None].expand(B, 7, 16, -1).reshape(B * 7, 16, -1), cf_a.reshape(B * 7, horizon, -1)).float()[:, h_eval].view(B, 7, 16, -1)
        cand = torch.cat([p_act[:, h_eval:h_eval + 1], cf_p], dim=1)  # (B, 8, 16, D)
        cd = F.normalize((cand - s0[:, None]).flatten(2), dim=-1)
        td = F.normalize((tgt[:, h_eval] - s0).flatten(1), dim=-1).unsqueeze(1)
        cs = F.normalize(cand.flatten(2), dim=-1)
        ts = F.normalize(tgt[:, h_eval].flatten(1), dim=-1).unsqueeze(1)
        scores8 = 0.5 * (cd * td).sum(-1) + 0.5 * (cs * ts).sum(-1)
        # Only count items where all 7 counterfactuals differ from true action
        a_diff = (cf_a - a_seq[:, None]).abs().mean(dim=(-1, -2))
        mask8 = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), a_diff > 0.08], dim=1)
        scores8 = scores8.masked_fill(~mask8, -1e4)
        valid8 = (a_diff > 0.08).all(dim=1)
        hit8 = (scores8.argmax(-1) == 0).float()
        act_nce8_hits.append(np.where(valid8.cpu().numpy(), hit8.cpu().numpy(), np.nan))

        # 4-way Stick-direction sensitivity (same buttons, 0 / 90 / 180 / 270 deg stick rotation — chance = 25%!)
        a90 = a_seq.clone(); a90[..., 0], a90[..., 1] = -a_seq[..., 1], a_seq[..., 0]
        a180 = a_seq.clone(); a180[..., 0], a180[..., 1] = -a_seq[..., 0], -a_seq[..., 1]
        a270 = a_seq.clone(); a270[..., 0], a270[..., 1] = a_seq[..., 1], -a_seq[..., 0]
        s4_a = torch.stack([a_seq, a90, a180, a270], dim=1)
        with torch.autocast("cuda", torch.bfloat16):
            s4_p = wm_act.rollout(s0[:, None].expand(B, 4, 16, -1).reshape(B * 4, 16, -1), s4_a.reshape(B * 4, horizon, -1)).float()[:, h_eval].view(B, 4, 16, -1)
        sc4 = 0.5 * (F.normalize((s4_p - s0[:, None]).flatten(2), dim=-1) * td).sum(-1) + 0.5 * (F.normalize(s4_p.flatten(2), dim=-1) * ts).sum(-1)
        stick4_hits.append((sc4.argmax(-1) == 0).float().cpu().numpy())

        # 2-way Button sensitivity (EXACT same stick, true buttons vs zeroed buttons — chance = 50%!)
        a_nobtn = a_seq.clone()
        a_nobtn[..., 3:] = 0.0
        with torch.autocast("cuda", torch.bfloat16):
            p_nobtn = wm_act.rollout(s0, a_nobtn).float()[:, h_eval]
        b2_p = torch.stack([p_act[:, h_eval], p_nobtn], dim=1)
        sc2 = 0.5 * (F.normalize((b2_p - s0[:, None]).flatten(2), dim=-1) * td).sum(-1) + 0.5 * (F.normalize(b2_p.flatten(2), dim=-1) * ts).sum(-1)
        btn2_hits.append((sc2.argmax(-1) == 0).float().cpu().numpy())

    mse_copy = np.concatenate(mse_copy, 0)
    mse_blind = np.concatenate(mse_blind, 0)
    mse_act = np.concatenate(mse_act, 0)
    cosd_blind = np.concatenate(cosd_blind, 0)
    cosd_act = np.concatenate(cosd_act, 0)
    act_nce8 = np.concatenate(act_nce8_hits, 0)
    stick4 = np.concatenate(stick4_hits, 0)
    btn2 = np.concatenate(btn2_hits, 0)
    emp_all = np.concatenate(emp_scores, 0)

    mov_thr = 100.0 if game == "sm64" else 80.0
    blk_thr = 25.0 if game == "sm64" else 20.0
    m_mov = valid_play & (dists > mov_thr)
    m_blk = valid_play & pushing & (dists < blk_thr) & (yaw_chg < 10.0)
    m_open = valid_play & pushing & (dists > mov_thr) & (yaw_chg < 10.0)

    # Empowerment AUC: higher empowerment in open space (y=1) than wall-blocked (y=0)
    emp_mask = m_open | m_blk
    emp_y = m_open[emp_mask].astype(np.int64)
    emp_auc = roc_auc(emp_y, emp_all[emp_mask]) if emp_mask.sum() > 20 else float("nan")

    out = {
        "n_eval": int(B_all),
        "n_moving": int(m_mov.sum()),
        "n_blocked_matched_yaw": int(m_blk.sum()),
        "n_open_matched_yaw": int(m_open.sum()),
        "mse_by_h": {
            f"h{h+1}": {
                "copy_all": round(float(mse_copy[:, h].mean()), 4),
                "blind_all": round(float(mse_blind[:, h].mean()), 4),
                "act_all": round(float(mse_act[:, h].mean()), 4),
                "copy_moving": round(float(mse_copy[m_mov, h].mean()), 4),
                "blind_moving": round(float(mse_blind[m_mov, h].mean()), 4),
                "act_moving": round(float(mse_act[m_mov, h].mean()), 4),
                "copy_blocked": round(float(mse_copy[m_blk, h].mean()), 4) if m_blk.any() else None,
                "act_blocked": round(float(mse_act[m_blk, h].mean()), 4) if m_blk.any() else None,
            }
            for h in (1, 4, horizon - 1)
        },
        "delta_cos_h8": {
            "blind_all": round(float(cosd_blind[:, -1].mean()), 4),
            "act_all": round(float(cosd_act[:, -1].mean()), 4),
            "blind_moving": round(float(cosd_blind[m_mov, -1].mean()), 4),
            "act_moving": round(float(cosd_act[m_mov, -1].mean()), 4),
            "blind_switch": round(float(cosd_blind[valid_play & act_switch, -1].mean()), 4),
            "act_switch": round(float(cosd_act[valid_play & act_switch, -1].mean()), 4),
        },
        "action_contrastive_8way_acc": round(float(np.nanmean(act_nce8[valid_play])), 4),
        "action_contrastive_8way_moving_acc": round(float(np.nanmean(act_nce8[m_mov])), 4),
        "stick_4way_rot_acc": round(float(stick4[valid_play & held_stick].mean()), 4) if (valid_play & held_stick).any() else None,
        "stick_4way_n": int((valid_play & held_stick).sum()),
        "button_2way_held_acc": round(float(btn2[valid_play & btn_held].mean()), 4) if (valid_play & btn_held).any() else None,
        "button_2way_held_n": int((valid_play & btn_held).sum()),
        "empowerment_open_vs_blocked_auc": round(emp_auc, 4),
        "empowerment_open_mean": round(float(emp_all[m_open].mean()), 4) if m_open.any() else None,
        "empowerment_blocked_mean": round(float(emp_all[m_blk].mean()), 4) if m_blk.any() else None,
    }
    return out


def train_and_eval_goal_brain(game, wm_act, S, A, pads_all, first_np, dev, steps=1200, batch_size=128, lr=4e-4):
    """Train Contrastive RL Critic + Hindsight Goal Policy (+ H3 WM imagination) on even bodies; eval on odd bodies."""
    N_b, T = first_np.shape
    nb = pads_all.shape[-1] - 1
    stick_tab = build_stick_table(dev)
    brain = ContrastiveGoalBrain(d_token=S.shape[-1], n_tokens=S.shape[-2], stick_n=CELLS, n_buttons=nb, act_dim=A.shape[-1]).to(dev)
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Precompute episode end index for every (b, t) so hindsight goals NEVER cross episode boundaries!
    ep_end = np.zeros((N_b, T), dtype=np.int64)
    for b in range(N_b):
        end = T - 1
        for t in range(T - 1, -1, -1):
            ep_end[b, t] = end
            if first_np[b, t]:
                end = t - 1

    tr_bodies = [b for b in range(N_b) if b % 2 == 0]
    te_bodies = [b for b in range(N_b) if b % 2 == 1]

    def sample_hindsight_batch(body_list, B, rng, min_dt=3, max_dt=35):
        bs = rng.choice(body_list, size=B)
        ts = rng.integers(10, T - min_dt - 2, size=B)
        hi = np.minimum(ep_end[bs, ts], ts + max_dt)
        # Ensure at least min_dt room
        bad = hi < ts + min_dt
        if bad.any():
            ts[bad] = np.maximum(10, ep_end[bs[bad], ts[bad]] - min_dt - 5)
            hi = np.minimum(ep_end[bs, ts], ts + max_dt)
        dts = np.array([rng.integers(min_dt, max(min_dt + 1, int(h - t) + 1)) for t, h in zip(ts, hi)], dtype=np.int64)
        gs = np.minimum(ts + dts, T - 1)
        b_t = torch.from_numpy(bs).to(dev)
        t_t = torch.from_numpy(ts).to(dev)
        g_t = torch.from_numpy(gs).to(dev)
        return S[b_t, t_t], A[b_t, t_t], pads_all[b_t, t_t], S[b_t, g_t]

    cand_pads, cand_vecs = make_candidate_actions(nb, dev, stick_tab)
    rng = np.random.default_rng(2026)
    t0 = time.time()
    brain.train()
    for step in range(1, steps + 1):
        s_t, a_t, pad_t, g_t = sample_hindsight_batch(tr_bodies, batch_size, rng)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            l_crl, info = brain.crl_loss(s_t, a_t, g_t)
            # Advantage-weighted hindsight policy regression
            adv_w = (info["adv"].clamp(-3.0, 4.0) * 0.5).exp().clamp(0.25, 4.0)
            l_pol, pol_acc = brain.policy_loss(s_t, g_t, pad_t, weights=adv_w)

            # H3-legal World-Model Imagination Hindsight augmentation (32 imagined trajectories per step!)
            if step > 400 and step % 2 == 0:
                with torch.no_grad():
                    s_im0 = s_t[:32]
                    k_idx = torch.randint(0, len(cand_pads), (32,), device=dev)
                    im_pad = cand_pads[k_idx]
                    im_vec = cand_vecs[k_idx][:, None, :].expand(-1, 6, -1)
                    g_im = wm_act.rollout(s_im0, im_vec)[:, -1].detach()
                l_im, _ = brain.policy_loss(s_im0, g_im, im_pad)
                loss = l_crl + l_pol + 0.25 * l_im
            else:
                loss = l_crl + l_pol

        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 625 == 0 or step == steps:
            print(f"    [GoalBrain] step {step}/{steps} ({time.time()-t0:.1f}s) crl_v={info['crl_v_acc']:.3f} crl_q={info['crl_q_acc']:.3f} pol_acc={pol_acc:.3f}", flush=True)

    # Evaluate on held-out ODD bodies!
    brain.eval()
    erng = np.random.default_rng(31415)
    v_accs, q_accs, pol_true_accs, pol_shuf_accs = [], [], [], []
    with torch.no_grad():
        for _ in range(30):
            s_t, a_t, pad_t, g_t = sample_hindsight_batch(te_bodies, 64, erng)
            _, info = brain.crl_loss(s_t, a_t, g_t)
            v_accs.append(info["crl_v_acc"])
            q_accs.append(info["crl_q_acc"])
            _, acc_true = brain.policy_loss(s_t, g_t, pad_t)
            # Goal-shuffled control: same s_t, wrong goal g_shuf!
            g_shuf = g_t[torch.randperm(len(g_t), device=dev)]
            _, acc_shuf = brain.policy_loss(s_t, g_shuf, pad_t)
            pol_true_accs.append(acc_true)
            pol_shuf_accs.append(acc_shuf)

        # Benchmark single-body MPC + policy decision latency (H5 check!)
        s1 = S[0:1, 20]
        g1 = S[0:1, 35]
        for _ in range(5):
            brain.act_mpc(wm_act, s1, g1, cand_pads, stick_tab, horizon=5)
        torch.cuda.synchronize(dev)
        t_mpc = []
        for _ in range(40):
            ts0 = time.perf_counter()
            brain.act_mpc(wm_act, s1, g1, cand_pads, stick_tab, horizon=5)
            torch.cuda.synchronize(dev)
            t_mpc.append((time.perf_counter() - ts0) * 1000.0)
        t_mpc.sort()

    res = {
        "crl_v_1of64_acc": round(float(np.mean(v_accs)), 4),
        "crl_q_1of64_acc": round(float(np.mean(q_accs)), 4),
        "chance_1of64": round(1.0 / 64.0, 4),
        "policy_true_goal_stick_acc": round(float(np.mean(pol_true_accs)), 4),
        "policy_wrong_goal_stick_acc": round(float(np.mean(pol_shuf_accs)), 4),
        "mpc_B1_p50_ms": round(t_mpc[len(t_mpc) // 2], 3),
        "mpc_B1_p95_ms": round(t_mpc[int(len(t_mpc) * 0.95)], 3),
    }
    return brain, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=["sm64", "doom"])
    p.add_argument("--data", default="runs/lab/H1-backbone/20261201/data")
    p.add_argument("--out", default="runs/lab/H2-worldmodel/20261201")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--wm-steps", type=int, default=2000)
    p.add_argument("--goal-steps", type=int, default=1200)
    args = p.parse_args()

    dev = torch.device(args.device)
    out_dir = Path(args.out) / args.game
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = extract_or_load_latents(args.game, args.data, out_dir / "latents.pt", args.device)
    last_all = payload["last"]    # (N_b, T, 16, 1024) fp16
    delta_all = payload["delta"]  # (N_b, T, 16, 1024) fp16
    pads_all = payload["pad"]     # (N_b, T, 1+NB) uint8
    first_np = payload["first"].numpy()
    telem = payload["telem"]

    # Fit FrozenProjector STRICTLY on train (even) bodies!
    N_b = last_all.shape[0]
    even_b = [b for b in range(N_b) if b % 2 == 0]
    proj = FrozenProjector(d_in=1024, k_each=128).to(dev)
    proj.fit(last_all[even_b].to(dev), delta_all[even_b].to(dev))

    # Project all bodies to frozen whitened (N_b, T, 16, 256) on GPU
    S = torch.empty((N_b, last_all.shape[1], 16, 256), device=dev, dtype=torch.float32)
    with torch.no_grad():
        for b in range(N_b):
            S[b] = proj(last_all[b].to(dev), delta_all[b].to(dev))
    stick_tab = build_stick_table(dev)
    pads_gpu = pads_all.to(dev)
    A = encode_pad(pads_gpu, stick_tab)

    all_pairs = valid_starts(first_np, horizon=8, min_t=10)
    tr_pairs = all_pairs[all_pairs[:, 0] % 2 == 0]
    te_pairs = all_pairs[all_pairs[:, 0] % 2 == 1]
    print(f"[{args.game}] Valid 8-step windows: train={len(tr_pairs)} (even bodies), test={len(te_pairs)} (odd bodies)", flush=True)

    print(f"[{args.game}] Training ActionWorldModel (real actions)...", flush=True)
    wm_act = train_world_model(S, A, tr_pairs, dev, blind=False, steps=args.wm_steps)
    print(f"[{args.game}] Training ActionWorldModel (blind control, zero actions)...", flush=True)
    wm_blind = train_world_model(S, A, tr_pairs, dev, blind=True, steps=args.wm_steps)

    wm_eval = eval_world_model(args.game, wm_act, wm_blind, S, A, pads_all.numpy(), telem, te_pairs, dev, horizon=8)
    print(f"\n[{args.game}] === HAZARD 2A (WORLD MODEL & EMPOWERMENT) ===", flush=True)
    print(json.dumps(wm_eval, indent=2), flush=True)

    print(f"\n[{args.game}] Training ContrastiveGoalBrain (+ H3 WM imagination)...", flush=True)
    brain, goal_eval = train_and_eval_goal_brain(args.game, wm_act, S, A, pads_gpu, first_np, dev, steps=args.goal_steps)
    print(f"\n[{args.game}] === HAZARD 2B-OFFLINE (CONTRASTIVE CRITIC & HINDSIGHT POLICY) ===", flush=True)
    print(json.dumps(goal_eval, indent=2), flush=True)

    # Save checkpoints for live closed-loop goal-reaching test!
    torch.save({
        "game": args.game,
        "nb": pads_all.shape[-1] - 1,
        "proj": proj.state_dict(),
        "wm": wm_act.state_dict(),
        "brain": brain.state_dict(),
    }, out_dir / "h2_ckpt.pt")

    summary = {"game": args.game, "wm": wm_eval, "goal_offline": goal_eval}
    (out_dir / "h2_offline.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.game}] Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
