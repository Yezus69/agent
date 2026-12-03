import copy
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from couch.adapter.fleet import ShardedFleet
from couch.brain.hqgc import DinoPatches, HQGCAgent

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")
ACT_FLAG_SWIMMING = 0x00002000


def ou_explore_step(rng, stick_xy, btn_state):
    rho = 0.90
    stick_xy = rho * stick_xy + math.sqrt(1.0 - rho * rho) * rng.standard_normal(stick_xy.shape)
    q = np.clip(np.round(stick_xy * 2.2), -2, 2).astype(np.int64)
    cell = (q[:, 1] + 2) * 5 + (q[:, 0] + 2)

    p_on = np.array([0.09, 0.02, 0.02, 0.05, 0.05, 0.01, 0.01])
    p_off = np.array([0.25, 0.40, 0.40, 0.25, 0.25, 0.50, 0.50])
    u = rng.random(btn_state.shape)
    turn_on = (btn_state == 0) & (u < p_on)
    turn_off = (btn_state == 1) & (u < p_off)
    btn_state = np.where(turn_on, 1, np.where(turn_off, 0, btn_state))

    acts = np.zeros((len(cell), 1 + len(BUTTONS)), dtype=np.int32)
    acts[:, 0] = cell
    acts[:, 1:] = btn_state
    return acts, stick_xy, btn_state


def gather_windows(patches_tb, bodies, ticks, win=4):
    # patches_tb: (N, T, 64, 768) tensor on GPU
    offs = torch.arange(-win + 1, 1, device=ticks.device)
    t_idx = (ticks[:, None] + offs[None, :]).clamp_min(0)
    b_idx = bodies[:, None].expand(-1, win)
    return patches_tb[b_idx, t_idx]


def roc_auc(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    sum_pos = ranks[:n_pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman_r(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / (denom + 1e-12))


def yaw_diff_deg(y1, y2):
    # SM64 s16 yaw: 65536 = 360 deg
    d = ((y1.astype(np.int32) - y2.astype(np.int32) + 32768) % 65536) - 32768
    return np.abs(d) * (360.0 / 65536.0)


def collect_sm64(out_dir, n_bodies=24, n_ticks=900, seed=42000, gpus=(0, 1)):
    t0 = time.perf_counter()
    sim_dir = out_dir / "collect_sims"
    fleet = ShardedFleet(
        n_bodies, sim_dir, seed, shards=6, framebuffer=(320, 240), gpus=gpus, prefix=(15, 25), buttons=BUTTONS
    )
    rng = np.random.default_rng(seed)
    stick_xy = np.zeros((n_bodies, 2), dtype=np.float64)
    btn_state = np.zeros((n_bodies, len(BUTTONS)), dtype=np.int64)

    frames = np.empty((n_bodies, n_ticks, 240, 320, 3), dtype=np.uint8)
    acts = np.empty((n_bodies, n_ticks, 1 + len(BUTTONS)), dtype=np.int32)
    pos = np.empty((n_bodies, n_ticks, 3), dtype=np.float32)
    level = np.empty((n_bodies, n_ticks), dtype=np.int16)
    cam_yaw = np.empty((n_bodies, n_ticks), dtype=np.int16)
    mario_act = np.empty((n_bodies, n_ticks), dtype=np.uint32)

    try:
        cur_frames = fleet.initial_frames()
        cur_tel = fleet.telem()
        for t in range(n_ticks):
            frames[:, t] = cur_frames
            pos[:, t, 0] = cur_tel["x"]
            pos[:, t, 1] = cur_tel["y"]
            pos[:, t, 2] = cur_tel["z"]
            level[:, t] = cur_tel["level"]
            cam_yaw[:, t] = cur_tel["cam_yaw"]
            mario_act[:, t] = cur_tel["action"]

            a, stick_xy, btn_state = ou_explore_step(rng, stick_xy, btn_state)
            acts[:, t] = a
            cur_frames = fleet.step(a)
            cur_tel = fleet.telem()
    finally:
        fleet.close()

    dt = time.perf_counter() - t0
    in_water = (mario_act & ACT_FLAG_SWIMMING) != 0
    print(
        f"[Collect] {n_bodies}x{n_ticks}={n_bodies*n_ticks} frames in {dt:.1f}s | "
        f"levels={dict(zip(*np.unique(level, return_counts=True)))} | "
        f"water_share={in_water.mean():.3f} | "
        f"pos_range x=[{pos[:,:,0].min():.0f},{pos[:,:,0].max():.0f}] "
        f"y=[{pos[:,:,1].min():.0f},{pos[:,:,1].max():.0f}] z=[{pos[:,:,2].min():.0f},{pos[:,:,2].max():.0f}]",
        flush=True,
    )
    return dict(frames=frames, acts=acts, pos=pos, level=level, cam_yaw=cam_yaw, mario_act=mario_act)


def encode_all_patches(dino, frames, dev):
    t0 = time.perf_counter()
    N, T = frames.shape[:2]
    patches = torch.empty((N, T, 64, dino.dim), dtype=torch.float16, device=dev)
    for b in range(N):
        patches[b] = dino.encode(frames[b])
    torch.cuda.synchronize(dev)
    print(f"[Encode] {N*T} frames -> {tuple(patches.shape)} fp16 in {time.perf_counter()-t0:.1f}s", flush=True)
    return patches


def grad_surgery(model):
    norms = {}
    zeros = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        gn = p.grad.norm().item()
        top = name.split(".")[0]
        norms[top] = norms.get(top, 0.0) + gn * gn
        if gn == 0.0:
            zeros.append(name)
    return {k: round(v ** 0.5, 4) for k, v in norms.items()}, zeros


def train_qrl_and_policy(
    agent,
    patches_train,
    acts_train,
    dev,
    qrl_steps=2500,
    pol_steps=2000,
    batch_size=256,
    train_qrl=True,
    use_raw_cos=False,
    shuffle_goals=False,
    seed=0,
    label="HQGC",
):
    torch.manual_seed(seed)
    N, T = patches_train.shape[:2]
    acts_t = torch.from_numpy(acts_train).to(dev)
    log = []

    if train_qrl:
        opt_qrl = torch.optim.AdamW(
            list(agent.encoder.parameters()) + list(agent.metric.parameters()), lr=3e-4, weight_decay=1e-4
        )
        opt_lam = torch.optim.Adam([agent.log_lam], lr=2e-2)
        t0 = time.perf_counter()
        for step in range(1, qrl_steps + 1):
            b = torch.randint(0, N, (batch_size,), device=dev)
            t = torch.randint(0, T - 9, (batch_size,), device=dev)
            x_t = gather_windows(patches_train, b, t, agent.win)
            x_t1 = gather_windows(patches_train, b, t + 1, agent.win)
            x_t4 = gather_windows(patches_train, b, t + 4, agent.win)
            x_t8 = gather_windows(patches_train, b, t + 8, agent.win)

            primal, dual, st = agent.qrl_loss(x_t, x_t1, x_t4, x_t8)
            opt_qrl.zero_grad(set_to_none=True)
            opt_lam.zero_grad(set_to_none=True)
            (primal + dual).backward()
            if step in (500, qrl_steps):
                gn, z = grad_surgery(agent)
                st["grad_norms"] = gn
                st["zero_grads"] = z
            torch.nn.utils.clip_grad_norm_(
                list(agent.encoder.parameters()) + list(agent.metric.parameters()), 5.0
            )
            opt_qrl.step()
            opt_lam.step()
            with torch.no_grad():
                agent.log_lam.clamp_(-2.0, 6.0)
            if step in (1, 500, 1500, qrl_steps):
                print(
                    f"[{label} QRL {step:4d}] d1={st['d1_mean']:.2f} d4={st['d4_mean']:.2f} "
                    f"d8={st['d8_mean']:.2f} d_rand={st['d_rand_mean']:.1f} viol={st['viol']:.4f} "
                    f"lam={st['lam']:.2f} t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
                log.append({"phase": "qrl", "step": step, **st})

    opt_pol = torch.optim.AdamW(
        list(agent.pi_h.parameters()) + list(agent.pi_l.parameters()), lr=3e-4, weight_decay=1e-4
    )
    t0 = time.perf_counter()
    h_step = 4
    k_sub = 16
    for step in range(1, pol_steps + 1):
        b = torch.randint(0, N, (batch_size,), device=dev)
        t = torch.randint(0, T - k_sub - 1, (batch_size,), device=dev)

        # Low-level goals: 50% same-episode short future [4, 24], 50% random replay state
        half = batch_size // 2
        dt_l = torch.randint(4, 25, (half,), device=dev)
        b_wl = torch.cat([b[:half], torch.randint(0, N, (batch_size - half,), device=dev)])
        t_wl = torch.cat([(t[:half] + dt_l).clamp_max(T - 1), torch.randint(0, T, (batch_size - half,), device=dev)])

        # High-level goals: 50% same-episode far future [16, 180], 50% random replay state
        dt_h = torch.randint(k_sub, 181, (half,), device=dev)
        b_gh = torch.cat([b[:half], torch.randint(0, N, (batch_size - half,), device=dev)])
        t_gh = torch.cat([(t[:half] + dt_h).clamp_max(T - 1), torch.randint(0, T, (batch_size - half,), device=dev)])

        x_t = gather_windows(patches_train, b, t, agent.win)
        x_th = gather_windows(patches_train, b, t + h_step, agent.win)
        x_tk = gather_windows(patches_train, b, t + k_sub, agent.win)
        x_wl = gather_windows(patches_train, b_wl, t_wl, agent.win)
        x_gh = gather_windows(patches_train, b_gh, t_gh, agent.win)

        stick_act = acts_t[b, t, 0]
        btn_act = acts_t[b, t, 1:]

        p_loss, st = agent.policy_loss(
            x_t, x_th, x_tk, x_wl, x_gh, stick_act, btn_act,
            use_raw_cos=use_raw_cos, shuffle_goals=shuffle_goals,
        )
        opt_pol.zero_grad(set_to_none=True)
        p_loss.backward()
        if step in (500, pol_steps):
            gn, z = grad_surgery(agent)
            st["grad_norms"] = gn
            st["zero_grads"] = z
        torch.nn.utils.clip_grad_norm_(list(agent.pi_h.parameters()) + list(agent.pi_l.parameters()), 5.0)
        opt_pol.step()
        if step in (1, 500, 1500, pol_steps):
            print(
                f"[{label} POL {step:4d}] loss_l={st['loss_l']:.3f} loss_h={st['loss_h']:.3f} "
                f"adv_l={st['adv_l_mean']:.2f}±{st['adv_l_std']:.2f} stick_acc={st['stick_acc']:.3f} "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            log.append({"phase": "pol", "step": step, **st})
    return log


@torch.no_grad()
def eval_offline_geometry(agents_dict, patches_eval, data_eval, dev):
    N, T = patches_eval.shape[:2]
    pos = data_eval["pos"]
    level = data_eval["level"]
    cam_yaw = data_eval["cam_yaw"]
    in_water = (data_eval["mario_act"] & ACT_FLAG_SWIMMING) != 0

    # Precompute latent embeddings for all eval frames
    embs = {}
    for name, ag in agents_dict.items():
        ag.eval()
        u_list = []
        for b in range(N):
            ts = torch.arange(T, device=dev)
            bs = torch.full((T,), b, device=dev, dtype=torch.long)
            xs = gather_windows(patches_eval, bs, ts, ag.win)
            u_chunks = []
            for i in range(0, T, 256):
                u_chunks.append(ag.metric.embed(ag.encode_window(xs[i:i + 256])))
            u_list.append(torch.cat(u_chunks, dim=0))
        embs[name] = torch.stack(u_list, dim=0)  # (N, T, D)

    raw_mean = patches_eval.float().mean(dim=2)  # (N, T, 768)
    raw_mean_norm = torch.nn.functional.normalize(raw_mean, dim=-1)
    raw_flat = patches_eval.float().reshape(N, T, -1)

    def pair_dist(metric_name, b1, t1, b2, t2):
        b1t = torch.as_tensor(b1, device=dev, dtype=torch.long)
        t1t = torch.as_tensor(t1, device=dev, dtype=torch.long)
        b2t = torch.as_tensor(b2, device=dev, dtype=torch.long)
        t2t = torch.as_tensor(t2, device=dev, dtype=torch.long)
        if metric_name == "RawDINO-Cos":
            return (1.0 - (raw_mean_norm[b1t, t1t] * raw_mean_norm[b2t, t2t]).sum(-1)).cpu().numpy()
        if metric_name == "RawDINO-PatchL2":
            # compute in chunks to keep memory tiny
            out = []
            for i in range(0, len(b1t), 1024):
                diff = raw_flat[b1t[i:i + 1024], t1t[i:i + 1024]] - raw_flat[b2t[i:i + 1024], t2t[i:i + 1024]]
                out.append(diff.pow(2).mean(-1).sqrt().cpu().numpy())
            return np.concatenate(out)
        ag = agents_dict[metric_name]
        u1 = embs[metric_name][b1t, t1t]
        u2 = embs[metric_name][b2t, t2t]
        return ag.metric.dist_from_embed(u1, u2).cpu().numpy()

    # Build flat pool of Castle Grounds (level == 16) points
    grounds = np.argwhere(level == 16)
    rng = np.random.default_rng(12345)

    # G1: R845 / R899 Camera-Turn vs Physical Travel test
    # Sample 400k candidate pairs and filter into exact pos (far, same view) & neg (same spot, turned view)
    m = len(grounds)
    i1 = rng.integers(0, m, 400000)
    i2 = rng.integers(0, m, 400000)
    b1, t1 = grounds[i1, 0], grounds[i1, 1]
    b2, t2 = grounds[i2, 0], grounds[i2, 1]
    p1, p2 = pos[b1, t1], pos[b2, t2]
    d3d = np.linalg.norm(p1 - p2, axis=-1)
    dyaw = yaw_diff_deg(cam_yaw[b1, t1], cam_yaw[b2, t2])
    dry = (~in_water[b1, t1]) & (~in_water[b2, t2])

    pos_mask = dry & (d3d >= 800.0) & (dyaw <= 35.0)
    neg_mask = dry & (d3d <= 300.0) & (dyaw >= 80.0)
    pos_idx = np.flatnonzero(pos_mask)[:4000]
    neg_idx = np.flatnonzero(neg_mask)[:4000]

    # G2: Asymmetry on real directed transitions (dt in [30, 150], moved >= 600)
    fb_b, fb_t1, fb_t2 = [], [], []
    drop_b, drop_t1, drop_t2 = [], [], []
    for _ in range(20000):
        bi = int(rng.integers(0, N))
        ta = int(rng.integers(0, T - 150))
        tb = ta + int(rng.integers(30, 150))
        if level[bi, ta] != 16 or level[bi, tb] != 16:
            continue
        dist = float(np.linalg.norm(pos[bi, ta] - pos[bi, tb]))
        if dist >= 600.0 and len(fb_b) < 3000:
            fb_b.append(bi); fb_t1.append(ta); fb_t2.append(tb)
        if (pos[bi, ta, 1] - pos[bi, tb, 1] >= 150.0 or (not in_water[bi, ta] and in_water[bi, tb])) and len(drop_b) < 2000:
            drop_b.append(bi); drop_t1.append(ta); drop_t2.append(tb)

    # Spawn-to-water vs water-to-spawn vs spawn-to-far-dry (R921 check)
    spawn_b = np.arange(N)
    spawn_t = np.zeros(N, dtype=np.int64)
    water_pts = np.argwhere((level == 16) & in_water)
    spawn_pos = pos[:, 0].mean(axis=0)
    dist_from_spawn = np.linalg.norm(pos - spawn_pos[None, None, :], axis=-1)
    far_dry_pts = np.argwhere((level == 16) & (~in_water) & (dist_from_spawn >= 1500.0))

    # G3: 3D distance correlation on 10,000 random dry pairs + same-spot clock test
    rand_dry = np.flatnonzero(dry)[:10000]
    same_spot_clock = np.flatnonzero(dry & (b1 == b2) & (d3d <= 200.0) & (np.abs(t2 - t1) >= 250))[:2000]

    results = {
        "counts": {
            "g1_pos": int(len(pos_idx)),
            "g1_neg": int(len(neg_idx)),
            "g2_move": int(len(fb_b)),
            "g2_drop_water": int(len(drop_b)),
            "water_pts": int(len(water_pts)),
            "far_dry_pts": int(len(far_dry_pts)),
            "clock_pairs": int(len(same_spot_clock)),
        },
        "metrics": {},
    }

    for mname in list(agents_dict.keys()) + ["RawDINO-Cos", "RawDINO-PatchL2"]:
        s_pos = pair_dist(mname, b1[pos_idx], t1[pos_idx], b2[pos_idx], t2[pos_idx])
        s_neg = pair_dist(mname, b1[neg_idx], t1[neg_idx], b2[neg_idx], t2[neg_idx])
        auc_r845 = roc_auc(s_pos, s_neg)

        d_fwd = pair_dist(mname, fb_b, fb_t1, fb_b, fb_t2)
        d_bwd = pair_dist(mname, fb_b, fb_t2, fb_b, fb_t1)
        fwd_lt_bwd = float((d_fwd < d_bwd).mean()) if len(d_fwd) else float("nan")

        if len(drop_b):
            dd_fwd = pair_dist(mname, drop_b, drop_t1, drop_b, drop_t2)
            dd_bwd = pair_dist(mname, drop_b, drop_t2, drop_b, drop_t1)
            drop_asym = float((dd_fwd < dd_bwd).mean())
            drop_ratio = float(dd_bwd.mean() / (dd_fwd.mean() + 1e-8))
        else:
            drop_asym, drop_ratio = float("nan"), float("nan")

        # Spawn vs water vs far dry
        d_sp_w, d_w_sp, d_sp_fd = float("nan"), float("nan"), float("nan")
        if len(water_pts) >= 20:
            wi = rng.integers(0, len(water_pts), min(500, len(water_pts)))
            sb = rng.integers(0, N, len(wi))
            st = np.zeros(len(wi), dtype=np.int64)
            d_sp_w = float(pair_dist(mname, sb, st, water_pts[wi, 0], water_pts[wi, 1]).mean())
            d_w_sp = float(pair_dist(mname, water_pts[wi, 0], water_pts[wi, 1], sb, st).mean())
        if len(far_dry_pts) >= 20:
            fi = rng.integers(0, len(far_dry_pts), min(500, len(far_dry_pts)))
            sb = rng.integers(0, N, len(fi))
            st = np.zeros(len(fi), dtype=np.int64)
            d_sp_fd = float(pair_dist(mname, sb, st, far_dry_pts[fi, 0], far_dry_pts[fi, 1]).mean())

        d_rand_m = pair_dist(mname, b1[rand_dry], t1[rand_dry], b2[rand_dry], t2[rand_dry])
        rho_3d = spearman_r(d_rand_m, d3d[rand_dry])

        # Same-spot clock drift
        if len(same_spot_clock):
            c_b = b1[same_spot_clock]
            t_early = np.minimum(t1[same_spot_clock], t2[same_spot_clock])
            t_late = np.maximum(t1[same_spot_clock], t2[same_spot_clock])
            sp_t = np.zeros_like(c_b)
            d_early = pair_dist(mname, c_b, sp_t, c_b, t_early)
            d_late = pair_dist(mname, c_b, sp_t, c_b, t_late)
            clock_drift = float((d_late - d_early).mean() / (d_rand_m.std() + 1e-8))
        else:
            clock_drift = float("nan")

        # Triangle inequality check for learned metrics
        tri_viol = 0.0
        if mname in agents_dict:
            t_idx = rng.integers(0, m, (10000, 3))
            d_xy = pair_dist(mname, grounds[t_idx[:, 0], 0], grounds[t_idx[:, 0], 1], grounds[t_idx[:, 1], 0], grounds[t_idx[:, 1], 1])
            d_yz = pair_dist(mname, grounds[t_idx[:, 1], 0], grounds[t_idx[:, 1], 1], grounds[t_idx[:, 2], 0], grounds[t_idx[:, 2], 1])
            d_xz = pair_dist(mname, grounds[t_idx[:, 0], 0], grounds[t_idx[:, 0], 1], grounds[t_idx[:, 2], 0], grounds[t_idx[:, 2], 1])
            tri_viol = float((d_xz - (d_xy + d_yz)).max())

        results["metrics"][mname] = {
            "G1_R845_auc": round(auc_r845, 4),
            "G1_pos_mean": round(float(s_pos.mean()), 3),
            "G1_neg_mean": round(float(s_neg.mean()), 3),
            "G2_move_fwd_lt_bwd": round(fwd_lt_bwd, 4),
            "G2_move_fwd_mean": round(float(d_fwd.mean()), 2),
            "G2_move_bwd_mean": round(float(d_bwd.mean()), 2),
            "G2_drop_fwd_lt_bwd": round(drop_asym, 4),
            "G2_drop_bwd_over_fwd": round(drop_ratio, 3),
            "G2_spawn_to_water": round(d_sp_w, 2),
            "G2_water_to_spawn": round(d_w_sp, 2),
            "G2_spawn_to_fardry": round(d_sp_fd, 2),
            "G3_spearman_3d": round(rho_3d, 4),
            "G3_clock_drift_sd": round(clock_drift, 4),
            "G4_tri_viol_max": float(f"{tri_viol:.2e}"),
        }
        print(f"[Offline {mname:15s}] {results['metrics'][mname]}", flush=True)

    return results


def select_eval_goals(data_train, patches_train, agent_iqe, dev):
    # Pick two spatially opposite reachable dry-ground target clips from training bodies
    # Strictly eval-only selection: agents ONLY ever receive the raw pixel 4-frame clip!
    pos = data_train["pos"]
    level = data_train["level"]
    in_water = (data_train["mario_act"] & ACT_FLAG_SWIMMING) != 0
    spawn = pos[:, 0].mean(axis=0)

    dry = (level == 16) & (~in_water)
    pts = np.argwhere(dry)
    p = pos[pts[:, 0], pts[:, 1]]
    d_sp = np.linalg.norm(p - spawn[None, :], axis=-1)

    # Goal A: castle-ward / north (smallest z among reachable dry points 1200..2600 from spawn)
    cand_a = np.flatnonzero((d_sp >= 1200.0) & (d_sp <= 2600.0) & (p[:, 2] < spawn[2] - 800.0))
    if len(cand_a) == 0:
        cand_a = np.flatnonzero(d_sp >= 1000.0)
    idx_a = cand_a[int(np.argmin(p[cand_a, 2]))]
    ba, ta = int(pts[idx_a, 0]), int(pts[idx_a, 1])
    pos_a = pos[ba, ta]

    # Goal B: opposite direction from Goal A (far from Goal A >= 2000 AND 1200..2600 from spawn)
    d_a = np.linalg.norm(p - pos_a[None, :], axis=-1)
    cand_b = np.flatnonzero((d_sp >= 1200.0) & (d_sp <= 2600.0) & (d_a >= 2000.0))
    if len(cand_b) == 0:
        cand_b = np.flatnonzero(d_a >= 1500.0)
    # Pick one well-visited direction (median height, away from edge)
    idx_b = cand_b[int(np.argmax(d_a[cand_b] - 0.3 * np.abs(d_sp[cand_b] - 1800.0)))]
    bb, tb = int(pts[idx_b, 0]), int(pts[idx_b, 1])
    pos_b = pos[bb, tb]

    # Also find top-8 unsupervised IQE frontier states from spawn (ZERO telemetry used!)
    agent_iqe.eval()
    with torch.no_grad():
        N, T = patches_train.shape[:2]
        sp_b = torch.arange(N, device=dev)
        sp_t = torch.zeros(N, device=dev, dtype=torch.long)
        u_sp = agent_iqe.metric.embed(agent_iqe.encode_window(gather_windows(patches_train, sp_b, sp_t, agent_iqe.win))).mean(0, keepdim=True)
        # Score every 10th tick
        sub_t = torch.arange(0, T, 10, device=dev)
        all_d = []
        all_bt = []
        for b in range(N):
            bs = torch.full((len(sub_t),), b, device=dev, dtype=torch.long)
            xs = gather_windows(patches_train, bs, sub_t, agent_iqe.win)
            u = agent_iqe.metric.embed(agent_iqe.encode_window(xs))
            d = agent_iqe.metric.dist_from_embed(u_sp.expand(len(u), -1), u).cpu().numpy()
            for ti, dv in zip(sub_t.cpu().numpy(), d):
                all_d.append(float(dv))
                all_bt.append((b, int(ti)))
        order = np.argsort(all_d)[::-1]
        frontier = []
        used_bodies = set()
        for oi in order:
            b, ti = all_bt[oi]
            if b in used_bodies:
                continue
            used_bodies.add(b)
            frontier.append((b, ti, all_d[oi], pos[b, ti].tolist(), bool(in_water[b, ti]), int(level[b, ti])))
            if len(frontier) >= 8:
                break

    print(
        f"[Goals] spawn={np.round(spawn, 0)} | "
        f"GoalA=(b{ba},t{ta}) pos={np.round(pos_a, 0)} d_sp={np.linalg.norm(pos_a-spawn):.0f} | "
        f"GoalB=(b{bb},t{tb}) pos={np.round(pos_b, 0)} d_sp={np.linalg.norm(pos_b-spawn):.0f} "
        f"d_AB={np.linalg.norm(pos_a-pos_b):.0f}",
        flush=True,
    )
    print(
        "[IQE Unsupervised Frontier Top-8] "
        + ", ".join(f"(b{b},t{t},d={d:.1f},lvl={lv},w={int(w)},d_sp={np.linalg.norm(np.array(pp)-spawn):.0f})" for b, t, d, pp, w, lv in frontier),
        flush=True,
    )
    return (ba, ta, pos_a), (bb, tb, pos_b), frontier


@torch.no_grad()
def run_frozen_live_eval(arms, goal_a_clip, goal_b_clip, pos_a, pos_b, dino, out_dir, dev, n_bodies=16, n_ticks=200, seed=555000, gpus=(0, 1)):
    # Encode the raw 4-frame RGB clips of Goal A and Goal B through frozen DinoPatches (pixels ONLY!)
    patch_a = dino.encode(goal_a_clip).unsqueeze(0)  # (1, 4, 64, 768)
    patch_b = dino.encode(goal_b_clip).unsqueeze(0)

    live_results = {}
    saved_strips = {}

    for arm_name, (agent, hierarchical) in arms.items():
        agent.eval()
        s_ga = agent.encode_window(patch_a).expand(n_bodies, -1)
        s_gb = agent.encode_window(patch_b).expand(n_bodies, -1)

        arm_runs = {}
        for g_label, s_goal in (("A", s_ga), ("B", s_gb)):
            sim_dir = out_dir / "live_sims" / f"{arm_name}_{g_label}"
            fleet = ShardedFleet(
                n_bodies, sim_dir, seed, shards=4, framebuffer=(320, 240), gpus=gpus, prefix=(15, 25), buttons=BUTTONS
            )
            ring = torch.zeros((n_bodies, agent.win, 64, dino.dim), dtype=torch.float16, device=dev)
            traj_pos = np.empty((n_bodies, n_ticks, 3), dtype=np.float32)
            traj_act = np.empty((n_bodies, n_ticks, 1 + len(BUTTONS)), dtype=np.int32)
            strip_frames = np.empty((min(4, n_bodies), 8, 240, 320, 3), dtype=np.uint8)
            strip_ticks = np.linspace(0, n_ticks - 1, 8).astype(int)
            strip_map = {int(tt): idx for idx, tt in enumerate(strip_ticks)}
            lats = []

            try:
                cur_frames = fleet.initial_frames()
                cur_tel = fleet.telem()
                for t in range(n_ticks):
                    traj_pos[:, t, 0] = cur_tel["x"]
                    traj_pos[:, t, 1] = cur_tel["y"]
                    traj_pos[:, t, 2] = cur_tel["z"]
                    if t in strip_map:
                        strip_frames[:, strip_map[t]] = cur_frames[:strip_frames.shape[0]]

                    t0 = time.perf_counter()
                    p = dino.encode(cur_frames)
                    if t == 0:
                        ring[:] = p[:, None, :, :].expand(-1, agent.win, -1, -1)
                    else:
                        ring[:, :-1] = ring[:, 1:].clone()
                        ring[:, -1] = p
                    s_t = agent.encode_window(ring)
                    stick, btn, _ = agent.act(s_t, s_goal, hierarchical=hierarchical, deterministic=False, temp=0.6)
                    torch.cuda.synchronize(dev)
                    lats.append((time.perf_counter() - t0) * 1000.0)

                    a_np = np.zeros((n_bodies, 1 + len(BUTTONS)), dtype=np.int32)
                    a_np[:, 0] = stick.cpu().numpy()
                    a_np[:, 1:] = btn.cpu().numpy()
                    traj_act[:, t] = a_np
                    cur_frames = fleet.step(a_np)
                    cur_tel = fleet.telem()
            finally:
                fleet.close()

            d_to_a = np.linalg.norm(traj_pos - pos_a[None, None, :], axis=-1)
            d_to_b = np.linalg.norm(traj_pos - pos_b[None, None, :], axis=-1)
            arm_runs[g_label] = dict(
                min_dA=d_to_a.min(axis=1),
                min_dB=d_to_b.min(axis=1),
                end_dA=d_to_a[:, -1],
                end_dB=d_to_b[:, -1],
                still_rate=float((traj_act[:, :, 0] == 12).mean()),
                sw_rate=float((traj_act[:, 1:, 0] != traj_act[:, :-1, 0]).mean()),
                btn_rates=[round(float(traj_act[:, :, 1 + k].mean()), 3) for k in range(len(BUTTONS))],
                lat_p50_ms=round(float(np.median(lats)), 2),
                lat_p95_ms=round(float(np.percentile(lats, 95)), 2),
            )
            saved_strips[(arm_name, g_label)] = strip_frames

        # Paired directional steering gain per seed
        gain_min = (arm_runs["B"]["min_dA"] - arm_runs["A"]["min_dA"]) + (arm_runs["A"]["min_dB"] - arm_runs["B"]["min_dB"])
        gain_end = (arm_runs["B"]["end_dA"] - arm_runs["A"]["end_dA"]) + (arm_runs["A"]["end_dB"] - arm_runs["B"]["end_dB"])
        rng = np.random.default_rng(0)
        boots = np.array([rng.choice(gain_min, size=len(gain_min), replace=True).mean() for _ in range(2000)])
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

        summary = {
            "givenA_min_dA": round(float(arm_runs["A"]["min_dA"].mean()), 1),
            "givenB_min_dA": round(float(arm_runs["B"]["min_dA"].mean()), 1),
            "givenB_min_dB": round(float(arm_runs["B"]["min_dB"].mean()), 1),
            "givenA_min_dB": round(float(arm_runs["A"]["min_dB"].mean()), 1),
            "paired_gain_min": round(float(gain_min.mean()), 1),
            "paired_gain_min_ci95": [round(ci_lo, 1), round(ci_hi, 1)],
            "paired_gain_end": round(float(gain_end.mean()), 1),
            "paired_win_rate": round(float((gain_min > 0).mean()), 3),
            "still_rate": round(0.5 * (arm_runs["A"]["still_rate"] + arm_runs["B"]["still_rate"]), 3),
            "sw_rate": round(0.5 * (arm_runs["A"]["sw_rate"] + arm_runs["B"]["sw_rate"]), 3),
            "btn_rates": arm_runs["A"]["btn_rates"],
            "batch16_lat_p50_ms": arm_runs["A"]["lat_p50_ms"],
        }
        live_results[arm_name] = summary
        print(f"[Live {arm_name:18s}] {summary}", flush=True)

    return live_results, saved_strips


def save_contact_sheet(rows, row_labels, out_path, thumb=(160, 120)):
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    pad_left = 170
    pad_top = 24
    w, h = thumb
    canvas = Image.new("RGB", (pad_left + n_cols * w, pad_top + n_rows * h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (imgs, lbl) in enumerate(zip(rows, row_labels)):
        y = pad_top + r_idx * h
        draw.text((8, y + h // 2 - 6), lbl, fill=(235, 235, 240))
        for c_idx, arr in enumerate(imgs):
            im = Image.fromarray(arr).resize((w, h), Image.BILINEAR)
            canvas.paste(im, (pad_left + c_idx * w, y))
    canvas.save(out_path)


def main():
    t_start = time.perf_counter()
    out_dir = Path("runs/lab/hqgc_falsifier")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:2")

    data = collect_sm64(out_dir, n_bodies=24, n_ticks=900, seed=42000, gpus=(0, 1))
    dino = DinoPatches(dev, hw=128, chunk=64)
    patches = encode_all_patches(dino, data["frames"], dev)

    n_train = 18
    patches_tr, patches_ev = patches[:n_train], patches[n_train:]
    acts_tr = data["acts"][:n_train]
    data_tr = {k: v[:n_train] for k, v in data.items()}
    data_ev = {k: v[n_train:] for k, v in data.items()}

    # Train Arm 1: HQGC-IQE
    agent_iqe = HQGCAgent(metric_kind="iqe", n_btn=len(BUTTONS)).to(dev)
    log_iqe = train_qrl_and_policy(agent_iqe, patches_tr, acts_tr, dev, qrl_steps=2500, pol_steps=2000, seed=1, label="HQGC-IQE")

    # Train Arm 2: SymL2-AWR
    agent_sym = HQGCAgent(metric_kind="syml2", n_btn=len(BUTTONS)).to(dev)
    log_sym = train_qrl_and_policy(agent_sym, patches_tr, acts_tr, dev, qrl_steps=2500, pol_steps=2000, seed=2, label="SymL2")

    # Train Arm 3: RawDino-AWR (shares IQE's trained encoder so feature quality is equal!)
    agent_raw = HQGCAgent(metric_kind="iqe", n_btn=len(BUTTONS)).to(dev)
    agent_raw.encoder.load_state_dict(copy.deepcopy(agent_iqe.encoder.state_dict()))
    agent_raw.metric.load_state_dict(copy.deepcopy(agent_iqe.metric.state_dict()))
    log_raw = train_qrl_and_policy(agent_raw, patches_tr, acts_tr, dev, qrl_steps=0, pol_steps=2000, train_qrl=False, use_raw_cos=True, seed=3, label="RawDino-AWR")

    # Train Arm 4: Null-Shuffled (shares IQE's trained encoder+metric, shuffled goals!)
    agent_null = HQGCAgent(metric_kind="iqe", n_btn=len(BUTTONS)).to(dev)
    agent_null.encoder.load_state_dict(copy.deepcopy(agent_iqe.encoder.state_dict()))
    agent_null.metric.load_state_dict(copy.deepcopy(agent_iqe.metric.state_dict()))
    log_null = train_qrl_and_policy(agent_null, patches_tr, acts_tr, dev, qrl_steps=0, pol_steps=2000, train_qrl=False, shuffle_goals=True, seed=4, label="Null-Shuf")

    # Stage 3: Offline geometry falsification on unseen bodies 18..23
    offline_res = eval_offline_geometry({"HQGC-IQE": agent_iqe, "SymL2": agent_sym}, patches_ev, data_ev, dev)

    # Select eval goals A and B (raw RGB clips only given to agents) + inspect unsupervised IQE frontier
    (ba, ta, pos_a), (bb, tb, pos_b), frontier = select_eval_goals(data_tr, patches_tr, agent_iqe, dev)
    idx_a = np.clip(np.arange(ta - 3, ta + 1), 0, data_tr["frames"].shape[1] - 1)
    idx_b = np.clip(np.arange(tb - 3, tb + 1), 0, data_tr["frames"].shape[1] - 1)
    clip_a = data_tr["frames"][ba, idx_a]
    clip_b = data_tr["frames"][bb, idx_b]

    # Save Goals & IQE Frontier sheet
    frontier_imgs = [data_tr["frames"][b, t] for b, t, *_ in frontier]
    save_contact_sheet(
        [list(clip_a), list(clip_b), frontier_imgs[:4], frontier_imgs[4:8]],
        ["Goal A (4f clip)", "Goal B (4f clip)", "IQE Frontier 1-4", "IQE Frontier 5-8"],
        out_dir / "goals_and_frontier.png",
    )

    # Stage 4: Frozen live real-time closed-loop SM64 evaluation on 16 unseen seeds
    arms = {
        "HQGC-IQE-hier": (agent_iqe, True),
        "HQGC-IQE-flat": (agent_iqe, False),
        "SymL2-hier": (agent_sym, True),
        "RawDino-AWR": (agent_raw, True),
        "Null-Shuffled": (agent_null, True),
    }
    live_res, strips = run_frozen_live_eval(
        arms, clip_a, clip_b, pos_a, pos_b, dino, out_dir, dev, n_bodies=16, n_ticks=200, seed=555000, gpus=(0, 1)
    )

    # Save live contact sheets for visual audit
    hq_rows, hq_lbls = [], []
    for s_i in range(3):
        hq_rows.append(list(strips[("HQGC-IQE-hier", "A")][s_i]))
        hq_lbls.append(f"IQE-hier s{s_i} -> A")
        hq_rows.append(list(strips[("HQGC-IQE-hier", "B")][s_i]))
        hq_lbls.append(f"IQE-hier s{s_i} -> B")
    save_contact_sheet(hq_rows, hq_lbls, out_dir / "live_paired_hqgc.png")

    ctrl_rows, ctrl_lbls = [], []
    for arm_k in ("RawDino-AWR", "Null-Shuffled"):
        for s_i in range(2):
            ctrl_rows.append(list(strips[(arm_k, "A")][s_i]))
            ctrl_lbls.append(f"{arm_k} s{s_i}->A")
            ctrl_rows.append(list(strips[(arm_k, "B")][s_i]))
            ctrl_lbls.append(f"{arm_k} s{s_i}->B")
    save_contact_sheet(ctrl_rows, ctrl_lbls, out_dir / "live_paired_controls.png")

    # Save checkpoints and full report JSON
    torch.save(
        {
            "iqe": agent_iqe.state_dict(),
            "sym": agent_sym.state_dict(),
            "raw": agent_raw.state_dict(),
            "null": agent_null.state_dict(),
        },
        out_dir / "checkpoints.pt",
    )
    report = {
        "total_wall_s": round(time.perf_counter() - t_start, 1),
        "offline": offline_res,
        "goals": {
            "A": {"body": ba, "tick": ta, "pos": pos_a.tolist()},
            "B": {"body": bb, "tick": tb, "pos": pos_b.tolist()},
        },
        "iqe_frontier_top8": frontier,
        "live": live_res,
        "logs": {"iqe": log_iqe, "sym": log_sym, "raw": log_raw, "null": log_null},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Total wall-clock: {report['total_wall_s']}s -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
