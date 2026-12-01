import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch import adapter
from couch.adapter.base import CELLS, STICK
from couch.brain.backbone import FrozenProjector, VJEPA2Backbone
from couch.brain.world_model import (
    ActionWorldModel, ContrastiveGoalBrain, build_stick_table, encode_pad, wm_loss,
)

STILL = STICK["center"]


def sample_omnidir_pad(rng, game, nb):
    p = np.zeros(1 + nb, dtype=np.uint8)
    p[0] = STILL
    outer = [0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24]
    if game == "sm64":
        u = rng.random()
        if u < 0.72:
            p[0] = int(rng.choice(outer))
            if rng.random() < 0.15:
                p[1 + 0] = 1  # jump
        elif u < 0.88:
            # Move + camera rotate
            p[0] = int(rng.choice(outer + [STILL]))
            p[1 + (3 if rng.random() < 0.5 else 4)] = 1
        else:
            p[0] = STILL
        dur = int(rng.integers(8, 22))
    else:
        u = rng.random()
        if u < 0.55:
            p[0] = int(rng.choice([22, 20, 24, 2, 0, 4, 10, 14]))
        elif u < 0.82:
            p[0] = int(rng.choice([STILL, 22, 2, 20, 24]))
            p[1 + (3 if rng.random() < 0.5 else 4)] = 1  # strafe
        else:
            p[0] = int(rng.choice([10, 14, 11, 13]))  # pure turn
        dur = int(rng.integers(6, 18))
    return p, dur


def make_nav_candidates(game, nb, device, stick_table):
    """Universal navigation action candidates (no STILL bias; covers 8 compass + turns/strafes + jump)."""
    pads = []
    if game == "sm64":
        for s in (22, 24, 14, 4, 2, 0, 10, 20, 17, 13, 7, 11, STILL):
            pads.append([s] + [0] * nb)
        for s in (22, 14, 2, 10):
            p = [s] + [0] * nb
            p[1 + 0] = 1  # jump
            pads.append(p)
        for b_idx in (3, 4):  # C_LEFT, C_RIGHT
            p = [22] + [0] * nb
            p[1 + b_idx] = 1
            pads.append(p)
            p2 = [STILL] + [0] * nb
            p2[1 + b_idx] = 1
            pads.append(p2)
    else:
        for s in (22, 20, 24, 2, 0, 4, 10, 14, 11, 13, 17, 7, STILL):
            pads.append([s] + [0] * nb)
        for s in (STILL, 22, 2, 10, 14):
            for b_idx in (3, 4):  # strafe L/R
                p = [s] + [0] * nb
                p[1 + b_idx] = 1
                pads.append(p)
    pads_t = torch.tensor(pads, dtype=torch.long, device=device)
    return pads_t, encode_pad(pads_t, stick_table)


def make_env(game, n, sims_dir, seed, gpus):
    sims_dir = Path(sims_dir)
    sims_dir.mkdir(parents=True, exist_ok=True)
    if game == "sm64":
        from couch.adapter.fleet import make as make_sm64
        from couch.adapter.sm64_senses import BUTTONS as SM64_BTNS
        env = make_sm64(n, sims_dir, seed, shards=min(8, n), buttons=SM64_BTNS, prefix=(15, 25), gpus=gpus)
        nb = len(SM64_BTNS)
    else:
        gmod = adapter.game("doom")
        env = gmod.fleet(n, sims_dir, seed, shards=min(8, n))
        nb = len(gmod.BUTTONS)
    return env, nb


def collect_selfplay(game, n, ticks, seed, device, gpus, run_dir):
    """Pure Day-1 omnidirectional self-play streamed directly through frozen V-JEPA 2."""
    env, nb = make_env(game, n, Path(run_dir) / "collect_sims", seed, gpus)
    bb = VJEPA2Backbone(device, batch_size=n, clip_t=8, hw=(256, 256), use_graph=True)
    rng = np.random.default_rng(seed + 42)
    rem = np.zeros(n, dtype=np.int32)
    cur_pad = np.tile(np.array([STILL] + [0] * nb, dtype=np.uint8), (n, 1))

    last_buf = torch.empty((n, ticks, 16, 1024), dtype=torch.float16)
    delta_buf = torch.empty((n, ticks, 16, 1024), dtype=torch.float16)
    pad_buf = np.zeros((n, ticks, 1 + nb), dtype=np.uint8)
    first_buf = np.zeros((n, ticks), dtype=bool)
    warmup = 30 if game == "doom" else 15
    t0 = time.time()
    try:
        frames = env.initial_frames().copy()
        for w in range(warmup):
            bb.step(frames, first=(np.ones(n, dtype=bool) if w == 0 else env.dones()))
            frames = env.step(cur_pad).copy()

        for t in range(ticks):
            first = env.dones()
            if t == 0:
                first = np.ones(n, dtype=bool)
            l4, d4 = bb.step(frames, first=first)
            last_buf[:, t] = l4.half().cpu()
            delta_buf[:, t] = d4.half().cpu()
            first_buf[:, t] = first
            for i in range(n):
                if rem[i] <= 0 or first[i]:
                    cur_pad[i], rem[i] = sample_omnidir_pad(rng, game, nb)
                rem[i] -= 1
            pad_buf[:, t] = cur_pad
            frames = env.step(cur_pad).copy()
            if (t + 1) % 200 == 0:
                print(f"  [{game} collect] tick {t+1}/{ticks} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        env.close()
        del bb
        torch.cuda.empty_cache()

    print(f"  [{game} collect] done {n}x{ticks} frames in {time.time()-t0:.1f}s", flush=True)
    return last_buf, delta_buf, torch.from_numpy(pad_buf), first_buf, nb


def train_models(game, last_buf, delta_buf, pads_t, first_np, nb, dev, wm_steps=2200, goal_steps=2000):
    N_b, T = first_np.shape
    proj = FrozenProjector(1024, 128).to(dev)
    proj.fit(last_buf.to(dev), delta_buf.to(dev))

    S = torch.empty((N_b, T, 16, 256), device=dev, dtype=torch.float32)
    with torch.no_grad():
        for b in range(N_b):
            S[b] = proj(last_buf[b].to(dev), delta_buf[b].to(dev))
    stick_tab = build_stick_table(dev)
    pads_gpu = pads_t.to(dev)
    A = encode_pad(pads_gpu, stick_tab)

    # Valid 8-step starts
    starts = []
    for b in range(N_b):
        for t in range(8, T - 9):
            if not first_np[b, t + 1:t + 9].any():
                starts.append((b, t))
    starts = np.array(starts, dtype=np.int64)

    # 1. Train ActionWorldModel
    wm = ActionWorldModel(d_token=256, n_tokens=16, act_dim=3 + nb, layers=4, heads=8, dropout=0.1).to(dev)
    opt = torch.optim.AdamW(wm.parameters(), lr=4e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=wm_steps, eta_min=2e-5)
    rng = np.random.default_rng(101)
    t_off = torch.arange(9, device=dev)
    a_off = torch.arange(8, device=dev)
    t0 = time.time()
    wm.train()
    for step in range(1, wm_steps + 1):
        idx = rng.integers(0, len(starts), size=64)
        b_idx = torch.from_numpy(starts[idx, 0]).to(dev)
        t_idx = torch.from_numpy(starts[idx, 1]).to(dev)
        s_seq = S[b_idx[:, None], t_idx[:, None] + t_off[None, :]]
        a_seq = A[b_idx[:, None], t_idx[:, None] + a_off[None, :]]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss, info = wm_loss(wm, s_seq, a_seq, n_cf=7, tau=0.15, nce_w=0.15)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 550 == 0 or step == wm_steps:
            print(f"  [{game} WM] {step}/{wm_steps} ({time.time()-t0:.1f}s) state={info['l_state']:.4f} cos_d={info['cos_d_last']:.3f} nce={info['nce_acc']:.3f}", flush=True)
    wm.eval()

    # 2. Train ContrastiveGoalBrain (static-only V_crl/Q_crl/Policy + H3 WM imagination)
    brain = ContrastiveGoalBrain(d_token=256, n_tokens=16, stick_n=CELLS, n_buttons=nb, act_dim=3 + nb).to(dev)
    opt_g = torch.optim.AdamW(brain.parameters(), lr=4e-4, weight_decay=0.04)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=goal_steps, eta_min=2e-5)
    ep_end = np.zeros((N_b, T), dtype=np.int64)
    for b in range(N_b):
        end = T - 1
        for t in range(T - 1, -1, -1):
            ep_end[b, t] = end
            if first_np[b, t]:
                end = t - 1
    cand_pads, cand_vecs = make_nav_candidates(game, nb, dev, stick_tab)

    t0 = time.time()
    brain.train()
    for step in range(1, goal_steps + 1):
        B = 128
        bs = rng.integers(0, N_b, size=B)
        ts = rng.integers(8, T - 5, size=B)
        hi = np.minimum(ep_end[bs, ts], ts + 30)
        bad = hi < ts + 3
        if bad.any():
            ts[bad] = np.maximum(8, ep_end[bs[bad], ts[bad]] - 8)
            hi = np.minimum(ep_end[bs, ts], ts + 30)
        dts = np.array([rng.integers(3, max(4, int(h - t) + 1)) for t, h in zip(ts, hi)], dtype=np.int64)
        gs = np.minimum(ts + dts, T - 1)
        b_t, t_t, g_t = torch.from_numpy(bs).to(dev), torch.from_numpy(ts).to(dev), torch.from_numpy(gs).to(dev)
        s_t, a_t, pad_t, goal_t = S[b_t, t_t], A[b_t, t_t], pads_gpu[b_t, t_t], S[b_t, g_t]

        opt_g.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            l_crl, info = brain.crl_loss(s_t, a_t, goal_t)
            adv_w = (info["adv"].clamp(-3.0, 4.0) * 0.5).exp().clamp(0.25, 4.0)
            l_pol, pol_acc = brain.policy_loss(s_t, goal_t, pad_t, weights=adv_w)
            if step > 400 and step % 2 == 0:
                with torch.no_grad():
                    s_im0 = s_t[:32]
                    k_idx = torch.randint(0, len(cand_pads), (32,), device=dev)
                    im_pad = cand_pads[k_idx]
                    im_vec = cand_vecs[k_idx][:, None, :].expand(-1, 8, -1)
                    g_im = wm.rollout(s_im0, im_vec)[:, -1].detach()
                l_im, _ = brain.policy_loss(s_im0, g_im, im_pad)
                loss = l_crl + l_pol + 0.30 * l_im
            else:
                loss = l_crl + l_pol
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        opt_g.step()
        sched_g.step()
        if step % 500 == 0 or step == goal_steps:
            print(f"  [{game} Goal] {step}/{goal_steps} ({time.time()-t0:.1f}s) v={info['crl_v_acc']:.3f} q={info['crl_q_acc']:.3f} pol={pol_acc:.3f}", flush=True)
    brain.eval()
    return proj, wm, brain


def sample_disp_pad(rng, game, nb, mode):
    p = np.zeros(1 + nb, dtype=np.uint8)
    p[0] = STILL
    if mode == "visible":
        # Move backward/sideways so the recorded goal location remains visible in/near FOV!
        if game == "sm64":
            p[0] = int(rng.choice([2, 0, 4, 10, 14]))  # back / back-diag / side
        else:
            u = rng.random()
            if u < 0.5:
                p[0] = 2  # walk backward keeping goal directly ahead!
            else:
                p[0] = 2
                p[1 + (3 if rng.random() < 0.5 else 4)] = 1  # back + strafe!
    else:
        # Full 360-degree random displacement (harder: goal may be behind the agent!)
        if game == "sm64":
            p[0] = int(rng.choice([0, 2, 4, 10, 14, 20, 22, 24]))
        else:
            p[0] = int(rng.choice([22, 20, 24, 2, 0, 4]))
            if rng.random() < 0.4:
                p[1 + (3 if rng.random() < 0.5 else 4)] = 1
    return p


def eval_closed_loop(game, mode, arm, proj, wm, brain, nb, n, trials, seed, device, gpus, out_dir):
    dev = torch.device(device)
    stick_tab = build_stick_table(dev)
    cand_pads, _ = make_nav_candidates(game, nb, dev, stick_tab)
    bb = VJEPA2Backbone(device, batch_size=n, clip_t=8, hw=(256, 256), use_graph=True)
    env, _ = make_env(game, n, Path(out_dir) / f"sims_{game}_{mode}_{arm}", seed, gpus)

    disp_ticks = 16 if game == "sm64" else 15
    ctrl_ticks = 55 if game == "sm64" else 45
    min_disp = 100.0 if game == "sm64" else 60.0
    succ_r = 120.0 if game == "sm64" else 75.0
    warmup = 35 if game == "doom" else 20

    rng = np.random.default_rng(seed + 777)
    still_pad = np.tile(np.array([STILL] + [0] * nb, dtype=np.uint8), (n, 1))
    records, sample_vis = [], []

    def get_pos(tel):
        return np.stack([tel["x"], tel["z"]], 1).astype(np.float32) if game == "sm64" else np.stack([tel["x"], tel["y"]], 1).astype(np.float32)

    def get_valid(tel):
        return ((tel["level"] == 16) | (tel["level"] == 9) | (tel["level"] == 6)) if game == "sm64" else (tel["dead"] == 0)

    try:
        frames = env.initial_frames().copy()
        for w in range(warmup):
            bb.step(frames, first=(np.ones(n, dtype=bool) if w == 0 else env.dones()))
            frames = env.step(still_pad).copy()

        for tr in range(trials):
            # Walk 10 random ticks before capturing goal so every trial starts from a distinct real spot!
            pre_pads = np.stack([sample_omnidir_pad(rng, game, nb)[0] for _ in range(n)], 0)
            for _ in range(10):
                frames = env.step(pre_pads).copy()
                bb.step(frames, first=env.dones())

            tel0 = env.telem()
            pos0 = get_pos(tel0)
            valid0 = get_valid(tel0)
            l4, d4 = bb.step(frames, first=env.dones())
            g_true = proj(l4, d4)
            goal_frames = frames.copy()

            # Phase 2: identical displacement away from pos0
            disp_pads = np.stack([sample_disp_pad(rng, game, nb, mode) for _ in range(n)], 0)
            for _ in range(disp_ticks):
                frames = env.step(disp_pads).copy()
                bb.step(frames, first=env.dones())

            tel1 = env.telem()
            pos1 = get_pos(tel1)
            valid1 = valid0 & get_valid(tel1)
            d_start = np.linalg.norm(pos1 - pos0, axis=1)
            start_frames = frames.copy()

            g_cond = torch.roll(g_true, shifts=max(1, n // 2), dims=0) if arm == "mpc_wrong_goal" else g_true
            d_min = d_start.copy()
            d_final = d_start.copy()
            mid_frames = frames.copy()
            best_frames = frames.copy()
            rand_pad = still_pad.copy()
            pad = still_pad.copy()

            for t in range(ctrl_ticks):
                l4, d4 = bb.step(frames, first=env.dones())
                s_tok = proj(l4, d4)
                if arm in ("mpc_true", "mpc_wrong_goal"):
                    if t % 3 == 0:
                        pad = brain.act_mpc(wm, s_tok, g_cond, cand_pads, stick_tab, horizon=8, policy_prior_w=0.6).cpu().numpy()
                elif arm == "policy_true":
                    if t % 2 == 0:
                        with torch.no_grad():
                            s_lg, b_lg = brain.policy_logits(s_tok, g_cond)
                            s_c = s_lg.argmax(-1)
                            b_c = (torch.sigmoid(b_lg) > 0.5).long()
                            pad = torch.cat([s_c[:, None], b_c], dim=-1).to(torch.uint8).cpu().numpy()
                elif arm == "random":
                    if t % 10 == 0:
                        rand_pad = np.stack([sample_omnidir_pad(rng, game, nb)[0] for _ in range(n)], 0)
                    pad = rand_pad

                frames = env.step(pad).copy()
                tel_t = env.telem()
                pos_t = get_pos(tel_t)
                valid1 &= get_valid(tel_t)
                d_cur = np.linalg.norm(pos_t - pos0, axis=1)
                imp = d_cur < d_min
                if imp.any():
                    best_frames[imp] = frames[imp]
                d_min = np.minimum(d_min, d_cur)
                d_final = d_cur
                if t == ctrl_ticks // 2:
                    mid_frames = frames.copy()

            for i in range(n):
                if valid1[i] and d_start[i] >= min_disp:
                    records.append({
                        "d_start": float(d_start[i]),
                        "d_min": float(d_min[i]),
                        "d_final": float(d_final[i]),
                        "closed_frac": float((d_start[i] - d_min[i]) / max(1.0, d_start[i])),
                        "final_closed_frac": float((d_start[i] - d_final[i]) / max(1.0, d_start[i])),
                        "success": bool(d_min[i] <= succ_r),
                    })
                    if len(sample_vis) < 4:
                        sample_vis.append((
                            f"b={i} tr={tr} d0={d_start[i]:.0f} dmin={d_min[i]:.0f} df={d_final[i]:.0f} ok={int(d_min[i]<=succ_r)}",
                            goal_frames[i].copy(), start_frames[i].copy(), mid_frames[i].copy(), best_frames[i].copy(),
                        ))
    finally:
        env.close()
        del bb
        torch.cuda.empty_cache()

    if sample_vis and arm in ("mpc_true", "mpc_wrong_goal", "policy_true"):
        W, H, top = 160, 120, 20
        img = Image.new("RGB", (4 * W, len(sample_vis) * (H + top)), (20, 20, 20))
        draw = ImageDraw.Draw(img)
        for r_i, (lbl, fg, fs, fm, fb) in enumerate(sample_vis):
            y0 = r_i * (H + top)
            draw.text((6, y0 + 3), f"{game}:{mode}:{arm} | {lbl}", fill=(240, 240, 240))
            for c_i, fr in enumerate((fg, fs, fm, fb)):
                img.paste(Image.fromarray(fr).resize((W, H)), (c_i * W, y0 + top))
        img.save(Path(out_dir) / f"contact_{game}_{mode}_{arm}.jpg")

    n_ok = len(records)
    summary = {
        "n_valid": n_ok,
        "success_rate": round(float(np.mean([r["success"] for r in records])), 4) if n_ok else 0.0,
        "mean_d_start": round(float(np.mean([r["d_start"] for r in records])), 1) if n_ok else 0.0,
        "mean_d_min": round(float(np.mean([r["d_min"] for r in records])), 1) if n_ok else 0.0,
        "mean_d_final": round(float(np.mean([r["d_final"] for r in records])), 1) if n_ok else 0.0,
        "mean_closed_frac": round(float(np.mean([r["closed_frac"] for r in records])), 4) if n_ok else 0.0,
        "mean_final_closed_frac": round(float(np.mean([r["final_closed_frac"] for r in records])), 4) if n_ok else 0.0,
    }
    print(f"  [{game:4s} | {mode:9s} | {arm:14s}] {json.dumps(summary)}", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=["sm64", "doom"])
    p.add_argument("--out", default="runs/lab/H2-worldmodel/20261201/selfplay_goal")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--collect-envs", type=int, default=24)
    p.add_argument("--collect-ticks", type=int, default=600)
    p.add_argument("--eval-envs", type=int, default=16)
    p.add_argument("--eval-trials", type=int, default=6)
    args = p.parse_args()

    out_dir = Path(args.out) / args.game
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    gpus = tuple(int(g) for g in args.gpus.split(","))

    train_seed = 810001 if args.game == "sm64" else 820001
    eval_seed = 888001 if args.game == "sm64" else 889001

    print(f"\n=== [{args.game}] Collecting Day-1 Omnidirectional Self-Play ({args.collect_envs}x{args.collect_ticks}) ===", flush=True)
    last_buf, delta_buf, pads_t, first_np, nb = collect_selfplay(args.game, args.collect_envs, args.collect_ticks, train_seed, args.device, gpus, out_dir)

    print(f"\n=== [{args.game}] Training WM + Static-Space ContrastiveGoalBrain ===", flush=True)
    proj, wm, brain = train_models(args.game, last_buf, delta_buf, pads_t, first_np, nb, dev)
    torch.save({"game": args.game, "nb": nb, "proj": proj.state_dict(), "wm": wm.state_dict(), "brain": brain.state_dict()}, out_dir / "ckpt.pt")

    print(f"\n=== [{args.game}] Live Closed-Loop Falsifier on Brand-New Seed {eval_seed} ===", flush=True)
    results = {}
    for mode in ("visible", "random360"):
        results[mode] = {}
        for arm in ("mpc_true", "policy_true", "mpc_wrong_goal", "random"):
            results[mode][arm] = eval_closed_loop(
                args.game, mode, arm, proj, wm, brain, nb, args.eval_envs, args.eval_trials,
                eval_seed + (0 if mode == "visible" else 50000), args.device, gpus, out_dir,
            )
    (out_dir / "closed_loop_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[{args.game}] Saved full results to {out_dir / 'closed_loop_results.json'}", flush=True)


if __name__ == "__main__":
    main()
