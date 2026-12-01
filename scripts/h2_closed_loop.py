import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch import adapter
from couch.adapter.base import CELLS, STICK
from couch.brain.backbone import FrozenProjector, VJEPA2Backbone
from couch.brain.world_model import (
    ActionWorldModel, ContrastiveGoalBrain, build_stick_table, encode_pad,
)
from scripts.h2_worldmodel import make_candidate_actions

STILL = STICK["center"]


def sample_displacement_pad(rng, game, nb):
    p = np.zeros(1 + nb, dtype=np.uint8)
    p[0] = STILL
    if game == "sm64":
        outer = [0, 2, 4, 10, 14, 20, 22, 24]
        p[0] = int(rng.choice(outer))
    else:
        # Doom: move forward/back/strafe + gentle turn so body genuinely translates away
        mode = rng.random()
        if mode < 0.65:
            p[0] = int(rng.choice([22, 20, 24, 2]))
        else:
            p[0] = int(rng.choice([22, 12]))
            p[1 + (3 if rng.random() < 0.5 else 4)] = 1
    return p


def run_arm(game, arm, ckpt_path, n, trials, seed, device, gpus, out_dir):
    dev = torch.device(device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    nb = int(ck["nb"])
    proj = FrozenProjector(1024, 128).to(dev)
    proj.load_state_dict(ck["proj"])
    proj.eval()
    wm = ActionWorldModel(d_token=256, n_tokens=16, act_dim=3 + nb, layers=4, heads=8).to(dev)
    wm.load_state_dict(ck["wm"])
    wm.eval()
    brain = ContrastiveGoalBrain(d_token=256, n_tokens=16, stick_n=CELLS, n_buttons=nb, act_dim=3 + nb).to(dev)
    brain.load_state_dict(ck["brain"])
    brain.eval()

    stick_tab = build_stick_table(dev)
    cand_pads, _ = make_candidate_actions(nb, dev, stick_tab)
    bb = VJEPA2Backbone(device, batch_size=n, clip_t=8, hw=(256, 256), use_graph=True)

    run_dir = Path(out_dir) / f"{game}_{arm}"
    sims = run_dir / "sims"
    sims.mkdir(parents=True, exist_ok=True)
    if game == "sm64":
        from couch.adapter.fleet import make as make_sm64
        from couch.adapter.sm64_senses import BUTTONS as SM64_BTNS
        env = make_sm64(n, sims, seed, shards=min(8, n), buttons=SM64_BTNS, prefix=(15, 25), gpus=gpus)
        disp_ticks, ctrl_ticks, min_disp, succ_r = 25, 70, 120.0, 120.0
    else:
        gmod = adapter.game("doom")
        env = gmod.fleet(n, sims, seed, shards=min(8, n))
        disp_ticks, ctrl_ticks, min_disp, succ_r = 22, 60, 70.0, 80.0

    rng = np.random.default_rng(seed + 12345)
    still_pad = np.tile(np.array([STILL] + [0] * nb, dtype=np.uint8), (n, 1))
    trial_records = []
    lat_ms = []
    sample_vis = []

    def get_pos(tel):
        if game == "sm64":
            return np.stack([tel["x"], tel["z"]], axis=1).astype(np.float32)
        return np.stack([tel["x"], tel["y"]], axis=1).astype(np.float32)

    def get_valid(tel):
        if game == "sm64":
            return (tel["level"] == 16) | (tel["level"] == 9) | (tel["level"] == 6)
        return tel["dead"] == 0

    try:
        frames = env.initial_frames().copy()
        # Warm up 12 ticks standing still to fill V-JEPA 2 ring buffer cleanly
        for t in range(12):
            first = env.dones() if t > 0 else np.ones(n, dtype=bool)
            bb.step(frames, first=first)
            frames = env.step(still_pad).copy()

        for tr in range(trials):
            # Phase 1: capture goal latent g_true at current real position (no savestate!)
            tel0 = env.telem()
            pos0 = get_pos(tel0)
            valid0 = get_valid(tel0)
            l4, d4 = bb.step(frames, first=env.dones())
            g_true = proj(l4, d4)  # (N, 16, 256)
            goal_frames = frames.copy()

            # Phase 2: identical random held-action displacement away from pos0
            disp_pads = np.stack([sample_displacement_pad(rng, game, nb) for _ in range(n)], axis=0)
            for dt in range(disp_ticks):
                frames = env.step(disp_pads).copy()
                bb.step(frames, first=env.dones())
                # Halfway through, turn slightly or change direction for variety
                if dt == disp_ticks // 2:
                    disp_pads = np.stack([sample_displacement_pad(rng, game, nb) for _ in range(n)], axis=0)

            tel1 = env.telem()
            pos1 = get_pos(tel1)
            valid1 = valid0 & get_valid(tel1)
            d_start = np.linalg.norm(pos1 - pos0, axis=1)
            start_frames = frames.copy()

            # Choose target latent: true goal or mismatched wrong goal (circular shift across bodies)
            if arm == "mpc_wrong_goal":
                g_cond = torch.roll(g_true, shifts=max(1, n // 2), dims=0)
            else:
                g_cond = g_true

            d_min = d_start.copy()
            d_final = d_start.copy()
            mid_frames = frames.copy()
            best_frames = frames.copy()
            rand_pad = still_pad.copy()

            # Phase 3: closed-loop goal-directed control (pure pixels -> V-JEPA 2 -> policy/MPC -> pad!)
            for t in range(ctrl_ticks):
                t0 = time.perf_counter()
                l4, d4 = bb.step(frames, first=env.dones())
                s_tok = proj(l4, d4)
                if arm in ("mpc_true", "mpc_wrong_goal"):
                    # Hold MPC decision for 2 ticks (5 Hz replanning, 10 Hz execution) for coherent motion
                    if t % 2 == 0:
                        pad_t = brain.act_mpc(wm, s_tok, g_cond, cand_pads, stick_tab, horizon=5, policy_prior_w=0.35)
                        pad = pad_t.cpu().numpy()
                elif arm == "policy_true":
                    with torch.no_grad():
                        s_lg, b_lg = brain.policy_logits(s_tok, g_cond)
                        s_c = s_lg.argmax(-1)
                        b_c = (torch.sigmoid(b_lg) > 0.5).long()
                        pad = torch.cat([s_c[:, None], b_c], dim=-1).to(torch.uint8).cpu().numpy()
                elif arm == "random":
                    if t % 10 == 0:
                        rand_pad = np.stack([sample_displacement_pad(rng, game, nb) for _ in range(n)], axis=0)
                    pad = rand_pad
                else:
                    raise ValueError(arm)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

                frames = env.step(pad).copy()
                tel_t = env.telem()
                pos_t = get_pos(tel_t)
                valid1 &= get_valid(tel_t)
                d_cur = np.linalg.norm(pos_t - pos0, axis=1)
                improved = d_cur < d_min
                if improved.any():
                    best_frames[improved] = frames[improved]
                d_min = np.minimum(d_min, d_cur)
                d_final = d_cur
                if t == ctrl_ticks // 2:
                    mid_frames = frames.copy()

            for i in range(n):
                if valid1[i] and d_start[i] >= min_disp:
                    trial_records.append({
                        "trial": tr, "body": i,
                        "d_start": float(d_start[i]),
                        "d_min": float(d_min[i]),
                        "d_final": float(d_final[i]),
                        "closed_frac": float((d_start[i] - d_min[i]) / max(1.0, d_start[i])),
                        "final_closed_frac": float((d_start[i] - d_final[i]) / max(1.0, d_start[i])),
                        "success": bool(d_min[i] <= succ_r),
                    })
                    if len(sample_vis) < 4:
                        sample_vis.append((
                            f"b={i} tr={tr} d0={d_start[i]:.0f} dmin={d_min[i]:.0f} ok={int(d_min[i]<=succ_r)}",
                            goal_frames[i].copy(), start_frames[i].copy(), mid_frames[i].copy(), best_frames[i].copy(),
                        ))
    finally:
        env.close()

    # Save visual contact sheet of first 4 valid trials
    if sample_vis:
        W, H, top = 160, 120, 20
        img = Image.new("RGB", (4 * W, len(sample_vis) * (H + top)), (20, 20, 20))
        draw = ImageDraw.Draw(img)
        for r_i, (lbl, fg, fs, fm, fb) in enumerate(sample_vis):
            y0 = r_i * (H + top)
            draw.text((6, y0 + 3), f"{game}:{arm} | {lbl} [Goal | Start | Mid | Closest]", fill=(240, 240, 240))
            for c_i, fr in enumerate((fg, fs, fm, fb)):
                img.paste(Image.fromarray(fr).resize((W, H)), (c_i * W, y0 + top))
        img.save(Path(out_dir) / f"contact_{game}_{arm}.jpg")

    lat_ms.sort()
    n_ok = len(trial_records)
    summary = {
        "game": game, "arm": arm, "n_valid_trials": n_ok,
        "success_rate": round(float(np.mean([r["success"] for r in trial_records])), 4) if n_ok else 0.0,
        "mean_d_start": round(float(np.mean([r["d_start"] for r in trial_records])), 1) if n_ok else 0.0,
        "mean_d_min": round(float(np.mean([r["d_min"] for r in trial_records])), 1) if n_ok else 0.0,
        "mean_closed_frac": round(float(np.mean([r["closed_frac"] for r in trial_records])), 4) if n_ok else 0.0,
        "mean_final_closed_frac": round(float(np.mean([r["final_closed_frac"] for r in trial_records])), 4) if n_ok else 0.0,
        "batch_step_p50_ms": round(lat_ms[len(lat_ms) // 2], 2) if lat_ms else 0.0,
        "per_body_ms_est": round(lat_ms[len(lat_ms) // 2] / n, 2) if lat_ms else 0.0,
    }
    print(f"  [{game} | {arm:15s}] {json.dumps(summary)}", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=["sm64", "doom"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="runs/lab/H2-worldmodel/20261201/closed_loop")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--seed", type=int, default=777001)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    args = p.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    gpus = tuple(int(g) for g in args.gpus.split(","))
    results = {}
    for arm in ("mpc_true", "policy_true", "mpc_wrong_goal", "random"):
        results[arm] = run_arm(args.game, arm, args.ckpt, args.envs, args.trials, args.seed, args.device, gpus, args.out)
    (Path(args.out) / f"results_{args.game}.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved closed-loop results to {Path(args.out) / f'results_{args.game}.json'}", flush=True)


if __name__ == "__main__":
    main()
