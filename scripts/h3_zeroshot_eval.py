import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch import adapter
from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.age8_core import Age8Core, Age8StreamState
from couch.brain.backbone import VJEPA2Backbone
from couch.brain.world_model import build_stick_table, encode_pad

STILL = STICK["center"]
OUTER = [0, 2, 4, 10, 14, 20, 22, 24]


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


def rotate_pad_180(pad_np, stick_xy_np):
    """Apply a secret 180-degree stick rotation to test zero-shot in-context control ID on real games!"""
    out = pad_np.copy()
    for i in range(len(out)):
        c = int(out[i, 0])
        if c == STILL:
            continue
        x, y = -stick_xy_np[c, 0], -stick_xy_np[c, 1]
        d2 = (stick_xy_np[:, 0] - x) ** 2 + (stick_xy_np[:, 1] - y) ** 2
        out[i, 0] = int(np.argmin(d2))
    return out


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


def angle_diff_rad(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def run_eval_arm(game, arm, ckpt_path, n, ticks, seed, device, gpus, out_dir):
    dev = torch.device(device)
    env, nb = make_env(game, n, Path(out_dir) / f"sims_{game}_{arm}", seed, gpus)
    stick_tab = build_stick_table(dev)
    stick_xy_np = stick_tab[:, :2].cpu().numpy()

    model = None
    bb = None
    stream = None
    if arm.startswith("age8"):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        model = Age8Core(d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], ctx=cfg["ctx"], stick_n=CELLS, n_buttons=cfg["nb"], dropout=0.0).to(dev).eval()
        model.load_state_dict(ck["model"])
        bb = VJEPA2Backbone(device, batch_size=n, clip_t=8, hw=(256, 256), use_graph=True)
        stream = Age8StreamState(n, ctx=cfg["ctx"], act_dim=3 + cfg["nb"], device=device)

    rot180 = "rot180" in arm
    rng = np.random.default_rng(seed + 555)
    still_pad = np.tile(np.array([STILL] + [0] * nb, dtype=np.uint8), (n, 1))
    prev_pad = still_pad.copy()
    held_rem = np.zeros(n, dtype=np.int32)
    held_pad = still_pad.copy()

    warmup = 35 if game == "doom" else 15
    pos_hist = []
    yaw_hist = []
    valid_hist = []
    pad_hist = []
    blk_prob_hist = []
    pred_eff_hist = []
    vis_snaps = []

    def get_pos_yaw_valid(tel):
        if game == "sm64":
            pos = np.stack([tel["x"], tel["z"]], 1).astype(np.float32)
            yaw = tel["cam_yaw"].astype(np.float32) * (2 * math.pi / 65536.0)
            valid = (tel["level"] == 16) | (tel["level"] == 9) | (tel["level"] == 6)
        else:
            pos = np.stack([tel["x"], tel["y"]], 1).astype(np.float32)
            yaw = np.deg2rad(tel["angle"].astype(np.float32))
            valid = tel["dead"] == 0
        return pos, yaw, valid

    try:
        frames = env.initial_frames().copy()
        for w in range(warmup):
            if bb is not None:
                bb.step(frames, first=(np.ones(n, dtype=bool) if w == 0 else env.dones()))
            frames = env.step(still_pad).copy()

        for t in range(ticks):
            first = env.dones()
            if t == 0:
                first = np.ones(n, dtype=bool)
            tel = env.telem()
            pos, yaw, valid = get_pos_yaw_valid(tel)

            if arm.startswith("age8"):
                l4, d4 = bb.step(frames, first=first)
                pad_t, info = stream.step(model, l4, d4, torch.from_numpy(prev_pad), first=first, greedy=False, temp=0.55)
                raw_pad = pad_t[:, :1 + nb].cpu().numpy()
                # Mask meta_buttons (START = pause menu, declared in sm64.yaml/doom.yaml) during gameplay nav test
                if game == "sm64":
                    raw_pad[:, 1 + 7] = 0  # START
                    raw_pad[:, 1 + 5] = 0  # C_UP (first-person look-lock freezes Mario until A pressed)
                # Query in-context control-ID head on the chosen action BEFORE executing it!
                pad_q = torch.from_numpy(raw_pad).to(dev)
                a_vec = encode_pad(pad_q, stick_tab)
                if a_vec.shape[-1] < model.act_dim:
                    a_vec = torch.cat([a_vec, torch.zeros(n, model.act_dim - a_vec.shape[-1], device=dev)], -1)
                with torch.no_grad():
                    pe = model.predict_effect(info["h"], a_vec[:, :model.act_dim]).cpu().numpy()
                blk_prob_hist.append(info["blocked_prob"].cpu().numpy())
                pred_eff_hist.append(pe)
            elif arm == "held_random":
                for i in range(n):
                    if held_rem[i] <= 0 or first[i]:
                        held_pad[i] = 0
                        held_pad[i, 0] = int(rng.choice(OUTER))
                        if rng.random() < 0.25:
                            held_pad[i, 1 + int(rng.choice([0, 3, 4]))] = 1
                        held_rem[i] = int(rng.integers(12, 26))
                    held_rem[i] -= 1
                raw_pad = held_pad.copy()
                blk_prob_hist.append(np.zeros(n, np.float32))
                pred_eff_hist.append(np.zeros((n, 3), np.float32))
            else:
                raw_pad = np.zeros((n, 1 + nb), dtype=np.uint8)
                raw_pad[:, 0] = rng.integers(0, 25, size=n)
                blk_prob_hist.append(np.zeros(n, np.float32))
                pred_eff_hist.append(np.zeros((n, 3), np.float32))

            exec_pad = rotate_pad_180(raw_pad, stick_xy_np) if rot180 else raw_pad
            pos_hist.append(pos)
            yaw_hist.append(yaw)
            valid_hist.append(valid)
            pad_hist.append(exec_pad.copy())
            if t in (5, 35, 90, 180) and arm in ("age8_zeroshot", "age8_rot180"):
                vis_snaps.append((t, frames[:4].copy(), blk_prob_hist[-1][:4].copy()))

            prev_pad = raw_pad  # Agent sees its OWN commanded pad (NOT the secret 180-deg adapter rotation!)
            frames = env.step(exec_pad).copy()
    finally:
        env.close()
        del bb
        torch.cuda.empty_cache()

    pos_arr = np.stack(pos_hist, 0)    # (T, N, 2)
    yaw_arr = np.stack(yaw_hist, 0)    # (T, N)
    val_arr = np.stack(valid_hist, 0)  # (T, N)
    pad_arr = np.stack(pad_hist, 0)    # (T, N, 1+NB)
    blk_p = np.stack(blk_prob_hist, 0) # (T, N)
    pe_arr = np.stack(pred_eff_hist, 0)# (T, N, 3)

    # Save contact sheet of 4 live zero-shot trajectories
    if vis_snaps:
        W, H, top = 160, 120, 20
        img = Image.new("RGB", (len(vis_snaps) * W, 4 * (H + top)), (20, 20, 20))
        draw = ImageDraw.Draw(img)
        for bi in range(4):
            y0 = bi * (H + top)
            for ci, (tk, frs, bps) in enumerate(vis_snaps):
                draw.text((ci * W + 4, y0 + 3), f"b={bi} t={tk} blkP={bps[bi]:.2f}", fill=(240, 240, 140))
                img.paste(Image.fromarray(frs[bi]).resize((W, H)), (ci * W, y0 + top))
        img.save(Path(out_dir) / f"contact_h3_{game}_{arm}.jpg")

    # Compute rigorous evaluation metrics!
    blk_thr = 25.0 if game == "sm64" else 20.0
    mov_thr = 100.0 if game == "sm64" else 80.0
    cell_sz = 250.0 if game == "sm64" else 128.0

    blocked_flags = np.zeros((ticks, n), dtype=bool)
    push_flags = np.zeros((ticks, n), dtype=bool)
    blk_y_eval, blk_s_eval = [], []

    # In-context Control-ID accuracy over time windows: [0..8], [18..50], [50..ticks-5]
    cid_windows = {"t0_8": ([], []), "t18_50": ([], []), "t50_end": ([], [])}

    for t in range(ticks - 5):
        dp5 = pos_arr[t + 5] - pos_arr[t]
        d5 = np.linalg.norm(dp5, axis=1)
        dyaw5 = np.array([angle_diff_rad(yaw_arr[t + 5, i], yaw_arr[t, i]) for i in range(n)])
        # Project true displacement into camera frame at t
        for i in range(n):
            if not val_arr[t:t + 6, i].all():
                continue
            r0 = stick_dir(int(pad_arr[t, i, 0]))[2]
            pushing = r0 >= 1
            push_flags[t, i] = pushing
            if pushing and d5[i] < blk_thr:
                blocked_flags[t, i] = True
            if pushing and (d5[i] < blk_thr or d5[i] > mov_thr) and abs(dyaw5[i]) < 0.18:
                blk_y_eval.append(1 if d5[i] < blk_thr else 0)
                blk_s_eval.append(float(blk_p[t + 2, i]))

            # True egocentric motion vector vs Age8Core's predicted effect!
            if game == "sm64":
                # SM64 cam_yaw=0 looks along +Z or -Z; measure sign-consistent correlation across (fwd, lat, dyaw)
                th = yaw_arr[t, i]
                fwd = dp5[i, 0] * math.sin(th) + dp5[i, 1] * math.cos(th)
                lat = dp5[i, 0] * math.cos(th) - dp5[i, 1] * math.sin(th)
                true_v = np.array([fwd / 120.0, lat / 120.0, dyaw5[i]], dtype=np.float32)
            else:
                th = yaw_arr[t, i]
                fwd = dp5[i, 0] * math.cos(th) + dp5[i, 1] * math.sin(th)
                lat = -dp5[i, 0] * math.sin(th) + dp5[i, 1] * math.cos(th)
                true_v = np.array([fwd / 100.0, lat / 100.0, -dyaw5[i]], dtype=np.float32)
            if np.linalg.norm(true_v) > 0.25:
                wk = "t0_8" if t < 8 else ("t18_50" if t < 50 else "t50_end")
                cid_windows[wk][0].append(pe_arr[t, i])
                cid_windows[wk][1].append(true_v)

    # Max consecutive wall-stuck bout per body + unique 3D spatial cells explored + path length!
    max_bouts, uniq_cells, path_lens, blk_fracs = [], [], [], []
    for i in range(n):
        v_mask = val_arr[:, i]
        if v_mask.sum() < 50:
            continue
        cur, best = 0, 0
        for t in range(ticks - 5):
            if blocked_flags[t, i]:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        max_bouts.append(best)
        p_cnt = max(1, int(push_flags[:, i].sum()))
        blk_fracs.append(float(blocked_flags[:, i].sum()) / p_cnt)
        pts = pos_arr[v_mask, i]
        cells = set((int(math.floor(p[0] / cell_sz)), int(math.floor(p[1] / cell_sz))) for p in pts)
        uniq_cells.append(len(cells))
        step_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        # Filter teleport/respawn jumps (> 250u in 0.1 s)
        path_lens.append(float(step_d[step_d < 250.0].sum()))

    # Control-ID Pearson/cosine correlation per time window (take abs max-axis / yaw-aligned cosine to handle game sign conventions!)
    cid_summary = {}
    for wk, (preds, trues) in cid_windows.items():
        if len(preds) < 20:
            cid_summary[wk] = None
            continue
        P = np.stack(preds, 0)
        Y = np.stack(trues, 0)
        # Per-axis Pearson correlation (fwd, lat, yaw) — independent of global sign convention, report signed!
        corrs = {}
        for ci, cname in enumerate(("fwd", "lat", "yaw")):
            ps, ys = P[:, ci], Y[:, ci]
            if ps.std() > 1e-5 and ys.std() > 1e-5:
                corrs[cname] = round(float(np.corrcoef(ps, ys)[0, 1]), 4)
            else:
                corrs[cname] = 0.0
        cid_summary[wk] = corrs

    summary = {
        "game": game, "arm": arm, "n_bodies": len(uniq_cells),
        "blocked_frac": round(float(np.mean(blk_fracs)), 4) if blk_fracs else None,
        "mean_max_stuck_ticks": round(float(np.mean(max_bouts)), 1) if max_bouts else None,
        "p90_max_stuck_ticks": round(float(np.percentile(max_bouts, 90)), 1) if max_bouts else None,
        "mean_unique_cells": round(float(np.mean(uniq_cells)), 2) if uniq_cells else None,
        "mean_path_dist": round(float(np.mean(path_lens)), 1) if path_lens else None,
        "zero_shot_blockage_head_auc": round(roc_auc(blk_y_eval, blk_s_eval), 4) if len(blk_y_eval) > 30 else None,
        "control_id_corr": cid_summary,
    }
    print(f"  [{game:4s} | {arm:14s}] {json.dumps(summary)}", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/lab/H3-sim2game/20261201/age8_core/age8_final.pt")
    p.add_argument("--games", default="sm64,doom")
    p.add_argument("--out", default="runs/lab/H3-sim2game/20261201/zeroshot_eval")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--ticks", type=int, default=260)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    args = p.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    gpus = tuple(int(g) for g in args.gpus.split(","))
    all_res = {}
    for g in args.games.split(","):
        seed = 901001 if g == "sm64" else 902001
        all_res[g] = {}
        print(f"\n=== ZERO-SHOT TRANSFER FALSIFIER: {g.upper()} (seed={seed}) ===", flush=True)
        for arm in ("age8_zeroshot", "age8_rot180", "held_random", "random"):
            all_res[g][arm] = run_eval_arm(g, arm, args.ckpt, args.envs, args.ticks, seed, args.device, gpus, args.out)
    (Path(args.out) / "zeroshot_results.json").write_text(json.dumps(all_res, indent=2))
    print("\nSaved to", Path(args.out) / "zeroshot_results.json", flush=True)


if __name__ == "__main__":
    main()
