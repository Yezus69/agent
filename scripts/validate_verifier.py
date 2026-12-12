"""Validate pure-pixel LocalVlmVerifier precision, recall, and speed before online training."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from couch import adapter
from couch.adapter.base import STICK
from couch.brain.gcrl import GRID_H, GRID_W, _shared_eye
from couch.brain.gcrl_online import SpatialGoalValueNet
from couch.brain.pulses import PulseArm
from couch.brain.visual_verifier import LocalVlmVerifier, load_teacher_effects, make_strip, select_attempt_indices
from scripts.motion_challenge import MotionChallenge


def ground_truth_hit(tel_slice, task: str) -> bool:
    level = tel_slice["level"]
    a = tel_slice["action"]
    if task == "Read the Sign":
        return bool(((level == 16) & (a == 4872)).any())
    if task == "Climb the Tree":
        return bool(((level == 16) & np.isin(a, [135267136, 1049411, 1049412, 1049413])).any())
    if task == "Enter the Castle":
        return bool(((level == 6) & np.maximum.accumulate(level == 16)).any())
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--teacher-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=920001)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8792")
    ap.add_argument("--vlm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--goals", nargs="+", default=["Read the Sign", "Climb the Tree"])
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    base = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = base["gcrl"]
    seq_len = int(cfg.get("seq_len", 8))
    buttons = list(base["buttons"])
    game = adapter.game("sm64")
    cols = [0, *(1 + game.BUTTONS.index(b) for b in buttons)]
    keep = np.isin(game.BUTTONS, buttons)

    net = SpatialGoalValueNet(cfg["patch_dim"], len(buttons), hidden=cfg["hidden"]).to(device).eval()
    net.load_base_weights(cfg["weights"])
    n = 16
    eye = _shared_eye(device, n)
    opener = PulseArm(str(args.ckpt), game.BUTTONS, keep, device, seed=args.seed)
    verifier = LocalVlmVerifier(url=args.vlm_url, model=args.vlm_model, workers=args.workers)
    t_rng = torch.Generator(device=device)
    t_rng.manual_seed(args.seed + 7)

    angles = [-135, -90, -45, 0, 45, 90, 135, 180]
    effects = load_teacher_effects(args.teacher_root)
    all_items = []
    gt_list = []

    for gi, goal in enumerate(args.goals):
        g_cpu = base["goals"][goal]
        g = {
            "p": g_cpu["p"].to(device).float(),
            "d": g_cpu["d"].to(device).float(),
            "cls": g_cpu["cls"].to(device).float(),
            "arrive": float(g_cpu["arrive"]),
        }
        with torch.inference_mode():
            g["psi"] = net.encode_goal(g["p"], g["d"], g["cls"])

        opener.reset(n)
        seen = np.zeros((n, opener.policy.recognize.out_features), dtype=bool)
        age = np.full(n, -1, dtype=np.int64)
        stage = np.zeros(n, dtype=np.int64)
        feat_win = torch.zeros(n, seq_len, 256 + 128, device=device)
        win_init = np.zeros(n, dtype=bool)
        prev_d0 = torch.zeros(n, 1, GRID_H, GRID_W, device=device)
        held_stick = torch.full((n,), STICK["center"], dtype=torch.long, device=device)
        hold_left = torch.zeros(n, dtype=torch.long, device=device)
        ch = MotionChallenge(args.seed + gi * 31, 8, 1, angles, 5, 0)

        rgb_b = [[] for _ in range(n)]
        cls_b = [[] for _ in range(n)]
        sim_b = [[] for _ in range(n)]
        tel_b = [[] for _ in range(n)]

        sim_dir = args.out / f"sims_{gi}"
        env = game.fleet(n, sim_dir, args.seed + gi * 31, gpus=(args.gpu,), shards=8)
        try:
            frames = env.initial_frames()
            sy, sx = (px // bins for px, bins in zip(frames.shape[1:3], opener.size, strict=True))
            for tick in range(900):
                first_b = np.full(n, tick == 0, dtype=bool)
                pad = opener.act(frames, first_b)
                firing = (opener.left == opener.span).cpu().numpy()
                if firing.any():
                    obs = torch.as_tensor(frames[firing, ::sy, ::sx], device=device)
                    classes = opener.policy(obs)[0].argmax(1).cpu().numpy()
                    seen[np.flatnonzero(firing), classes] = True
                enter = (age < 0) & seen.all(1) & (opener.left.cpu().numpy() == 0)
                age[enter] = 0
                win_init[enter] = False
                ready = age >= 0
                pad[ready] = 0
                pad[ready, 0] = STICK["center"]
                active = age >= opener.span

                if ready.any():
                    with torch.inference_mode():
                        st = eye.encode_static(frames)
                        d_n = st["depth_n"]
                        gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
                        gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
                        d = torch.stack([d_n, gx, gy], dim=1).float()
                        p, cls = net.project_raw(st["p"], st["cls"])
                        fresh = torch.as_tensor(~win_init, device=device)
                        dd = torch.where(fresh[:, None, None, None], torch.zeros_like(d[:, :1]), d[:, :1] - prev_d0)
                        prev_d0 = d[:, :1].clone()
                        step_feat = torch.cat([net.encode_frame_feat(p, d, dd), net.cls_proj(cls)], dim=-1)
                        feat_win = torch.roll(feat_win, shifts=-1, dims=1)
                        feat_win[:, -1] = step_feat
                        if fresh.any():
                            feat_win[fresh] = step_feat[fresh].unsqueeze(1).expand(-1, seq_len, -1)
                            win_init[ready] = True
                        z = net.gru(feat_win, None)[0][:, -1]

                        if active.any():
                            k_st = g["p"].size(0)
                            if k_st > 1:
                                st_idx = torch.as_tensor(stage, device=device)
                                sp = torch.bmm(p, g["p"][st_idx].transpose(1, 2)).max(dim=-1).values.mean(dim=-1).cpu().numpy()
                                stage[(sp >= g["arrive"]) & active & (stage < k_st - 1)] += 1
                            st_idx = torch.as_tensor(stage, device=device)
                            s_log, b_log, _ = net.act_logits(z, p, d, dd, g["p"][st_idx], g["d"][st_idx], g["psi"][st_idx])
                            need = hold_left <= 0
                            if need.any():
                                samp = torch.multinomial(F.softmax(s_log / 0.7, dim=-1), 1, generator=t_rng).squeeze(1)
                                held_stick = torch.where(need, samp, held_stick)
                                hold_left = torch.where(need, torch.full_like(hold_left, 2), hold_left)
                            hold_left = (hold_left - 1).clamp_min(0)
                            bp = torch.sigmoid(b_log)
                            btns = (torch.rand(bp.shape, device=device, generator=t_rng) < bp).to(torch.uint8)
                            pred = torch.cat([held_stick.unsqueeze(1).to(torch.uint8), btns], dim=1).cpu().numpy()
                            pad[np.ix_(active, cols)] = pred[active]

                            sim_last = torch.bmm(p, g["p"][-1:].expand(n, -1, -1).transpose(1, 2)).max(dim=-1).values.mean(dim=-1).cpu().numpy()
                            c_np = cls.cpu().numpy()
                            for i in np.flatnonzero(active):
                                if len(rgb_b[i]) < 220:
                                    rgb_b[i].append(frames[i].copy())
                                    cls_b[i].append(c_np[i].copy())
                                    sim_b[i].append(float(sim_last[i]))
                    age[ready] += 1

                ch.apply(tick, pad[8:], active[8:])
                frames = env.step(pad)
                tel_now = env.telem()
                for i in np.flatnonzero(active):
                    if len(tel_b[i]) < len(rgb_b[i]):
                        tel_b[i].append(tel_now[i].copy())
                if all(len(x) >= 220 for x in rgb_b):
                    break
        finally:
            env.close()

        for i in range(n):
            rgb_arr = np.stack(rgb_b[i], axis=0)
            cls_arr = np.stack(cls_b[i], axis=0)
            sim_arr = np.array(sim_b[i], dtype=np.float32)
            tel_arr = np.stack(tel_b[i], axis=0)
            t_pk, t_eff, p1, p2 = select_attempt_indices(cls_arr, sim_arr)
            gt = ground_truth_hit(tel_arr, goal)
            gt_list.append(gt)
            all_items.append({
                "id": f"g{gi}_b{i:02d}",
                "task": goal,
                "effect": effects[goal],
                "rgb": rgb_arr,
                "pass1_idx": p1,
                "pass2_idx": p2,
                "t_peak": t_pk,
                "sim_peak": float(sim_arr[t_pk]),
                "gt": gt,
            })

    t0 = time.time()
    res = verifier.verify_batch(all_items, audit_dir=args.out / "vlm_logs")
    dt = time.time() - t0

    tp = fp = fn = tn = inconc = 0
    rows_img = []
    per_goal = {}
    for it, r in zip(all_items, res, strict=True):
        status = str(r.get("status", "inconclusive"))
        pred = status == "achieved"
        gt = bool(it["gt"])
        g = it["task"]
        per_goal.setdefault(g, {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "inconc": 0})
        if status == "inconclusive":
            inconc += 1; per_goal[g]["inconc"] += 1; lbl = "INC"
        elif pred and gt:
            tp += 1; per_goal[g]["tp"] += 1; lbl = "TP"
        elif pred and not gt:
            fp += 1; per_goal[g]["fp"] += 1; lbl = "FP"
        elif (not pred) and gt:
            fn += 1; per_goal[g]["fn"] += 1; lbl = "FN"
        else:
            tn += 1; per_goal[g]["tn"] += 1; lbl = "TN"
        if lbl in ("TP", "FP", "FN", "INC") or len(rows_img) < 16:
            im = make_strip(it["rgb"], it["pass1_idx"], mirror=False, scale=1).resize((640, 120), Image.BILINEAR)
            c = Image.new("RGB", (640, 138), (18, 20, 24))
            c.paste(im, (0, 18))
            d = ImageDraw.Draw(c)
            ev = str((r.get("pass1") or {}).get("evidence", ""))[:60]
            col = {"TP": (80, 255, 110), "FP": (255, 80, 80), "FN": (255, 220, 80), "TN": (170, 180, 190), "INC": (220, 140, 255)}[lbl]
            d.text((4, 2), f"{lbl} | {it['task']} | pk={it['t_peak']} sim={it['sim_peak']:.2f} | {ev}", fill=col)
            rows_img.append(np.array(c))

    if rows_img:
        Image.fromarray(np.vstack(rows_img)).save(args.out / "verifier_audit.jpg", quality=92)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    summary = {
        "total": len(all_items),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "inconc": inconc,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "vlm_calls": verifier.total_calls,
        "vlm_s": round(dt, 2),
        "clips_per_s": round(len(all_items) / max(0.01, dt), 2),
        "per_goal": per_goal,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
