"""Online Verified Goal Practice (H1/H4/H6-pure) with exact joint PPO and matched shuffled-reward control."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from couch import adapter
from couch.adapter.base import CELLS, RING, STICK, stick_dir
from couch.brain.gcrl import GRID_H, GRID_W, _shared_eye
from couch.brain.gcrl_online import SpatialGoalValueNet
from couch.brain.pulses import PulseArm
from couch.configs import load as load_game_cfg
from couch.brain.visual_verifier import (
    LocalVlmVerifier,
    ScreenerManager,
    load_teacher_effects,
    make_strip,
    select_attempt_indices,
)

OUTER = np.array([c for _, c in RING], dtype=np.uint8)


def _stick_soft_matrix(sigma: float = 0.25, peak: float = 0.75) -> torch.Tensor:
    dirs = np.array([stick_dir(c) for c in range(CELLS)], dtype=np.float32)
    xy = dirs[:, :2] * (dirs[:, 2:3] / 2.0)
    dist2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    neigh = np.exp(-dist2 / (2.0 * sigma * sigma))
    np.fill_diagonal(neigh, 0.0)
    c = STICK["center"]
    neigh[:, c] = 0.0
    neigh[c, :] = 0.0
    inner = [i for i in range(CELLS) if dirs[i, 2] == 1]
    neigh[c, inner] = 1.0
    neigh /= neigh.sum(axis=-1, keepdims=True)
    mat = (1.0 - peak) * neigh
    mat[np.arange(CELLS), np.arange(CELLS)] = peak
    return torch.from_numpy(mat).float()


def _save_audit_grid(records: list[dict], out_path: Path, max_rows: int = 12) -> None:
    if not records:
        return
    wins = [r for r in records if r["r_raw"]]
    losses = [r for r in records if not r["r_raw"]]
    picked = wins[: max_rows // 2] + losses[: max_rows - min(len(wins), max_rows // 2)]
    if not picked:
        return
    rows = []
    for r in picked:
        im = make_strip(r["rgb"], r["pass1_idx"], mirror=False, scale=1).resize((640, 120), Image.BILINEAR)
        canvas = Image.new("RGB", (640, 138), (18, 20, 24))
        canvas.paste(im, (0, 18))
        draw = ImageDraw.Draw(canvas)
        ev = ""
        if isinstance(r.get("vlm_pass1"), dict):
            ev = str(r["vlm_pass1"].get("evidence", ""))[:62]
        st = r.get("status", "failed").upper()[:4]
        color = (90, 255, 110) if r["r_raw"] else ((220, 140, 255) if st == "INCO" else (255, 140, 120))
        draw.text((4, 2), f"{st} | {r['task']} | pk={r['t_peak']} sim={r['sim_peak']:.2f} | {ev}", fill=color)
        rows.append(np.array(canvas))
    Image.fromarray(np.vstack(rows)).save(out_path, quality=90)


def _extract_window(p_full: np.ndarray, d_full: np.ndarray, c_full: np.ndarray, pos: int, seq_len: int):
    """Exact bit-for-bit rollout GRU window + depth delta using prepended preceding context."""
    idx = np.clip(pos - np.arange(seq_len, -1, -1), 0, len(p_full) - 1)
    d_ext = d_full[idx].astype(np.float32)
    return (
        p_full[idx[1:]].astype(np.float32),
        d_ext[1:],
        d_ext[1:, :1] - d_ext[:-1, :1],
        c_full[idx[1:]].astype(np.float32),
    )


def save_checkpoint(path: Path, base_ckpt: dict, net: SpatialGoalValueNet, args, active_btn_mask: list[bool]) -> None:
    cfg = dict(base_ckpt["gcrl"])
    cfg["weights"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    cfg["cfg_w"] = 0.0
    cfg["q_alpha"] = 0.0
    cfg["decode_mode"] = "sample"
    cfg["decode_temp"] = float(args.temp)
    cfg["decode_hold"] = int(args.hold)
    cfg["decode_btn"] = "sample"
    cfg["btn_thresh"] = 0.5
    cfg["active_btn_mask"] = [bool(x) for x in active_btn_mask]
    out = {
        "access": base_ckpt["access"],
        "buttons": base_ckpt["buttons"],
        "size": base_ckpt["size"],
        "gcrl": cfg,
        "goals": base_ckpt["goals"],
    }
    tmp = path.with_suffix(".tmp")
    torch.save(out, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--teacher-root", type=Path, required=True, help="Directory holding teacher-authored effects (H6)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bodies", type=int, default=16)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--goals", nargs="+", required=True)
    ap.add_argument("--attempts-per-life", type=int, default=3)
    ap.add_argument("--attempt-ticks", type=int, default=220)
    ap.add_argument("--batches", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--hold", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--mb-size", type=int, default=128)
    ap.add_argument("--sil-weight", type=float, default=0.5)
    ap.add_argument("--her-weight", type=float, default=0.25)
    ap.add_argument("--v-weight", type=float, default=0.5)
    ap.add_argument("--ent-stick", type=float, default=0.002)
    ap.add_argument("--init-perturb-prob", type=float, default=0.5)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8792")
    ap.add_argument("--vlm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--vlm-workers", type=int, default=8)
    ap.add_argument("--use-screener", action="store_true")
    ap.add_argument("--shuffle-rewards", action="store_true")
    ap.add_argument("--save-every", type=int, default=6)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + "\n")

    device = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Strictly separate RNG streams so --shuffle-rewards NEVER shifts exogenous starts, perturbations, or goal schedule
    sim_rng = np.random.default_rng(args.seed + 1001)
    upd_rng = np.random.default_rng(args.seed + 2002)
    shuf_rng = np.random.default_rng(args.seed + 77777)
    t_rng = torch.Generator(device=device)
    t_rng.manual_seed(args.seed + 99)

    base_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    cfg = base_ckpt["gcrl"]
    seq_len = int(cfg.get("seq_len", 8))
    buttons = list(base_ckpt["buttons"])
    game = adapter.game(args.game)
    game_cfg = load_game_cfg(args.game)
    meta_set = set(game_cfg.get("meta_buttons", []))
    # Mask meta_buttons (e.g. START pause menu) to 0 during active play & exclude from PPO button logp (H6-general)
    abm_list = [b not in meta_set for b in buttons]
    active_btn_mask = torch.tensor(abm_list, dtype=torch.bool, device=device)
    cols = [0, *(1 + game.BUTTONS.index(b) for b in buttons)]
    keep = np.isin(game.BUTTONS, buttons)

    net = SpatialGoalValueNet(cfg["patch_dim"], len(buttons), hidden=cfg["hidden"]).to(device)
    net.load_base_weights(cfg["weights"])
    eye = _shared_eye(device, args.bodies)
    soft_mat = _stick_soft_matrix(sigma=0.25, peak=0.75).to(device)

    teacher_effects = load_teacher_effects(args.teacher_root)
    goal_names = list(args.goals)
    goals_gpu = {}
    for gn in goal_names:
        if gn not in base_ckpt["goals"]:
            raise ValueError(f"Unknown goal {gn!r}; available={list(base_ckpt['goals'])}")
        if gn not in teacher_effects:
            raise ValueError(f"Missing teacher-authored effect for {gn!r} under {args.teacher_root}")
        g = base_ckpt["goals"][gn]
        goals_gpu[gn] = {
            "p": g["p"].to(device).float(),
            "d": g["d"].to(device).float(),
            "cls": g["cls"].to(device).float(),
            "arrive": float(g["arrive"]),
            "effect": teacher_effects[gn],
        }
    goal_to_id = {gn: i for i, gn in enumerate(goal_names)}

    opener = PulseArm(str(args.init_ckpt), game.BUTTONS, keep, device, seed=args.seed)
    verifier = LocalVlmVerifier(url=args.vlm_url, model=args.vlm_model, workers=args.vlm_workers)
    screener = ScreenerManager(len(goal_names), device=device)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    v_opt = torch.optim.AdamW(net.v_head.parameters(), lr=1e-3, weight_decay=1e-4)

    success_bank: dict[str, deque] = {gn: deque(maxlen=128) for gn in goal_names}
    her_bank: deque = deque(maxlen=192)
    ema_rate_raw = {gn: 0.5 for gn in goal_names}
    total_attempts = 0
    total_active_ticks = 0
    total_opener_ticks = 0
    t_start_wall = time.time()

    def fresh_buf():
        return {
            "rgb": [], "p": [], "d": [], "cls": [], "stage": [], "sim": [],
            "stick": [], "btns": [], "logp_joint": [], "v": [], "hold_start": [],
        }

    save_checkpoint(args.out / "init.pt", base_ckpt, net, args, abm_list)

    for b_idx in range(1, args.batches + 1):
        b_t0 = time.time()
        net.eval()
        with torch.inference_mode():
            for gn in goal_names:
                g = goals_gpu[gn]
                g["psi"] = net.encode_goal(g["p"], g["d"], g["cls"])

        n = args.bodies
        opener.reset(n)
        seen = np.zeros((n, opener.policy.recognize.out_features), dtype=bool)
        age = np.full(n, -1, dtype=np.int64)
        feat_win = torch.zeros(n, seq_len, 256 + 128, device=device)
        win_init = np.zeros(n, dtype=bool)
        prev_d0 = torch.zeros(n, 1, GRID_H, GRID_W, device=device)

        # Exogenous matched goal schedule from sim_rng (identical across real & shuffled arms, strict non-repeat!)
        goal_sched = []
        for i in range(n):
            seq = []
            first_g = goal_names[(i + b_idx) % len(goal_names)]
            seq.append(first_g)
            for _m in range(1, args.attempts_per_life):
                cands = [g for g in goal_names if g != seq[-1]] if len(goal_names) > 1 else goal_names
                seq.append(cands[int(sim_rng.integers(len(cands)))])
            goal_sched.append(seq)

        cur_stage = np.zeros(n, dtype=np.int64)
        att_tick = np.zeros(n, dtype=np.int64)
        att_num = np.zeros(n, dtype=np.int64)
        held_stick = torch.full((n,), STICK["center"], dtype=torch.long, device=device)
        hold_left = torch.zeros(n, dtype=torch.long, device=device)

        # Exogenous exploratory initial turn on attempt 0 (3..7 ticks, identical across real & shuffled arms!)
        init_p_dur = np.where(sim_rng.random(n) < args.init_perturb_prob, sim_rng.integers(3, 8, size=n), 0)
        init_p_stick = OUTER[sim_rng.integers(len(OUTER), size=n)]

        # Rolling context rings of last (seq_len + 1) frames BEFORE each attempt starts -> exact GRU & dd match!
        ctx_rings = [{"p": deque(maxlen=seq_len + 1), "d": deque(maxlen=seq_len + 1), "cls": deque(maxlen=seq_len + 1)} for _ in range(n)]
        att_ctx_snap = [None for _ in range(n)]
        cur_bufs = [fresh_buf() for _ in range(n)]
        completed_attempts: list[dict] = []

        sim_dir = args.out / "sims" / f"b{b_idx:04d}"
        fleet_seed = int(sim_rng.integers(2**31))
        env = game.fleet(n, sim_dir, fleet_seed, gpus=(args.gpu,), shards=args.shards)
        max_ticks = 760 + args.attempts_per_life * args.attempt_ticks + 40
        batch_opener_ticks = 0
        try:
            frames = env.initial_frames()
            sy, sx = (px // bins for px, bins in zip(frames.shape[1:3], opener.size, strict=True))
            for tick in range(max_ticks):
                first_b = np.full(n, tick == 0, dtype=bool)
                if tick and env.dones().any():
                    dones = env.dones()
                    first_b |= dones
                    seen[dones] = False
                    age[dones] = -1
                    win_init[dones] = False
                    hold_left[dones] = 0
                    for di in np.flatnonzero(dones):
                        # Clear partial attempt & context cleanly on restart (Astra [0037] #5)
                        cur_bufs[di] = fresh_buf()
                        att_ctx_snap[di] = None
                        att_tick[di] = 0
                        cur_stage[di] = 0
                        ctx_rings[di]["p"].clear()
                        ctx_rings[di]["d"].clear()
                        ctx_rings[di]["cls"].clear()

                out_pad = opener.act(frames, first_b)
                firing = (opener.left == opener.span).cpu().numpy()
                if firing.any():
                    obs = torch.as_tensor(frames[firing, ::sy, ::sx], device=device)
                    classes = opener.policy(obs)[0].argmax(1).cpu().numpy()
                    seen[np.flatnonzero(firing), classes] = True

                enter = (age < 0) & seen.all(1) & (opener.left.cpu().numpy() == 0)
                age[enter] = 0
                win_init[enter] = False
                ready = age >= 0
                batch_opener_ticks += int((~ready).sum())
                out_pad[ready] = 0
                out_pad[ready, 0] = STICK["center"]
                active = (age >= opener.span) & (att_num < args.attempts_per_life)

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

                        o_sp = net.encode_frame_feat(p, d, dd)
                        o_cl = net.cls_proj(cls)
                        step_feat = torch.cat([o_sp, o_cl], dim=-1)

                        feat_win = torch.roll(feat_win, shifts=-1, dims=1)
                        feat_win[:, -1] = step_feat
                        if fresh.any():
                            feat_win[fresh] = step_feat[fresh].unsqueeze(1).expand(-1, seq_len, -1)
                            win_init[ready] = True
                            # Seed context ring with seq_len+1 copies matching left-clamp on fresh frame
                            p_fr = p[fresh].half().cpu().numpy()
                            d_fr = d[fresh].half().cpu().numpy()
                            c_fr = cls[fresh].half().cpu().numpy()
                            for loc, fi in enumerate(np.flatnonzero(fresh.cpu().numpy())):
                                ctx_rings[fi]["p"].clear()
                                ctx_rings[fi]["d"].clear()
                                ctx_rings[fi]["cls"].clear()
                                for _ in range(seq_len + 1):
                                    ctx_rings[fi]["p"].append(p_fr[loc].copy())
                                    ctx_rings[fi]["d"].append(d_fr[loc].copy())
                                    ctx_rings[fi]["cls"].append(c_fr[loc].copy())

                        z = net.gru(feat_win, None)[0][:, -1]

                        p_all_cpu = p.half().cpu().numpy()
                        d_all_cpu = d.half().cpu().numpy()
                        c_all_cpu = cls.half().cpu().numpy()

                        # Bodies in opener->active transition or active perturbation still advance context ring
                        if active.any():
                            act_idx = np.flatnonzero(active)
                            gp_list, gd_list, gpsi_list, sim_last_list = [], [], [], []
                            for i in act_idx:
                                gn = goal_sched[i][int(att_num[i])]
                                g = goals_gpu[gn]
                                k_st = g["p"].size(0)
                                if k_st > 1:
                                    sp_cur = float(torch.matmul(p[i], g["p"][cur_stage[i]].T).max(dim=-1).values.mean().item())
                                    if sp_cur >= g["arrive"] and cur_stage[i] < k_st - 1:
                                        cur_stage[i] += 1
                                st_i = cur_stage[i]
                                gp_list.append(g["p"][st_i])
                                gd_list.append(g["d"][st_i])
                                gpsi_list.append(g["psi"][st_i])
                                sim_last_list.append(float(torch.matmul(p[i], g["p"][-1].T).max(dim=-1).values.mean().item()))

                            ai_t = torch.as_tensor(act_idx, device=device)
                            gp = torch.stack(gp_list, dim=0)
                            gd = torch.stack(gd_list, dim=0)
                            gpsi = torch.stack(gpsi_list, dim=0)

                            s_log, b_log, v_log, _ = net.act_and_value(z[ai_t], p[ai_t], d[ai_t], dd[ai_t], gp, gd, gpsi)
                            s_scaled = F.log_softmax(s_log / max(0.05, args.temp), dim=-1)
                            s_probs = s_scaled.exp()
                            b_probs = torch.sigmoid(b_log)

                            need_new = hold_left[ai_t] <= 0
                            sampled_s = torch.multinomial(s_probs, 1, generator=t_rng).squeeze(1)
                            new_hs = torch.where(need_new, sampled_s, held_stick[ai_t])
                            new_hl = torch.where(need_new, torch.full_like(hold_left[ai_t], max(1, args.hold)), hold_left[ai_t])
                            held_stick[ai_t] = new_hs
                            hold_left[ai_t] = (new_hl - 1).clamp_min(0)

                            btns_t = ((torch.rand(b_probs.shape, device=device, generator=t_rng) < b_probs) & active_btn_mask.unsqueeze(0)).to(torch.uint8)
                            logp_s_t = s_scaled.gather(1, new_hs.unsqueeze(1)).squeeze(1)
                            logp_b_mat = -F.binary_cross_entropy_with_logits(b_log, btns_t.float(), reduction="none")
                            logp_b_sum = (logp_b_mat * active_btn_mask.float()).sum(dim=-1)
                            # Exact joint log-prob of actions sampled at this tick (excluding masked meta_buttons)
                            logp_joint_t = torch.where(need_new, logp_s_t + logp_b_sum, logp_b_sum)
                            v_prob_t = torch.sigmoid(v_log)

                            hs_cpu = new_hs.cpu().numpy().astype(np.uint8)
                            btns_cpu = btns_t.cpu().numpy().astype(np.uint8)
                            lpj_cpu = logp_joint_t.cpu().numpy().astype(np.float32)
                            vp_cpu = v_prob_t.cpu().numpy().astype(np.float32)
                            nn_cpu = need_new.cpu().numpy().astype(bool)

                            for k_loc, i in enumerate(act_idx):
                                in_perturb = (att_num[i] == 0) and (att_tick[i] < init_p_dur[i])
                                if in_perturb:
                                    out_pad[i] = 0
                                    out_pad[i, 0] = init_p_stick[i]
                                    hold_left[i] = 0
                                else:
                                    if att_ctx_snap[i] is None:
                                        # Snapshot the EXACT preceding seq_len+1 frames BEFORE current tick i
                                        att_ctx_snap[i] = (
                                            np.stack(list(ctx_rings[i]["p"]), axis=0),
                                            np.stack(list(ctx_rings[i]["d"]), axis=0),
                                            np.stack(list(ctx_rings[i]["cls"]), axis=0),
                                        )
                                    out_pad[i, cols[0]] = hs_cpu[k_loc]
                                    out_pad[i, cols[1:]] = btns_cpu[k_loc]
                                    buf = cur_bufs[i]
                                    buf["rgb"].append(frames[i].copy())
                                    buf["p"].append(p_all_cpu[i].copy())
                                    buf["d"].append(d_all_cpu[i].copy())
                                    buf["cls"].append(c_all_cpu[i].copy())
                                    buf["stage"].append(int(cur_stage[i]))
                                    buf["sim"].append(float(sim_last_list[k_loc]))
                                    buf["stick"].append(int(hs_cpu[k_loc]))
                                    buf["btns"].append(btns_cpu[k_loc].copy())
                                    buf["logp_joint"].append(float(lpj_cpu[k_loc]))
                                    buf["v"].append(float(vp_cpu[k_loc]))
                                    buf["hold_start"].append(bool(nn_cpu[k_loc]))

                                att_tick[i] += 1
                                if att_tick[i] >= args.attempt_ticks:
                                    buf = cur_bufs[i]
                                    gn = goal_sched[i][int(att_num[i])]
                                    if len(buf["p"]) >= 16 and att_ctx_snap[i] is not None:
                                        cp, cd, cc = att_ctx_snap[i]
                                        completed_attempts.append({
                                            "body": int(i),
                                            "att_num": int(att_num[i]),
                                            "task": gn,
                                            "goal_id": goal_to_id[gn],
                                            "ctx_len": len(cp),
                                            "rgb": np.stack(buf["rgb"], axis=0),
                                            "p_full": np.concatenate([cp, np.stack(buf["p"], axis=0)], axis=0),
                                            "d_full": np.concatenate([cd, np.stack(buf["d"], axis=0)], axis=0),
                                            "cls_full": np.concatenate([cc, np.stack(buf["cls"], axis=0)], axis=0),
                                            "stage": np.array(buf["stage"], dtype=np.int64),
                                            "sim": np.array(buf["sim"], dtype=np.float32),
                                            "stick": np.array(buf["stick"], dtype=np.uint8),
                                            "btns": np.stack(buf["btns"], axis=0),
                                            "logp_joint": np.array(buf["logp_joint"], dtype=np.float32),
                                            "v": np.array(buf["v"], dtype=np.float32),
                                            "hold_start": np.array(buf["hold_start"], dtype=bool),
                                        })
                                    cur_bufs[i] = fresh_buf()
                                    att_ctx_snap[i] = None
                                    att_tick[i] = 0
                                    att_num[i] += 1
                                    cur_stage[i] = 0
                                    hold_left[i] = 0

                        # Push current frame into context ring AFTER snapshotting/evaluating this tick
                        for ri in np.flatnonzero(ready & (~fresh.cpu().numpy())):
                            ctx_rings[ri]["p"].append(p_all_cpu[ri].copy())
                            ctx_rings[ri]["d"].append(d_all_cpu[ri].copy())
                            ctx_rings[ri]["cls"].append(c_all_cpu[ri].copy())

                    age[ready] += 1

                frames = env.step(out_pad)
                if (att_num >= args.attempts_per_life).all():
                    break
        finally:
            env.close()

        t_sim = time.time() - b_t0
        t_v0 = time.time()

        # Pure-pixel peak localization & VLM verification (saving every strip for full evidence)
        scr_feats = []
        for idx, att in enumerate(completed_attempts):
            cl = att["ctx_len"]
            c_f32 = att["cls_full"][cl:].astype(np.float32)
            t_pk, t_eff, p1_idx, p2_idx = select_attempt_indices(c_f32, att["sim"])
            att["t_peak"] = t_pk
            att["t_eff"] = t_eff
            att["pass1_idx"] = p1_idx
            att["pass2_idx"] = p2_idx
            att["sim_peak"] = float(att["sim"][t_pk])
            feat = screener.model.build_feature(c_f32, t_pk, att["sim_peak"], att["goal_id"], len(goal_names))
            att["scr_feat"] = feat
            scr_feats.append(feat)

        probs_scr = screener.predict_prob(np.stack(scr_feats, axis=0)) if (args.use_screener and scr_feats) else np.ones(len(completed_attempts), dtype=np.float32)
        to_vlm_idx = [
            idx for idx, p_s in enumerate(probs_scr)
            if (not args.use_screener) or (not screener.calibrated) or (p_s >= screener.threshold) or (upd_rng.random() < 0.15)
        ]

        vlm_items = [
            {
                "id": f"b{b_idx:04d}_{idx:02d}",
                "task": completed_attempts[idx]["task"],
                "effect": goals_gpu[completed_attempts[idx]["task"]]["effect"],
                "rgb": completed_attempts[idx]["rgb"],
                "pass1_idx": completed_attempts[idx]["pass1_idx"],
                "pass2_idx": completed_attempts[idx]["pass2_idx"],
            }
            for idx in to_vlm_idx
        ]
        vlm_audit_dir = args.out / "verify_logs" / f"b{b_idx:04d}"
        vlm_res = verifier.verify_batch(vlm_items, audit_dir=vlm_audit_dir)
        vlm_map = {idx: res for idx, res in zip(to_vlm_idx, vlm_res, strict=True)}

        for idx, att in enumerate(completed_attempts):
            if idx in vlm_map:
                res = vlm_map[idx]
                status = str(res.get("status", "inconclusive"))
                achieved = status == "achieved"
                att["status"] = status
                att["vlm_pass1"] = res["pass1"]
                att["vlm_pass2"] = res["pass2"]
                if status in ("achieved", "failed"):
                    screener.add(att["scr_feat"], achieved, att["goal_id"])
            else:
                att["status"] = "failed"
                achieved = False
            att["r_raw"] = achieved
            att["r_train"] = achieved
            att["t_eff_train"] = att["t_eff"] if achieved else (len(att["stick"]) - 1)

        if args.use_screener and (b_idx % 2 == 0):
            scr_stat = screener.fit_and_calibrate(min_samples=80, seed=args.seed)
        else:
            scr_stat = {"calibrated": screener.calibrated, "n": len(screener.feats)}

        if b_idx in (1, 2, 5) or (b_idx % 10 == 0):
            _save_audit_grid(completed_attempts, args.out / f"audit_b{b_idx:04d}.jpg")

        for att in completed_attempts:
            del att["rgb"]

        valid_attempts = [a for a in completed_attempts if a["status"] in ("achieved", "failed")]
        n_inconc = len(completed_attempts) - len(valid_attempts)
        # Fail closed on verifier outage (Astra [0037] #4)
        if completed_attempts and n_inconc > max(2, len(completed_attempts) // 4):
            raise RuntimeError(f"Verifier outage: {n_inconc}/{len(completed_attempts)} inconclusive in batch {b_idx}")

        per_goal_raw = {gn: [0, 0] for gn in goal_names}
        for att in valid_attempts:
            per_goal_raw[att["task"]][1] += 1
            if att["r_raw"]:
                per_goal_raw[att["task"]][0] += 1
        for gn in goal_names:
            w, tot = per_goal_raw[gn]
            if tot > 0:
                ema_rate_raw[gn] = 0.85 * ema_rate_raw[gn] + 0.15 * (w / tot)

        # EXACT MATCHED SHUFFLED-WITHIN-GOAL CONTROL using completely separate shuf_rng (zero RNG or truncation leak!)
        if args.shuffle_rewards:
            for gn in goal_names:
                g_atts = [a for a in valid_attempts if a["task"] == gn]
                if len(g_atts) > 1:
                    pairs = [(a["r_raw"], a["t_eff"]) for a in g_atts]
                    perm = shuf_rng.permutation(len(g_atts))
                    for a, pi in zip(g_atts, perm, strict=True):
                        r_p, te_p = pairs[int(pi)]
                        a["r_train"] = bool(r_p)
                        a["t_eff_train"] = min(len(a["stick"]) - 1, int(te_p)) if r_p else (len(a["stick"]) - 1)

        total_opener_ticks += batch_opener_ticks
        for att in valid_attempts:
            total_attempts += 1
            total_active_ticks += len(att["stick"])
            cl = att["ctx_len"]
            her_bank.append({
                "ctx_len": cl,
                "p_full": att["p_full"].copy(),
                "d_full": att["d_full"].copy(),
                "cls_full": att["cls_full"].copy(),
                "stick": att["stick"].copy(),
                "btns": att["btns"].copy(),
            })
            if att["r_train"]:
                cut = max(8, min(len(att["stick"]), int(att["t_eff_train"]) + 1))
                success_bank[att["task"]].append({
                    "task": att["task"],
                    "ctx_len": cl,
                    "p_full": att["p_full"][: cl + cut].copy(),
                    "d_full": att["d_full"][: cl + cut].copy(),
                    "cls_full": att["cls_full"][: cl + cut].copy(),
                    "stage": att["stage"][:cut].copy(),
                    "stick": att["stick"][:cut].copy(),
                    "btns": att["btns"][:cut].copy(),
                })

        t_ver = time.time() - t_v0
        t_u0 = time.time()

        flat_items = []
        for ai, att in enumerate(valid_attempts):
            cut = min(len(att["stick"]), int(att["t_eff_train"]) + 1) if att["r_train"] else len(att["stick"])
            r_val = 1.0 if att["r_train"] else 0.0
            for t in range(cut):
                flat_items.append((ai, t, r_val))

        # Keep cuDNN GRU in train() for backward while disabling Dropout so forward matches rollout eval() bit-for-bit
        net.train()
        net.drop.eval()

        def pack_mb(idx_mb):
            p_l, d_l, dd_l, c_l = [], [], [], []
            gp_l, gd_l, gc_l = [], [], []
            s_l, b_l, lpj_l, r_l, v_old_l, hs_l = [], [], [], [], [], []
            for j in idx_mb:
                ai, t, rv = flat_items[int(j)]
                att = valid_attempts[ai]
                ps, ds, dds, cs = _extract_window(att["p_full"], att["d_full"], att["cls_full"], att["ctx_len"] + t, seq_len)
                p_l.append(ps); d_l.append(ds); dd_l.append(dds); c_l.append(cs)
                g = goals_gpu[att["task"]]
                st_i = min(int(att["stage"][t]), g["p"].size(0) - 1)
                gp_l.append(g["p"][st_i]); gd_l.append(g["d"][st_i]); gc_l.append(g["cls"][st_i])
                s_l.append(int(att["stick"][t]))
                b_l.append(att["btns"][t])
                lpj_l.append(float(att["logp_joint"][t]))
                r_l.append(rv)
                v_old_l.append(float(att["v"][t]))
                hs_l.append(bool(att["hold_start"][t]))
            return (
                torch.from_numpy(np.stack(p_l)).to(device, non_blocking=True),
                torch.from_numpy(np.stack(d_l)).to(device, non_blocking=True),
                torch.from_numpy(np.stack(dd_l)).to(device, non_blocking=True),
                torch.from_numpy(np.stack(c_l)).to(device, non_blocking=True),
                torch.stack(gp_l, dim=0),
                torch.stack(gd_l, dim=0),
                torch.stack(gc_l, dim=0),
                torch.tensor(s_l, dtype=torch.long, device=device),
                torch.from_numpy(np.stack(b_l)).to(device, non_blocking=True).float(),
                torch.tensor(lpj_l, dtype=torch.float32, device=device),
                torch.tensor(r_l, dtype=torch.float32, device=device),
                torch.tensor(v_old_l, dtype=torch.float32, device=device),
                torch.tensor(hs_l, dtype=torch.bool, device=device),
            )

        # EXACT ZERO-UPDATE PPO RATIO ASSERTION BEFORE STEP 0 (Astra [0037] #1)
        ratio_err = 0.0
        if len(flat_items) >= args.mb_size:
            with torch.inference_mode():
                check_idx = np.linspace(0, len(flat_items) - 1, min(64, len(flat_items)), dtype=int)
                p_seq, d_seq, dd_seq, c_seq, gp, gd, gc, stick_t, btns_t, old_lpj, _, _, hs_mask = pack_mb(check_idx)
                z = net.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
                psi_g = net.encode_goal(gp, gd, gc)
                s_log, b_log, _, _ = net.act_and_value(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], gp, gd, psi_g)
                s_sc = F.log_softmax(s_log / max(0.05, args.temp), dim=-1)
                new_lps = s_sc.gather(1, stick_t.unsqueeze(1)).squeeze(1)
                new_lpb = (-F.binary_cross_entropy_with_logits(b_log, btns_t, reduction="none") * active_btn_mask.float()).sum(dim=-1)
                new_lpj = torch.where(hs_mask, new_lps + new_lpb, new_lpb)
                ratio_err = float((new_lpj - old_lpj).abs().max().item())
            if ratio_err > 5e-3:
                raise RuntimeError(f"On-policy PPO logp mismatch before update: max_abs_diff={ratio_err:.6f}")

            # On batch 1, pre-calibrate detached v_head (zero actor change!) so E[R - V] ≈ 0 from step 0
            if b_idx == 1:
                for _ in range(2):
                    order_v = upd_rng.permutation(len(flat_items))
                    for st_i in range(0, len(order_v) - args.mb_size + 1, args.mb_size):
                        p_seq, d_seq, dd_seq, c_seq, gp, gd, gc, _, _, _, r_t, _, _ = pack_mb(order_v[st_i : st_i + args.mb_size])
                        with torch.no_grad():
                            z = net.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
                            psi_g = net.encode_goal(gp, gd, gc)
                        _, _, v_log, _ = net.act_and_value(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], gp, gd, psi_g)
                        lv = F.binary_cross_entropy_with_logits(v_log, r_t)
                        v_opt.zero_grad(set_to_none=True)
                        lv.backward()
                        v_opt.step()
                # Refresh stored rollout v_old cleanly after batch-1 calibration (actor weights untouched!)
                with torch.inference_mode():
                    for ai, att in enumerate(valid_attempts):
                        t_n = len(att["stick"])
                        idxs = [(ai, t) for t in range(t_n)]
                        vs = []
                        for s0 in range(0, t_n, 128):
                            sub = idxs[s0 : s0 + 128]
                            pl, dl, ddl, cl_l, gpl, gdl, gcl = [], [], [], [], [], [], []
                            g = goals_gpu[att["task"]]
                            for _, tt in sub:
                                ps, ds, dds, cs = _extract_window(att["p_full"], att["d_full"], att["cls_full"], att["ctx_len"] + tt, seq_len)
                                pl.append(ps); dl.append(ds); ddl.append(dds); cl_l.append(cs)
                                sti = min(int(att["stage"][tt]), g["p"].size(0) - 1)
                                gpl.append(g["p"][sti]); gdl.append(g["d"][sti]); gcl.append(g["cls"][sti])
                            p_s = torch.from_numpy(np.stack(pl)).to(device)
                            d_s = torch.from_numpy(np.stack(dl)).to(device)
                            dd_s = torch.from_numpy(np.stack(ddl)).to(device)
                            c_s = torch.from_numpy(np.stack(cl_l)).to(device)
                            gp_s, gd_s, gc_s = torch.stack(gpl), torch.stack(gdl), torch.stack(gcl)
                            z_s = net.encode_seq(p_s, d_s, dd_s, c_s)[:, -1]
                            psi_s = net.encode_goal(gp_s, gd_s, gc_s)
                            _, _, vl_s, _ = net.act_and_value(z_s, p_s[:, -1], d_s[:, -1], dd_s[:, -1], gp_s, gd_s, psi_s)
                            vs.append(torch.sigmoid(vl_s).cpu().numpy())
                        att["v"] = np.concatenate(vs, axis=0).astype(np.float32)

        lv_sum = lppo_sum = lsil_sum = lher_sum = ent_sum = clip_frac_sum = 0.0
        n_steps = 0

        if len(flat_items) >= args.mb_size:
            for _ep in range(args.ppo_epochs):
                order = upd_rng.permutation(len(flat_items))
                for start in range(0, len(order) - args.mb_size + 1, args.mb_size):
                    idx_mb = order[start : start + args.mb_size]
                    p_seq, d_seq, dd_seq, c_seq, gp, gd, gc, stick_t, btns_t, old_lpj, r_t, v_old_t, hs_mask = pack_mb(idx_mb)

                    z = net.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
                    psi_g = net.encode_goal(gp, gd, gc)
                    s_log, b_log, v_log, _ = net.act_and_value(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], gp, gd, psi_g)

                    # 1. Outcome value BCE (detached trunk -> zero critic corruption); frozen rollout V_old -> stable A = R - V_old
                    l_v = F.binary_cross_entropy_with_logits(v_log, r_t)
                    adv = r_t - v_old_t

                    # 2. Exact Joint Clipped PPO (unbiased over stick + active non-meta buttons, zero std division!)
                    s_scaled = F.log_softmax(s_log / max(0.05, args.temp), dim=-1)
                    new_lps = s_scaled.gather(1, stick_t.unsqueeze(1)).squeeze(1)
                    new_lpb = (-F.binary_cross_entropy_with_logits(b_log, btns_t, reduction="none") * active_btn_mask.float()).sum(dim=-1)
                    new_lpj = torch.where(hs_mask, new_lps + new_lpb, new_lpb)
                    rho = (new_lpj - old_lpj).clamp(-5.0, 5.0).exp()
                    l_ppo = -torch.minimum(rho * adv, rho.clamp(0.8, 1.2) * adv).mean()
                    clip_frac = float(((rho < 0.8) | (rho > 1.2)).float().mean().item())
                    ent_s = -(s_scaled.exp() * s_scaled).sum(dim=-1).mean()

                    loss = args.v_weight * l_v + l_ppo - args.ent_stick * ent_s

                    # 3. Goal-Balanced Verified-Success Replay CE (cut at t_eff -> zero trailing coasting)
                    avail_goals = [gn for gn in goal_names if len(success_bank[gn]) > 0]
                    l_sil = torch.zeros((), device=device)
                    if avail_goals and args.sil_weight > 0:
                        sil_n = 64
                        sp_l, sd_l, sdd_l, sc_l, sgp_l, sgd_l, sgc_l, ss_l, sb_l = [], [], [], [], [], [], [], [], []
                        for si in range(sil_n):
                            gn = avail_goals[si % len(avail_goals)]
                            bank = success_bank[gn]
                            ep = bank[int(upd_rng.integers(len(bank)))]
                            t = int(upd_rng.integers(len(ep["stick"])))
                            ps, ds, dds, cs = _extract_window(ep["p_full"], ep["d_full"], ep["cls_full"], ep["ctx_len"] + t, seq_len)
                            sp_l.append(ps); sd_l.append(ds); sdd_l.append(dds); sc_l.append(cs)
                            g = goals_gpu[gn]
                            st_i = min(int(ep["stage"][t]), g["p"].size(0) - 1)
                            sgp_l.append(g["p"][st_i]); sgd_l.append(g["d"][st_i]); sgc_l.append(g["cls"][st_i])
                            ss_l.append(int(ep["stick"][t])); sb_l.append(ep["btns"][t])
                        sp_seq = torch.from_numpy(np.stack(sp_l)).to(device, non_blocking=True)
                        sd_seq = torch.from_numpy(np.stack(sd_l)).to(device, non_blocking=True)
                        sdd_seq = torch.from_numpy(np.stack(sdd_l)).to(device, non_blocking=True)
                        sc_seq = torch.from_numpy(np.stack(sc_l)).to(device, non_blocking=True)
                        sgp, sgd, sgc = torch.stack(sgp_l), torch.stack(sgd_l), torch.stack(sgc_l)
                        ss_t = torch.tensor(ss_l, dtype=torch.long, device=device)
                        sb_t = torch.from_numpy(np.stack(sb_l)).to(device, non_blocking=True).float()
                        sz = net.encode_seq(sp_seq, sd_seq, sdd_seq, sc_seq)[:, -1]
                        spsi = net.encode_goal(sgp, sgd, sgc)
                        ss_log, sb_log, _ = net.act_logits(sz, sp_seq[:, -1], sd_seq[:, -1], sdd_seq[:, -1], sgp, sgd, spsi)
                        l_sil = -(soft_mat[ss_t] * F.log_softmax(ss_log, dim=-1)).sum(dim=-1).mean() + F.binary_cross_entropy_with_logits(sb_log, sb_t)
                        loss = loss + args.sil_weight * l_sil

                    # 4. Active-Motion Hindsight Relabeling (relabels all branches by what they actually achieved)
                    l_her = torch.zeros((), device=device)
                    if len(her_bank) >= 4 and args.her_weight > 0:
                        hp_l, hd_l, hdd_l, hc_l, hgp_l, hgd_l, hgc_l, hs_t_l, hb_t_l = [], [], [], [], [], [], [], [], []
                        tries = 0
                        while len(hp_l) < 64 and tries < 256:
                            tries += 1
                            ep = her_bank[int(upd_rng.integers(len(her_bank)))]
                            el = len(ep["stick"])
                            if el < 14:
                                continue
                            t = int(upd_rng.integers(0, el - 8))
                            if ep["stick"][t] == STICK["center"] and not ep["btns"][t].any():
                                continue
                            k = int(upd_rng.integers(4, min(65, el - t)))
                            gt = t + k
                            cl = ep["ctx_len"]
                            c0 = ep["cls_full"][cl + t].astype(np.float32)
                            cg = ep["cls_full"][cl + gt].astype(np.float32)
                            if (1.0 - float(np.dot(c0, cg))) < 0.05:
                                continue
                            ps, ds, dds, cs = _extract_window(ep["p_full"], ep["d_full"], ep["cls_full"], cl + t, seq_len)
                            hp_l.append(ps); hd_l.append(ds); hdd_l.append(dds); hc_l.append(cs)
                            hgp_l.append(ep["p_full"][cl + gt].astype(np.float32))
                            hgd_l.append(ep["d_full"][cl + gt].astype(np.float32))
                            hgc_l.append(cg)
                            hs_t_l.append(int(ep["stick"][t]))
                            hb_t_l.append(ep["btns"][t])
                        if len(hp_l) >= 16:
                            hp_seq = torch.from_numpy(np.stack(hp_l)).to(device, non_blocking=True)
                            hd_seq = torch.from_numpy(np.stack(hd_l)).to(device, non_blocking=True)
                            hdd_seq = torch.from_numpy(np.stack(hdd_l)).to(device, non_blocking=True)
                            hc_seq = torch.from_numpy(np.stack(hc_l)).to(device, non_blocking=True)
                            hgp = torch.from_numpy(np.stack(hgp_l)).to(device, non_blocking=True)
                            hgd = torch.from_numpy(np.stack(hgd_l)).to(device, non_blocking=True)
                            hgc = torch.from_numpy(np.stack(hgc_l)).to(device, non_blocking=True)
                            hs_t = torch.tensor(hs_t_l, dtype=torch.long, device=device)
                            hb_t = torch.from_numpy(np.stack(hb_t_l)).to(device, non_blocking=True).float()
                            hz = net.encode_seq(hp_seq, hd_seq, hdd_seq, hc_seq)[:, -1]
                            hpsi = net.encode_goal(hgp, hgd, hgc)
                            hs_log, hb_log, _ = net.act_logits(hz, hp_seq[:, -1], hd_seq[:, -1], hdd_seq[:, -1], hgp, hgd, hpsi)
                            l_her = -(soft_mat[hs_t] * F.log_softmax(hs_log, dim=-1)).sum(dim=-1).mean() + F.binary_cross_entropy_with_logits(hb_log, hb_t)
                            loss = loss + args.her_weight * l_her

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

                    lv_sum += float(l_v.item())
                    lppo_sum += float(l_ppo.item())
                    lsil_sum += float(l_sil.item())
                    lher_sum += float(l_her.item())
                    ent_sum += float(ent_s.item())
                    clip_frac_sum += clip_frac
                    n_steps += 1

        t_upd = time.time() - t_u0
        ctr_rate = float(np.mean([float((a["stick"] == STICK["center"]).mean()) for a in valid_attempts])) if valid_attempts else 0.0
        a_rate = float(np.mean([float(a["btns"][:, 0].mean()) for a in valid_attempts])) if valid_attempts else 0.0
        b_rate = float(np.mean([float(a["btns"][:, 1].mean()) for a in valid_attempts])) if valid_attempts else 0.0
        v_mean = float(np.mean([float(a["v"].mean()) for a in valid_attempts])) if valid_attempts else 0.0
        active_bh = total_active_ticks / 36000.0
        total_bh = (total_active_ticks + total_opener_ticks) / 36000.0
        rec = {
            "batch": b_idx,
            "wall_s": round(time.time() - t_start_wall, 1),
            "t_sim": round(t_sim, 1),
            "t_ver": round(t_ver, 1),
            "t_upd": round(t_upd, 1),
            "attempts": total_attempts,
            "inconc": n_inconc,
            "active_bh": round(active_bh, 3),
            "total_bh": round(total_bh, 3),
            "vlm_calls": verifier.total_calls,
            "ratio_err": round(ratio_err, 6),
            "clip_frac": round(clip_frac_sum / max(1, n_steps), 3),
            "per_goal_raw": {gn: f"{per_goal_raw[gn][0]}/{per_goal_raw[gn][1]}" for gn in goal_names},
            "ema_raw": {gn: round(ema_rate_raw[gn], 3) for gn in goal_names},
            "bank": {gn: len(success_bank[gn]) for gn in goal_names},
            "v_mean": round(v_mean, 3),
            "ctr": round(ctr_rate, 3),
            "a_rate": round(a_rate, 4),
            "b_rate": round(b_rate, 4),
            "l_v": round(lv_sum / max(1, n_steps), 4),
            "l_ppo": round(lppo_sum / max(1, n_steps), 4),
            "l_sil": round(lsil_sum / max(1, n_steps), 4),
            "l_her": round(lher_sum / max(1, n_steps), 4),
            "ent": round(ent_sum / max(1, n_steps), 3),
            "scr": scr_stat,
            "shuffled": bool(args.shuffle_rewards),
        }
        with (args.out / "history.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        g_str = " ".join(f"{gn.split()[-1]}:{rec['per_goal_raw'][gn]}(ema={rec['ema_raw'][gn]:.2f},bk={rec['bank'][gn]})" for gn in goal_names)
        print(
            f"[b{b_idx:03d} | {rec['wall_s']:5.0f}s | bh={active_bh:.2f}/{total_bh:.2f} | vlm={verifier.total_calls} | rerr={ratio_err:.1e}] "
            f"{g_str} | V={v_mean:.2f} ctr={ctr_rate:.2f} A={a_rate:.3f} B={b_rate:.3f} "
            f"| lv={rec['l_v']:.3f} ppo={rec['l_ppo']:+.3f} sil={rec['l_sil']:.2f} clip={rec['clip_frac']:.2f} "
            f"(sim={t_sim:.1f}s ver={t_ver:.1f}s upd={t_upd:.1f}s)",
            flush=True,
        )

        save_checkpoint(args.out / "latest.pt", base_ckpt, net, args, abm_list)
        if b_idx % args.save_every == 0 or b_idx == args.batches:
            save_checkpoint(args.out / f"b{b_idx:04d}.pt", base_ckpt, net, args, abm_list)


if __name__ == "__main__":
    main()
