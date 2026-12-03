import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch import adapter
from couch.brain.jac_servo import (
    GRID_H,
    GRID_W,
    OUTER32,
    STILL,
    UNIT,
    JacServoArm,
    JacServoNet,
    button_swap_indices,
    extract_bg_patches,
    loss_jacobian,
    loss_target,
    measure_visual_flow,
)
from couch.brain.vlm_coach import DEFAULT_MODEL, DEFAULT_PORT, VlmCoachClient
from couch.perception.encoder import Eyes
from scripts.gate import EVAL, allowed_buttons, make_fleet


def select_candidates(cands, existing_cls, k, rng, stall_thr=0.965):
    m = len(cands)
    if m <= k:
        return list(range(m))
    cls_all = F.normalize(torch.stack([c["cls"].float() for c in cands]), dim=-1)
    dp_norms = np.array([c["dp_norm"] for c in cands], dtype=np.float32)
    sim4s = np.array([c["sim4"] for c in cands], dtype=np.float32)

    picked = []
    used = np.zeros(m, dtype=bool)
    max_sim_picked = np.full(m, -1.0, dtype=np.float32)

    def add_pick(idx: int):
        used[idx] = True
        picked.append(idx)
        sim_i = (cls_all @ cls_all[idx]).numpy()
        np.maximum(max_sim_picked, sim_i, out=max_sim_picked)

    # 1) 15% uniform on-policy draw
    n_uni = max(1, int(0.15 * k))
    for i in rng.choice(m, size=min(n_uni, m), replace=False):
        add_pick(int(i))

    # 2) 20% deduplicated high-change / stalled frontier moments (pixel-only)
    n_front = max(1, int(0.20 * k))
    score_hi = dp_norms / (np.percentile(dp_norms, 90) + 1e-6) + 1.5 * (sim4s > stall_thr).astype(np.float32)
    added = 0
    for i in np.argsort(-score_hi):
        i = int(i)
        if not used[i] and max_sim_picked[i] < 0.96:
            add_pick(i)
            added += 1
            if added >= n_front or len(picked) >= k:
                break

    # 3) Remaining via greedy farthest-point cosine novelty on DINOv3 CLS
    if existing_cls is not None and len(existing_cls) > 0:
        max_sim = np.maximum(max_sim_picked, (cls_all @ existing_cls.T).amax(dim=-1).numpy())
    else:
        max_sim = max_sim_picked.copy()
    max_sim[used] = 2.0

    while len(picked) < k:
        i = int(np.argmin(max_sim))
        if used[i]:
            break
        used[i] = True
        picked.append(i)
        sim_i = (cls_all @ cls_all[i]).numpy()
        np.maximum(max_sim, sim_i, out=max_sim)
        max_sim[used] = 2.0
    return picked


def save_label_sheet(samples, net, device, buttons, keep, out_path, n_show=16):
    if not samples:
        return
    idx = np.linspace(0, len(samples) - 1, min(n_show, len(samples))).round().astype(int)
    cols = 4
    rows = (len(idx) + cols - 1) // cols
    W, H, top = 240, 180, 26
    canvas = Image.new("RGB", (cols * W, rows * (H + top)), (18, 18, 18))
    dr = ImageDraw.Draw(canvas)
    net.eval()
    with torch.no_grad():
        for k, si in enumerate(idx):
            s = samples[si]
            r, c = divmod(k, cols)
            x0, y0 = c * W, r * (H + top)
            im = Image.fromarray(s["rgb"]).resize((W, H), Image.Resampling.BILINEAR)
            canvas.paste(im, (x0, y0 + top))
            gx = x0 + int(s["x"] * W)
            gy = y0 + top + int(s["y"] * H)
            dr.ellipse([gx - 6, gy - 6, gx + 6, gy + 6], outline=(0, 255, 80), width=2)
            _, xy_h, f_h, bl = net(s["p"][None].to(device), s["dp"][None].to(device), s["cls"][None].to(device))
            px = x0 + int((float(xy_h[0, 0]) * 0.5 + 0.5) * W)
            py = y0 + top + int((float(xy_h[0, 1]) * 0.5 + 0.5) * H)
            dr.line([(px - 5, py), (px + 5, py)], fill=(255, 50, 50), width=2)
            dr.line([(px, py - 5), (px, py + 5)], fill=(255, 50, 50), width=2)
            pb = [buttons[j] for j in range(len(buttons)) if keep[j] and float(torch.sigmoid(bl[0, j])) >= 0.5]
            dr.text((x0 + 3, y0 + 1), f"T:{s['s'][:22]} b={','.join(s['b'])}", fill=(150, 255, 150))
            dr.text((x0 + 3, y0 + 13), f"S:f={float(f_h[0]):+.1f}(t={s['f']:+.1f}) b={','.join(pb)}", fill=(255, 180, 180))
    canvas.save(out_path, quality=90)


def calibrate_jacobian(env, eyes, net, device, nb, ticks, warmup, rng):
    t0 = time.perf_counter()
    d_name = "depth-anything/Depth-Anything-V2-Small-hf"
    d_proc = AutoImageProcessor.from_pretrained(d_name)
    d_mod = AutoModelForDepthEstimation.from_pretrained(d_name).to(device, torch.bfloat16).eval().requires_grad_(False)

    @torch.no_grad()
    def batch_depth(rgbs):
        inp = d_proc(images=list(rgbs), return_tensors="pt")["pixel_values"].to(device, torch.bfloat16)
        d = d_mod(pixel_values=inp).predicted_depth
        return F.interpolate(d[:, None].float(), (GRID_H, GRID_W), mode="bilinear", align_corners=False)[:, 0]

    n = env.n
    frames = env.initial_frames().copy()
    still = np.zeros((n, 1 + nb), dtype=np.uint8)
    still[:, 0] = STILL
    for _ in range(warmup):
        frames = env.step(still).copy()

    p0 = eyes(frames)[0]
    p_hist = [p0]
    d_hist = [batch_depth(frames)]
    bg_ring = extract_bg_patches(p0).unsqueeze(0).repeat(4, 1, 1, 1)
    ring_idx = 0

    cells = rng.choice(OUTER32, size=n)
    burst = np.zeros(n, dtype=np.int32)
    U_list, F_list, sim4_list = [], [], []

    for t in range(ticks):
        re = (burst >= 4) | env.dones()
        if re.any():
            cells[re] = rng.choice(OUTER32, size=int(re.sum()))
            burst[re] = 0
        pad = np.zeros((n, 1 + nb), dtype=np.uint8)
        pad[:, 0] = cells
        frames = env.step(pad).copy()
        dones = env.dones()
        p_now = eyes(frames)[0]
        d_now = batch_depth(frames)

        bg = extract_bg_patches(p_now)
        sim4 = torch.quantile((bg * bg_ring[ring_idx % 4]).sum(dim=-1), 0.75, dim=-1).cpu().numpy()
        if dones.any():
            dt = torch.as_tensor(dones, device=device, dtype=torch.bool)
            for k in range(4):
                bg_ring[k, dt] = bg[dt]
        elif t >= 4:
            sim4_list.append(sim4)
        bg_ring[ring_idx % 4] = bg
        ring_idx += 1

        p_hist.append(p_now)
        d_hist.append(d_now)
        burst += 1
        if len(p_hist) >= 3:
            keep_m = (burst >= 3) & (~dones)
            if keep_m.any():
                flow, valid = measure_visual_flow(p_hist[-3], p_hist[-1], d_hist[-3], d_hist[-1])
                ok = valid.cpu().numpy() & keep_m
                if ok.any():
                    U_list.append(torch.from_numpy(UNIT[cells[ok]]).to(device))
                    F_list.append(flow[ok])
        if len(p_hist) > 3:
            p_hist.pop(0)
            d_hist.pop(0)

    del d_mod, d_proc
    torch.cuda.empty_cache()

    if sim4_list:
        s4_all = np.concatenate(sim4_list)
        stall_thr = float(np.clip(np.percentile(s4_all, 95), 0.90, 0.99))
        net.stall_thr.fill_(stall_thr)
    else:
        stall_thr = float(net.stall_thr.item())

    last_grad_norm = 0.0
    loss_val = 0.0
    n_pairs = 0
    if U_list:
        U = torch.cat(U_list, dim=0)
        FL = torch.cat(F_list, dim=0)
        n_pairs = int(len(U))
        scale = FL.std(dim=0).clamp_min(1e-4)
        net.flow_scale.copy_(scale)

        opt = torch.optim.Adam([net.J], lr=5e-2)
        for _ in range(250):
            opt.zero_grad()
            loss = loss_jacobian(net, U, FL)
            loss.backward()
            last_grad_norm = float(net.J.grad.norm().item())
            opt.step()
        loss_val = float(loss.item())

    R = net.polar_R().detach().cpu().numpy()
    ang = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    det = float(np.linalg.det(R))
    info = {
        "n_pairs": n_pairs,
        "sec": round(time.perf_counter() - t0, 2),
        "J": np.round(net.J.detach().cpu().numpy(), 3).tolist(),
        "R": np.round(R, 3).tolist(),
        "angle_deg": round(ang, 2),
        "det_R": round(det, 2),
        "flow_scale": np.round(net.flow_scale.cpu().numpy(), 4).tolist(),
        "stall_thr": round(stall_thr, 4),
        "loss_jac": round(loss_val, 4),
        "J_grad_norm": round(last_grad_norm, 5),
    }
    return frames, info


def _stack_split(split, device):
    return (
        torch.stack(split["p"]).to(device),
        torch.stack(split["dp"]).to(device),
        torch.stack(split["cls"]).to(device),
        torch.stack(split["xy"]).to(device),
        torch.stack(split["f"]).to(device),
        torch.stack(split["b"]).to(device),
    )


@torch.no_grad()
def _eval_split(net, split, device, keep_t, buttons, keep):
    if not split["p"]:
        return {}
    P, DP, CL, XY, FV, BV = _stack_split(split, device)
    net.eval()
    tot_loss = 0.0
    n_tot = len(P)
    xy_ps, bp_s = [], []
    for e0 in range(0, n_tot, 256):
        sl = slice(e0, e0 + 256)
        l_chunk, _ = loss_target(net, P[sl], DP[sl], CL[sl], XY[sl], FV[sl], BV[sl], keep_t)
        tot_loss += float(l_chunk.item()) * len(P[sl])
        _, xyp, _, blp = net(P[sl], DP[sl], CL[sl])
        xy_ps.append(xyp)
        bp_s.append((torch.sigmoid(blp) >= 0.5).float())
    xy_p = torch.cat(xy_ps, dim=0)
    bp = torch.cat(bp_s, dim=0)
    nb = len(buttons)
    btn_rates = {buttons[j]: round(float(BV[:, j].mean()), 3) for j in range(nb) if keep[j]}
    pred_rates = {buttons[j]: round(float(bp[:, j].mean()), 3) for j in range(nb) if keep[j]}
    mask = keep_t.bool()
    btn_acc = float((bp[:, mask] == BV[:, mask]).float().mean()) if mask.any() else 1.0
    out = {
        "loss": round(tot_loss / max(1, n_tot), 4),
        "xy_mae": round(float((xy_p - XY).abs().mean()), 4),
        "btn_acc": round(btn_acc, 4),
        "tgt_b": btn_rates,
        "pred_b": pred_rates,
    }
    del P, DP, CL, XY, FV, BV
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, choices=("sm64", "doom"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--bodies", type=int, default=16)
    ap.add_argument("--seed", type=int, default=801001)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--vlm-url", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    ap.add_argument("--vlm-gpu", type=int, default=2)
    ap.add_argument("--vlm-model", default=DEFAULT_MODEL)
    ap.add_argument("--jac-ticks", type=int, default=160)
    ap.add_argument("--round-ticks", default="160,300,300,300,300,300")
    ap.add_argument("--round-queries", default="240,200,160,120,80,0")
    ap.add_argument("--prefix", default="15,25")
    ap.add_argument("--vlm-scale", type=int, default=2)
    ap.add_argument("--gain-x", type=float, default=1.6)
    a = ap.parse_args()

    t_start = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    buttons = tuple(adapter.game(a.game).BUTTONS)
    nb = len(buttons)
    keep = allowed_buttons(a.game, buttons, "yaml", [])
    keep_t = torch.from_numpy(keep).to(device)
    swap_pairs = button_swap_indices(buttons)

    round_ticks = [int(x) for x in a.round_ticks.split(",")]
    round_queries = [int(x) for x in a.round_queries.split(",")]
    assert len(round_ticks) == len(round_queries)
    last_q_round = max((i for i, q in enumerate(round_queries) if q > 0), default=-1)

    eyes = Eyes(device, hw=(240, 320), batch_size=a.bodies)
    net = JacServoNet(n_buttons=nb).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[train] game={a.game} bodies={a.bodies} params={n_params} allowed={[b for b, k in zip(buttons, keep) if k]}", flush=True)

    prefix = None if a.prefix == "none" else tuple(int(x) for x in a.prefix.split(","))
    env = make_fleet(a.game, a.bodies, out / "sims", a.seed, False, tuple(int(g) for g in a.gpus.split(",")), prefix)
    coach = None
    try:
        # Phase 1: Self-supervised Jacobian & stall-threshold calibration (0 VLM calls)
        frames, jac_info = calibrate_jacobian(env, eyes, net, device, nb, a.jac_ticks, EVAL[a.game]["warmup"], rng)
        print(f"[jac] {json.dumps(jac_info)}", flush=True)

        coach = VlmCoachClient(
            url=a.vlm_url, gpu=a.vlm_gpu, model=a.vlm_model, auto_start=True, log_path=out / "vlm_server.log"
        )

        # Shared rollout Arm (identical state machine to frozen gate.py eval)
        arm = JacServoArm(buttons=buttons, allowed=keep, device=str(device), seed=a.seed, net=net, eyes=eyes)
        arm.gain_x = a.gain_x
        arm.sync_calibration()
        arm.reset(a.bodies)

        tr_ds = {k: [] for k in ("p", "dp", "cls", "xy", "f", "b")}
        val_ds = {k: [] for k in ("p", "dp", "cls", "xy", "f", "b")}
        existing_cls = None
        vis_samples = []
        n_frames_labeled = 0

        n = a.bodies
        prev_rgb = frames.copy()
        exp_cells = rng.choice(OUTER32, size=n)
        exp_left = np.zeros(n, dtype=np.int32)

        opt = torch.optim.AdamW([p for name, p in net.named_parameters() if name != "J"], lr=1e-3, weight_decay=3e-2)
        logs = []
        total_vlm_calls = 0
        total_body_ticks = 0

        for r_idx, (t_r, q_r) in enumerate(zip(round_ticks, round_queries)):
            tr0 = time.perf_counter()
            cands = []
            net.eval()
            eps_noise = max(0.0, 0.20 * (1.0 - r_idx / max(1, last_q_round))) if last_q_round > 0 else 0.0
            online_castle = 0
            online_frags = 0
            prev_tel = env.telem()

            for t in range(t_r):
                dones = env.dones() | ((r_idx == 0) & (t == 0))
                p_now, cls_now = eyes(frames)
                dp_now, sim4 = arm.update_state(p_now, dones)

                if q_r > 0 and (t % 3 == 0):
                    dp_norms = dp_now.float().norm(dim=-1).mean(dim=-1).cpu().numpy()
                    for b in range(n):
                        cands.append(
                            {
                                "rgb": frames[b].copy(),
                                "prev_rgb": frames[b].copy() if dones[b] else prev_rgb[b].copy(),
                                "first": bool(dones[b]),
                                "p": p_now[b].cpu(),
                                "dp": dp_now[b].cpu(),
                                "cls": cls_now[b].cpu(),
                                "dp_norm": float(dp_norms[b]),
                                "sim4": float(sim4[b]),
                            }
                        )

                if r_idx == 0:
                    re = (exp_left <= 0) | dones
                    if re.any():
                        exp_cells[re] = rng.choice(OUTER32, size=int(re.sum()))
                        exp_left[re] = rng.integers(8, 18, size=int(re.sum()))
                    exp_left -= 1
                    btns = np.zeros((n, nb), dtype=np.uint8)
                    pad = np.concatenate([exp_cells[:, None].astype(np.uint8), btns], axis=1)
                else:
                    pad = arm.act_from_obs(p_now, dp_now, cls_now, sim4, eps_noise=eps_noise, rng=rng)

                prev_rgb = frames.copy()
                frames = env.step(pad).copy()
                total_body_ticks += n

                # Diagnostic-only telemetry read (H1: never fed into model, loss, selection, or stopping)
                cur_tel = env.telem()
                if a.game == "sm64":
                    online_castle += int(((cur_tel["level"] == 6) & (prev_tel["level"] != 6)).sum())
                else:
                    same_m = cur_tel["match"] == prev_tel["match"]
                    df = np.where(same_m, cur_tel["frags"].astype(np.int64) - prev_tel["frags"].astype(np.int64), 0)
                    online_frags += int(np.maximum(0, df).sum())
                prev_tel = cur_tel

            vlm_dt = 0.0
            n_ok = 0
            sample_tags = []
            if q_r > 0 and cands:
                picks = select_candidates(cands, existing_cls, q_r, rng, stall_thr=arm.stall_thr)
                rgbs = [cands[i]["rgb"] for i in picks]
                labels = []
                for s0 in range(0, len(rgbs), 64):
                    lbls, dt_b = coach.label_batch(a.game, rgbs[s0 : s0 + 64], scale=a.vlm_scale)
                    labels.extend(lbls)
                    vlm_dt += dt_b
                total_vlm_calls += len(rgbs)

                ok_items = [(cands[i], lb) for i, lb in zip(picks, labels) if lb["ok"]]
                n_ok = len(ok_items)
                if ok_items:
                    flip_rgbs = [np.ascontiguousarray(c["rgb"][:, ::-1]) for c, _ in ok_items]
                    flip_prev = [np.ascontiguousarray(c["prev_rgb"][:, ::-1]) for c, _ in ok_items]
                    fp_list, fc_list, fdp_list = [], [], []
                    for s0 in range(0, len(flip_rgbs), a.bodies):
                        chunk = np.stack(flip_rgbs[s0 : s0 + a.bodies])
                        p_f, c_f = eyes(chunk)
                        p_prev_f, _ = eyes(np.stack(flip_prev[s0 : s0 + a.bodies]))
                        for j_c in range(len(chunk)):
                            is_first = ok_items[s0 + j_c][0]["first"]
                            fp_list.append(p_f[j_c].cpu())
                            fc_list.append(c_f[j_c].cpu())
                            fdp_list.append(torch.zeros_like(p_f[j_c]).cpu() if is_first else (p_f[j_c] - p_prev_f[j_c]).cpu())

                    new_cls = []
                    for idx_o, (c, lb) in enumerate(ok_items):
                        tx = float(lb["x"]) * 2.0 - 1.0
                        ty = float(lb["y"]) * 2.0 - 1.0
                        f_v = float(lb["f"])
                        bv = np.zeros(nb, dtype=np.float32)
                        for bname in lb["b"]:
                            if bname in buttons:
                                bv[buttons.index(bname)] = 1.0
                        bv_f = bv.copy()
                        for ia, ib in swap_pairs:
                            bv_f[ia], bv_f[ib] = bv_f[ib], bv_f[ia]

                        # Group original + flip twin into the same split (10% held-out validation, zero leakage)
                        dst = val_ds if (n_frames_labeled % 10 == 0) else tr_ds
                        n_frames_labeled += 1

                        for p_v, dp_v, c_v, xy_v, b_v in (
                            (c["p"], c["dp"], c["cls"], [tx, ty], bv.copy()),
                            (fp_list[idx_o], fdp_list[idx_o], fc_list[idx_o], [-tx, ty], bv_f),
                        ):
                            dst["p"].append(p_v)
                            dst["dp"].append(dp_v)
                            dst["cls"].append(c_v)
                            dst["xy"].append(torch.tensor(xy_v, dtype=torch.float32))
                            dst["f"].append(torch.tensor(f_v, dtype=torch.float32))
                            dst["b"].append(torch.from_numpy(b_v))

                        new_cls.append(F.normalize(c["cls"].float(), dim=-1))
                        if len(sample_tags) < 6:
                            sample_tags.append(f"{lb['s']}(x={lb['x']:.2f},f={f_v:+.1f},b={lb['b']})")
                        if len(vis_samples) < 64 or (idx_o % 10 == 0):
                            vis_samples.append({**c, **lb})

                    new_cls_t = torch.stack(new_cls)
                    existing_cls = new_cls_t if existing_cls is None else torch.cat([existing_cls, new_cls_t], dim=0)

            train_info = {}
            if q_r > 0 and tr_ds["p"]:
                P, DP, CL, XY, FV, BV = _stack_split(tr_ds, device)
                is_final_train = r_idx == last_q_round
                n_steps = 320 if is_final_train else 200
                bs = min(64, len(P))
                best_val = float("inf")
                best_state = None
                last_parts = {}
                max_gn = 0.0

                for step_i in range(n_steps):
                    net.train()
                    if is_final_train:
                        lr_now = 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step_i / max(1, n_steps - 1))))
                        for g in opt.param_groups:
                            g["lr"] = float(lr_now)
                    bi = torch.randint(0, len(P), (bs,), device=device)
                    dp_b = DP[bi].float()
                    dp_mask = (torch.rand(bs, 1, 1, device=device) > 0.10).float()
                    p_b = P[bi].float() + 0.02 * torch.randn_like(P[bi].float())
                    opt.zero_grad()
                    loss, last_parts = loss_target(net, p_b, dp_b * dp_mask, CL[bi].float(), XY[bi], FV[bi], BV[bi], keep_t)
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
                    max_gn = max(max_gn, gn)
                    opt.step()

                    if is_final_train and val_ds["p"] and ((step_i + 1) % 40 == 0 or step_i == n_steps - 1):
                        v_m = _eval_split(net, val_ds, device, keep_t, buttons, keep)
                        if v_m["loss"] < best_val:
                            best_val = v_m["loss"]
                            best_state = copy.deepcopy(net.state_dict())

                if best_state is not None:
                    net.load_state_dict(best_state)
                del P, DP, CL, XY, FV, BV

                tr_m = _eval_split(net, tr_ds, device, keep_t, buttons, keep)
                val_m = _eval_split(net, val_ds, device, keep_t, buttons, keep)
                train_info = {
                    "n_tr": len(tr_ds["p"]),
                    "n_val": len(val_ds["p"]),
                    "loss": {k: round(v, 4) for k, v in last_parts.items()},
                    "tr_xy_mae": tr_m.get("xy_mae"),
                    "val_loss": val_m.get("loss"),
                    "val_xy_mae": val_m.get("xy_mae"),
                    "val_btn_acc": val_m.get("btn_acc"),
                    "grad_max": round(max_gn, 3),
                    "tgt_b": tr_m.get("tgt_b"),
                    "pred_b": tr_m.get("pred_b"),
                }

            round_bh = (t_r * n) / 36000.0
            rec = {
                "round": r_idx + 1,
                "ticks": t_r,
                "vlm_q": q_r,
                "vlm_ok": n_ok,
                "vlm_dt": round(vlm_dt, 2),
                "calls_per_bh": round(q_r / max(round_bh, 1e-6), 1),
                "round_s": round(time.perf_counter() - tr0, 1),
                "diag_events": online_castle if a.game == "sm64" else online_frags,
                **train_info,
                "samples": sample_tags[:3],
            }
            logs.append(rec)
            print(f"[r{r_idx+1}] {json.dumps(rec)}", flush=True)

        ckpt = {
            "model": net.state_dict(),
            "ch": net.ch,
            "buttons": buttons,
            "allowed": keep.tolist(),
            "game": a.game,
            "gain_x": a.gain_x,
            "btn_thr": 0.5,
            "stall_thr": float(net.stall_thr.item()),
            "jac": jac_info,
            "total_vlm_calls": total_vlm_calls,
            "total_bh": round(total_body_ticks / 36000.0, 4),
            "wall_s": round(time.perf_counter() - t_start, 1),
            "logs": logs,
        }
        torch.save(ckpt, out / "final.pt")
        (out / "train_summary.json").write_text(json.dumps({k: v for k, v in ckpt.items() if k != "model"}, indent=1))
        save_label_sheet(vis_samples, net, device, buttons, keep, out / "vlm_check.jpg")
        print(f"[done] saved {out / 'final.pt'} in {ckpt['wall_s']}s (total_vlm={total_vlm_calls}, total_bh={ckpt['total_bh']})", flush=True)
    finally:
        env.close()
        if coach is not None:
            coach.close()


if __name__ == "__main__":
    main()
