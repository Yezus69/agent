import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch import adapter
from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.age8_core import Age8Core, Age8StreamState
from couch.brain.backbone import VJEPA2Backbone
from couch.brain.episodic import NeuralEpisodicMemory, ZeroShotBlockageSensor, spatial_place_key
from couch.brain.world_model import build_stick_table, encode_pad
from couch.sim.proc3d import Proc3DEnv

STILL = STICK["center"]
OUTER = [0, 2, 4, 10, 14, 20, 22, 24]


def fit_or_load_block_sensor(path, device):
    path = Path(path)
    sensor = ZeroShotBlockageSensor(dim=6144).to(device)
    if path.is_file():
        sensor.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return sensor

    print("[H4] Fitting ZeroShotBlockageSensor strictly on Proc3D (zero real-game data)...", flush=True)
    dev = torch.device(device)
    env = Proc3DEnv(n_envs=32, hw=(112, 112), device=device, seed=4401)
    bb = VJEPA2Backbone(device, batch_size=32, clip_t=8, hw=(256, 256), use_graph=True)
    rng = np.random.default_rng(4402)
    rem = np.zeros(32, dtype=np.int32)
    pad_np = np.zeros((32, 10), dtype=np.int64)
    pad_np[:, 0] = STILL

    X_l, y_l = [], []
    dist_h = torch.zeros(32, 5, device=dev)
    push_h = torch.zeros(32, 5, dtype=torch.bool, device=dev)
    first = np.ones(32, dtype=bool)
    for t in range(180):
        imgs = env.render()
        l4, d4 = bb.step(imgs, first=first)
        feat = ZeroShotBlockageSensor.extract_feat(l4, d4)
        for i in range(32):
            if rem[i] <= 0 or first[i]:
                pad_np[i] = 0
                pad_np[i, 0] = int(rng.choice(OUTER))
                if rng.random() < 0.25:
                    pad_np[i, 1 + int(rng.integers(0, 9))] = 1
                rem[i] = int(rng.integers(8, 22))
            rem[i] -= 1
        info = env.step(torch.from_numpy(pad_np).to(dev), auto_reset=True)
        dist_h = torch.roll(dist_h, -1, dims=1); dist_h[:, -1] = info["dist_xz"]
        push_h = torch.roll(push_h, -1, dims=1); push_h[:, -1] = info["pushing"]
        if t >= 12:
            d5 = dist_h.sum(dim=1)
            p5 = push_h.all(dim=1)
            is_blk = p5 & (d5 < 0.55)
            is_mov = p5 & (d5 > 1.75)
            keep = is_blk | is_mov
            if keep.any():
                X_l.append(feat[keep].cpu())
                y_l.append(is_blk[keep].float().cpu())
        first = info["done"].cpu().numpy()

    X = torch.cat(X_l, 0).to(dev)
    y = torch.cat(y_l, 0).to(dev)
    sensor.fit_from_data(X, y, wd=100.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sensor.state_dict(), path)
    del bb
    torch.cuda.empty_cache()
    print(f"[H4] Saved ZeroShotBlockageSensor (N={len(X)}, blk={int(y.sum())}) to {path}", flush=True)
    return sensor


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


def pixel_red_flash(frames):
    """Universal screen-pixel damage/hurt flash detector for FPS (pure RGB pixels, zero telemetry, H1!)."""
    # frames: (N, H, W, 3) uint8 -> strong red dominance over green/blue
    f = frames[:, :200].astype(np.float32)  # exclude bottom status bar
    red_excess = (f[..., 0] - 0.5 * (f[..., 1] + f[..., 2])).mean(axis=(1, 2))
    return red_excess > 45.0


def run_episodic_arm(game, arm, model, sensor, n, ticks, seed, device, gpus, out_dir, record_for_consolidation=False):
    dev = torch.device(device)
    env, nb = make_env(game, n, Path(out_dir) / f"sims_{game}_{arm}", seed, gpus)
    bb = VJEPA2Backbone(device, batch_size=n, clip_t=8, hw=(256, 256), use_graph=True)
    stream = Age8StreamState(n, ctx=model.ctx, act_dim=model.act_dim, device=device)

    mode = "normal" if arm == "episodic_on" else ("off" if arm in ("episodic_off", "consolidated_empty_mem") else "inverted")
    mem = NeuralEpisodicMemory(
        n_envs=n, key_dim=5120, max_entries=1024, trace_len=24,
        sim_thresh=0.36,  # Universal centered cosine threshold (far places ~-0.05, q95 ~0.22; same spot >0.36!)
        tau=0.06, strength=8.0, device=device, mode=mode,
    )
    stick_tab = build_stick_table(dev)
    sxy = stick_tab[:, :2]
    stick_unit = torch.where(sxy.norm(dim=-1, keepdim=True) > 0.05, sxy / sxy.norm(dim=-1, keepdim=True).clamp(min=1e-6), torch.zeros_like(sxy)).cpu().numpy()

    still_pad = np.tile(np.array([STILL] + [0] * nb, dtype=np.uint8), (n, 1))
    prev_pad = still_pad.copy()
    warmup = 35 if game == "doom" else 15
    consec_blk = np.zeros(n, dtype=np.int32)
    prev_red = np.zeros(n, dtype=bool)
    cooldown = np.zeros(n, dtype=np.int32)
    # Online self-calibrating z-score for zero-shot blockage logit (zero game-specific threshold!)
    logit_ring = []

    pos_hist, val_hist, pad_hist, hurt_hist, blk_sen_hist = [], [], [], [], []
    ep_lat_ms = []
    pending_consol = []  # (tick, body, v_pad, a_pad, last_i, target_probs, is_ep_hit)
    consol_samples = []
    gen_rng = torch.Generator(device=dev).manual_seed(seed + 101)

    def get_eval_state(tel):
        if game == "sm64":
            pos = np.stack([tel["x"], tel["z"]], 1).astype(np.float32)
            valid = (tel["level"] == 16) | (tel["level"] == 9) | (tel["level"] == 6)
            dmg = tel["health"].astype(np.float32)
        else:
            pos = np.stack([tel["x"], tel["y"]], 1).astype(np.float32)
            valid = tel["dead"] == 0
            dmg = tel["damage_taken"].astype(np.float32)
        return pos, valid, dmg

    try:
        frames = env.initial_frames().copy()
        for w in range(warmup):
            bb.step(frames, first=(np.ones(n, dtype=bool) if w == 0 else env.dones()))
            frames = env.step(still_pad).copy()

        for t in range(ticks):
            first = env.dones()
            if t == 0:
                first = np.ones(n, dtype=bool)
            if first.any():
                mem.reset_trace(first)
                consec_blk[first] = 0
                cooldown[first] = 0

            tel = env.telem()
            pos, valid, dmg = get_eval_state(tel)
            l4, d4 = bb.step(frames, first=first)
            pkey = spatial_place_key(l4)  # (N, 5120)

            # Pixel-only universal hazard sensing via online self-calibrated z-score (H1 + H6: ZERO telemetry, ZERO game threshold!)
            blk_lg = sensor.logit(l4, d4).cpu().numpy()
            logit_ring.append(blk_lg.copy())
            if len(logit_ring) > 120:
                logit_ring.pop(0)
            if len(logit_ring) >= 15:
                hist_lg = np.concatenate(logit_ring, 0)
                blk_z = (blk_lg - float(hist_lg.mean())) / max(0.05, float(hist_lg.std()))
            else:
                blk_z = np.zeros(n, dtype=np.float32)
            pushing_prev = np.array([stick_dir(int(prev_pad[i, 0]))[2] >= 1 for i in range(n)], dtype=bool)
            consec_blk = np.where((blk_z > 1.35) & pushing_prev, consec_blk + 1, 0)
            blk_trigger = (consec_blk >= 3) & (cooldown <= 0)
            blk_p = blk_z

            if game == "doom":
                red_now = pixel_red_flash(frames)
                hurt_trigger = red_now & ~prev_red & (cooldown <= 0)
                prev_red = red_now
            else:
                hurt_trigger = np.zeros(n, dtype=bool)

            if blk_trigger.any():
                mem.write_event(blk_trigger, outcome_val=-1.0, lags=(2, 6, 12))
                cooldown[blk_trigger] = 10
            if hurt_trigger.any():
                mem.write_event(hurt_trigger, outcome_val=-1.5, lags=(3, 8, 15))
                cooldown[hurt_trigger] = 15
            cooldown = np.maximum(0, cooldown - 1)

            # Cortex forward pass (100% frozen weights!)
            _, info = stream.step(model, l4, d4, torch.from_numpy(prev_pad), first=first, greedy=True)

            # Fast Neural Episodic Memory retrieval & action-logit modulation (ZERO SGD!)
            t_ep0 = time.perf_counter()
            ep_bias, max_sim = mem.stick_logit_bias(pkey)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ep_lat_ms.append((time.perf_counter() - t_ep0) * 1000.0)

            s_lg = info["stick_logits"] + ep_bias
            b_lg = info["btn_logits"]
            s_probs = (s_lg / 0.55).softmax(-1)
            s_pick = torch.multinomial(s_probs, 1, generator=gen_rng).squeeze(-1)
            b_pick = (torch.rand(b_lg.shape, generator=gen_rng, device=dev) < torch.sigmoid(b_lg)).long()
            raw_pad = torch.cat([s_pick[:, None], b_pick[:, :nb]], dim=-1).to(torch.uint8).cpu().numpy()
            if game == "sm64":
                raw_pad[:, 1 + 7] = 0  # START
                raw_pad[:, 1 + 5] = 0  # C_UP

            # Record BOTH episodic-modulated states AND clean open-travel states; filter strictly by pixel-sensed non-blockage 5 ticks later!
            if record_for_consolidation and len(pending_consol) < 1200 and t >= 20:
                hit_m = (max_sim >= mem.sim_thresh) & (ep_bias.abs().max(dim=-1).values > 0.4)
                clean_m = (~hit_m) & (torch.from_numpy((blk_z < -0.3) & pushing_prev).to(dev)) & (torch.rand(n, device=dev) < 0.06)
                pick_m = hit_m | clean_m
                if pick_m.any():
                    for bi in torch.nonzero(pick_m, as_tuple=False).squeeze(-1).tolist():
                        L = int(stream.length[bi].item())
                        if L >= 16:
                            v_pad = torch.zeros(model.ctx, stream.vis.shape[-1], dtype=torch.float16)
                            a_pad = torch.zeros(model.ctx, stream.act.shape[-1], dtype=torch.float16)
                            v_pad[:L] = stream.vis[bi, :L].half().cpu()
                            a_pad[:L] = stream.act[bi, :L].half().cpu()
                            pending_consol.append((t, bi, v_pad, a_pad, L - 1, s_probs[bi].detach().cpu(), bool(hit_m[bi].item())))

            mem.record_step(pkey, torch.from_numpy(raw_pad).to(dev))

            pos_hist.append(pos)
            val_hist.append(valid)
            pad_hist.append(raw_pad.copy())
            hurt_hist.append(dmg)
            blk_sen_hist.append(blk_p)

            prev_pad = raw_pad
            frames = env.step(raw_pad).copy()
    finally:
        env.close()
        del bb
        torch.cuda.empty_cache()

    pos_arr = np.stack(pos_hist, 0)    # (T, N, 2)
    val_arr = np.stack(val_hist, 0)    # (T, N)
    pad_arr = np.stack(pad_hist, 0)    # (T, N, 1+NB)
    dmg_arr = np.stack(hurt_hist, 0)   # (T, N)
    blk_z_arr = np.stack(blk_sen_hist, 0)  # (T, N) strictly pixel-sensed blockage z-score!

    # Keep only consolidation samples that resulted in pixel-sensed free movement (blk_z < 0.5 over next 5 ticks, 100% H1!)
    for (tk, bi, vp, ap, li, sp, is_ep) in pending_consol:
        if tk + 6 < ticks and float(blk_z_arr[tk + 2:tk + 7, bi].mean()) < 0.4:
            consol_samples.append((vp, ap, li, sp))

    blk_thr = 25.0 if game == "sm64" else 20.0
    revisit_r = 250.0 if game == "sm64" else 130.0
    cell_sz = 250.0 if game == "sm64" else 128.0

    # Evaluate true telemetry blockage & Try #1 -> Try #2 natural revisit adaptation!
    blocked = np.zeros((ticks, n), dtype=bool)
    pushing = np.zeros((ticks, n), dtype=bool)
    for t in range(ticks - 5):
        d5 = np.linalg.norm(pos_arr[t + 5] - pos_arr[t], axis=1)
        for i in range(n):
            if not val_arr[t:t + 6, i].all():
                continue
            r0 = stick_dir(int(pad_arr[t, i, 0]))[2]
            pushing[t, i] = r0 >= 1
            blocked[t, i] = (r0 >= 1) and (d5[i] < blk_thr)

    # Identify real Try #1 hazard moments (first tick of a true blockage bout or Doom damage event)
    # and check what action the agent chooses upon NATURAL REVISIT (t2 >= t1 + 35, dist < revisit_r)!
    revisit_cos = []
    revisit_repeat_blk = []
    n_try1_hazards = 0
    for i in range(n):
        hazards = []
        last_h = -50
        for t in range(15, ticks - 45):
            if not val_arr[t, i]:
                continue
            is_h = (blocked[t, i] and (t - last_h >= 20))
            if game == "doom" and t > 0 and (dmg_arr[t, i] > dmg_arr[t - 1, i]) and (t - last_h >= 20):
                is_h = True
            if is_h:
                u1 = stick_unit[int(pad_arr[t, i, 0])]
                if np.linalg.norm(u1) > 0.1:
                    hazards.append((t, pos_arr[t, i].copy(), u1.copy()))
                    last_h = t
        n_try1_hazards += len(hazards)

        for (t1, p1, u1) in hazards:
            # Find first natural revisit >= 35 ticks later within revisit_r (having left > 1.3 * revisit_r in between!)
            left = False
            for t2 in range(t1 + 10, ticks - 6):
                if not val_arr[t2, i]:
                    left = True  # respawned / new life!
                    continue
                dist = float(np.linalg.norm(pos_arr[t2, i] - p1))
                if dist > revisit_r * 1.25:
                    left = True
                if left and (t2 >= t1 + 35) and dist < revisit_r:
                    u2 = stick_unit[int(pad_arr[t2, i, 0])]
                    if np.linalg.norm(u2) > 0.1:
                        revisit_cos.append(float(np.dot(u1, u2)))
                        revisit_repeat_blk.append(1.0 if blocked[t2:t2 + 6, i].any() else 0.0)
                    break

    max_bouts, uniq_cells, blk_fracs = [], [], []
    for i in range(n):
        vm = val_arr[:, i]
        if vm.sum() < 50:
            continue
        cur, best = 0, 0
        for t in range(ticks - 5):
            if blocked[t, i]:
                cur += 1; best = max(best, cur)
            else:
                cur = 0
        max_bouts.append(best)
        blk_fracs.append(float(blocked[:, i].sum()) / max(1, int(pushing[:, i].sum())))
        pts = pos_arr[vm, i]
        uniq_cells.append(len(set((int(math.floor(p[0] / cell_sz)), int(math.floor(p[1] / cell_sz))) for p in pts)))

    ep_lat_ms.sort()
    summary = {
        "game": game, "arm": arm,
        "mem_writes": int(mem.total_writes),
        "mem_hits": int(mem.total_hits),
        "ep_query_p50_ms": round(ep_lat_ms[len(ep_lat_ms) // 2], 3) if ep_lat_ms else 0.0,
        "n_try1_hazards": int(n_try1_hazards),
        "n_natural_revisits": len(revisit_cos),
        "try2_action_cos_to_try1_fail": round(float(np.mean(revisit_cos)), 4) if revisit_cos else None,
        "try2_repeat_block_rate": round(float(np.mean(revisit_repeat_blk)), 4) if revisit_repeat_blk else None,
        "blocked_frac": round(float(np.mean(blk_fracs)), 4) if blk_fracs else None,
        "mean_max_stuck_ticks": round(float(np.mean(max_bouts)), 1) if max_bouts else None,
        "mean_unique_cells": round(float(np.mean(uniq_cells)), 2) if uniq_cells else None,
    }
    print(f"  [{game:4s} | {arm:22s}] {json.dumps(summary)}", flush=True)
    return summary, consol_samples


@torch.no_grad()
def eval_proc3d_retention(model, device, n_eps=64, ep_len=120, seed=55555):
    """Measure retention of earlier Proc3D alcove-escape & in-context control-ID skills (forgetting check!)."""
    dev = torch.device(device)
    B = 32
    env = Proc3DEnv(n_envs=B, hw=(112, 112), device=device, n_buttons=9, seed=seed)
    bb = VJEPA2Backbone(device, batch_size=B, clip_t=8, hw=(256, 256), use_graph=True)
    stream = Age8StreamState(B, ctx=model.ctx, act_dim=model.act_dim, device=device)
    stick_tab = build_stick_table(dev)

    esc_ok, esc_tot = 0, 0
    cid_cos_l = []
    for _ in range(n_eps // B):
        env.reset(randomize_controls=True)
        bb.reset()
        stream.reset()
        init_pos = env.pos.clone()
        max_disp = torch.zeros(B, device=dev)
        prev_pad = torch.zeros(B, 10, dtype=torch.long, device=dev)
        prev_pad[:, 0] = STILL
        for t in range(ep_len):
            imgs = env.render()
            first = np.ones(B, dtype=bool) if t == 0 else np.zeros(B, dtype=bool)
            l4, d4 = bb.step(imgs, first=first)
            pad_t, info = stream.step(model, l4, d4, prev_pad, first=first, greedy=False, temp=0.6)
            if t >= 20:
                a_v = encode_pad(pad_t.to(dev), stick_tab)
                pe = model.predict_effect(info["h"], a_v)
                rx, ry, mb = env.decode_controller(pad_t.to(dev))
                _, b_cL, b_cR, b_sL, b_sR, _ = mb.unbind(-1)
                is_t = env.ctrl_mode == 1
                te = torch.stack([ry, torch.where(is_t, (b_sR - b_sL) * 0.85, rx), torch.where(is_t, rx + 0.6 * (b_cR - b_cL), b_cR - b_cL)], -1)
                valid = te.norm(dim=-1) > 0.2
                if valid.any():
                    cid_cos_l.append(float(F.cosine_similarity(pe[valid], te[valid], dim=-1).mean()))
            env.step(pad_t.to(dev), auto_reset=False)
            max_disp = torch.maximum(max_disp, torch.hypot(env.pos[:, 0] - init_pos[:, 0], env.pos[:, 2] - init_pos[:, 2]))
            prev_pad = pad_t.to(dev)
        esc_ok += int((max_disp > 4.0).sum().item())
        esc_tot += B
    del bb
    torch.cuda.empty_cache()
    return {"proc3d_escape_rate": round(esc_ok / max(1, esc_tot), 4), "proc3d_cid_cos": round(float(np.mean(cid_cos_l)), 4)}


def slow_consolidate(base_model, consol_samples, device, steps=180, lr=1e-4, kl_anchor=1.0):
    """KL-anchored slow cortex consolidation: distills episodic Try #2 adaptations into frozen weights without forgetting!"""
    dev = torch.device(device)
    if len(consol_samples) < 16:
        print("  [Consolidate] Too few episodic samples to consolidate:", len(consol_samples), flush=True)
        return copy.deepcopy(base_model)

    anchor = copy.deepcopy(base_model).to(dev).eval().requires_grad_(False)
    model = copy.deepcopy(base_model).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)

    # Also sample a small self-generated Proc3D anchor set (32 windows) to prevent catastrophic forgetting!
    env = Proc3DEnv(n_envs=16, hw=(112, 112), device=device, n_buttons=9, seed=7771)
    bb = VJEPA2Backbone(device, batch_size=16, clip_t=8, hw=(256, 256), use_graph=True)
    stream = Age8StreamState(16, ctx=model.ctx, act_dim=model.act_dim, device=device)
    prev_pad = torch.zeros(16, 10, dtype=torch.long, device=dev); prev_pad[:, 0] = STILL
    anc_v, anc_a = [], []
    with torch.no_grad():
        for t in range(48):
            l4, d4 = bb.step(env.render(), first=(np.ones(16, dtype=bool) if t == 0 else np.zeros(16, dtype=bool)))
            pad_t, _ = stream.step(anchor, l4, d4, prev_pad, first=(np.ones(16, dtype=bool) if t == 0 else np.zeros(16, dtype=bool)))
            env.step(pad_t.to(dev), auto_reset=False)
            prev_pad = pad_t.to(dev)
        anc_v = stream.vis.clone()  # (16, 48, 10240) bf16
        anc_a = stream.act.clone()  # (16, 48, 12) bf16
        with torch.autocast("cuda", torch.bfloat16):
            anc_out = anchor(anc_v, anc_a)
            anc_s_logp = anc_out["stick"].float().log_softmax(-1).detach()
            anc_b_p = torch.sigmoid(anc_out["btn"].float()).detach()
    del bb
    torch.cuda.empty_cache()

    V_ep = torch.stack([s[0] for s in consol_samples], 0).to(dev, torch.bfloat16)
    A_ep = torch.stack([s[1] for s in consol_samples], 0).to(dev, torch.bfloat16)
    L_ep = torch.tensor([s[2] for s in consol_samples], dtype=torch.long, device=dev)
    P_ep = torch.stack([s[3] for s in consol_samples], 0).to(dev, torch.float32)

    rng = np.random.default_rng(42)
    N = len(V_ep)
    for st in range(1, steps + 1):
        idx = torch.from_numpy(rng.integers(0, N, size=min(32, N))).to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = model(V_ep[idx], A_ep[idx])
            b_ar = torch.arange(len(idx), device=dev)
            s_lg = out["stick"][b_ar, L_ep[idx]].float()
            l_ep = -(P_ep[idx] * s_lg.log_softmax(-1)).sum(dim=-1).mean()

            # KL anchor on Proc3D working-memory trajectories (preserves control-ID & alcove escape!)
            out_a = model(anc_v, anc_a)
            kl_s = F.kl_div(out_a["stick"].float().log_softmax(-1), anc_s_logp.exp(), reduction="batchmean")
            kl_b = F.binary_cross_entropy_with_logits(out_a["btn"].float(), anc_b_p)
            loss = l_ep + kl_anchor * (kl_s + kl_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 60 == 0 or st == steps:
            print(f"    [Consolidate] step {st}/{steps} l_ep={float(l_ep):.3f} kl_anc={float(kl_s):.4f}", flush=True)
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=["sm64", "doom"])
    p.add_argument("--ckpt", default="runs/lab/H3-sim2game/20261201/age8_core/age8_final.pt")
    p.add_argument("--sensor", default="runs/lab/H4-episodic/20261201/block_sensor.pt")
    p.add_argument("--out", default="runs/lab/H4-episodic/20261201")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--ticks", type=int, default=500)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--run-consolidation", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out) / args.game
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    gpus = tuple(int(g) for g in args.gpus.split(","))

    sensor = fit_or_load_block_sensor(args.sensor, args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = Age8Core(d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], ctx=cfg["ctx"], stick_n=CELLS, n_buttons=cfg["nb"], dropout=0.0).to(dev).eval()
    model.load_state_dict(ck["model"])

    seed = 941001 if args.game == "sm64" else 942001
    print(f"\n=== HAZARD 4A: FROZEN TRY #1 -> TRY #2 EPISODIC ADAPTATION ({args.game.upper()}, seed={seed}, 0 SGD!) ===", flush=True)
    res = {}
    res["episodic_on"], consol_samples = run_episodic_arm(
        args.game, "episodic_on", model, sensor, args.envs, args.ticks, seed, args.device, gpus, out_dir,
        record_for_consolidation=args.run_consolidation,
    )
    res["episodic_off"], _ = run_episodic_arm(args.game, "episodic_off", model, sensor, args.envs, args.ticks, seed, args.device, gpus, out_dir)
    res["episodic_inverted"], _ = run_episodic_arm(args.game, "episodic_inverted", model, sensor, args.envs, args.ticks, seed, args.device, gpus, out_dir)

    if args.run_consolidation:
        print(f"\n=== HAZARD 4B: KL-ANCHORED SLOW CONSOLIDATION + EMPTY-MEMORY & FORGETTING CHECK ({args.game.upper()}) ===", flush=True)
        pre_ret = eval_proc3d_retention(model, args.device, n_eps=64, ep_len=120, seed=55555)
        cons_model = slow_consolidate(model, consol_samples, args.device, steps=180, lr=1e-4, kl_anchor=1.5)
        post_ret = eval_proc3d_retention(cons_model, args.device, n_eps=64, ep_len=120, seed=55555)
        new_seed = 945001 if args.game == "sm64" else 946001
        res["pre_consol_new_seed_empty_mem"], _ = run_episodic_arm(args.game, "episodic_off", model, sensor, args.envs, args.ticks, new_seed, args.device, gpus, out_dir)
        res["post_consol_new_seed_empty_mem"], _ = run_episodic_arm(args.game, "consolidated_empty_mem", cons_model, sensor, args.envs, args.ticks, new_seed, args.device, gpus, out_dir)
        res["retention_pre_proc3d"] = pre_ret
        res["retention_post_proc3d"] = post_ret
        torch.save({"model": cons_model.state_dict(), "cfg": cfg}, out_dir / "age8_consolidated.pt")
        print(f"  [Retention] pre={pre_ret}  post={post_ret}", flush=True)

    (out_dir / "h4_results.json").write_text(json.dumps(res, indent=2))
    print(f"\n[{args.game}] Saved Hazard 4 results to {out_dir / 'h4_results.json'}", flush=True)


if __name__ == "__main__":
    main()
