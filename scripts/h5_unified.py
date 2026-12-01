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
from couch.adapter.doom_senses import DoomHudReader
from couch.agent.hud import Reader as Sm64HudReader
from couch.agent.s2 import S2
from couch.brain.age8_core import Age8Core, Age8StreamState
from couch.brain.backbone import VJEPA2Backbone
from couch.brain.episodic import ZeroShotBlockageSensor, spatial_place_key
from couch.brain.unified import UnifiedBrain
from couch.brain.world_model import build_stick_table, encode_pad
from couch.configs import load as load_cfg

STILL = STICK["center"]


def allowed_button_mask(game):
    """Universal H6 button mask read strictly from each game's YAML manual config (no per-game hardcoding!)."""
    gmod = adapter.game(game)
    cfg = load_cfg(game)
    act_btns = set(cfg.get("action_buttons", gmod.BUTTONS))
    # Also allow horizontal camera rotation (C_LEFT, C_RIGHT) if present in game buttons
    act_btns |= {"C_LEFT", "C_RIGHT"}
    return np.array([b in act_btns for b in gmod.BUTTONS], dtype=bool)


def make_env(game, n, sims_dir, seed, gpus):
    sims_dir = Path(sims_dir)
    sims_dir.mkdir(parents=True, exist_ok=True)
    if game == "sm64":
        from couch.adapter.fleet import make as make_sm64
        from couch.adapter.sm64_senses import BUTTONS as SM64_BTNS, Saves
        saves = Saves(sims_dir, n, "runs/core/saves/one-star.sav")
        saves.start()
        env = make_sm64(n, sims_dir, seed, shards=min(8, n), buttons=SM64_BTNS, prefix=(15, 25), gpus=gpus)
        nb = len(SM64_BTNS)
    else:
        gmod = adapter.game("doom")
        env = gmod.fleet(n, sims_dir, seed, shards=min(8, n))
        nb = len(gmod.BUTTONS)
    return env, nb


class PixelHudRewards:
    """Universal pixel-only HUD counter & hurt sensor (H1 strict: zero telemetry!)."""

    def __init__(self, game, n, device):
        self.game = game
        self.n = n
        self.device = device
        if game == "doom":
            self.reader = DoomHudReader()
            self.prev_frags = np.zeros(n, np.int32)
            self.prev_hp = np.full(n, 100, np.int32)
            self.prev_arm = np.zeros(n, np.int32)
            self.prev_ammo = np.full(n, 50, np.int32)
            self.init = np.zeros(n, bool)
        else:
            self.reader = Sm64HudReader("runs/core/senses/reader.pt", device)
            self.prev_coins = np.zeros(n, np.int32)
            self.prev_stars = np.ones(n, np.int32)
            self.star_cand = np.full(n, -1, np.int32)
            self.star_hold = np.zeros(n, np.int32)
            self.prev_hp = np.full(n, 8, np.int32)
            self.prev_scene = np.zeros(n, np.int32)
            self.init = np.zeros(n, bool)

    def reset(self, mask):
        m = np.asarray(mask, bool)
        self.init[m] = False
        if self.game == "sm64":
            self.star_cand[m] = -1
            self.star_hold[m] = 0

    @torch.no_grad()
    def step(self, frames, first):
        """Returns universal pixel-only (r_obj, r_prog, r_hurt, dark) arrays of shape (N,)."""
        self.reset(first)
        n = len(frames)
        r_obj = np.zeros(n, np.float32)
        r_prog = np.zeros(n, np.float32)
        r_hurt = np.zeros(n, np.float32)

        if self.game == "doom":
            rd = self.reader(frames)
            dark = rd["dark"]
            ok = rd["bar_ok"] & ~rd["dead"]
            for i in range(n):
                if not ok[i]:
                    if rd["dead"][i] and self.init[i]:
                        r_hurt[i] += 2.0
                        self.init[i] = False
                    continue
                fr, hp, arm, am = int(rd["frags"][i]), int(rd["health"][i]), int(rd["armor"][i]), int(rd["ammo"][i])
                if self.init[i]:
                    if fr > self.prev_frags[i] and fr - self.prev_frags[i] <= 3:
                        r_obj[i] += float(fr - self.prev_frags[i])
                    if float(rd["gold"][i]) > 6.0 or (arm > self.prev_arm[i]) or (am > self.prev_ammo[i] + 2):
                        r_prog[i] += 1.0
                    if float(rd["pain"][i]) > 10.0 or (hp >= 0 and self.prev_hp[i] >= 0 and hp < self.prev_hp[i] - 5):
                        r_hurt[i] += 1.0
                if fr >= -10:
                    self.prev_frags[i] = fr
                if hp >= 0:
                    self.prev_hp[i] = hp
                if arm >= 0:
                    self.prev_arm[i] = arm
                if am >= 0:
                    self.prev_ammo[i] = am
                self.init[i] = True
            return r_obj, r_prog, r_hurt, dark
        else:
            lum = frames[:, ::4, ::4].reshape(n, -1).mean(1)
            dark = (lum < 20) | (lum > 250)
            rd = self.reader(frames)
            for i in range(n):
                if dark[i]:
                    continue
                coins = int(rd["coins"][i])
                stars = int(rd["stars"][i])
                hp = int(rd["health"][i])
                sc = int(rd["scene"][i])  # 0=grounds, 1=castle, 2=course, 3=menu
                if self.init[i]:
                    # Require 5 consecutive matching star reads (OBJECTIVE_HOLD=5) to kill 1-tick HUD flicker!
                    if stars > self.prev_stars[i] and stars - self.prev_stars[i] <= 2:
                        if stars == self.star_cand[i]:
                            self.star_hold[i] += 1
                            if self.star_hold[i] == 5:
                                r_obj[i] += 1.0
                                self.prev_stars[i] = stars
                        else:
                            self.star_cand[i] = stars
                            self.star_hold[i] = 1
                    else:
                        self.star_cand[i] = -1
                        self.star_hold[i] = 0
                    if coins > self.prev_coins[i] and coins - self.prev_coins[i] <= 5 and sc == 2:
                        r_prog[i] += float(coins - self.prev_coins[i])
                    if hp >= 0 and self.prev_hp[i] >= 0 and hp < self.prev_hp[i] and hp <= 7:
                        r_hurt[i] += 1.0
                else:
                    if stars >= 0:
                        self.prev_stars[i] = stars
                if coins >= 0:
                    self.prev_coins[i] = coins
                if hp >= 0 and hp <= 8:
                    self.prev_hp[i] = hp
                self.prev_scene[i] = sc
                self.init[i] = True
            return r_obj, r_prog, r_hurt, dark


def farthest_point_keyframes(keys_np, n_select=16, seed=42, weights=None):
    """Select n_select maximally diverse own-play keyframes in centered V-JEPA 2 place space (zero telemetry!)."""
    N = len(keys_np)
    rng = np.random.default_rng(seed)
    # Subsample pool if large for instant speed
    pool_idx = rng.choice(N, size=min(N, 2500), replace=False)
    K = keys_np[pool_idx].astype(np.float32)
    K = K - K.mean(0, keepdims=True)
    K = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-6)

    if weights is not None:
        w_pool = weights[pool_idx]
        first = int(np.argmax(w_pool))
    else:
        first = int(rng.integers(0, len(K)))
    chosen = [first]
    min_dist = 1.0 - (K @ K[first])
    for _ in range(n_select - 1):
        # Slightly bias toward high-potential frontier points when weights provided
        score = min_dist if weights is None else min_dist * (0.7 + 0.3 * np.clip(weights[pool_idx], 0.0, 3.0))
        nxt = int(np.argmax(score))
        chosen.append(nxt)
        d_new = 1.0 - (K @ K[nxt])
        min_dist = np.minimum(min_dist, d_new)
    return pool_idx[np.array(chosen, dtype=np.int64)]


def build_s2_sheet(frames_16, out_path):
    """Build clean 4x4 numbered contact sheet (1..16) for 1-call frontier VLM grounding."""
    W, H, top = 240, 180, 22
    sheet = Image.new("RGB", (4 * W, 4 * (H + top)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for i, fr in enumerate(frames_16):
        r, c = i // 4, i % 4
        x0, y0 = c * W, r * (H + top)
        draw.rectangle([x0, y0, x0 + W, y0 + top], fill=(30, 30, 30))
        draw.text((x0 + 8, y0 + 3), f"FRAME #{i + 1}", fill=(255, 230, 60))
        sheet.paste(Image.fromarray(fr).resize((W, H)), (x0, y0 + top))
    sheet.save(out_path)
    return np.array(sheet)


def query_s2_sheet(s2, game, sheet_rgb, round_idx, batch_idx, brief):
    """ONE single frontier VLM call grading 16 own-experience keyframes using strictly the manual brief (H6)."""
    # Trim brief cleanly to core objective + structure + HUD (~2500 chars) to stay token-frugal
    short_brief = brief[:2400]
    prompt = (
        f"GAME MANUAL EXCERPT:\n{short_brief}\n\n"
        "The attached 4x4 image shows 16 numbered moments (FRAME #1 to FRAME #16) from an agent's OWN play.\n"
        "Score EVERY frame #1..#16 with an integer from -2 to +3 judging progress toward the game's main objective:\n"
        "  -2: death screen, pause/menu, stuck in water/moat, or face-first against a blank dead-end wall\n"
        "  -1: stalled / off-track / poor position facing away from progress\n"
        "   0: neutral starting area / wandering with no clear landmark or target\n"
        "  +1: clear forward progress (approaching a bridge/door/open corridor, picking up weapons/items, or spotting an opponent/landmark)\n"
        "  +2: strong progress (inside castle/key room, entering a main course, aiming directly at an opponent, or advancing up a path)\n"
        "  +3: frontier breakthrough (inside a course climbing/near enemies or boss, active hit/frag/star/coin progress)\n"
        'Answer with JSON ONLY: {"scores": {"1": int, "2": int, ..., "16": int}, "best": [int, int], "why": "short 1-sentence rationale"}.'
    )
    ans = s2.ask(prompt, frames=[sheet_rgb], scale=1, key=f"{game}_r{round_idx}_b{batch_idx}").result(90)
    scores = np.zeros(16, dtype=np.float32)
    ok = False
    if isinstance(ans, dict) and isinstance(ans.get("scores"), dict):
        sc_map = ans["scores"]
        hits = 0
        for i in range(16):
            v = sc_map.get(str(i + 1), sc_map.get(i + 1))
            if isinstance(v, (int, float)):
                scores[i] = float(np.clip(v, -2.0, 3.0))
                hits += 1
        ok = hits >= 12
    print(f"    [S2 {game} r{round_idx} b{batch_idx}] ok={ok} scores={scores.astype(int).tolist()} why={str((ans or {}).get('why', ''))[:110]}", flush=True)
    return scores, ok, ans


@torch.no_grad()
def collect_own_play(game, model, sensor, n, ticks, seed, device, gpus, run_dir, temp=0.75, eps_rand=0.12):
    """Collect agent's own play for RL + sparse S2 subgoal grounding (zero telemetry in training!)."""
    dev = torch.device(device)
    env, nb = make_env(game, n, Path(run_dir) / "sims", seed, gpus)
    allowed_btn_mask = allowed_button_mask(game)
    bb = VJEPA2Backbone(device, batch_size=n, clip_t=8, hw=(256, 256), use_graph=True)
    stream = Age8StreamState(n, ctx=model.ctx, act_dim=model.act_dim, device=device)
    hud = PixelHudRewards(game, n, device)
    stick_tab = build_stick_table(dev)

    still_pad = np.tile(np.array([STILL] + [0] * nb, dtype=np.uint8), (n, 1))
    prev_pad = still_pad.copy()
    warmup = 35 if game == "doom" else 15
    rng = np.random.default_rng(seed + 333)
    gen_rng = torch.Generator(device=dev).manual_seed(seed + 444)

    vis_buf = torch.empty((n, ticks, 10 * 1024), dtype=torch.float16)
    pact_buf = torch.empty((n, ticks, model.act_dim), dtype=torch.float16)
    pad_buf = np.zeros((n, ticks, 1 + nb), dtype=np.uint8)
    key_buf = np.zeros((n, ticks, 5120), dtype=np.float16)
    blk_lg_buf = np.zeros((n, ticks), dtype=np.float32)
    r_obj_buf = np.zeros((n, ticks), dtype=np.float32)
    r_prog_buf = np.zeros((n, ticks), dtype=np.float32)
    r_hurt_buf = np.zeros((n, ticks), dtype=np.float32)
    dark_buf = np.zeros((n, ticks), dtype=bool)
    first_buf = np.zeros((n, ticks), dtype=bool)
    phi_est_buf = np.zeros((n, ticks), dtype=np.float32)
    # Keep stride-5 small RGB snapshots ONLY for S2 contact-sheet keyframe selection (own play!)
    snap_stride = 5
    snaps = np.zeros((n, ticks // snap_stride, 240, 320, 3), dtype=np.uint8)

    # Occasional held-action exploration overlay (keeps exploration broad across bridges/doors/weapons/firing!)
    exp_rem = np.zeros(n, dtype=np.int32)
    exp_pad = still_pad.copy()
    outer = [0, 2, 4, 10, 14, 20, 22, 24]
    t0 = time.time()
    try:
        frames = env.initial_frames().copy()
        for w in range(warmup):
            bb.step(frames, first=(np.ones(n, dtype=bool) if w == 0 else env.dones()))
            frames = env.step(still_pad).copy()

        for t in range(ticks):
            first = env.dones()
            if t == 0:
                first = np.ones(n, dtype=bool)
            l4, d4 = bb.step(frames, first=first)
            pkey = spatial_place_key(l4)
            blk_lg = sensor.logit(l4, d4).cpu().numpy()
            ro, rp, rh, dark = hud.step(frames, first)

            # Forward through UnifiedBrain (core + onboard sem_phi!)
            _, info = stream.step(model.core, l4, d4, torch.from_numpy(prev_pad), first=first, greedy=True)
            phi_now = model.sem_head(info["h"]).squeeze(-1).cpu().numpy()

            s_lg = info["stick_logits"]
            b_lg = info["btn_logits"]
            s_pick = torch.multinomial((s_lg / temp).softmax(-1), 1, generator=gen_rng).squeeze(-1)
            # Small exploration floor on action buttons (A/B/Z/C_L/C_R) so agent discovers jumping/shooting/doors!
            b_p = torch.sigmoid(b_lg).clamp(0.04, 0.92)
            b_pick = (torch.rand(b_p.shape, generator=gen_rng, device=dev) < b_p).long()
            raw_pad = torch.cat([s_pick[:, None], b_pick[:, :nb]], dim=-1).to(torch.uint8).cpu().numpy()

            # Held exploration bursts on eps_rand fraction
            for i in range(n):
                if exp_rem[i] > 0:
                    raw_pad[i] = exp_pad[i]
                    exp_rem[i] -= 1
                elif rng.random() < eps_rand / 12.0:
                    exp_pad[i] = 0
                    exp_pad[i, 0] = int(rng.choice(outer))
                    if rng.random() < 0.45:
                        exp_pad[i, 1 + int(rng.choice([0, 1, 3, 4]))] = 1
                    exp_rem[i] = int(rng.integers(8, 18))
                    raw_pad[i] = exp_pad[i]

            # Apply universal YAML button mask (no pause/ceiling-lock buttons during gameplay!)
            raw_pad[:, 1:] *= allowed_btn_mask[None, :].astype(np.uint8)

            v_now = Age8Core.summarize_vjepa(l4, d4)
            a_vec = encode_pad(torch.from_numpy(prev_pad).to(dev), stick_tab)
            if a_vec.shape[-1] < model.act_dim:
                a_vec = torch.cat([a_vec, torch.zeros(n, model.act_dim - a_vec.shape[-1], device=dev)], -1)

            vis_buf[:, t] = v_now.half().cpu()
            pact_buf[:, t] = a_vec[:, :model.act_dim].half().cpu()
            pad_buf[:, t] = raw_pad
            key_buf[:, t] = pkey.half().cpu().numpy()
            blk_lg_buf[:, t] = blk_lg
            r_obj_buf[:, t] = ro
            r_prog_buf[:, t] = rp
            r_hurt_buf[:, t] = rh
            dark_buf[:, t] = dark
            first_buf[:, t] = first
            phi_est_buf[:, t] = phi_now
            if t % snap_stride == 0 and (t // snap_stride) < snaps.shape[1]:
                snaps[:, t // snap_stride] = frames

            prev_pad = raw_pad
            frames = env.step(raw_pad).copy()
    finally:
        env.close()
        del bb
        torch.cuda.empty_cache()

    print(f"  [{game} collect] {n}x{ticks} ({n*ticks/36000:.3f} bh) in {time.time()-t0:.1f}s | hud_obj={r_obj_buf.sum():.0f} hud_prog={r_prog_buf.sum():.0f} hud_hurt={r_hurt_buf.sum():.0f}", flush=True)
    return {
        "vis": vis_buf, "pact": pact_buf, "pad": torch.from_numpy(pad_buf),
        "keys": key_buf, "blk_lg": blk_lg_buf, "r_obj": r_obj_buf, "r_prog": r_prog_buf,
        "r_hurt": r_hurt_buf, "dark": dark_buf, "first": first_buf, "phi_est": phi_est_buf,
        "snaps": snaps, "snap_stride": snap_stride,
    }


def score_buffer_with_bank(buf, graded_keys, graded_scores, use_onboard_phi=False):
    """Map graded S2 keyframe bank (or onboard Phi in Round 3 = 0 LLM!) to every tick -> potential-based RL returns."""
    N, T = buf["first"].shape
    if use_onboard_phi or len(graded_keys) == 0:
        phi = buf["phi_est"].copy()
    else:
        # Center keys using buffer's own running mean (zero telemetry!)
        K_all = buf["keys"].reshape(N * T, -1).astype(np.float32)
        mu = K_all.mean(0, keepdims=True)
        K_c = K_all - mu
        K_c /= (np.linalg.norm(K_c, axis=1, keepdims=True) + 1e-6)
        G = np.stack(graded_keys, 0).astype(np.float32) - mu
        G /= (np.linalg.norm(G, axis=1, keepdims=True) + 1e-6)
        S_g = np.array(graded_scores, dtype=np.float32)  # (M,)
        # Top-5 softmax kernel in centered V-JEPA 2 place space
        sims = K_c @ G.T  # (N*T, M)
        # Keep sharp temperature so nearby landmarks dominate cleanly
        logits = (sims - sims.max(axis=1, keepdims=True)) / 0.08
        w = np.exp(logits)
        w /= (w.sum(axis=1, keepdims=True) + 1e-8)
        phi = (w @ S_g).reshape(N, T).astype(np.float32)

    # Self-calibrated blockage penalty z-score
    bl = buf["blk_lg"]
    blk_z = (bl - float(bl.mean())) / max(0.05, float(bl.std()))
    r_blk = -0.15 * np.maximum(0.0, blk_z - 1.2)

    # Potential-based shaping F(t) = gamma * Phi(t+1) - Phi(t) + direct mild frontier pull + pixel HUD!
    gamma = 0.96
    rew = np.zeros((N, T), dtype=np.float32)
    for t in range(T - 1):
        cut = buf["first"][:, t + 1] | buf["dark"][:, t] | buf["dark"][:, t + 1]
        pot = np.where(cut, 0.0, gamma * phi[:, t + 1] - phi[:, t])
        # Small state-centered level term ONLY on lit frames (encourages staying in deeper rooms/courses/combat!)
        phi_c = phi[:, t] - float(phi.mean())
        rew[:, t] = (
            1.5 * pot
            + 0.08 * np.where(buf["dark"][:, t], 0.0, phi_c)
            + 6.0 * buf["r_obj"][:, t]
            + 1.2 * buf["r_prog"][:, t]
            - 0.8 * buf["r_hurt"][:, t]
            + r_blk[:, t]
        )

    # Discounted return G_t (respecting episode cuts!)
    ret = np.zeros((N, T), dtype=np.float32)
    running = np.zeros(N, dtype=np.float32)
    for t in range(T - 1, -1, -1):
        running = np.where(buf["first"][:, min(T - 1, t + 1)], 0.0, running)
        running = rew[:, t] + gamma * running
        ret[:, t] = running
    return phi, ret


def train_unified_awr(model, anchor_model, buffers, phis, rets, nb, dev, steps=1000, batch_size=32, lr=2e-4, kl_w=0.35):
    """Train UnifiedBrain via Advantage-Weighted RL (AWR) + Onboard Semantic Potential Distillation + KL Anchor."""
    # Concatenate all rounds' experience cleanly
    vis_all = torch.cat([b["vis"] for b in buffers], dim=0).to(dev)    # (M, T, 10240) fp16
    pact_all = torch.cat([b["pact"] for b in buffers], dim=0).to(dev)  # (M, T, A) fp16
    pad_all = torch.cat([b["pad"] for b in buffers], dim=0).to(dev)    # (M, T, 1+NB) uint8
    phi_all = torch.from_numpy(np.concatenate(phis, axis=0)).to(dev)   # (M, T) fp32
    ret_all = torch.from_numpy(np.concatenate(rets, axis=0)).to(dev)   # (M, T) fp32

    M, T = phi_all.shape
    ctx = model.ctx
    t_off = torch.arange(ctx, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = np.random.default_rng(555 + steps)
    model.train()
    anchor_model.eval()
    t0 = time.time()

    for step in range(1, steps + 1):
        ep_i = torch.from_numpy(rng.integers(0, M, size=batch_size)).to(dev)
        t0_i = torch.from_numpy(rng.integers(0, max(1, T - ctx), size=batch_size)).to(dev)
        ts = t0_i[:, None] + t_off[None, :]  # (B, ctx)

        v = vis_all[ep_i[:, None], ts].to(torch.bfloat16)
        pa = pact_all[ep_i[:, None], ts].to(torch.bfloat16)
        pads = pad_all[ep_i[:, None], ts].long()
        phi_t = phi_all[ep_i[:, None], ts]
        ret_t = ret_all[ep_i[:, None], ts]

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            anc = anchor_model(v, pa)
            anc_s_p = anc["stick"].float().softmax(-1)
            anc_b_p = torch.sigmoid(anc["btn"][..., :nb].float())

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = model(v, pa)
            # 1. Distill onboard semantic potential Phi_theta(h_t) -> zero LLM needed at test time (H7)!
            l_phi = F.smooth_l1_loss(out["sem_phi"].float(), phi_t)
            # 2. RL Value critic V_theta(h_t)
            val = out["value"].float()
            l_val = F.smooth_l1_loss(val, ret_t)
            # 3. Advantage-Weighted RL (AWR) on last 16 ticks of each context window (full working memory!)
            adv = (ret_t[:, -16:] - val[:, -16:].detach())
            adv = (adv - adv.mean()) / adv.std().clamp(min=0.25)
            awr_w = (adv * 0.85).clamp(-2.5, 3.0).exp()
            awr_w = awr_w / awr_w.mean().clamp(min=1e-5)

            s_lg = out["stick"][:, -16:].float()
            b_lg = out["btn"][:, -16:, :nb].float()
            s_tgt = pads[:, -16:, 0].clamp(0, model.stick_n - 1)
            b_tgt = (pads[:, -16:, 1:1 + nb] > 0).float()

            l_s = F.cross_entropy(s_lg.reshape(-1, model.stick_n), s_tgt.reshape(-1), reduction="none").view_as(awr_w)
            l_b = F.binary_cross_entropy_with_logits(b_lg, b_tgt, reduction="none").mean(dim=-1)
            l_awr = (awr_w * (l_s + 0.8 * l_b)).mean()

            # 4. KL anchor to Age8Core / previous round (preserves 3D navigation & prevents collapse!)
            kl_s = F.kl_div(out["stick"].float().log_softmax(-1), anc_s_p, reduction="batchmean") / ctx
            kl_b = F.binary_cross_entropy_with_logits(out["btn"][..., :nb].float(), anc_b_p)
            loss = l_awr + 0.5 * l_phi + 0.5 * l_val + kl_w * (kl_s + 0.5 * kl_b)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            print(f"    [AWR] step {step}/{steps} ({time.time()-t0:.1f}s) awr={float(l_awr.detach()):.3f} phi={float(l_phi.detach()):.3f} val={float(l_val.detach()):.3f} kl={float(kl_s.detach()):.4f}", flush=True)

    model.eval()
    del vis_all, pact_all, pad_all, phi_all, ret_all
    torch.cuda.empty_cache()


@torch.no_grad()
def eval_sealed_realtime(game, tag, model, seed, device, gpus, out_dir, n_waves=2, wave_envs=8, ticks=450):
    """SEALED 10 Hz REAL-TIME FROZEN EXAM (H5 + H7): 0 LLM, frozen weights alone, true 100ms wall-clock pacing!"""
    dev = torch.device(device)
    model.eval()
    # 1. Measure single-body (B=1) frame-to-pad latency cleanly (H5!)
    bb1 = VJEPA2Backbone(device, batch_size=1, clip_t=8, hw=(256, 256), use_graph=True)
    st1 = Age8StreamState(1, ctx=model.ctx, act_dim=model.act_dim, device=device)
    dummy_fr = np.random.randint(0, 255, (1, 240, 320, 3), dtype=np.uint8)
    dummy_pad = torch.zeros(1, 10, dtype=torch.uint8)
    dummy_pad[0, 0] = STILL
    for w in range(10):
        l4, d4 = bb1.step(dummy_fr, first=np.array([w == 0]))
        st1.step(model.core, l4, d4, dummy_pad, first=np.array([w == 0]), greedy=True)
    torch.cuda.synchronize(dev)
    b1_lat = []
    for _ in range(50):
        ts0 = time.perf_counter()
        l4, d4 = bb1.step(dummy_fr, first=np.array([False]))
        st1.step(model.core, l4, d4, dummy_pad, first=np.array([False]), greedy=False, temp=0.6)
        torch.cuda.synchronize(dev)
        b1_lat.append((time.perf_counter() - ts0) * 1000.0)
    b1_lat.sort()
    del bb1, st1
    torch.cuda.empty_cache()

    # 2. Run sealed frozen exam paced in real time at 10 Hz (wave_envs=8 bodies in parallel x n_waves=2 -> 16 bodies!)
    all_metrics = []
    wave_lat_ms = []
    late_decisions = 0
    total_decisions = 0
    vis_snaps = []

    for wi in range(n_waves):
        env, nb = make_env(game, wave_envs, Path(out_dir) / f"exam_{tag}_w{wi}", seed + wi * 10000, gpus)
        allowed_btn_mask = allowed_button_mask(game)
        bb = VJEPA2Backbone(device, batch_size=wave_envs, clip_t=8, hw=(256, 256), use_graph=True)
        stream = Age8StreamState(wave_envs, ctx=model.ctx, act_dim=model.act_dim, device=device)
        still_pad = np.tile(np.array([STILL] + [0] * nb, dtype=np.uint8), (wave_envs, 1))
        prev_pad = still_pad.copy()
        warmup = 35 if game == "doom" else 15
        gen_rng = torch.Generator(device=dev).manual_seed(seed + wi * 777 + 1)

        tel_rows = []
        pad_rows = []
        try:
            frames = env.initial_frames().copy()
            for w in range(warmup):
                bb.step(frames, first=(np.ones(wave_envs, dtype=bool) if w == 0 else env.dones()))
                frames = env.step(still_pad).copy()

            next_deadline = time.perf_counter()
            for t in range(ticks):
                t_dec0 = time.perf_counter()
                first = env.dones()
                if t == 0:
                    first = np.ones(wave_envs, dtype=bool)
                l4, d4 = bb.step(frames, first=first)
                _, info = stream.step(model.core, l4, d4, torch.from_numpy(prev_pad), first=first, greedy=True)
                s_pick = torch.multinomial((info["stick_logits"] / 0.55).softmax(-1), 1, generator=gen_rng).squeeze(-1)
                b_pick = (torch.rand(info["btn_logits"].shape, generator=gen_rng, device=dev) < torch.sigmoid(info["btn_logits"])).long()
                raw_pad = torch.cat([s_pick[:, None], b_pick[:, :nb]], dim=-1).to(torch.uint8).cpu().numpy()
                raw_pad[:, 1:] *= allowed_btn_mask[None, :].astype(np.uint8)
                torch.cuda.synchronize(dev)
                dt_ms = (time.perf_counter() - t_dec0) * 1000.0
                wave_lat_ms.append(dt_ms)
                total_decisions += 1
                if dt_ms > 100.0:
                    late_decisions += 1

                # Real-time 10 Hz pacing (100 ms per tick!)
                next_deadline += 0.100
                rem_s = next_deadline - time.perf_counter()
                if rem_s > 0:
                    time.sleep(rem_s)
                else:
                    next_deadline = time.perf_counter()

                tel_rows.append(env.telem())
                pad_rows.append(raw_pad.copy())
                if wi == 0 and t in (30, 140, 280, 420):
                    vis_snaps.append((t, frames[:4].copy()))
                prev_pad = raw_pad
                frames = env.step(raw_pad).copy()
        finally:
            env.close()
            del bb
            torch.cuda.empty_cache()

        # Evaluate strictly from eval-only telemetry!
        for bi in range(wave_envs):
            if game == "sm64":
                lvls = np.array([int(r["level"][bi]) for r in tel_rows])
                xs = np.array([float(r["x"][bi]) for r in tel_rows])
                ys = np.array([float(r["y"][bi]) for r in tel_rows])
                zs = np.array([float(r["z"][bi]) for r in tel_rows])
                stars = np.array([int(r["stars"][bi]) for r in tel_rows])
                pos = np.stack([xs, zs], -1)
                # Castle Grounds progress: castle door is around x=0, z=-1200 (starts at x=-1328, z=6483; bridge at z~1500..4500)
                grd = lvls == 16
                min_z_grd = float(zs[grd].min()) if grd.any() else 7000.0
                entered_castle = bool((lvls == 6).any())
                entered_bob = bool((lvls == 9).any())
                bridge_reached = bool(grd.any() and (zs[grd] < 4000.0).any()) or entered_castle or entered_bob
                max_bob_y = float(ys[lvls == 9].max()) if entered_bob else 0.0
                # Wall blockage
                d5 = np.linalg.norm(pos[5:] - pos[:-5], axis=1)
                push = np.array([stick_dir(int(pad_rows[t][bi, 0]))[2] >= 1 for t in range(ticks - 5)])
                blk_f = float((push & (d5 < 25.0)).sum()) / max(1, int(push.sum()))
                cells = len(set((int(math.floor(p[0] / 250.0)), int(math.floor(p[1] / 250.0))) for p in pos))
                all_metrics.append({
                    "bridge": int(bridge_reached), "castle": int(entered_castle), "bob": int(entered_bob),
                    "min_z_grounds": min_z_grd, "max_bob_y": max_bob_y, "stars_gain": int(stars.max() - stars[0]),
                    "blocked_frac": blk_f, "unique_cells": cells,
                })
            else:
                xs = np.array([float(r["x"][bi]) for r in tel_rows])
                ys = np.array([float(r["y"][bi]) for r in tel_rows])
                pos = np.stack([xs, ys], -1)
                frags = int(tel_rows[-1]["frags"][bi]) - int(tel_rows[0]["frags"][bi])
                kills = int(tel_rows[-1]["kills"][bi]) - int(tel_rows[0]["kills"][bi])
                hits = int(tel_rows[-1]["hits"][bi]) - int(tel_rows[0]["hits"][bi])
                dmg_dealt = int(tel_rows[-1]["damage"][bi]) - int(tel_rows[0]["damage"][bi])
                deaths = int(tel_rows[-1]["deaths"][bi]) - int(tel_rows[0]["deaths"][bi])
                # Weapon/item pickups (armor or ammo jumps)
                arms = np.array([int(r["armor"][bi]) for r in tel_rows])
                ammos = np.array([int(r["ammo"][bi]) for r in tel_rows])
                pickups = int((np.diff(arms) > 0).sum() + (np.diff(ammos) > 2).sum())
                d5 = np.linalg.norm(pos[5:] - pos[:-5], axis=1)
                push = np.array([stick_dir(int(pad_rows[t][bi, 0]))[2] >= 1 for t in range(ticks - 5)])
                blk_f = float((push & (d5 < 20.0)).sum()) / max(1, int(push.sum()))
                cells = len(set((int(math.floor(p[0] / 128.0)), int(math.floor(p[1] / 128.0))) for p in pos))
                all_metrics.append({
                    "frags": frags, "kills": kills, "hits": hits, "damage_dealt": dmg_dealt,
                    "deaths": deaths, "pickups": pickups, "blocked_frac": blk_f, "unique_cells": cells,
                })

    if vis_snaps:
        W, H, top = 160, 120, 20
        img = Image.new("RGB", (len(vis_snaps) * W, 4 * (H + top)), (20, 20, 20))
        draw = ImageDraw.Draw(img)
        for bi in range(4):
            y0 = bi * (H + top)
            for ci, (tk, frs) in enumerate(vis_snaps):
                draw.text((ci * W + 4, y0 + 3), f"{tag} b={bi} t={tk}", fill=(240, 240, 140))
                img.paste(Image.fromarray(frs[bi]).resize((W, H)), (ci * W, y0 + top))
        img.save(Path(out_dir) / f"contact_exam_{game}_{tag}.jpg")

    wave_lat_ms.sort()
    n_b = len(all_metrics)
    bh = (n_b * ticks) / 36000.0
    base = {
        "game": game, "tag": tag, "n_bodies": n_b, "body_hours": round(bh, 3), "seed": seed,
        "llm_at_test_time": 0,
        "b1_frame_to_pad_ms": {"p50": round(b1_lat[len(b1_lat) // 2], 2), "p95": round(b1_lat[int(len(b1_lat) * 0.95)], 2), "p99": round(b1_lat[int(len(b1_lat) * 0.99)], 2)},
        "rt_wave8_ms_p50": round(wave_lat_ms[len(wave_lat_ms) // 2], 2),
        "late_decisions": f"{late_decisions}/{total_decisions}",
    }
    if game == "sm64":
        base.update({
            "bridge_reached": f"{sum(m['bridge'] for m in all_metrics)}/{n_b}",
            "castle_entered": f"{sum(m['castle'] for m in all_metrics)}/{n_b}",
            "bob_entered": f"{sum(m['bob'] for m in all_metrics)}/{n_b}",
            "mean_min_z_grounds": round(float(np.mean([m["min_z_grounds"] for m in all_metrics])), 1),
            "max_bob_y": round(float(max(m["max_bob_y"] for m in all_metrics)), 1),
            "stars_gained": int(sum(m["stars_gain"] for m in all_metrics)),
            "blocked_frac": round(float(np.mean([m["blocked_frac"] for m in all_metrics])), 4),
            "mean_unique_cells": round(float(np.mean([m["unique_cells"] for m in all_metrics])), 2),
        })
    else:
        tot_f = sum(m["frags"] for m in all_metrics)
        tot_k = sum(m["kills"] for m in all_metrics)
        tot_h = sum(m["hits"] for m in all_metrics)
        tot_d = sum(m["damage_dealt"] for m in all_metrics)
        tot_p = sum(m["pickups"] for m in all_metrics)
        base.update({
            "total_frags": int(tot_f), "frags_per_bh": round(tot_f / max(1e-6, bh), 2),
            "total_kills": int(tot_k), "total_hits": int(tot_h), "hits_per_bh": round(tot_h / max(1e-6, bh), 1),
            "total_damage_dealt": int(tot_d), "total_pickups": int(tot_p),
            "blocked_frac": round(float(np.mean([m["blocked_frac"] for m in all_metrics])), 4),
            "mean_unique_cells": round(float(np.mean([m["unique_cells"] for m in all_metrics])), 2),
        })
    print(f"  [SEALED RT EXAM | {game:4s} | {tag:6s}] {json.dumps(base)}", flush=True)
    return base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=["sm64", "doom"])
    p.add_argument("--age8-ckpt", default="runs/lab/H3-sim2game/20261201/age8_core/age8_final.pt")
    p.add_argument("--sensor", default="runs/lab/H4-episodic/20261201/block_sensor.pt")
    p.add_argument("--out", default="runs/lab/H5-unified/20261201")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--collect-envs", type=int, default=24)
    p.add_argument("--collect-ticks", type=int, default=500)
    p.add_argument("--s2-schedule", default="2,1,0")
    p.add_argument("--init-unified", default="")
    args = p.parse_args()

    out_dir = Path(args.out) / args.game
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    gpus = tuple(int(g) for g in args.gpus.split(","))
    cfg_game = load_cfg(args.game)
    brief = cfg_game["brief"]
    nb = 9 if args.game == "sm64" else 8

    sensor = ZeroShotBlockageSensor(6144).to(dev)
    sensor.load_state_dict(torch.load(args.sensor, map_location=dev, weights_only=True))

    model = UnifiedBrain(d=384, layers=6, heads=6, ctx=48, stick_n=CELLS, n_buttons=9, dropout=0.1).to(dev)
    if args.init_unified:
        model.load_state_dict(torch.load(args.init_unified, map_location="cpu", weights_only=False)["model"])
    else:
        model.load_age8_init(args.age8_ckpt)
    anchor = copy.deepcopy(model).to(dev).eval().requires_grad_(False)

    sealed_seed = 951001 if args.game == "sm64" else 952001
    train_seed_base = 971001 if args.game == "sm64" else 972001

    results = {"game": args.game, "exams": {}, "llm_schedule": []}

    print(f"\n=== [{args.game.upper()}] ROUND 0: SEALED 10 Hz REAL-TIME FROZEN START BASELINE (0 LLM, 0 updates) ===", flush=True)
    results["exams"]["r0_start"] = eval_sealed_realtime(args.game, "r0_start", model, sealed_seed, args.device, gpus, out_dir)

    s2_sched = [int(x) for x in args.s2_schedule.split(",") if x.strip()]
    need_s2 = any(c > 0 for c in s2_sched)
    s2 = S2(model="gpt-6.2-astra", effort="low", workers=2, max_weekly=99, log=str(out_dir / "s2_log.jsonl")) if need_s2 else None
    graded_keys, graded_scores = [], []
    buffers, phis, rets = [], [], []
    total_bh = 0.0

    round_cfg = [(i + 1, c, 900, max(0.55, 0.75 - 0.1 * i), max(0.04, 0.14 - 0.05 * i)) for i, c in enumerate(s2_sched)]

    try:
        for r_idx, n_calls, awr_steps, temp, eps_rand in round_cfg:
            print(f"\n=== [{args.game.upper()}] ROUND {r_idx}: OWN PLAY + {n_calls} S2 CALLS + DISTILLED RL ===", flush=True)
            buf = collect_own_play(
                args.game, model, sensor, args.collect_envs, args.collect_ticks,
                train_seed_base + r_idx * 1000, args.device, gpus, out_dir / f"r{r_idx}_collect",
                temp=temp, eps_rand=eps_rand,
            )
            bh_r = (args.collect_envs * args.collect_ticks) / 36000.0
            total_bh += bh_r

            s2_used = 0
            if n_calls > 0 and s2 is not None:
                snaps = buf["snaps"]
                stride = buf["snap_stride"]
                N, Ts = snaps.shape[:2]
                snap_keys = buf["keys"][:, ::stride][:, :Ts].reshape(N * Ts, -1)
                snap_frames = snaps.reshape(N * Ts, 240, 320, 3)
                snap_phi = buf["phi_est"][:, ::stride][:, :Ts].reshape(N * Ts) if r_idx > 1 else None
                for ci in range(n_calls):
                    idxs = farthest_point_keyframes(snap_keys, n_select=16, seed=100 * r_idx + ci, weights=snap_phi)
                    sheet = build_s2_sheet(snap_frames[idxs], out_dir / f"s2_r{r_idx}_c{ci}.jpg")
                    sc16, ok, _ = query_s2_sheet(s2, args.game, sheet, r_idx, ci, brief)
                    s2_used += 1
                    if ok:
                        for ki, sc_v in zip(idxs, sc16):
                            graded_keys.append(snap_keys[ki].copy())
                            graded_scores.append(float(sc_v))

            results["llm_schedule"].append({
                "round": r_idx, "s2_calls": s2_used, "round_bh": round(bh_r, 3),
                "llm_calls_per_bh": round(s2_used / bh_r, 2), "graded_bank_size": len(graded_keys),
            })

            buffers.append(buf)
            phis, rets = [], []
            for b in buffers:
                ph, rt = score_buffer_with_bank(b, graded_keys, graded_scores, use_onboard_phi=(n_calls == 0))
                phis.append(ph)
                rets.append(rt)

            train_unified_awr(model, anchor, buffers, phis, rets, nb, dev, steps=awr_steps, batch_size=32, lr=2e-4, kl_w=0.35)
            anchor = copy.deepcopy(model).to(dev).eval().requires_grad_(False)
            torch.save({"model": model.state_dict(), "round": r_idx, "game": args.game}, out_dir / f"unified_r{r_idx}.pt")

            if s2 is not None and not s2.closed and all(c == 0 for _, c, *_ in round_cfg[r_idx:]):
                results["s2_final_stats"] = s2.stats()
                s2.close()

            results["exams"][f"r{r_idx}_frozen"] = eval_sealed_realtime(args.game, f"r{r_idx}", model, sealed_seed, args.device, gpus, out_dir)
    finally:
        if s2 is not None and not s2.closed:
            s2.close()

    (out_dir / "h5_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[{args.game.upper()}] Saved full Hazard 5 results to {out_dir / 'h5_results.json'}", flush=True)


if __name__ == "__main__":
    main()
