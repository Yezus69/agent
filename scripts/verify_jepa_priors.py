import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch import adapter
from couch.adapter.base import stick_dir
from couch.adapter.doom_senses import DoomPlayFleet
from couch.adapter.fleet import make as make_sm64
from couch.brain.geosem_brain import SpatialEpisodicMemory
from couch.brain.geosem_eye import AFF_IDX, TriStreamEye
from couch.brain.jepa_world import JepaWorld
from couch.sim.genesis_physics import GenesisPhysicsGym

OUTER8 = (0, 2, 4, 10, 14, 20, 22, 24)


def roc_auc(y, s):
    y, s = np.asarray(y, np.int32), np.asarray(s, np.float64)
    p, n = (y == 1).sum(), (y == 0).sum()
    if p == 0 or n == 0:
        return float("nan")
    r = np.empty_like(s); r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - p * (p + 1) / 2.0) / (p * n))


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, np.float64), np.asarray(y_pred, np.float64)
    var = np.mean((y_true - y_true.mean(axis=0, keepdims=True)) ** 2)
    return float(1.0 - np.mean((y_true - y_pred) ** 2) / max(var, 1e-8))


@torch.no_grad()
def verify_genesis_priors(jw, eye_sd, device="cuda:0"):
    """Verify multi-step gravity/ballistics, visual odometry, blockage, AND 2611.24778v1 counterfactual residual reuse!"""
    dev = torch.device(device)
    B, T, M = 16, 120, jw.macro_h
    # 1. Held-out multi-step gravity, odometry & blockage test (clean held-out seed, canonical controls)
    env = GenesisPhysicsGym(n_envs=B, hw=(128, 128), device=str(dev), seed=9911, randomize_controls=False, wind_scale=0.0)
    eye = TriStreamEye(dev, n_streams=B, seed=0, graph=False, chunk=B)
    if eye_sd:
        eye.load_state_dict(eye_sd)
    mem = SpatialEpisodicMemory(B, cap=192, d_place=eye.d_place, device=dev)
    fr, fst = env.reset()
    outer_t = torch.tensor(OUTER8, dtype=torch.long, device=dev)
    pp = torch.zeros(B, 10, dtype=torch.long, device=dev); pp[:, 0] = 12
    cp = pp.clone()
    bg, ba, bm, bn, bpp, bp, bs = [], [], [], [], [], [], []
    b_pos, b_cy, b_gr, b_wm, b_md = [], [], [], [], []
    for t in range(T):
        geo, aff, _, mot, vp = eye.step(fr, new=fst)
        ds, dn, nm = mem.step(vp, store=(t % 4 == 0))
        if t % M == 0:
            cp.zero_()
            cp[:, 0] = outer_t[torch.randint(0, 8, (B,), device=dev)]
            cp[torch.rand(B, device=dev) < 0.25, 1] = 1
        bg.append(geo); ba.append(aff); bm.append(mot); bn.append(nm)
        bpp.append(pp.clone()); bp.append(cp.clone())
        bs.append(torch.stack([ds, dn, torch.zeros(B, device=dev), fst.float(),
                               aff[:, 7:, 3:11, AFF_IDX["hazard"]].mean((1, 2)),
                               aff[:, :, :, AFF_IDX["ui_dialog"]].mean((1, 2))], -1))
        b_pos.append(env.avatar.get_pos().clone()); b_cy.append(env.cam_yaw.clone())
        b_gr.append(torch.stack([env.grounded.float(), env.height_above_g], -1))
        fr, fst = env.step(cp)
        tel = env.telem()
        b_wm.append(tel["want_move"].clone()); b_md.append(tel["move_dir"].clone())
        pp = cp.clone()

    geo, aff, mot, nov = torch.stack(bg, 1), torch.stack(ba, 1), torch.stack(bm, 1), torch.stack(bn, 1)
    ppad, pad, sense = torch.stack(bpp, 1), torch.stack(bp, 1), torch.stack(bs, 1)
    pos = torch.stack(b_pos, 1); cy = torch.stack(b_cy, 1); gr = torch.stack(b_gr, 1)
    wm = torch.stack(b_wm, 1); mdir = torch.stack(b_md, 1)
    seg = torch.ones(B, T, dtype=torch.long, device=dev)

    with torch.autocast("cuda", torch.bfloat16):
        c_seq, z_seq = jw.forward_context(geo, aff, mot, nov, ppad, sense, seg)
        # Visual odometry R^2 on held-out transitions (t >= 20, macro-step M)
        vo_hat = jw.visual_odometry(z_seq[:, 20:T - M], z_seq[:, 20 + M:], macro=True).cpu().numpy()
    dp = pos[:, 20 + M:] - pos[:, 20:T - M]
    cy0 = cy[:, 20:T - M]
    fx0, fy0 = cy0.sin(), cy0.cos(); rx0, ry0 = fy0, -fx0
    ego_true = torch.stack([
        dp[..., 0] * fx0 + dp[..., 1] * fy0,
        dp[..., 0] * rx0 + dp[..., 1] * ry0,
        dp[..., 2],
        torch.atan2((cy[:, 20 + M:] - cy0).sin(), (cy[:, 20 + M:] - cy0).cos()),
    ], -1).cpu().numpy()
    vo_r2 = r2_score(ego_true.reshape(-1, 4), vo_hat.reshape(-1, 4))

    # Multi-step autoregressive rollout accuracy across k=1..4 (0.4s .. 1.6s!)
    starts = list(range(24, T - 4 * M, M))
    z_cur = z_seq[:, starts].reshape(-1, jw.d)
    c_cur = c_seq[:, starts].reshape(-1, jw.d)
    step_metrics = {}
    for k in range(4):
        tk = [s + k * M for s in starts]
        tn = [s + (k + 1) * M for s in starts]
        ak = pad[:, tk].reshape(-1, 10)
        with torch.autocast("cuda", torch.bfloat16):
            z_cur, eg_h, gr_h, ct_h, _ = jw.step_latent(z_cur, c_cur, ak)
        dp_k = pos[:, tn] - pos[:, tk]
        cy_k = cy[:, tk]; fx_k, fy_k = cy_k.sin(), cy_k.cos(); rx_k, ry_k = fy_k, -fx_k
        eg_t = torch.stack([
            dp_k[..., 0] * fx_k + dp_k[..., 1] * fy_k,
            dp_k[..., 0] * rx_k + dp_k[..., 1] * ry_k,
            dp_k[..., 2],
            torch.atan2((cy[:, tn] - cy_k).sin(), (cy[:, tn] - cy_k).cos()),
        ], -1).reshape(-1, 4).cpu().numpy()
        gr_t = gr[:, tn].reshape(-1, 2).cpu().numpy()
        proj = (dp_k[..., 0] * mdir[:, tk, 0] + dp_k[..., 1] * mdir[:, tk, 1]).reshape(-1)
        wm_k = wm[:, tk].reshape(-1)
        blk_t = (proj[wm_k] < 0.55).float().cpu().numpy()
        blk_p = torch.sigmoid(ct_h[wm_k, 0]).cpu().numpy()
        step_metrics[f"k{k+1}"] = {
            "ego_r2": round(r2_score(eg_t, eg_h.cpu().numpy()), 3),
            "h_r2": round(r2_score(gr_t[:, 1:2], gr_h[:, 1:2].cpu().numpy()), 3),
            "gnd_auc": round(roc_auc((gr_t[:, 0] > 0.5).astype(int), torch.sigmoid(gr_h[:, 0]).cpu().numpy()), 3),
            "blk_auc": round(roc_auc(blk_t.astype(int), blk_p), 3),
        }

    # 2. Exact Balestriero & LeCun (2611.24778v1) Counterfactual Residual Reuse Test under UNSEEN Wind Disturbance!
    env.wind_scale = 0.0
    env.reset()
    # Set 3P camera mode BEFORE building calibration context c_ctx so c_ctx accurately knows embodiment is 3P!
    env.cam_kind.fill_(1); env.cam_yaw.zero_()
    env.wind_xy.zero_()
    st = jw.new_stream(B, device=dev, dtype=torch.bfloat16)
    pp_c = torch.zeros(B, 10, dtype=torch.long, device=dev); pp_c[:, 0] = 12
    fr, _ = env.step(pp_c)
    for t in range(20):
        a = torch.zeros(B, 10, dtype=torch.long, device=dev); a[:, 0] = outer_t[(t // 4) % 8]
        geo, aff, _, mot, vp = eye.step(fr, new=torch.ones(B, dtype=torch.bool, device=dev) if t == 0 else None)
        sn = torch.zeros(B, 6, device=dev)
        with torch.autocast("cuda", torch.bfloat16):
            c_ctx, z_ctx = jw.step_context(st, geo, aff, mot, torch.ones(B, 14, 14, device=dev) * 0.5, pp_c, sn)
        fr, _ = env.step(a); pp_c = a

    # Now place in open courtyard, apply unseen persistent horizontal wind force, test factual vs residual-reuse counterfactual!
    env.cam_kind.fill_(1); env.cam_yaw.zero_()
    pos_save = torch.zeros(B, 3, device=dev)
    pos_save[:, 0] = torch.linspace(-4.0, 4.0, B, device=dev)
    pos_save[:, 1] = -6.0; pos_save[:, 2] = 0.65
    wind_real = (torch.rand(B, 2, device=dev) * 2.0 - 1.0) * 14.0  # strong unseen additive horizontal force!
    a_exec = torch.zeros(B, 10, dtype=torch.long, device=dev); a_exec[:, 0] = outer_t[torch.arange(B, device=dev) % 8]
    a_alt = torch.zeros(B, 10, dtype=torch.long, device=dev); a_alt[:, 0] = outer_t[(torch.arange(B, device=dev) + 2) % 8]

    def _run_branch(act):
        env.avatar.set_pos(pos_save.clone())
        env.avatar.set_dofs_velocity(torch.zeros((B, 6), device=dev))
        env.wind_xy.copy_(wind_real)
        env._update_visuals_and_cameras()
        fr0, _, _, _ = env.cam.render(rgb=True, depth=False)
        geo0, aff0, _, mot0, _ = eye.step(fr0.to(torch.uint8), new=torch.ones(B, dtype=torch.bool, device=dev))
        with torch.autocast("cuda", torch.bfloat16):
            z0 = jw.encode_state(geo0, aff0, mot0, torch.ones(B, 14, 14, device=dev) * 0.5)
        cy0_b = env.cam_yaw.clone()
        for _ in range(M):
            fr1, _ = env.step(act)
            geo1, aff1, _, mot1, _ = eye.step(fr1)
        with torch.autocast("cuda", torch.bfloat16):
            z1 = jw.encode_state(geo1, aff1, mot1, torch.ones(B, 14, 14, device=dev) * 0.5)
            vo_obs = jw.visual_odometry(z0, z1, macro=True)
        dp_b = env.avatar.get_pos() - pos_save
        fx_b, fy_b = cy0_b.sin(), cy0_b.cos(); rx_b, ry_b = fy_b, -fx_b
        s_true = torch.stack([dp_b[:, 0] * fx_b + dp_b[:, 1] * fy_b, dp_b[:, 0] * rx_b + dp_b[:, 1] * ry_b, dp_b[:, 2],
                              torch.atan2((env.cam_yaw - cy0_b).sin(), (env.cam_yaw - cy0_b).cos())], -1)
        return z0, s_true, vo_obs

    z0_f, s_true_exec, vo_obs_exec = _run_branch(a_exec)
    _, s_true_alt, _ = _run_branch(a_alt)
    with torch.autocast("cuda", torch.bfloat16):
        _, mu_alt, _, _, _ = jw.step_latent(z0_f, c_ctx, a_alt)
        s_cf_vo, _, _, _ = jw.counterfactual_ego(z0_f, c_ctx, a_exec, vo_obs_exec, a_alt[:, None])
        s_cf_gt, _, _, _ = jw.counterfactual_ego(z0_f, c_ctx, a_exec, s_true_exec, a_alt[:, None])
    # Score xy displacement RMSE, ratio rho (2611.24778v1 Sec 4.1), and multi-heading R^2 under unseen wind!
    y_alt = s_true_alt[:, :2].cpu().numpy()
    p_fac = mu_alt[:, :2].cpu().numpy()
    p_vo = s_cf_vo[:, 0, :2].cpu().numpy()
    p_gt = s_cf_gt[:, 0, :2].cpu().numpy()
    rmse_fac = float(np.sqrt(np.mean((y_alt - p_fac) ** 2)))
    rmse_vo = float(np.sqrt(np.mean((y_alt - p_vo) ** 2)))
    rmse_gt = float(np.sqrt(np.mean((y_alt - p_gt) ** 2)))
    cf_factual_r2 = r2_score(y_alt, p_fac)
    cf_vo_r2 = r2_score(y_alt, p_vo)
    cf_gt_r2 = r2_score(y_alt, p_gt)

    return {
        "genesis_vo_r2": round(vo_r2, 3),
        "multistep": step_metrics,
        "cf_2611_wind_xy": {
            "factual_r2": round(cf_factual_r2, 3),
            "vo_cf_r2": round(cf_vo_r2, 3),
            "gt_cf_r2": round(cf_gt_r2, 3),
            "factual_rmse_m": round(rmse_fac, 3),
            "vo_cf_rmse_m": round(rmse_vo, 3),
            "gt_cf_rmse_m": round(rmse_gt, 3),
            "rho_vo": round(rmse_vo / max(rmse_fac, 1e-6), 3),
            "rho_gt": round(rmse_gt / max(rmse_fac, 1e-6), 3),
        },
    }


@torch.no_grad()
def verify_real_game_zs(jw, eye_sd, game, device="cuda:0"):
    """Zero-shot transfer of Visual Odometry, 3D Egomotion, and Physical Blockage to unseen REAL SM64 / ViZDoom!"""
    dev = torch.device(device)
    B, T, M = 8, 140, jw.macro_h
    btns = tuple(adapter.game(game).BUTTONS); nb = len(btns)
    tmp = Path("/tmp/jepa_zs_eval") / game
    if game == "sm64":
        env = make_sm64(B, tmp, seed=8301, shards=4, buttons=btns, prefix=(15, 25), gpus=(dev.index or 0,))
        warmup = 15
    else:
        env = DoomPlayFleet(B, tmp, seed=8301, shards=4)
        warmup = 35
    eye = TriStreamEye(dev, n_streams=B, seed=0, graph=False, chunk=B)
    if eye_sd:
        eye.load_state_dict(eye_sd)
    mem = SpatialEpisodicMemory(B, cap=192, d_place=eye.d_place, device=dev)
    still = np.zeros((B, 1 + nb), np.uint8); still[:, 0] = 12
    fr = env.initial_frames().copy()
    for _ in range(warmup):
        eye.step(fr); fr = env.step(still).copy()

    rng = np.random.default_rng(8301)
    cp = np.zeros((B, 10), np.int64); cp[:, 0] = 12; pp = cp.copy()
    bg, ba, bm, bn, bpp, bp, bs = [], [], [], [], [], [], []
    b_pos = np.zeros((B, T, 3), np.float32)
    b_wm = np.zeros((B, T), np.bool_)
    try:
        for t in range(T):
            geo, aff, _, mot, vp = eye.step(fr)
            ds, dn, nm = mem.step(vp, store=(t % 4 == 0))
            if t % M == 0:
                for i in range(B):
                    old = cp[i, 0]; cp[i] = 0
                    cp[i, 0] = int(rng.choice([c for c in OUTER8 if c != old]))
                    if rng.random() < 0.20:
                        cp[i, 1] = 1
            bg.append(geo); ba.append(aff); bm.append(mot); bn.append(nm)
            bpp.append(torch.from_numpy(pp).to(dev)); bp.append(torch.from_numpy(cp).to(dev))
            bs.append(torch.stack([ds, dn, torch.zeros(B, device=dev), torch.zeros(B, device=dev),
                                   aff[:, 7:, 3:11, AFF_IDX["hazard"]].mean((1, 2)),
                                   aff[:, :, :, AFF_IDX["ui_dialog"]].mean((1, 2))], -1))
            tel = env.telem()
            if game == "sm64":
                b_pos[:, t] = np.stack([tel["x"], tel["z"], tel["y"]], -1)
                sxy = np.array([stick_dir(int(c))[:2] for c in cp[:, 0]])
                b_wm[:, t] = np.linalg.norm(sxy, axis=-1) > 0.35
            else:
                b_pos[:, t] = np.stack([tel["x"], tel["y"], tel["z"]], -1)
                sxy = np.array([stick_dir(int(c))[:2] for c in cp[:, 0]])
                b_wm[:, t] = (np.abs(sxy[:, 1]) > 0.35) | (cp[:, 4] > 0) | (cp[:, 5] > 0)
            fr = env.step(cp[:, :1 + nb].astype(np.uint8)).copy()
            pp = cp.copy()
    finally:
        env.close()

    geo, aff, mot, nov = torch.stack(bg, 1), torch.stack(ba, 1), torch.stack(bm, 1), torch.stack(bn, 1)
    ppad, pad, sense = torch.stack(bpp, 1), torch.stack(bp, 1), torch.stack(bs, 1)
    seg = torch.ones(B, T, dtype=torch.long, device=dev)
    starts = list(range(24, T - M, M))
    with torch.autocast("cuda", torch.bfloat16):
        c_seq, z_seq = jw.forward_context(geo, aff, mot, nov, ppad, sense, seg)
        vo_hat = jw.visual_odometry(z_seq[:, starts], z_seq[:, [s + M for s in starts]], macro=True)
        _, eg_h, _, ct_h, _ = jw.step_latent(z_seq[:, starts].reshape(-1, jw.d), c_seq[:, starts].reshape(-1, jw.d), pad[:, starts].reshape(-1, 10))

    # Compare predicted speed/displacement magnitude & blockage vs real game ground truth (evaluation only!)
    dp_true = np.linalg.norm(b_pos[:, [s + M for s in starts], :2] - b_pos[:, starts, :2], axis=-1).reshape(-1)
    dz_true = (b_pos[:, [s + M for s in starts], 2] - b_pos[:, starts, 2]).reshape(-1)
    vo_spd = torch.hypot(vo_hat[..., 0], vo_hat[..., 1]).reshape(-1).cpu().numpy()
    vo_dz = vo_hat[..., 2].reshape(-1).cpu().numpy()
    wm_f = b_wm[:, starts].reshape(-1)
    blk_true = (dp_true[wm_f] < (30.0 if game == "sm64" else 22.0)).astype(int)
    blk_hat = torch.sigmoid(ct_h[:, 0]).cpu().numpy()[wm_f]
    spd_corr = float(np.corrcoef(dp_true, vo_spd)[0, 1]) if dp_true.std() > 1e-4 else 0.0
    dz_corr = float(np.corrcoef(dz_true, vo_dz)[0, 1]) if dz_true.std() > 1e-4 else 0.0
    return {
        "game": game,
        "zs_vo_speed_corr": round(spd_corr, 3),
        "zs_vo_dz_corr": round(dz_corr, 3),
        "zs_blk_auc": round(roc_auc(blk_true, blk_hat), 3),
        "blk_rate": round(float(blk_true.mean()), 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-genesis", action="store_true")
    args = p.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    jw = JepaWorld(**ck["jw_cfg"]).to(args.device).eval()
    jw.load_state_dict(ck["jw"])
    if not args.skip_genesis:
        print(json.dumps(verify_genesis_priors(jw, ck.get("eye"), args.device)), flush=True)
    for g in ("sm64", "doom"):
        print(json.dumps(verify_real_game_zs(jw, ck.get("eye"), g, args.device)), flush=True)


if __name__ == "__main__":
    main()
