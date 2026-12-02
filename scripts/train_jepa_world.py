import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import STICK
from couch.brain.geosem_brain import SpatialEpisodicMemory
from couch.brain.geosem_eye import AFF_IDX, TriStreamEye
from couch.brain.jepa_world import JepaWorld, N_SENSE_JEPA, prox_contrastive_loss as _prox_loss
from couch.sim.genesis_physics import GenesisPhysicsGym

STILL = STICK["center"]
OUTER8 = (0, 2, 4, 10, 14, 20, 22, 24)


def save_sheet(frames_hist, pad_hist, out_path, n_worlds=4, cols=12):
    T = len(frames_hist)
    H, W = frames_hist[0].shape[1:3]
    ticks = np.unique(np.linspace(0, T - 1, cols).round().astype(int))
    top = 14
    img = Image.new("RGB", (len(ticks) * W, n_worlds * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for r in range(n_worlds):
        for c, t in enumerate(ticks):
            x0, y0 = c * W, r * (H + top)
            img.paste(Image.fromarray(frames_hist[t][r]), (x0, y0 + top))
            btns = "".join(str(b) for b in range(pad_hist[t].shape[1] - 1) if pad_hist[t][r, 1 + b] > 0)
            dr.text((x0 + 2, y0 + 1), f"t{t} s{int(pad_hist[t][r, 0])} b{btns}", fill=(220, 240, 200))
    img.save(out_path, quality=88)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--rollout", type=int, default=96)
    p.add_argument("--macro-h", type=int, default=4)
    p.add_argument("--unroll-k", type=int, default=4)
    p.add_argument("--minutes", type=float, default=14.0)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=16)
    p.add_argument("--replay-cap", type=int, default=14)
    p.add_argument("--wind", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=5001)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--sheet-every", type=int, default=30)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    B, T, M, K_unroll, nb = args.envs, args.rollout, args.macro_h, args.unroll_k, 9
    env = GenesisPhysicsGym(
        n_envs=B, hw=(128, 128), device=str(dev), n_buttons=nb, seed=args.seed,
        ep_len=240, randomize_controls=True, wind_scale=args.wind,
    )
    eye = TriStreamEye(dev, n_streams=B, seed=0, graph=False, chunk=B)
    jw = JepaWorld(d_mot=eye.d_mot, d_place=eye.d_place, d=256, layers=4, heads=4, L=64, n_buttons=nb, macro_h=M).to(dev)
    dec_p = [p_ for n, p_ in jw.named_parameters() if p_.requires_grad and n.endswith(".weight") and p_.ndim >= 2]
    dec_ids = {id(p_) for p_ in dec_p}
    opt = torch.optim.AdamW([
        {"params": dec_p, "weight_decay": 1e-4},
        {"params": [p_ for p_ in jw.parameters() if p_.requires_grad and id(p_) not in dec_ids], "weight_decay": 0.0},
    ], lr=args.lr, eps=1e-5)

    mem = SpatialEpisodicMemory(B, cap=256, d_place=eye.d_place, device=dev)
    outer_t = torch.tensor(OUTER8, dtype=torch.long, device=dev)

    frames, first = env.reset()
    prev_pad = torch.zeros(B, 1 + nb, dtype=torch.long, device=dev); prev_pad[:, 0] = STILL
    cur_pad = prev_pad.clone()
    hold_left = torch.zeros(B, dtype=torch.long, device=dev)
    seg_id = torch.ones(B, dtype=torch.long, device=dev)
    next_seg = B + 1
    prev_rgb = frames.float().mean(dim=(1, 2)) / 255.0
    was_dark = torch.zeros(B, dtype=torch.bool, device=dev)
    replay_ring = []

    b_geo = torch.empty(B, T, 14, 14, 4, dtype=torch.float16, device=dev)
    b_aff = torch.empty(B, T, 14, 14, 10, dtype=torch.float16, device=dev)
    b_mot = torch.empty(B, T, 8, 8, eye.d_mot, dtype=torch.float16, device=dev)
    b_nov = torch.empty(B, T, 14, 14, dtype=torch.float16, device=dev)
    b_vp = torch.empty(B, T, 49, eye.d_place, dtype=torch.float16, device=dev)
    b_ppad = torch.empty(B, T, 1 + nb, dtype=torch.long, device=dev)
    b_pad = torch.empty(B, T, 1 + nb, dtype=torch.long, device=dev)
    b_sense = torch.empty(B, T, N_SENSE_JEPA, dtype=torch.float32, device=dev)
    b_seg = torch.empty(B, T, dtype=torch.long, device=dev)
    b_dstep = torch.empty(B, T, dtype=torch.float32, device=dev)
    # Exact Genesis physics targets (used strictly in Genesis training — ZERO telemetry on real games!)
    b_pos = torch.empty(B, T, 3, dtype=torch.float32, device=dev)
    b_cyaw = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_vego1 = torch.empty(B, T, 4, dtype=torch.float32, device=dev)
    b_grav = torch.empty(B, T, 2, dtype=torch.float32, device=dev)
    b_mdir = torch.empty(B, T, 2, dtype=torch.float32, device=dev)
    b_wm = torch.empty(B, T, dtype=torch.bool, device=dev)
    b_ui = torch.empty(B, T, dtype=torch.bool, device=dev)
    b_haz = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_hrt = torch.empty(B, T, dtype=torch.float32, device=dev)

    upd, opt_steps, total_steps = 0, 0, 0
    t_start = time.time()
    max_s = args.minutes * 60.0 if args.minutes > 0 else 1e12

    while (args.updates <= 0 or upd < args.updates) and (time.time() - t_start < max_s):
        t_u0 = time.perf_counter()
        jw.eval()
        want_sheet = (args.sheet_every > 0 and (upd % args.sheet_every == 0))
        sh_fr, sh_pd = [], []
        blk_ticks = haz_ticks = jmp_ticks = 0

        with torch.no_grad():
            for t in range(T):
                if bool(first.any()):
                    fi = first.nonzero().squeeze(1)
                    mem.reset(first)
                    prev_pad[fi] = 0; prev_pad[fi, 0] = STILL
                    cur_pad[fi] = 0; cur_pad[fi, 0] = STILL
                    hold_left[fi] = 0
                    was_dark[fi] = False
                    seg_id[fi] = torch.arange(next_seg, next_seg + len(fi), device=dev)
                    next_seg += len(fi)

                mean_rgb = frames.float().mean(dim=(1, 2)) / 255.0
                is_dark = mean_rgb.mean(dim=-1) < 0.06
                emerged = (~first) & was_dark & (~is_dark)
                is_flash = (~first) & (~is_dark) & (~was_dark) & ((mean_rgb - prev_rgb).abs().max(dim=-1).values > 0.25)
                pain_sig = (is_dark | is_flash).float()
                new_life = (first | emerged).float()
                prev_rgb = mean_rgb; was_dark = is_dark

                geo, aff, _, mot, vp = eye.step(frames, new=first)
                haz_foot = aff[:, 7:, 3:11, AFF_IDX["hazard"]].mean(dim=(1, 2))
                ui_frac = aff[:, :, :, AFF_IDX["ui_dialog"]].mean(dim=(1, 2))
                d_step, d_novel, nov_map = mem.step(vp, store=(t % 4 == 0) & (~is_dark))
                sense = torch.stack([d_step, d_novel, pain_sig, new_life, haz_foot, ui_frac], dim=-1)

                # Switch cleanly on exact multiples of macro_h (4 ticks) so K=4 autoregressive unrolls stay aligned!
                need_new = (hold_left <= 0) | first
                if bool(need_new.any()):
                    bab = torch.zeros(B, 1 + nb, dtype=torch.long, device=dev)
                    r_st = torch.rand(B, device=dev)
                    rand_outer = outer_t[torch.randint(0, len(outer_t), (B,), device=dev)]
                    rand_any = torch.randint(0, 25, (B,), device=dev)
                    bab[:, 0] = torch.where(r_st < 0.78, rand_outer, torch.where(r_st < 0.94, rand_any, torch.full((B,), STILL, device=dev)))
                    # Force strictly DIFFERENT stick on chunk boundaries for clean causal intervention!
                    same_s = bab[:, 0] == prev_pad[:, 0]
                    alt = outer_t[(torch.randint(1, len(outer_t), (B,), device=dev) + torch.arange(B, device=dev)) % len(outer_t)]
                    bab[:, 0] = torch.where(same_s, torch.where(alt == prev_pad[:, 0], outer_t[0], alt), bab[:, 0])
                    # Rich button exploration (Jump ~22%, Interact/Cam/Strafe ~20%) so gravity arcs & buttons are learned crisply!
                    r_b = torch.rand(B, device=dev)
                    do_jmp = r_b < 0.22
                    do_oth = (r_b >= 0.22) & (r_b < 0.44)
                    bab[do_jmp, 1] = 1
                    b_slot = torch.randint(1, 6, (B,), device=dev)
                    bab[torch.arange(B, device=dev)[do_oth], 1 + b_slot[do_oth]] = 1
                    cur_pad = torch.where(need_new[:, None], bab, cur_pad)
                    # Hold for M (4) or 2*M (8) ticks so multi-step unroll sees BOTH held and switching sequences!
                    new_hold = torch.where(torch.rand(B, device=dev) < 0.70, torch.full((B,), M, device=dev), torch.full((B,), 2 * M, device=dev))
                    hold_left = torch.where(need_new, new_hold, hold_left)

                hold_left = (hold_left - 1).clamp(min=0)
                pad = cur_pad.clone()

                b_geo[:, t] = geo.half(); b_aff[:, t] = aff.half(); b_mot[:, t] = mot.half()
                b_nov[:, t] = nov_map.half(); b_vp[:, t] = vp.half()
                b_ppad[:, t] = prev_pad; b_pad[:, t] = pad
                b_sense[:, t] = sense; b_seg[:, t] = seg_id; b_dstep[:, t] = d_step
                b_pos[:, t] = env.avatar.get_pos()
                b_cyaw[:, t] = env.cam_yaw
                b_grav[:, t, 0] = env.grounded.float()
                b_grav[:, t, 1] = env.height_above_g

                if want_sheet:
                    sh_fr.append(frames[:4].cpu().numpy())
                    sh_pd.append(pad[:4].cpu().numpy())

                frames_next, first_next = env.step(pad)
                tel = env.telem()
                b_vego1[:, t] = tel["v_ego"]
                b_wm[:, t] = tel["want_move"]
                b_mdir[:, t] = tel["move_dir"]
                b_ui[:, t] = tel["ui_open"]
                b_haz[:, t] = tel["in_hazard"].float()
                b_hrt[:, t] = tel["hurt"].float()
                blk_ticks += int(tel["blocked"].sum())
                haz_ticks += int(tel["in_hazard"].sum())
                jmp_ticks += int((~tel["grounded"]).sum())

                prev_pad = pad
                frames, first = frames_next, first_next

            # Compute exact macro-step (M=4 ticks = 0.4s) camera-frame 3D egomotion & contact outcomes!
            v_ego_m = torch.zeros(B, T, 4, dtype=torch.float32, device=dev)
            cont_true = torch.zeros(B, T, 3, dtype=torch.float32, device=dev)
            for t in range(T - M):
                dp = b_pos[:, t + M] - b_pos[:, t]
                cy0 = b_cyaw[:, t]
                fx0, fy0 = cy0.sin(), cy0.cos()
                rx0, ry0 = fy0, -fx0
                v_ego_m[:, t, 0] = dp[:, 0] * fx0 + dp[:, 1] * fy0  # d_fwd (meters in 0.4s)
                v_ego_m[:, t, 1] = dp[:, 0] * rx0 + dp[:, 1] * ry0  # d_right (meters in 0.4s)
                v_ego_m[:, t, 2] = dp[:, 2]                         # d_z (vertical meters in 0.4s)
                v_ego_m[:, t, 3] = torch.atan2((b_cyaw[:, t + M] - cy0).sin(), (b_cyaw[:, t + M] - cy0).cos())
                proj_m = dp[:, 0] * b_mdir[:, t, 0] + dp[:, 1] * b_mdir[:, t, 1]
                cont_true[:, t, 0] = (b_wm[:, t] & ((proj_m < 0.55) | b_ui[:, t])).float()
                cont_true[:, t, 1] = (b_haz[:, t + 1:t + M + 1].amax(dim=1) > 0.5).float()
                cont_true[:, t, 2] = (b_hrt[:, t + 1:t + M + 1].amax(dim=1) > 0.5).float()

        snap = {
            "geo": b_geo.cpu(), "aff": b_aff.cpu(), "mot": b_mot.cpu(), "nov": b_nov.cpu(), "vp": b_vp.cpu(),
            "ppad": b_ppad.cpu(), "pad": b_pad.cpu(), "sense": b_sense.cpu(), "seg": b_seg.cpu(), "dstep": b_dstep.cpu(),
            "v1": b_vego1.half().cpu(), "vm": v_ego_m.half().cpu(), "gr": b_grav.half().cpu(),
            "ct": cont_true.half().cpu(), "wm": b_wm.cpu(),
        }
        if len(replay_ring) < args.replay_cap:
            replay_ring.append(snap)
        else:
            replay_ring[upd % args.replay_cap] = snap

        jw.train()
        lvo_l, llat_l, lph_l, vr2_l, er2_l, lcos_l, ccos_l, pacc_l = [], [], [], [], [], [], [], []
        n_steps_opt = max(4, (B // args.minibatch) * args.epochs)
        for st_i in range(n_steps_opt):
            if st_i % 2 == 0 or len(replay_ring) < 2:
                idx = torch.randperm(B, device=dev)[:args.minibatch]
                geo_b, aff_b, mot_b, nov_b, vp_b = b_geo[idx], b_aff[idx], b_mot[idx], b_nov[idx], b_vp[idx]
                ppad_b, pad_b, sense_b, seg_b, dstep_b = b_ppad[idx], b_pad[idx], b_sense[idx], b_seg[idx], b_dstep[idx]
                v1_b, vm_b, gr_b, ct_b, wm_b = b_vego1[idx], v_ego_m[idx], b_grav[idx], cont_true[idx], b_wm[idx]
            else:
                sp = replay_ring[int(np.random.randint(0, len(replay_ring)))]
                idx = torch.randperm(B)[:args.minibatch]
                geo_b = sp["geo"][idx].to(dev, non_blocking=True)
                aff_b = sp["aff"][idx].to(dev, non_blocking=True)
                mot_b = sp["mot"][idx].to(dev, non_blocking=True)
                nov_b = sp["nov"][idx].to(dev, non_blocking=True)
                vp_b = sp["vp"][idx].to(dev, non_blocking=True)
                ppad_b = sp["ppad"][idx].to(dev, non_blocking=True)
                pad_b = sp["pad"][idx].to(dev, non_blocking=True)
                sense_b = sp["sense"][idx].to(dev, non_blocking=True)
                seg_b = sp["seg"][idx].to(dev, non_blocking=True)
                dstep_b = sp["dstep"][idx].to(dev, non_blocking=True)
                v1_b = sp["v1"][idx].float().to(dev, non_blocking=True)
                vm_b = sp["vm"][idx].float().to(dev, non_blocking=True)
                gr_b = sp["gr"][idx].float().to(dev, non_blocking=True)
                ct_b = sp["ct"][idx].float().to(dev, non_blocking=True)
                wm_b = sp["wm"][idx].to(dev, non_blocking=True)

            opt_steps += 1
            lr_now = args.lr * min(1.0, opt_steps / 50.0)
            for g in opt.param_groups:
                g["lr"] = lr_now

            with torch.autocast("cuda", torch.bfloat16):
                c_seq, z_seq = jw.forward_context(geo_b, aff_b, mot_b, nov_b, ppad_b, sense_b, seg_b)
                with torch.no_grad():
                    z_tgt = jw.encode_state(geo_b, aff_b, mot_b, nov_b, ema=True)
                l_vo, l_lat, l_phys, vo_r2, ego_r2, lcos = jw.jepa_losses(
                    c_seq, z_seq, z_tgt, pad_b, ppad_b, seg_b, v1_b, vm_b, gr_b, ct_b, wm_b,
                    unroll_k=K_unroll, has_physics=True,
                )
                l_prox, pacc = _prox_loss(jw.prox, vp_b, seg_b, dstep_b)
                loss = 1.5 * l_vo + 1.0 * l_lat + 1.0 * l_phys + 0.30 * l_prox

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(jw.parameters(), 1.0)
            opt.step()
            jw.update_ema(0.992)

            with torch.no_grad():
                cf = c_seq[:, -1].float()
                c_cos = float(torch.nn.functional.cosine_similarity(cf, cf.roll(1, 0), dim=-1).mean())
            lvo_l.append(float(l_vo.detach())); llat_l.append(float(l_lat.detach())); lph_l.append(float(l_phys.detach()))
            vr2_l.append(float(vo_r2.detach())); er2_l.append(float(ego_r2.detach())); lcos_l.append(float(lcos.detach()))
            ccos_l.append(c_cos); pacc_l.append(float(pacc.detach()))

        upd += 1
        total_steps += B * T
        fps = (B * T) / max(time.perf_counter() - t_u0, 1e-6)
        if want_sheet:
            save_sheet(sh_fr, sh_pd, out / f"sheet_u{upd:04d}.jpg")

        row = {
            "upd": upd, "steps": total_steps, "min": round((time.time() - t_start) / 60, 2), "fps": round(fps, 0),
            "l_vo": round(float(np.mean(lvo_l)), 3), "l_lat": round(float(np.mean(llat_l)), 3),
            "l_phys": round(float(np.mean(lph_l)), 3),
            "vo_r2": round(float(np.mean(vr2_l)), 3), "ego_r2": round(float(np.mean(er2_l)), 3),
            "lat_cos": round(float(np.mean(lcos_l)), 3), "c_cos": round(float(np.mean(ccos_l)), 3),
            "prox_acc": round(float(np.mean(pacc_l)), 3),
            "blk": round(blk_ticks / (B * T), 3), "air": round(jmp_ticks / (B * T), 3),
            "haz": round(haz_ticks / (B * T), 3),
        }
        line = json.dumps(row)
        print(line, flush=True)
        with open(out / "log.jsonl", "a") as fh:
            fh.write(line + "\n")

        if upd % args.save_every == 0:
            ck = {"jw": jw.state_dict(), "jw_cfg": jw.cfg, "eye": eye.state_dict(),
                  "opt": opt.state_dict(), "update": upd, "total_steps": total_steps}
            torch.save(ck, out / "latest.pt")
            torch.save(ck, out / f"ckpt_u{upd:04d}.pt")

    ck = {"jw": jw.state_dict(), "jw_cfg": jw.cfg, "eye": eye.state_dict(),
          "opt": opt.state_dict(), "update": upd, "total_steps": total_steps}
    torch.save(ck, out / "latest.pt")
    torch.save(ck, out / "final.pt")
    print(f"[done] saved {out / 'final.pt'} at upd={upd} steps={total_steps}", flush=True)


if __name__ == "__main__":
    main()
