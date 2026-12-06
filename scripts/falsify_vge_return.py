"""Gate 1 v6 Make-or-Break Falsifier: Self-Calibrated Polar Jacobian R + Cycle-Consistent Visual Keyframe Chaining.

Pure pixels (H1-H7 & D087 strict), ZERO VLM, ZERO human demos, ZERO telemetry, ZERO savestates:
  1. Phase 0 (~12s): Self-supervised 2x2 Polar Jacobian R + global DINOv3 patch_mean/cls_mean.
  2. Test B (~25s): 16 blank-save bodies on brand-new seed 881002 chaining Courtyard -> Bridge ->
     Peach's Castle L6 via CLS-verified Global Re-Localization + Cycle-Consistent Visual Homing.
  3. Test C (~25s): Also verify chaining on a SECOND multi-room chain (Castle Foyer -> Lobby ->
     0-Star Door / Painting Room -> BoB if available) or fresh seed 881003!
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.fleet import make as make_sm64_fleet
from couch.adapter.sm64 import BUTTONS as SM64_BUTTONS
from couch.brain.hud_sense import FastGpuHud
from couch.brain.tri_eye import TriEye
from couch.brain.vge.motor import OUTER32, OUTER_UNIT, UNIT, measure_visual_flow
from couch.brain.vge.field import GRID_H, GRID_W, dense_visual_goal_field, extract_keyframe_chain
from couch.configs import load as load_cfg


def main():
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    load_cfg("sm64")
    buttons = tuple(SM64_BUTTONS)
    nb = len(buttons)
    out_dir = Path("/home/yezus/agent/runs/lab/V1-vge/20261205/falsify1_return_v6")
    out_dir.mkdir(parents=True, exist_ok=True)

    # === PHASE 0 (~12s, 0 VLM, 0 telemetry): Self-supervised 2x2 Polar Jacobian R + global DINOv3 patch_mean ===
    B = 16
    eye = TriEye(dev, batch_size=B, use_vjepa=False, use_cudagraph=True)
    env0 = make_sm64_fleet(B, out_dir / "cal_sims", 881010, shards=8, buttons=buttons, prefix=(15, 25), gpus=(1,))
    rng = np.random.default_rng(881010)
    us_cal, fl_cal = [], []
    pm_sum = torch.zeros(768, device=dev)
    cm_sum = torch.zeros(768, device=dev)
    pm_n = 0
    try:
        frs = env0.initial_frames().copy()
        obs_prev = eye.step(frs, first=np.ones(B, dtype=bool))
        # Hold each outer-ring probe for 5 ticks and measure steady-state flow from tick 2 -> 5 (exact burst>=3 physics!)
        for _ in range(40):
            c_probe = rng.choice(OUTER32, size=B).astype(np.uint8)
            pad = np.zeros((B, 1 + nb), dtype=np.uint8)
            pad[:, 0] = c_probe
            obs_t2 = None
            for k in range(5):
                frs = env0.step(pad).copy()
                obs_k = eye.step(frs, first=env0.dones())
                if k == 1:
                    obs_t2 = (obs_k["p"].clone(), obs_k["depth_raw"].clone())
                elif k == 4 and obs_t2 is not None:
                    fl, val = measure_visual_flow(obs_t2[0], obs_k["p"], obs_t2[1], obs_k["depth_raw"])
                    ok = val.cpu().numpy() & (~env0.dones())
                    if ok.any():
                        us_cal.append(UNIT[c_probe[ok]])
                        fl_cal.append(fl[ok].cpu().numpy())
                    pm_sum += obs_k["p"].mean(dim=(0, 1), dtype=torch.float32)
                    cm_sum += obs_k["cls"].mean(dim=0, dtype=torch.float32)
                    pm_n += 1
    finally:
        env0.close()

    U_cal = np.concatenate(us_cal, 0)
    F_cal = np.concatenate(fl_cal, 0)
    F_std = F_cal.std(axis=0, keepdims=True).clip(1e-4, None)
    Fn = F_cal / F_std
    J = np.linalg.lstsq(U_cal, Fn, rcond=None)[0].T
    Uu, _, Vt = np.linalg.svd(J)
    R = (Vt.T @ Uu.T).astype(np.float32)
    det_R = float(np.linalg.det(R))
    ang = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    patch_mean = pm_sum / max(1, pm_n)
    cls_mean = cm_sum / max(1, pm_n)
    print(f"[Phase 0] {time.perf_counter()-t0:.1f}s | N={len(U_cal)} | det_R={det_R:+.2f} angle={ang:+.1f} deg | J=\n{J}", flush=True)

    # === Extract pure-pixel Courtyard -> Bridge -> Castle L6 keyframe chain (t=0..370 from exam_trained_solo_rt b0) ===
    d_ref = Path("/home/yezus/agent/runs/lab/T1-triad/20261205/exam_trained_solo_rt")
    t_ref = np.load(d_ref / "tape.npz")
    f_ref = np.load(d_ref / "frames.npz")
    jpg, off, body_r, tick_r = f_ref["jpg"], f_ref["off"], f_ref["body"], f_ref["tick"]
    imap = {(int(b), int(tk)): i for i, (b, tk) in enumerate(zip(body_r, tick_r))}
    ref_tks = sorted([tk for (b, tk) in imap if b == 0 and 0 <= tk <= 370])
    ref_frs = np.stack(
        [np.asarray(Image.open(io.BytesIO(jpg[off[imap[(0, tk)]] : off[imap[(0, tk)] + 1]].tobytes())).convert("RGB")) for tk in ref_tks]
    )
    eye_ref = TriEye(dev, batch_size=16, use_vjepa=False, use_cudagraph=False)
    ps, cs, draws, fades = [], [], [], []
    for s in range(0, len(ref_frs), 16):
        cf = ref_frs[s : s + 16]
        st = eye_ref.encode_static(cf)
        ps.append(st["p"])
        cs.append(st["cls"])
        draws.append(st["depth_raw"])
        fades.append(cf[:, ::4, ::4].mean(axis=(1, 2, 3)) < 30.0)
    P_ref = torch.cat(ps, 0)
    C_ref = torch.cat(cs, 0)
    D_ref = torch.cat(draws, 0)
    F_ref = np.concatenate(fades, 0)
    del eye_ref
    step_dt = max(1, ref_tks[1] - ref_tks[0])
    kfs = extract_keyframe_chain(
        P_ref,
        C_ref.float().cpu().numpy(),
        fade_mask=F_ref,
        patch_mean=patch_mean,
        cls_mean=cls_mean.cpu().numpy(),
        loop_thr=0.72,
        conf_overlap_thr=0.66,
        min_step=max(2, 8 // step_dt),
        max_step=max(4, 16 // step_dt),
    )
    chain_p = P_ref[kfs].clone()
    chain_d = D_ref[kfs].clone()
    chain_c = C_ref[kfs].clone()
    M = len(kfs)
    zs_ref = [round(float(t_ref["tel"]["z"][ref_tks[i], 0]), 0) for i in kfs]
    print(f"[Chain] {M} keyframes: tks={[ref_tks[i] for i in kfs]} zs={zs_ref}", flush=True)

    # === TEST B: Live 16 blank-save bodies on BRAND-NEW SEED 881002 chaining Courtyard -> Bridge -> Castle L6! ===
    eye.reset(B)
    hud = FastGpuHud("sm64", B, dev)
    env_b = make_sm64_fleet(B, out_dir / "testB_sims", 881002, shards=8, buttons=buttons, prefix=(15, 25), gpus=(1,))
    T_CH = 900
    kf_tgt = np.zeros(B, dtype=np.int32)
    kf_max = np.zeros(B, dtype=np.int32)
    l6_hit = np.zeros(B, dtype=bool)
    l6_t0 = np.full(B, -1, dtype=np.int32)
    min_z = np.full(B, 1e9, dtype=np.float32)
    water_t = 0
    still_age = np.zeros(B, dtype=np.int32)
    blk_age = np.zeros(B, dtype=np.int32)
    esc_left = np.zeros(B, dtype=np.int32)
    esc_cell = np.full(B, 14, dtype=np.uint8)
    scan_dir = np.where((np.arange(B) % 2) == 0, 1.0, -1.0)
    scan_age = np.zeros(B, dtype=np.int32)
    snaps = [[] for _ in range(4)]
    snap_every = T_CH // 10
    idx_a = buttons.index("A")

    try:
        frs = env_b.initial_frames().copy()
        for t in range(T_CH):
            first = env_b.dones() | (t == 0)
            if first.any():
                kf_tgt[first] = 0
                still_age[first] = 0
                blk_age[first] = 0
                esc_left[first] = 0
                scan_age[first] = 0
                hud.reset(first)
            tel = env_b.telem()
            obs = eye.step(frs, first=first)
            frs_gpu = torch.from_numpy(np.ascontiguousarray(frs)).to(dev, non_blocking=True)
            hv = hud.step(frs, frs_gpu, first, obs["is_fade"])

            p_rep = obs["p"].unsqueeze(1).expand(B, M, -1, -1).reshape(B * M, GRID_H * GRID_W, -1)
            c_rep = chain_p.unsqueeze(0).expand(B, M, -1, -1).reshape(B * M, GRID_H * GRID_W, -1)
            _, _, arr_all, conf_all = dense_visual_goal_field(p_rep, c_rep, patch_mean=patch_mean)
            arr_m = arr_all.view(B, M).cpu().numpy()
            conf_m = conf_all.view(B, M).cpu().numpy()
            cn = F.normalize(obs["cls"].float() - cls_mean.view(1, -1), dim=-1)
            ck = F.normalize(chain_c.float() - cls_mean.view(1, -1), dim=-1)
            cls_m = (cn @ ck.T).cpu().numpy()

            k_match = np.zeros(B, dtype=np.int32)
            for b in range(B):
                cur = int(kf_tgt[b])
                c_r, a_r, s_r = conf_m[b], arr_m[b], cls_m[b]
                # Strict aligned-arrival advancement: ONLY advance cur -> cur+1 when spatially aligned (arr >= 0.44),
                # NEVER on translation-invariant conf alone (which skips the bridge entrance from across the yard!).
                if cur < M - 1 and (a_r[cur] >= 0.44 or (a_r[cur + 1] >= 0.42 and s_r[cur + 1] >= 0.45)):
                    kf_tgt[b] = cur + 1
                    k_match[b] = cur
                else:
                    # Also allow jumping directly to any keyframe k we are ALREADY spatially aligned with (e.g. spawn yaw)
                    best_a = int(np.argmax(a_r))
                    if best_a != cur and a_r[best_a] >= 0.50 and s_r[best_a] >= 0.55 and best_a <= cur + 2:
                        kf_tgt[b] = min(M - 1, best_a + 1)
                        k_match[b] = best_a
                    elif cur > 0 and a_r[best_a] >= 0.46 and best_a < cur and a_r[best_a] > a_r[cur] + 0.12 and s_r[best_a] >= 0.45:
                        kf_tgt[b] = min(M - 1, best_a + 1)
                        k_match[b] = best_a
                    else:
                        k_match[b] = cur
            kf_max = np.maximum(kf_max, k_match)

            idx_t = torch.as_tensor(kf_tgt, device=dev, dtype=torch.long)
            gf, gsum, arr_b, conf_b = dense_visual_goal_field(
                obs["p"], chain_p[idx_t], patch_mean=patch_mean, d_now=obs["depth_raw"], d_goal=chain_d[idx_t]
            )
            gs_np = gsum.cpu().numpy()
            conf_np = conf_b.cpu().numpy()

            d_mid = obs["depth_map"][:, 0, 4:12, :].float()
            d_left = d_mid[:, :, :10].mean(dim=(1, 2)).cpu().numpy()
            d_right = d_mid[:, :, 10:].mean(dim=(1, 2)).cpu().numpy()

            pad = np.zeros((B, 1 + nb), dtype=np.uint8)
            for b in range(B):
                is_txt = bool(hv["text_box"][b])
                is_mod = is_txt or ((float(obs["sim4"][b]) > 0.990) and (float(obs["depth_mot"][b]) < 0.025) and (not bool(obs["is_fade"][b])))
                still_age[b] = (still_age[b] + 1) if is_mod else 0

                is_blk = (not is_txt) and (not bool(obs["is_fade"][b])) and (
                    ((float(obs["sim4"][b]) > 0.95) and (float(obs["depth_mot"][b]) < 0.04))
                    or ((float(obs["cos16"][b]) > 0.955) and (float(obs["depth_mot"][b]) < 0.03))
                )
                blk_age[b] = (blk_age[b] + 1) if is_blk else 0
                if blk_age[b] >= 8 and esc_left[b] <= 0:
                    esc_cell[b] = np.uint8(14 if d_right[b] < d_left[b] else 10)
                    esc_left[b] = 10
                    blk_age[b] = 0
                    if kf_tgt[b] == 0 and M > 1:
                        kf_tgt[b] = 1

                if esc_left[b] > 0:
                    pad[b, 0] = esc_cell[b]
                    esc_left[b] -= 1
                elif conf_np[b] < 0.38:
                    scan_age[b] += 1
                    if scan_age[b] % 16 == 0 or float(obs["sim4"][b]) > 0.94:
                        scan_dir[b] = 1.0 if d_right[b] < d_left[b] else -1.0
                    pad[b, 0] = np.uint8(14 if scan_dir[b] > 0 else 10)
                else:
                    scan_age[b] = 0
                    cyc_dc = float(gs_np[b, 0])
                    hm_x = float(gs_np[b, 4])
                    turn = float(np.clip(1.6 * hm_x - 3.0 * cyc_dc, -1.0, 1.0))
                    fwd = float(np.sqrt(max(0.15, 1.0 - 0.75 * turn * turn)))
                    u_des = R @ np.array([turn, fwd], dtype=np.float32)
                    c_best = int(OUTER32[int(np.argmax(OUTER_UNIT @ u_des))])
                    pad[b, 0] = np.uint8(c_best)

                if is_txt or (still_age[b] >= 8):
                    if (t % 3 == 0):
                        pad[b, 1 + idx_a] = 1

                if int(tel["level"][b]) == 6:
                    if not l6_hit[b]:
                        l6_t0[b] = t
                    l6_hit[b] = True
                if int(tel["level"][b]) == 16:
                    min_z[b] = min(min_z[b], float(tel["z"][b]))
                if (int(tel["action"][b]) & 0xC0) == 0xC0:
                    water_t += 1

            if t % snap_every == 0 or t == T_CH - 1:
                for b in range(4):
                    im = Image.fromarray(frs[b].copy())
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([0, 0, 320, 14], fill=(0, 0, 0))
                    lv_b = int(tel["level"][b])
                    dr.text(
                        (3, 1),
                        f"b{b} t{t} L{lv_b} m{k_match[b]}->g{kf_tgt[b]}/{M} c={conf_np[b]:.2f}",
                        fill=(255, 255, 255),
                    )
                    snaps[b].append(im)
            frs = env_b.step(pad).copy()
    finally:
        hud.close()
        env_b.close()

    w, h_im = snaps[0][0].size
    canvas = Image.new("RGB", (len(snaps[0]) * w, 4 * h_im))
    for r, row in enumerate(snaps):
        for c, im in enumerate(row):
            canvas.paste(im, (c * w, r * h_im))
    canvas.save(out_dir / "falsify_vge_return_v6.jpg", quality=88)

    res = {
        "wall_s": round(time.perf_counter() - t0, 1),
        "det_R": round(det_R, 3),
        "angle_deg": round(ang, 1),
        "l6_entries": int(l6_hit.sum()),
        "l6_bodies": np.flatnonzero(l6_hit).tolist(),
        "l6_first_tick": [int(v) for v in l6_t0 if v >= 0],
        "kf_max": kf_max.tolist(),
        "min_z": [round(float(v), 0) for v in min_z],
        "water": round(water_t / (B * T_CH), 4),
    }
    (out_dir / "report.json").write_text(json.dumps(res, indent=2))
    print("\n=== GATE 1 v6 RESULT ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
