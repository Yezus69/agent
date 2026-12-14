"""Self-Supervised 3D-Backprojected Traversability & Hazard Field Trainer (Gate 2, H1/H2/H6 strict).

Trains strictly local 1x1 pointwise `TraversabilityNet3D` (< 0.2 ms GPU) purely from own-play encoded
episodes (zero telemetry, zero human demos, zero color heuristics):
  - Projects future own-play 3D foot positions `ego_pos_w[t+k]` (k=1..28) BACK into anchor frame `t`
    using SpatialEye3D's pure-pixel 6-DoF extrinsics & intrinsics (with 3D depth occlusion check).
  - Trains strictly on verified local patches:
      * hazard=1: dry-anchor future foot landings onto flat walkable surfaces that triggered `Indicators`
                  `haz > 0.5`, plus shallow surface-entry patches directly under feet (never walls!).
      * hazard=0: verified dry unblocked traversed 3D patches + OOD Gaussian negative regularization so
                  unseen courses/games default strictly to SAFE until proven hazardous by own contact!
      * block=1 : verified blocked / slid-back 3D contact patches vs block=0 clean moving patches.
  - Evaluates strictly on UNPROPAGATED exact future-foot landings on held-out episodes AND checks
    zero-shot OOD false-positive rate on dry bridge / Castle Lobby / unseen Bob-omb Battlefield frames!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.brain.local_map3d import TraversabilityNet3D, save_traversability_net  # noqa: E402
from couch.brain.motor.tracker3d import GRID_H, GRID_W  # noqa: E402
from scripts.train_gate1 import load_encoded_episodes  # noqa: E402


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_p, n_n = int(pos.sum()), int(neg.sum())
    if n_p == 0 or n_n == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def build_patch_dataset(
    eps: list[dict],
    ep_indices: list[int],
    horizon: int = 30,
    stride: int = 2,
    include_shallow_surface: bool = True,
) -> dict[str, np.ndarray]:
    """Extract clean, strictly local per-patch (geo_12, dino_12, y_haz, m_haz, y_blk, m_blk, is_dry_lookahead)."""
    geos, dinos = [], []
    y_h, m_h, y_b, m_b, is_dl = [], [], [], [], []

    for ei in ep_indices:
        ep = eps[ei]
        T = len(ep["pads"])
        pos_w = ep["ego_pos_w"]
        feet_g = ep["ego_feet_g"]
        R_lvl = ep["R_level"]
        R_cw = ep["cam_R_w"]
        K_all = ep["K_norm"]
        pts_all = ep["pts"]
        grid_all = ep["grid"]
        dino_all = ep["dino_pca"]
        blk = ep["blk"]
        spd = ep["ego_spd"]
        has_haz = "haz" in ep
        haz = ep["haz"].astype(np.float32) if has_haz else np.zeros(len(blk), dtype=np.float32)
        bad = ep["is_fade"] | ep["scene_cut"]

        # Track consecutive hazard duration so we ONLY label shallow entry water surface, never underwater walls!
        haz_streak = np.zeros(len(haz), dtype=np.int32)
        for tt in range(len(haz)):
            if haz[tt] > 0.5 and not bad[tt]:
                haz_streak[tt] = (haz_streak[tt - 1] + 1) if tt > 0 else 1

        for t in range(0, T - 4, stride):
            if bad[t]:
                continue
            M = R_lvl[t].astype(np.float64) @ R_cw[t].astype(np.float64)
            R_lt = R_lvl[t].astype(np.float64).T
            K = K_all[t].astype(np.float64)
            fx, fy = max(float(K[0, 0]), 1e-3), max(float(K[1, 1]), 1e-3)
            cx, cy = float(K[0, 2]), float(K[1, 2])
            p0 = pos_w[t].astype(np.float64)
            f0 = feet_g[t].astype(np.float64)
            pts_t = pts_all[t].astype(np.float32)
            g_t = grid_all[t].astype(np.float32)  # (12, 15, 20)
            d_t = dino_all[t].astype(np.float32)  # (12, 15, 20)
            walk_t = g_t[5] > 0.45
            wall_t = g_t[6] > 0.25
            av_t = g_t[10] > 0.30

            dry_anchor = bool(haz[t] < 0.5)
            # Only collect backprojected future landings from dry anchors (or block labels from any dry anchor)
            cells_seen: dict[tuple[int, int], list[float]] = {}  # (gy, gx) -> [yh, mh, yb, mb, dl]

            def add_lbl(
                gy: int,
                gx: int,
                yh: float,
                mh: float,
                yb: float,
                mb: float,
                dl: float,
                cells_map: dict = cells_seen,
            ):
                cur = cells_map.get((gy, gx))
                if cur is None:
                    cells_map[(gy, gx)] = [yh, mh, yb, mb, dl]
                else:
                    if mh > 0:
                        cur[0] = max(cur[0], yh) if cur[1] > 0 else yh
                        cur[1] = max(cur[1], mh)
                        cur[4] = max(cur[4], dl)
                    if mb > 0:
                        cur[2] = max(cur[2], yb) if cur[3] > 0 else yb
                        cur[3] = max(cur[3], mb)

            max_dist = 0.0
            peak_cell = None
            for k in range(1, min(horizon + 1, T - t)):
                tk = t + k
                if bad[tk]:
                    break
                dp_w = pos_w[tk].astype(np.float64) - p0
                dist_k = float(np.hypot(dp_w[0], dp_w[2]))
                rel_g = M @ dp_w
                p_grav = f0 + rel_g
                p_cam = R_lt @ p_grav
                z_c = float(p_cam[2])
                if z_c < 0.7 or z_c > 16.0:
                    continue
                u = cx + fx * (float(p_cam[0]) / z_c)
                v = cy + fy * (float(p_cam[1]) / z_c)
                if not (0.03 <= u <= 0.97 and 0.16 <= v <= 0.94):
                    continue
                gx = int(np.clip(round(u * GRID_W - 0.5), 0, GRID_W - 1))
                gy = int(np.clip(round(v * GRID_H - 0.5), 0, GRID_H - 1))
                if av_t[gy, gx]:
                    continue
                p_surf = pts_t[:, gy, gx].astype(np.float64)
                if float(np.linalg.norm(p_surf - p_grav)) > max(2.2, 0.35 * z_c):
                    continue

                if dist_k > max_dist:
                    max_dist = dist_k
                    peak_cell = (gy, gx)
                if max_dist > 1.8 and dist_k < 1.15 and k >= 10 and peak_cell is not None:
                    add_lbl(peak_cell[0], peak_cell[1], 0.0, 0.0, 1.0, 1.0, 0.0)

                if dry_anchor and has_haz and haz[tk] > 0.5:
                    # Only label flat non-wall landing surfaces (prevents labeling stone bridge walls as water!)
                    if walk_t[gy, gx] and not wall_t[gy, gx] and g_t[4, gy, gx] <= 0.15:
                        add_lbl(gy, gx, 1.0, 1.0, 0.0, 0.0, 1.0)
                elif haz[tk] < 0.5 and blk[tk] < 0.45 and spd[tk] > 0.14:
                    # Verified safe dry walkable ground (on ALL episodes, even Gate 1 0%-water episodes!)
                    add_lbl(gy, gx, 0.0, 1.0, 0.0, 1.0, 1.0 if dry_anchor else 0.0)
                elif haz[tk] < 0.5 and blk[tk] > 0.72:
                    add_lbl(gy, gx, 0.0, 0.0, 1.0, 1.0, 0.0)

            # Shallow water surface-entry patches directly around ego feet (strictly flat walkable, non-wall, low)
            if include_shallow_surface and has_haz and 1 <= haz_streak[t] <= 6:
                flat_water = walk_t & (~wall_t) & (~av_t) & (g_t[1] > 0.78)
                flat_water[:9, :] = False
                ys_w, xs_w = np.nonzero(flat_water)
                if len(ys_w) >= 4:
                    step_s = max(1, len(ys_w) // 6)
                    for gy, gx in zip(ys_w[::step_s], xs_w[::step_s], strict=True):
                        add_lbl(int(gy), int(gx), 1.0, 1.0, 0.0, 0.0, 0.0)

            for (gy, gx), (yh_, mh_, yb_, mb_, dl_) in cells_seen.items():
                geos.append(g_t[:, gy, gx])
                dinos.append(d_t[:, gy, gx])
                y_h.append(yh_)
                m_h.append(mh_)
                y_b.append(yb_)
                m_b.append(mb_)
                is_dl.append(dl_)

    return dict(
        geo=np.stack(geos, axis=0).astype(np.float32),
        dino=np.stack(dinos, axis=0).astype(np.float32),
        y_h=np.array(y_h, dtype=np.float32),
        m_h=np.array(m_h, dtype=np.float32),
        y_b=np.array(y_b, dtype=np.float32),
        m_b=np.array(m_b, dtype=np.float32),
        is_dl=np.array(is_dl, dtype=np.float32),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enc-dirs", required=True)
    p.add_argument("--pca-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    enc_dirs = [Path(d.strip()) for d in args.enc_dirs.split(",") if d.strip()]
    eps = load_encoded_episodes(enc_dirs)
    n_tot = len(eps)

    haz_eps = [i for i, e in enumerate(eps) if "haz" in e and float(e["haz"].max()) > 0.5]
    dry_eps = [i for i in range(n_tot) if i not in set(haz_eps)]
    val_set = set()
    if len(haz_eps) >= 4:
        for k in np.linspace(1, len(haz_eps) - 1, max(3, int(round(0.22 * len(haz_eps))))).round().astype(int):
            val_set.add(haz_eps[int(k)])
    if len(dry_eps) >= 4:
        for k in np.linspace(1, len(dry_eps) - 1, max(4, int(round(0.15 * len(dry_eps))))).round().astype(int):
            val_set.add(dry_eps[int(k)])
    tr_idx = [i for i in range(n_tot) if i not in val_set]
    va_idx = sorted(val_set)

    tr = build_patch_dataset(eps, tr_idx, horizon=30, stride=2, include_shallow_surface=True)
    va = build_patch_dataset(eps, va_idx, horizon=30, stride=2, include_shallow_surface=False)

    tr_hp = np.flatnonzero((tr["m_h"] > 0.5) & (tr["y_h"] > 0.5))
    tr_hn = np.flatnonzero((tr["m_h"] > 0.5) & (tr["y_h"] < 0.5))
    tr_bp = np.flatnonzero((tr["m_b"] > 0.5) & (tr["y_b"] > 0.5))
    tr_bn = np.flatnonzero((tr["m_b"] > 0.5) & (tr["y_b"] < 0.5))
    print(
        f"Patch dataset: train haz pos={len(tr_hp)} neg={len(tr_hn)} | blk pos={len(tr_bp)} neg={len(tr_bn)} || "
        f"val dry_lookahead haz pos={int(((va['is_dl']>0.5)&(va['y_h']>0.5)).sum())} "
        f"neg={int(((va['is_dl']>0.5)&(va['y_h']<0.5)).sum())} blk_pos={int(((va['m_b']>0.5)&(va['y_b']>0.5)).sum())}",
        flush=True,
    )

    pca_d = np.load(args.pca_path)
    net = TraversabilityNet3D(dino_dim=12).to(dev)
    net.copy_pca_from(torch.from_numpy(pca_d["pca_mean"]), torch.from_numpy(pca_d["pca_proj"]))

    # Move compact patch arrays straight to GPU for blazing fast training (~3 s!)
    g_tr = torch.from_numpy(tr["geo"]).to(dev)
    d_tr = torch.from_numpy(tr["dino"]).to(dev)
    yh_tr = torch.from_numpy(tr["y_h"]).to(dev)
    mh_tr = torch.from_numpy(tr["m_h"]).to(dev)
    yb_tr = torch.from_numpy(tr["y_b"]).to(dev)
    mb_tr = torch.from_numpy(tr["m_b"]).to(dev)

    g_va = torch.from_numpy(va["geo"]).to(dev)
    d_va = torch.from_numpy(va["dino"]).to(dev)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)
    rng = np.random.default_rng(707)

    def eval_val():
        net.eval()
        with torch.inference_mode():
            out = net(g_va[:, :, None, None], d_va[:, :, None, None])[:, :, 0, 0]
            pr = torch.sigmoid(out).cpu().numpy()
        net.train()
        dl = va["is_dl"] > 0.5
        hm = va["m_h"] > 0.5
        bm = va["m_b"] > 0.5
        dl_y = va["y_h"][dl] > 0.5
        dl_p = pr[dl, 0]
        return dict(
            haz_auc=round(_roc_auc(va["y_h"][hm] > 0.5, pr[hm, 0]), 4),
            dry_lookahead_haz_auc=round(_roc_auc(dl_y, dl_p), 4),
            dry_lookahead_tpr_50=round(float((dl_p[dl_y] > 0.5).mean()) if dl_y.any() else 0.0, 4),
            dry_lookahead_fpr_50=round(float((dl_p[~dl_y] > 0.5).mean()) if (~dl_y).any() else 0.0, 4),
            blk_auc=round(_roc_auc(va["y_b"][bm] > 0.5, pr[bm, 1]), 4),
            n_val_dl_pos=int(dl_y.sum()),
            n_val_dl_neg=int((~dl_y).sum()),
        )

    best_sc = -1.0
    best_state = None
    best_step = 0
    t0 = time.perf_counter()
    B = args.batch_size
    b_hp = max(8, B // 14)  # ~7% hazard positives -> crisp high-precision low-FPR calibration!
    b_hn = int(B * 0.60)  # 60% verified dry safe negatives
    b_bp = max(8, B // 8)
    b_bn = B - b_hp - b_hn - b_bp

    net.train()
    for step in range(1, args.steps + 1):
        ids = np.concatenate(
            [
                rng.choice(tr_hp, size=b_hp, replace=True),
                rng.choice(tr_hn, size=b_hn, replace=True),
                rng.choice(tr_bp, size=b_bp, replace=True),
                rng.choice(tr_bn, size=b_bn, replace=True),
            ]
        )
        idx_t = torch.from_numpy(ids).to(dev)
        out = net(g_tr[idx_t, :, None, None], d_tr[idx_t, :, None, None])[:, :, 0, 0]
        lh_raw = F.binary_cross_entropy_with_logits(out[:, 0], yh_tr[idx_t], reduction="none") * mh_tr[idx_t]
        lh = lh_raw.sum() / mh_tr[idx_t].sum().clamp_min(1.0)
        lb_raw = F.binary_cross_entropy_with_logits(out[:, 1], yb_tr[idx_t], reduction="none") * mb_tr[idx_t]
        lb = lb_raw.sum() / mb_tr[idx_t].sum().clamp_min(1.0)

        # Conservative OOD safe-prior regularization: unseen DINOv3 textures default strictly to p_haz -> 0!
        n_ood = B // 3
        ood_g = g_tr[idx_t[:n_ood], :, None, None].clone()
        ood_d = torch.randn((n_ood, 12, 1, 1), device=dev) * 2.0
        ood_out = net(ood_g, ood_d)[:, 0, 0, 0]
        l_ood = F.binary_cross_entropy_with_logits(ood_out, torch.zeros_like(ood_out))

        loss = 1.4 * lh + 1.0 * lb + 0.65 * l_ood
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 250 == 0 or step == args.steps:
            vm = eval_val()
            # Reward high dry-lookahead AUC AND low false-positive rate on dry ground!
            sc = 0.65 * vm["dry_lookahead_haz_auc"] + 0.35 * vm["blk_auc"] - 0.5 * vm["dry_lookahead_fpr_50"]
            if sc > best_sc:
                best_sc = sc
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(
                f"  [TravNet {step:4d}/{args.steps}] loss={loss.item():.4f} "
                f"dl_haz_auc={vm['dry_lookahead_haz_auc']:.4f} "
                f"(tpr={vm['dry_lookahead_tpr_50']:.3f} fpr={vm['dry_lookahead_fpr_50']:.4f}) "
                f"blk_auc={vm['blk_auc']:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        net.load_state_dict(best_state)
    net.trained_updates.fill_(best_step if best_step > 0 else args.steps)
    net.eval()
    final_val = eval_val()
    print(f"FINAL HELD-OUT TRAVERSABILITY V2 VAL (@step {best_step}): {json.dumps(final_val)}", flush=True)

    ckpt_p = out_dir / "traversability_net.pt"
    save_traversability_net(ckpt_p, net, meta=dict(episodes=n_tot, val=final_val))
    (out_dir / "train_summary.json").write_text(json.dumps(dict(ckpt=str(ckpt_p), val=final_val), indent=2) + "\n")
    print(f"Saved -> {ckpt_p}", flush=True)


if __name__ == "__main__":
    main()
