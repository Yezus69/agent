import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.adapter.base import STICK, stick_dir
from couch.brain.backbone import VJEPA2Backbone
from couch.sim.proc3d import Proc3DEnv

STILL = STICK["center"]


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


def feat_from_l4_d4(last_4, delta_4):
    # Universal zero-shot feature vector from V-JEPA 2 4x4 grid: global last + global delta + 2x2 delta quadrants
    # Shape: (..., 16, 1024) -> (..., 6*1024) = (..., 6144) -> L2-normalized per chunk for domain invariance!
    gl = F.normalize(last_4.float().mean(dim=-2), dim=-1)
    gd = F.normalize(delta_4.float().mean(dim=-2), dim=-1)
    d_grid = delta_4.float().view(*delta_4.shape[:-2], 4, 4, 1024)
    q00 = F.normalize(d_grid[..., :2, :2, :].mean(dim=(-3, -2)), dim=-1)
    q01 = F.normalize(d_grid[..., :2, 2:, :].mean(dim=(-3, -2)), dim=-1)
    q10 = F.normalize(d_grid[..., 2:, :2, :].mean(dim=(-3, -2)), dim=-1)
    q11 = F.normalize(d_grid[..., 2:, 2:, :].mean(dim=(-3, -2)), dim=-1)
    # Also raw scalar motion norms (critical universal blockage signal!)
    d_norm = delta_4.float().norm(dim=-1)  # (..., 16)
    d_stats = torch.stack([d_norm.mean(-1), d_norm.std(-1), d_norm.max(-1).values, d_norm.min(-1).values], dim=-1)
    return torch.cat([gl, gd, q00, q01, q10, q11, d_stats], dim=-1)


def fit_logreg(X_tr, y_tr, dev, wd=1.0):
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp(min=1e-4)
    X = (X_tr - mu) / sd
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    pos_w = ((y_tr == 0).sum().clamp(min=1) / (y_tr == 1).sum().clamp(min=1)).clamp(0.2, 5.0)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y_tr, pos_weight=pos_w) + 0.5 * wd * (w @ w)
        loss.backward()
        return loss
    opt.step(closure)
    return mu, sd, w.detach(), b.detach()


def eval_real_game(game, cache_path, probe_fn, dev):
    p = torch.load(cache_path, map_location="cpu", weights_only=False)
    last_all, delta_all = p["last"], p["delta"]  # (16, T, 16, 1024)
    pads = p["pad"].numpy()
    first = p["first"].numpy()
    telem = p["telem"]
    N_b, T = first.shape

    X_list, y_blk, y_yaw_m, y_speed, y_dyaw = [], [], [], [], []
    # Evaluate on ALL odd (held-out) bodies
    for b in range(1, N_b, 2):
        feats = feat_from_l4_d4(last_all[b].to(dev), delta_all[b].to(dev))
        pos = telem["pos"][b]
        for t in range(10, T - 6, 2):
            if first[b, t - 6:t + 6].any():
                continue
            if game == "sm64":
                if int(telem["level"][b, t]) not in (9, 16, 6):
                    continue
                dp_p = pos[t] - pos[t - 5]
                dp_f = pos[t + 5] - pos[t]
                dist_p = float(np.hypot(dp_p[0], dp_p[2]))
                dist_f = float(np.hypot(dp_f[0], dp_f[2]))
                ya = float(telem["cam_yaw"][b, t - 5]) * (360.0 / 65536.0)
                yb = float(telem["cam_yaw"][b, t]) * (360.0 / 65536.0)
                dyaw = abs((yb - ya + 180.0) % 360.0 - 180.0)
                pushing = all(stick_dir(int(pads[b, k, 0]))[2] >= 1 for k in range(t - 5, t))
                is_blk = pushing and dist_p < 25 and dist_f < 25
                is_mov = pushing and dist_p > 100
                dyaw_m = dyaw < 8.0
            else:
                if telem["dead"][b, t - 5:t + 2].any():
                    continue
                dp_p = pos[t] - pos[t - 5]
                dp_f = pos[t + 5] - pos[t]
                dist_p = float(np.hypot(dp_p[0], dp_p[1]))
                dist_f = float(np.hypot(dp_f[0], dp_f[1]))
                ya = float(telem["angle"][b, t - 5])
                yb = float(telem["angle"][b, t])
                dyaw = abs((yb - ya + 180.0) % 360.0 - 180.0)
                pushing = all(abs(stick_dir(int(pads[b, k, 0]))[1]) > 0.3 and stick_dir(int(pads[b, k, 0]))[2] >= 1 for k in range(t - 5, t)) or bool((pads[b, t - 5:t, 4] > 0).all()) or bool((pads[b, t - 5:t, 5] > 0).all())
                is_blk = pushing and dist_p < 20 and dist_f < 20
                is_mov = pushing and dist_p > 80
                dyaw_m = dyaw < 10.0

            if is_blk or is_mov:
                X_list.append(feats[t])
                y_blk.append(1 if is_blk else 0)
                y_yaw_m.append(dyaw_m)
                y_speed.append(dist_p)
                y_dyaw.append(dyaw)

    X_te = torch.stack(X_list, dim=0)
    y_blk = np.array(y_blk)
    y_yaw_m = np.array(y_yaw_m, dtype=bool)
    scores = probe_fn(X_te).cpu().numpy()
    auc_all = roc_auc(y_blk, scores)
    auc_my = roc_auc(y_blk[y_yaw_m], scores[y_yaw_m])
    return {
        "n_blocked": int(y_blk.sum()),
        "n_moving": int((y_blk == 0).sum()),
        "zero_shot_blockage_all_auc": round(auc_all, 4),
        "zero_shot_blockage_matched_yaw_auc": round(auc_my, 4),
    }


def main():
    dev = torch.device("cuda:0")
    out_dir = Path("runs/lab/H3-sim2game/20261201")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Benchmark Proc3D speed & save visual gallery
    env = Proc3DEnv(n_envs=64, hw=(112, 112), device="cuda:0", seed=1234)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    dummy_pad = torch.zeros(64, 10, dtype=torch.long, device=dev)
    dummy_pad[:, 0] = 22
    for _ in range(30):
        env.step(dummy_pad)
        imgs = env.render()
    torch.cuda.synchronize(dev)
    fps = (30 * 64) / (time.perf_counter() - t0)
    print(f"Proc3D B=64 112x112 throughput: {fps:.0f} frames/s ({1000*30/((30*64)/fps):.2f} ms per 64-env batch)", flush=True)

    # Save 4x4 visual gallery (8 3rd-person + 8 1st-person worlds!)
    env.reset(force_mode="3rd")
    im3 = env.render()[:8].cpu().numpy()
    env.reset(force_mode="1st")
    im1 = env.render()[:8].cpu().numpy()
    W, H = 160, 160
    gal = Image.new("RGB", (4 * W, 4 * H), (15, 15, 15))
    draw = ImageDraw.Draw(gal)
    for i in range(8):
        gal.paste(Image.fromarray(im3[i]).resize((W, H)), ((i % 4) * W, (i // 4) * H))
        draw.text(((i % 4) * W + 4, (i // 4) * H + 4), f"3rd-person #{i}", fill=(255, 255, 100))
    for i in range(8):
        gal.paste(Image.fromarray(im1[i]).resize((W, H)), ((i % 4) * W, (2 + i // 4) * H))
        draw.text(((i % 4) * W + 4, (2 + i // 4) * H + 4), f"1st-person #{i}", fill=(100, 255, 255))
    gal.save(out_dir / "proc3d_gallery.jpg")
    print("Saved visual gallery to", out_dir / "proc3d_gallery.jpg", flush=True)

    # 2. Collect Proc3D clips (32 parallel worlds x 160 ticks = 5,120 frames, mixed 1st + 3rd person, randomized controls!)
    env32 = Proc3DEnv(n_envs=32, hw=(112, 112), device="cuda:0", seed=2026)
    bb = VJEPA2Backbone("cuda:0", batch_size=32, clip_t=8, hw=(256, 256), use_graph=True)
    rng = np.random.default_rng(77)
    outer = [0, 2, 4, 10, 14, 20, 22, 24]
    rem = np.zeros(32, dtype=np.int32)
    pad_np = np.zeros((32, 10), dtype=np.int64)
    pad_np[:, 0] = STILL

    X_sim, y_sim, yaw_sim, mode_sim = [], [], [], []
    dist_hist = torch.zeros(32, 5, device=dev)
    dyaw_hist = torch.zeros(32, 5, device=dev)
    push_hist = torch.zeros(32, 5, dtype=torch.bool, device=dev)
    first = np.ones(32, dtype=bool)
    t0 = time.time()
    for t in range(160):
        imgs = env32.render()
        l4, d4 = bb.step(imgs, first=first)
        feats = feat_from_l4_d4(l4, d4)  # (32, 6148)

        for i in range(32):
            if rem[i] <= 0 or first[i]:
                pad_np[i] = 0
                u = rng.random()
                if u < 0.70:
                    pad_np[i, 0] = int(rng.choice(outer))
                    if rng.random() < 0.15:
                        pad_np[i, 1 + int(rng.integers(0, 9))] = 1
                elif u < 0.88:
                    pad_np[i, 0] = STILL
                    pad_np[i, 1 + int(rng.integers(0, 9))] = 1
                else:
                    pad_np[i, 0] = STILL
                rem[i] = int(rng.integers(8, 22))
            rem[i] -= 1

        info = env32.step(torch.from_numpy(pad_np).to(dev), auto_reset=True)
        dist_hist = torch.roll(dist_hist, -1, dims=1); dist_hist[:, -1] = info["dist_xz"]
        dyaw_hist = torch.roll(dyaw_hist, -1, dims=1); dyaw_hist[:, -1] = info["actual_dyaw"].abs()
        push_hist = torch.roll(push_hist, -1, dims=1); push_hist[:, -1] = info["pushing"]

        if t >= 12:
            d5 = dist_hist.sum(dim=1)
            yaw5 = dyaw_hist.sum(dim=1)
            p5 = push_hist.all(dim=1)
            is_blk = p5 & (d5 < 0.55) & (yaw5 < 0.18)
            is_mov = p5 & (d5 > 1.8) & (yaw5 < 0.18)
            keep = is_blk | is_mov
            if keep.any():
                X_sim.append(feats[keep].cpu())
                y_sim.append(is_blk[keep].float().cpu())
                mode_sim.append(env32.is_third[keep].cpu())
        first = info["done"].cpu().numpy()

    X_sim = torch.cat(X_sim, dim=0).to(dev)
    y_sim = torch.cat(y_sim, dim=0).to(dev)
    mode_sim = torch.cat(mode_sim, dim=0).to(dev)
    print(f"Collected Proc3D probe set in {time.time()-t0:.1f}s: N={len(X_sim)} (blocked={int(y_sim.sum())}, moving={int((y_sim==0).sum())})", flush=True)

    # Split Proc3D 80/20 to verify in-domain AUC, then fit on ALL Proc3D and test ZERO-SHOT on REAL SM64 & REAL ViZDoom!
    perm = torch.randperm(len(X_sim), device=dev)
    n_tr = int(0.8 * len(X_sim))
    mu_i, sd_i, w_i, b_i = fit_logreg(X_sim[perm[:n_tr]], y_sim[perm[:n_tr]], dev, wd=10.0)
    sc_i = (((X_sim[perm[n_tr:]] - mu_i) / sd_i) @ w_i + b_i).cpu().numpy()
    in_dom_auc = roc_auc(y_sim[perm[n_tr:]].cpu().numpy(), sc_i)
    print(f"  Proc3D held-out in-domain blockage AUC: {in_dom_auc:.4f}", flush=True)

    # Test several L2 regularization strengths (purely standard ridge-logistic on Proc3D -> ZERO-SHOT SM64 & Doom!)
    results = {"proc3d_fps_B64": round(fps, 1), "proc3d_in_domain_auc": round(in_dom_auc, 4), "zero_shot": {}}
    for wd in (10.0, 100.0, 500.0):
        mu, sd, w, b = fit_logreg(X_sim, y_sim, dev, wd=wd)
        probe_fn = lambda X, mu=mu, sd=sd, w=w, b=b: ((X - mu) / sd) @ w + b
        r_sm64 = eval_real_game("sm64", "runs/lab/H2-worldmodel/20261201/sm64/latents.pt", probe_fn, dev)
        r_doom = eval_real_game("doom", "runs/lab/H2-worldmodel/20261201/doom/latents.pt", probe_fn, dev)
        results["zero_shot"][f"wd_{int(wd)}"] = {"sm64": r_sm64, "doom": r_doom}
        print(f"  [ZERO-SHOT wd={int(wd):3d}] SM64={r_sm64}  DOOM={r_doom}", flush=True)

    # Also check ZERO-SHOT using ONLY V-JEPA 2 motion-norm stats (4 scalars, zero high-dim overfitting!)
    mu4, sd4, w4, b4 = fit_logreg(X_sim[:, -4:], y_sim, dev, wd=1.0)
    probe4 = lambda X: ((X[:, -4:] - mu4) / sd4) @ w4 + b4
    r4_sm64 = eval_real_game("sm64", "runs/lab/H2-worldmodel/20261201/sm64/latents.pt", probe4, dev)
    r4_doom = eval_real_game("doom", "runs/lab/H2-worldmodel/20261201/doom/latents.pt", probe4, dev)
    results["zero_shot"]["vjepa_delta_norm_4d"] = {"sm64": r4_sm64, "doom": r4_doom}
    print(f"  [ZERO-SHOT 4D-norm] SM64={r4_sm64}  DOOM={r4_doom}", flush=True)

    (out_dir / "sim2game_probe.json").write_text(json.dumps(results, indent=2))
    print("Saved to", out_dir / "sim2game_probe.json")


if __name__ == "__main__":
    main()
