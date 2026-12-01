import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.stats import spearmanr
from transformers import AutoModel, VJEPA2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.adapter.base import stick_dir


def decode_body(npz_path):
    z = np.load(npz_path)
    jpg, off = z["jpg"], z["off"]
    n = len(off) - 1
    frames = np.empty((n, 240, 320, 3), dtype=np.uint8)
    for i in range(n):
        buf = jpg[off[i]:off[i + 1]]
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = {"frames": frames, "pad": z["pad"], "first": z["first"]}
    for k in z.files:
        if k.startswith("t_"):
            out[k[2:]] = z[k]
    return out


def roc_auc(y_true, scores):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # tie handling
    vals, idx, counts = np.unique(s[order], return_index=True, return_counts=True)
    for i0, c in zip(idx, counts):
        if c > 1:
            ranks[order[i0:i0 + c]] = i0 + 1 + (c - 1) / 2.0
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_ridge(X_tr, y_tr, X_te, device="cuda:0", alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(device)
    y = y_tr.astype(np.float32)
    if y.ndim == 1:
        y = y[:, None]
    Ytr = torch.from_numpy(y).to(device)
    n, d = Xtr.shape
    half = n // 2
    Xa, ya = Xtr[:half], Ytr[:half]
    Xb, yb = Xtr[half:], Ytr[half:]
    ya_mu = ya.mean(0, keepdim=True)
    ya_c = ya - ya_mu

    def solve_dual_or_primal(X, yc, alpha):
        # Solve (X^T X + alpha*N*I) w = X^T yc (or dual if N < D)
        N, D = X.shape
        reg = alpha * N
        if N < D:
            K = X @ X.T
            K.diagonal().add_(reg)
            return X.T @ torch.linalg.solve(K, yc)
        A = X.T @ X
        A.diagonal().add_(reg)
        return torch.linalg.solve(A, X.T @ yc)

    best_a, best_mse = alphas[0], float("inf")
    for a in alphas:
        w = solve_dual_or_primal(Xa, ya_c, a)
        mse = float(((Xb @ w + ya_mu - yb) ** 2).mean())
        if mse < best_mse:
            best_mse, best_a = mse, a
    ymu = Ytr.mean(0, keepdim=True)
    w = solve_dual_or_primal(Xtr, Ytr - ymu, best_a)
    pred = (Xte @ w + ymu).cpu().numpy()
    return pred.squeeze(-1) if y_tr.ndim == 1 else pred


def fit_logreg_auc(X_tr, y_tr, X_te, y_te, device="cuda:0"):
    # Fast L2-regularized logistic regression in PyTorch L-BFGS (clean, exact, fast on GPU)
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return float("nan")
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    ytr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(device)

    n = len(Xtr)
    half = n // 2
    Xa, ya = Xtr[:half], ytr[:half]
    Xb, yb = Xtr[half:], ytr[half:].cpu().numpy()

    def solve(X, y, wd):
        w = torch.zeros(X.shape[1], device=device, requires_grad=True)
        b = torch.zeros(1, device=device, requires_grad=True)
        pos_w = ((y == 0).sum().clamp(min=1) / (y == 1).sum().clamp(min=1)).clamp(0.2, 5.0)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            logits = X @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w) + 0.5 * wd * (w @ w)
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach(), b.detach()

    best_wd, best_auc = 1e-2, -1.0
    for wd in (1e-3, 1e-2, 1e-1, 1.0):
        w, b = solve(Xa, ya, wd)
        sc = (Xb @ w + b).cpu().numpy()
        a = roc_auc(yb, sc)
        if a > best_auc:
            best_auc, best_wd = a, wd
    w, b = solve(Xtr, ytr, best_wd)
    scores = (Xte @ w + b).cpu().numpy()
    return roc_auc(y_te, scores)


def fit_multiclass_acc(X_tr, y_tr, X_te, y_te, n_cls, device="cuda:0"):
    if len(X_tr) < 50 or len(X_te) < 50:
        return float("nan"), float("nan")
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    ytr = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(device)
    yte = torch.from_numpy(y_te.astype(np.int64)).to(device)

    n = len(Xtr)
    half = n // 2
    Xa, ya, Xb, yb = Xtr[:half], ytr[:half], Xtr[half:], ytr[half:]

    def solve(X, y, wd):
        w = torch.zeros(X.shape[1], n_cls, device=device, requires_grad=True)
        b = torch.zeros(n_cls, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=40, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(X @ w + b, y) + 0.5 * wd * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach(), b.detach()

    best_wd, best_ce = 1e-2, float("inf")
    for wd in (1e-3, 1e-2, 1e-1, 1.0):
        w, b = solve(Xa, ya, wd)
        ce = float(F.cross_entropy(Xb @ w + b, yb))
        if ce < best_ce:
            best_ce, best_wd = ce, wd
    w, b = solve(Xtr, ytr, best_wd)
    logits = Xte @ w + b
    acc = float((logits.argmax(-1) == yte).float().mean())
    ce = float(F.cross_entropy(logits, yte))
    # Prior entropy baseline
    counts = np.bincount(y_tr, minlength=n_cls).astype(np.float64) + 1e-6
    prior = torch.from_numpy(np.log(counts / counts.sum())).float().to(device)
    prior_ce = float(F.cross_entropy(prior[None].expand(len(yte), -1), yte))
    return acc, prior_ce - ce  # accuracy, nats gained over prior


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2, axis=0) + 1e-9
    return 1.0 - ss_res / ss_tot


def pool_grid(tokens, gh, gw):
    # tokens: (B, gh*gw, D) -> global mean + 2x2 quadrant means (5*D) -> or compactly global + 2x2
    B, _, D = tokens.shape
    g = tokens.view(B, gh, gw, D)
    mh, mw = gh // 2, gw // 2
    q00 = g[:, :mh, :mw].mean((1, 2))
    q01 = g[:, :mh, mw:].mean((1, 2))
    q10 = g[:, mh:, :mw].mean((1, 2))
    q11 = g[:, mh:, mw:].mean((1, 2))
    gm = g.mean((1, 2))
    return gm, torch.cat([q00, q01, q10, q11], dim=-1)


@torch.inference_mode()
def extract_dinov3(bodies, device, batch_size=64):
    dev = torch.device(device)
    model = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m", dtype=torch.float32).to(dev, torch.bfloat16).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    per_body = []
    for bd in bodies:
        fr = bd["frames"]
        T = len(fr)
        cls_l, gm_l, q_l = [], [], []
        for i in range(0, T, batch_size):
            x = torch.from_numpy(fr[i:i + batch_size]).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
            x = ((x - mean) / std).to(torch.bfloat16)
            out = model(pixel_values=x).last_hidden_state.float()
            cls = out[:, 0]
            patches = out[:, 5:]  # 15x20 = 300
            gm, q = pool_grid(patches, 15, 20)
            cls_l.append(cls.cpu().numpy().astype(np.float16))
            gm_l.append(gm.cpu().numpy().astype(np.float16))
            q_l.append(q.cpu().numpy().astype(np.float16))
        per_body.append({
            "cls": np.concatenate(cls_l, 0),
            "gm": np.concatenate(gm_l, 0),
            "quad": np.concatenate(q_l, 0),
        })
    del model
    torch.cuda.empty_cache()
    return per_body


@torch.inference_mode()
def extract_vjepa2(bodies, device, clip_t=8, stride=1, hw=(256, 256), batch_size=16, eval_indices=None):
    dev = torch.device(device)
    model = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.float32).to(dev, torch.bfloat16).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    gh, gw = hw[0] // 16, hw[1] // 16
    ntub = clip_t // 2
    offsets = np.arange(-(clip_t - 1) * stride, 1, stride, dtype=np.int64)  # length clip_t ending at 0
    per_body = []
    for b_idx, bd in enumerate(bodies):
        fr = bd["frames"]
        T = len(fr)
        # Preprocess all frames of this body once to (T, 3, H, W) bf16 on GPU (~150 MB for 1200 frames!)
        pre = torch.empty((T, 3, hw[0], hw[1]), device=dev, dtype=torch.bfloat16)
        for i in range(0, T, 128):
            x = torch.from_numpy(fr[i:i + 128]).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
            x = F.interpolate(x, hw, mode="bilinear", align_corners=False)
            pre[i:i + 128] = ((x - mean) / std).to(torch.bfloat16)

        idxs = eval_indices[b_idx] if eval_indices is not None else np.arange(T)
        D = 1024
        last_m = np.zeros((len(idxs), D), dtype=np.float16)
        mean_m = np.zeros((len(idxs), D), dtype=np.float16)
        diff_m = np.zeros((len(idxs), D), dtype=np.float16)
        quad_m = np.zeros((len(idxs), 4 * D), dtype=np.float16)

        for start in range(0, len(idxs), batch_size):
            batch_t = idxs[start:start + batch_size]
            frame_ids = np.clip(batch_t[:, None] + offsets[None, :], 0, T - 1)
            clips = pre[torch.from_numpy(frame_ids).to(dev)]  # (B, clip_t, 3, H, W)
            out = model(pixel_values_videos=clips, skip_predictor=True).last_hidden_state.float()
            out = out.view(len(batch_t), ntub, gh * gw, D)
            t_last = out[:, -1]
            t_first = out[:, 0]
            lm, q = pool_grid(t_last, gh, gw)
            fm = t_first.mean(1)
            mm = out.mean((1, 2))
            last_m[start:start + len(batch_t)] = lm.cpu().numpy().astype(np.float16)
            mean_m[start:start + len(batch_t)] = mm.cpu().numpy().astype(np.float16)
            diff_m[start:start + len(batch_t)] = (lm - fm).cpu().numpy().astype(np.float16)
            quad_m[start:start + len(batch_t)] = q.cpu().numpy().astype(np.float16)
        del pre
        per_body.append({
            "idx": idxs,
            "last": last_m,
            "mean": mean_m,
            "diff": diff_m,
            "quad": quad_m,
        })
    del model
    torch.cuda.empty_cache()
    return per_body


def angle_diff_deg(a, b):
    d = (a - b + 180.0) % 360.0 - 180.0
    return d


def build_sm64_labels(bodies, idxs_per_body):
    rows = []
    for b, (bd, idxs) in enumerate(zip(bodies, idxs_per_body)):
        T = len(bd["frames"])
        pos = bd["pos"]
        lvl = bd["level"]
        cam_deg = bd["cam_yaw"].astype(np.float64) * (360.0 / 65536.0)
        pad = bd["pad"]
        health = bd["health"].astype(np.float64)
        first = bd["first"]
        action_u32 = bd["action"]

        # Precompute per-tick stick ring & direction
        ux = np.zeros(T, np.float32)
        uy = np.zeros(T, np.float32)
        ring = np.zeros(T, np.int32)
        for t in range(T):
            x, y, r = stick_dir(int(pad[t, 0]))
            ux[t], uy[t], ring[t] = x, y, r

        for t in idxs:
            if t < 15 or t + 6 >= T:
                continue
            if first[t - 8:t + 6].any():
                continue
            l0 = int(lvl[t])
            if l0 not in (9, 16, 6):  # BoB=9, Castle Grounds=16, Inside Castle=6
                continue
            if not (lvl[t - 6:t + 6] == l0).all():
                continue

            # Past 0.5 s [t-5, t] and future 0.5 s [t, t+5]
            dp_past = pos[t] - pos[t - 5]
            dp_fut = pos[t + 5] - pos[t]
            dist_past = float(np.hypot(dp_past[0], dp_past[2]))
            dist_fut = float(np.hypot(dp_fut[0], dp_fut[2]))
            dy_past = float(dp_past[1])
            dyaw = float(angle_diff_deg(cam_deg[t], cam_deg[t - 5]))

            # Project past displacement into camera frame at t-5
            # In SM64, cam_yaw=0 looks along +Z or -Z; cos/sin basis is rotation-invariant up to sign
            rad = np.deg2rad(cam_deg[t - 5])
            fwd = dp_past[0] * np.sin(rad) + dp_past[2] * np.cos(rad)
            lat = dp_past[0] * np.cos(rad) - dp_past[2] * np.sin(rad)

            # Active stick pushing over past 0.5s
            pushing = bool((ring[t - 5:t] >= 1).all())
            # Stick held constant over [t-5, t)
            held_stick = bool((pad[t - 5:t, 0] == pad[t - 5, 0]).all())
            # 9-way stick sector: 0=still, 1..8=compass sectors
            if ring[t - 5] == 0:
                stick_cls = 0
            else:
                ang = (np.arctan2(uy[t - 5], ux[t - 5]) + np.pi) / (2 * np.pi)
                stick_cls = 1 + int(np.floor((ang * 8 + 0.5) % 8))

            # Airborne / water from SM64 action group bits (upper nibble 0x0800=air, 0x3000=water)
            act_grp = int(action_u32[t]) & 0x000001C0
            airborne = int(act_grp == 0x00000080 or abs(dy_past) > 25.0)
            in_water = int(act_grp == 0x000000C0)
            hurt = int(health[t] < health[t - 5] - 100)

            rows.append({
                "body": b, "t": int(t), "level": l0,
                "dist_past": dist_past, "dist_fut": dist_fut,
                "dy_past": dy_past, "dyaw": dyaw,
                "fwd": float(fwd), "lat": float(lat),
                "pushing": pushing, "held_stick": held_stick, "stick_cls": stick_cls,
                "airborne": airborne, "in_water": in_water, "hurt": hurt,
                "pos": pos[t].copy(), "cam_deg": float(cam_deg[t]),
            })
    return rows


def build_doom_labels(bodies, idxs_per_body):
    rows = []
    for b, (bd, idxs) in enumerate(zip(bodies, idxs_per_body)):
        T = len(bd["frames"])
        pos = bd["pos"]
        ang = bd["angle"].astype(np.float64)
        pad = bd["pad"]
        foes = bd["foes"]
        dmg = bd["damage_taken"]
        hits = bd["hits"]
        dead = bd["dead"]
        first = bd["first"]

        ux = np.zeros(T, np.float32)
        uy = np.zeros(T, np.float32)
        ring = np.zeros(T, np.int32)
        for t in range(T):
            x, y, r = stick_dir(int(pad[t, 0]))
            ux[t], uy[t], ring[t] = x, y, r

        for t in idxs:
            if t < 15 or t + 6 >= T:
                continue
            if first[t - 8:t + 6].any() or dead[t - 5:t + 2].any():
                continue
            dp_past = pos[t] - pos[t - 5]
            dp_fut = pos[t + 5] - pos[t]
            dist_past = float(np.hypot(dp_past[0], dp_past[1]))
            dist_fut = float(np.hypot(dp_fut[0], dp_fut[1]))
            dyaw = float(angle_diff_deg(ang[t], ang[t - 5]))
            rad = np.deg2rad(ang[t - 5])
            fwd = dp_past[0] * np.cos(rad) + dp_past[1] * np.sin(rad)
            lat = -dp_past[0] * np.sin(rad) + dp_past[1] * np.cos(rad)

            # Moving command: forward/back stick or strafe button C_LEFT(3)/C_RIGHT(4)
            cmd_move = bool(((np.abs(uy[t - 5:t]) > 0.3) & (ring[t - 5:t] >= 1)).all() or (pad[t - 5:t, 1 + 3] > 0).all() or (pad[t - 5:t, 1 + 4] > 0).all())
            # Held action class (0=still, 1=fwd, 2=back, 3=turnL, 4=turnR, 5=strafeL, 6=strafeR)
            held = bool((pad[t - 5:t] == pad[t - 5]).all())
            if pad[t - 5, 1 + 3] > 0:
                act_cls = 5
            elif pad[t - 5, 1 + 4] > 0:
                act_cls = 6
            elif ring[t - 5] == 0:
                act_cls = 0
            elif abs(uy[t - 5]) >= abs(ux[t - 5]):
                act_cls = 1 if uy[t - 5] > 0 else 2
            else:
                act_cls = 4 if ux[t - 5] > 0 else 3

            rows.append({
                "body": b, "t": int(t),
                "dist_past": dist_past, "dist_fut": dist_fut,
                "dyaw": dyaw, "fwd": float(fwd), "lat": float(lat),
                "cmd_move": cmd_move, "held": held, "act_cls": act_cls,
                "foes": int(foes[t]), "foes_any": int(foes[t] > 0),
                "hurt": int(dmg[t] > dmg[t - 5]),
                "hit_dealt": int(hits[t] > hits[t - 5]),
                "pos": pos[t].copy(), "cam_deg": float(ang[t]),
            })
    return rows


def r845_zero_shot_auc(rows, feats_by_bt, dist_same, dist_far, yaw_turn_min=60.0, yaw_same_max=25.0, max_pairs=8000):
    """Exact R845 test: cosine distance on (far translation, same view) vs (same spot, turned view)."""
    rng = np.random.default_rng(42)
    by_body = {}
    for r in rows:
        by_body.setdefault(r["body"], []).append(r)

    turn_dists, move_dists = [], []
    for b, b_rows in by_body.items():
        if len(b_rows) < 20:
            continue
        pos = np.stack([r["pos"] for r in b_rows])
        yaw = np.array([r["cam_deg"] for r in b_rows])
        vecs = np.stack([feats_by_bt[(b, r["t"])] for r in b_rows]).astype(np.float32)
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)

        # Horizontal distance (SM64 uses x,z; Doom uses x,y -> 3D Euclidean works cleanly for both!)
        diff = pos[:, None, :] - pos[None, :, :]
        dmat = np.linalg.norm(diff, axis=-1)
        ymat = np.abs(angle_diff_deg(yaw[:, None], yaw[None, :]))
        ti, tj = np.where((dmat <= dist_same) & (ymat >= yaw_turn_min))
        mi, mj = np.where((dmat >= dist_far) & (ymat <= yaw_same_max))
        if len(ti) > 0:
            sel = rng.choice(len(ti), min(len(ti), max_pairs // max(1, len(by_body))), replace=False)
            cos_d = 1.0 - np.sum(vecs[ti[sel]] * vecs[tj[sel]], axis=-1)
            turn_dists.append(cos_d)
        if len(mi) > 0:
            sel = rng.choice(len(mi), min(len(mi), max_pairs // max(1, len(by_body))), replace=False)
            cos_d = 1.0 - np.sum(vecs[mi[sel]] * vecs[mj[sel]], axis=-1)
            move_dists.append(cos_d)
    if not turn_dists or not move_dists:
        return float("nan"), 0, 0
    td = np.concatenate(turn_dists)
    md = np.concatenate(move_dists)
    y = np.concatenate([np.zeros(len(td)), np.ones(len(md))])
    s = np.concatenate([td, md])
    # AUC > 0.5 means representation rates true 3D translation as LARGER change than pure camera turn!
    return roc_auc(y, s), int(len(td)), int(len(md))


def eval_feature_set(name, feat_fn, rows, game, device, zero_shot_fn=None):
    # Strictly split train=even bodies, test=odd bodies!
    tr_idx = [i for i, r in enumerate(rows) if r["body"] % 2 == 0]
    te_idx = [i for i, r in enumerate(rows) if r["body"] % 2 == 1]
    X_all = np.stack([feat_fn(r["body"], r["t"]) for r in rows]).astype(np.float32)
    res = {"dim": int(X_all.shape[1]), "n_train": len(tr_idx), "n_test": len(te_idx)}

    def split_mask(cond_fn):
        tr = [i for i in tr_idx if cond_fn(rows[i])]
        te = [i for i in te_idx if cond_fn(rows[i])]
        return tr, te

    if game == "sm64":
        # 1. Blockage (pushing stick: blocked <25 vs moving >100)
        tr, te = split_mask(lambda r: r["pushing"] and ((r["dist_past"] < 25 and r["dist_fut"] < 25) or (r["dist_past"] > 100)))
        y_tr = np.array([1 if rows[i]["dist_past"] < 25 else 0 for i in tr])
        y_te = np.array([1 if rows[i]["dist_past"] < 25 else 0 for i in te])
        res["blockage_all_auc"] = round(fit_logreg_auc(X_all[tr], y_tr, X_all[te], y_te, device), 4)
        res["blockage_all_n"] = [int(y_tr.sum()), int((y_tr == 0).sum()), int(y_te.sum()), int((y_te == 0).sum())]

        # 2. Blockage matched yaw (|dyaw| < 8 deg — kills turning-in-place confounder!)
        tr, te = split_mask(lambda r: r["pushing"] and abs(r["dyaw"]) < 8.0 and ((r["dist_past"] < 25 and r["dist_fut"] < 25) or (r["dist_past"] > 100)))
        y_tr = np.array([1 if rows[i]["dist_past"] < 25 else 0 for i in tr])
        y_te = np.array([1 if rows[i]["dist_past"] < 25 else 0 for i in te])
        res["blockage_matched_yaw_auc"] = round(fit_logreg_auc(X_all[tr], y_tr, X_all[te], y_te, device), 4)

        # 3. Blockage BoB-only (level == 9)
        tr, te = split_mask(lambda r: r["level"] == 9 and r["pushing"] and ((r["dist_past"] < 25 and r["dist_fut"] < 25) or (r["dist_past"] > 100)))
        y_tr = np.array([1 if rows[i]["dist_past"] < 25 else 0 for i in tr])
        y_te = np.array([1 if rows[i]["dist_past"] < 25 else 0 for i in te])
        res["blockage_bob_auc"] = round(fit_logreg_auc(X_all[tr], y_tr, X_all[te], y_te, device), 4)

        # 4. 3D Ego-motion regression (speed, fwd, lat, dz, dyaw)
        Y = np.array([[r["dist_past"], r["fwd"], r["lat"], r["dy_past"], r["dyaw"]] for r in rows], dtype=np.float64)
        pred = fit_ridge(X_all[tr_idx], Y[tr_idx], X_all[te_idx], device=device)
        r2s = r2_score(Y[te_idx], pred)
        res["ego_r2"] = {k: round(float(v), 4) for k, v in zip(("speed", "fwd", "lat", "dz", "dyaw"), r2s)}

        # 5. Airborne & water
        y_air = np.array([r["airborne"] for r in rows])
        res["airborne_auc"] = round(fit_logreg_auc(X_all[tr_idx], y_air[tr_idx], X_all[te_idx], y_air[te_idx], device), 4)
        y_wat = np.array([r["in_water"] for r in rows])
        res["in_water_auc"] = round(fit_logreg_auc(X_all[tr_idx], y_wat[tr_idx], X_all[te_idx], y_wat[te_idx], device), 4)

        # 6. Inverse dynamics (held stick 9-way)
        tr, te = split_mask(lambda r: r["held_stick"])
        y_tr = np.array([rows[i]["stick_cls"] for i in tr])
        y_te = np.array([rows[i]["stick_cls"] for i in te])
        acc, nats = fit_multiclass_acc(X_all[tr], y_tr, X_all[te], y_te, 9, device)
        res["inv_dyn_acc"] = round(acc, 4)
        res["inv_dyn_nats"] = round(nats, 4)

        # 7. R845 zero-shot cosine geometry (held-out bodies only!)
        if zero_shot_fn is not None:
            te_rows = [rows[i] for i in te_idx]
            fmap = {(r["body"], r["t"]): zero_shot_fn(r["body"], r["t"]) for r in te_rows}
            auc_845, nt, nm = r845_zero_shot_auc(te_rows, fmap, dist_same=80.0, dist_far=350.0)
            res["r845_zeroshot_auc"] = round(auc_845, 4)
            res["r845_pairs"] = [nt, nm]
    else:
        # DOOM
        tr, te = split_mask(lambda r: r["cmd_move"] and ((r["dist_past"] < 20 and r["dist_fut"] < 20) or (r["dist_past"] > 80)))
        y_tr = np.array([1 if rows[i]["dist_past"] < 20 else 0 for i in tr])
        y_te = np.array([1 if rows[i]["dist_past"] < 20 else 0 for i in te])
        res["blockage_all_auc"] = round(fit_logreg_auc(X_all[tr], y_tr, X_all[te], y_te, device), 4)
        res["blockage_all_n"] = [int(y_tr.sum()), int((y_tr == 0).sum()), int(y_te.sum()), int((y_te == 0).sum())]

        tr, te = split_mask(lambda r: r["cmd_move"] and abs(r["dyaw"]) < 10.0 and ((r["dist_past"] < 20 and r["dist_fut"] < 20) or (r["dist_past"] > 80)))
        y_tr = np.array([1 if rows[i]["dist_past"] < 20 else 0 for i in tr])
        y_te = np.array([1 if rows[i]["dist_past"] < 20 else 0 for i in te])
        res["blockage_matched_yaw_auc"] = round(fit_logreg_auc(X_all[tr], y_tr, X_all[te], y_te, device), 4)

        Y = np.array([[r["dist_past"], r["fwd"], r["lat"], r["dyaw"]] for r in rows], dtype=np.float64)
        pred = fit_ridge(X_all[tr_idx], Y[tr_idx], X_all[te_idx], device=device)
        r2s = r2_score(Y[te_idx], pred)
        res["ego_r2"] = {k: round(float(v), 4) for k, v in zip(("speed", "fwd", "lat", "dyaw"), r2s)}

        y_foe = np.array([r["foes_any"] for r in rows])
        res["foes_visible_auc"] = round(fit_logreg_auc(X_all[tr_idx], y_foe[tr_idx], X_all[te_idx], y_foe[te_idx], device), 4)
        y_hurt = np.array([r["hurt"] for r in rows])
        res["hurt_auc"] = round(fit_logreg_auc(X_all[tr_idx], y_hurt[tr_idx], X_all[te_idx], y_hurt[te_idx], device), 4)

        tr, te = split_mask(lambda r: r["held"])
        y_tr = np.array([rows[i]["act_cls"] for i in tr])
        y_te = np.array([rows[i]["act_cls"] for i in te])
        acc, nats = fit_multiclass_acc(X_all[tr], y_tr, X_all[te], y_te, 7, device)
        res["inv_dyn_acc"] = round(acc, 4)
        res["inv_dyn_nats"] = round(nats, 4)

        if zero_shot_fn is not None:
            te_rows = [rows[i] for i in te_idx]
            fmap = {(r["body"], r["t"]): zero_shot_fn(r["body"], r["t"]) for r in te_rows}
            auc_845, nt, nm = r845_zero_shot_auc(te_rows, fmap, dist_same=40.0, dist_far=200.0)
            res["r845_zeroshot_auc"] = round(auc_845, 4)
            res["r845_pairs"] = [nt, nm]

    return res


def save_contact_sheet(bodies, rows, game, out_path):
    """Save visual contact sheet of blocked vs free-moving vs pure-turn clips for human/agent inspection."""
    if game == "sm64":
        cats = [
            ("SM64 Blocked (pushing, <25u)", [r for r in rows if r["pushing"] and r["dist_past"] < 25 and r["dist_fut"] < 25 and abs(r["dyaw"]) < 8]),
            ("SM64 Free Travel (>120u)", [r for r in rows if r["pushing"] and r["dist_past"] > 120 and abs(r["dyaw"]) < 8]),
            ("SM64 Pure Cam Turn (|dyaw|>30)", [r for r in rows if r["dist_past"] < 25 and abs(r["dyaw"]) > 30]),
            ("SM64 BoB Course", [r for r in rows if r["level"] == 9]),
        ]
    else:
        cats = [
            ("Doom Blocked (<20u)", [r for r in rows if r["cmd_move"] and r["dist_past"] < 20 and r["dist_fut"] < 20 and abs(r["dyaw"]) < 10]),
            ("Doom Free Travel (>90u)", [r for r in rows if r["cmd_move"] and r["dist_past"] > 90 and abs(r["dyaw"]) < 10]),
            ("Doom Pure Turn (|dyaw|>35)", [r for r in rows if r["dist_past"] < 20 and abs(r["dyaw"]) > 35]),
            ("Doom Foes Visible", [r for r in rows if r["foes_any"] == 1]),
        ]
    W, H = 160, 120
    pad_top = 22
    cols = 4  # 4 frames from a clip: t-6, t-4, t-2, t
    img = Image.new("RGB", (cols * W, len(cats) * (H + pad_top)), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    for row_i, (title, cand) in enumerate(cats):
        y0 = row_i * (H + pad_top)
        if not cand:
            draw.text((6, y0 + 4), f"{title} [NONE]", fill=(255, 100, 100))
            continue
        r = cand[len(cand) // 2]
        draw.text((6, y0 + 4), f"{title} | b={r['body']} t={r['t']} d={r['dist_past']:.0f} dyaw={r['dyaw']:.0f}", fill=(240, 240, 240))
        fr = bodies[r["body"]]["frames"]
        for c_i, dt in enumerate((-6, -4, -2, 0)):
            f = Image.fromarray(fr[max(0, r["t"] + dt)]).resize((W, H))
            img.paste(f, (c_i * W, y0 + pad_top))
    img.save(out_path)


def run_game(game, data_dir, out_dir, device, stride_eval=2):
    print(f"\n================ {game.upper()} ================", flush=True)
    paths = sorted((Path(data_dir) / game).glob("body_*.npz"))
    bodies = [decode_body(p) for p in paths]
    print(f"Loaded {len(bodies)} bodies, {len(bodies[0]['frames'])} ticks each", flush=True)

    # Evaluate every stride_eval ticks (gives ~5 Hz dense coverage = 4,500–9,000 samples)
    idxs_per_body = [np.arange(16, len(bd["frames"]) - 6, stride_eval, dtype=np.int64) for bd in bodies]
    rows = build_sm64_labels(bodies, idxs_per_body) if game == "sm64" else build_doom_labels(bodies, idxs_per_body)
    print(f"Valid labeled rows: {len(rows)} (train even={sum(r['body']%2==0 for r in rows)}, test odd={sum(r['body']%2==1 for r in rows)})", flush=True)
    save_contact_sheet(bodies, rows, game, Path(out_dir) / f"contact_{game}.jpg")

    t0 = time.time()
    print("Extracting DINOv3...", flush=True)
    dino = extract_dinov3(bodies, device)
    print(f"  DINOv3 done in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    print("Extracting V-JEPA 2 T=4 (0.4s)...", flush=True)
    vj4 = extract_vjepa2(bodies, device, clip_t=4, stride=1, hw=(256, 256), batch_size=32, eval_indices=idxs_per_body)
    print(f"  V-JEPA2 T=4 done in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    print("Extracting V-JEPA 2 T=8 (0.8s)...", flush=True)
    vj8 = extract_vjepa2(bodies, device, clip_t=8, stride=1, hw=(256, 256), batch_size=16, eval_indices=idxs_per_body)
    print(f"  V-JEPA2 T=8 done in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    print("Extracting V-JEPA 2 T=8 stride=2 (1.4s)...", flush=True)
    vj8s2 = extract_vjepa2(bodies, device, clip_t=8, stride=2, hw=(256, 256), batch_size=16, eval_indices=idxs_per_body)
    print(f"  V-JEPA2 T=8 s2 done in {time.time()-t0:.1f}s", flush=True)

    # Index map from (body, t) -> position in idxs_per_body[body]
    pos_map = [{int(t): i for i, t in enumerate(idxs)} for idxs in idxs_per_body]

    def f_dino1(b, t):
        return np.concatenate([dino[b]["cls"][t], dino[b]["gm"][t], dino[b]["quad"][t]]).astype(np.float32)

    def f_dino_multi(b, t):
        g0 = dino[b]["gm"][t].astype(np.float32)
        c0 = dino[b]["cls"][t].astype(np.float32)
        d1 = g0 - dino[b]["gm"][t - 2].astype(np.float32)
        d3 = g0 - dino[b]["gm"][t - 5].astype(np.float32)
        d6 = g0 - dino[b]["gm"][t - 7].astype(np.float32)
        dq = dino[b]["quad"][t].astype(np.float32) - dino[b]["quad"][t - 5].astype(np.float32)
        return np.concatenate([c0, g0, d1, d3, d6, dq])

    def make_vj_fn(vj):
        def fn(b, t):
            i = pos_map[b][t]
            return np.concatenate([vj[b]["last"][i], vj[b]["mean"][i], vj[b]["diff"][i], vj[b]["quad"][i]]).astype(np.float32)
        return fn

    def f_vj8_plus_dino(b, t):
        i = pos_map[b][t]
        return np.concatenate([vj8[b]["last"][i], vj8[b]["mean"][i], vj8[b]["diff"][i], dino[b]["gm"][t], dino[b]["gm"][t] - dino[b]["gm"][t - 5]]).astype(np.float32)

    configs = [
        ("dinov3_1f", f_dino1, lambda b, t: dino[b]["gm"][t]),
        ("dinov3_multi", f_dino_multi, lambda b, t: np.concatenate([dino[b]["gm"][t], dino[b]["gm"][t - 5]])),
        ("vjepa2_T4", make_vj_fn(vj4), lambda b, t: vj4[b]["mean"][pos_map[b][t]]),
        ("vjepa2_T8", make_vj_fn(vj8), lambda b, t: vj8[b]["mean"][pos_map[b][t]]),
        ("vjepa2_T8_s2", make_vj_fn(vj8s2), lambda b, t: vj8s2[b]["mean"][pos_map[b][t]]),
        ("vjepa2_T8_plus_dinov3", f_vj8_plus_dino, lambda b, t: vj8[b]["mean"][pos_map[b][t]]),
    ]
    out = {}
    for cname, ffn, zsfn in configs:
        r = eval_feature_set(cname, ffn, rows, game, device, zero_shot_fn=zsfn)
        out[cname] = r
        print(f"  [{cname:22s}] {json.dumps(r)}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="runs/lab/H1-backbone/20261201/data")
    p.add_argument("--out", default="runs/lab/H1-backbone/20261201")
    p.add_argument("--games", default="sm64,doom")
    p.add_argument("--device", default="cuda:2")
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    res = {}
    for g in args.games.split(","):
        res[g] = run_game(g, args.data, args.out, args.device)
    (Path(args.out) / "probes.json").write_text(json.dumps(res, indent=2))
    print("\nSaved probes to", Path(args.out) / "probes.json")


if __name__ == "__main__":
    main()
