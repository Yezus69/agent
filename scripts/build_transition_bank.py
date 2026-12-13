"""Discover, train, and adversarially falsify pure-pixel (H1/H6) learned temporal transitions (transition_bank_v1).

Key differences from v1 stationary state bank (outcome_bank_v1):
1. Fine 5x6 spatial DINOv3 grid (30 cells, mild top-26/30 trim = 13% HUD tolerance vs 25% in v1 -> eliminates
   lower-courtyard vs upper-plateau & spawn vs bridge mixing!) + 5x6 Depth-Anything-V2 geometry.
2. Learned Before->After TransitionVerifierNet(z_pre, z_post) trained strictly on training rollouts
   (pilot1, train01..03, G7/G11 archives) + training split of live adversarial challenges:
   - Live passive-idle + camera-sweep challenge (train split: half of launches; held-out split: other half!)
   - Live jump/action-in-place challenge (zero horizontal stick, random A/B/Z + camera; half train, half held-out!)
   - Real-play adversarial negatives: stationary pairs, time-reversed pairs (B->A), wall-facing/low-openness
     pairs, and pit/trench-fall arrivals!
3. Evaluates strictly HELD-OUT on:
   - valid01 + valid02 (48 launches),
   - isolate0 (108 single-probe launches -> reports EXACT index-3 coverage, control-arm 100t rate + Wilson 95% CI!),
   - HELD-OUT halves of camera_challenge & inplace_challenge (never seen during training!),
   - Held-out time-reversed trajectories, wall-facing frames, and trench-fall transitions!
4. Renders side-by-side BEFORE (t=3) -> AFTER (t_hit) visual contact sheets on isolate0 so every transition
   is verified visually with zero hidden mixing!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.transition_bank import (
    NUM_CELLS,
    FineVisualEncoder,
    TransitionBank,
    TransitionVerifierNet,
    center_norm_fine,
    fine_spatial_depth_sim,
)

R0_SHA256 = "eb1b96adec04423cba9574c39b3e0853e9733b8bbfbe035e6cb7748f8edf00fa"


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _load_c1_fine(folder: Path, encoder: FineVisualEncoder, r0_sha: str, batch_size: int = 128) -> list[dict]:
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    tr = np.load(folder / "transitions.npz")
    ready = np.asarray(tr["ready"], dtype=bool)
    ev = np.load(folder / "events.npy") if (folder / "events.npy").exists() else None
    cfg = json.loads((folder / "config.json").read_text())
    is_r0 = cfg.get("sha256", "") == r0_sha
    t_plus, n = rgb.shape[:2]

    t_starts = [int(np.where(ready[:, b])[0][0]) if ready[:, b].any() else t_plus for b in range(n)]
    slices, fr_list = [], []
    for b in range(n):
        t0 = t_starts[b]
        if t0 >= t_plus:
            slices.append((0, 0, 0))
            continue
        k0 = max(0, t0 - 3)
        arr = np.array(rgb[k0:t_plus, b], copy=True)
        fr_list.append(arr)
        slices.append((k0, t0, len(arr)))

    flat = np.concatenate(fr_list, axis=0)
    enc = encoder.encode_frames(flat, batch_size=batch_size)
    bodies = []
    off = 0
    for b in range(n):
        k0, t0, L = slices[b]
        if L == 0:
            continue
        sl = slice(off, off + L)
        off += L
        # Pure-pixel depth openness proxy scaled cleanly by sqrt(30) since enc["depth"] is L2-normalized over 30 cells!
        d56 = enc["depth"][sl].view(L, 5, 6) * math.sqrt(NUM_CELLS)
        openness = (d56[:, 3:, :].mean(dim=(1, 2)) - d56[:, :2, :].mean(dim=(1, 2))).numpy()
        bodies.append(
            {
                "source": folder.name,
                "body": b,
                "launch_id": f"{folder.name}_b{b:02d}",
                "is_r0": is_r0,
                "k0": k0,
                "t_onset": t0,
                "length": L,
                "grid_raw": enc["grid"][sl],       # [L, 30, 768] f16
                "depth": enc["depth"][sl],         # [L, 30] f32
                "fade": enc["fade"][sl].numpy(),   # [L] bool
                "occl": enc["occl"][sl].numpy(),   # [L] bool
                "openness": openness,              # [L] f32 (low/negative -> close wall/enclosed!)
                "hurt": ev[k0 : t_plus - 1, b, 3] if ev is not None else np.zeros(L - 1, dtype=np.float32),
                "rgb_path": str(folder / "rgb.npy"),
            }
        )
    return bodies


def _load_probe_fine(folder: Path, encoder: FineVisualEncoder, batch_size: int = 128) -> dict:
    """Load a 104xN single-probe folder (camera_challenge, inplace_challenge, isolate0 batch)."""
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    tr = np.load(folder / "transitions.npz")
    t_plus, n, h, w, c = rgb.shape
    flat = np.array(rgb, copy=True).reshape(t_plus * n, h, w, c)
    enc = encoder.encode_frames(flat, batch_size=batch_size)
    d56 = enc["depth"].view(t_plus, n, 5, 6) * math.sqrt(NUM_CELLS)
    openness = (d56[:, :, 3:, :].mean(dim=(2, 3)) - d56[:, :, :2, :].mean(dim=(2, 3))).numpy()
    return {
        "name": folder.name,
        "rgb_path": str(folder / "rgb.npy"),
        "t_plus": t_plus,
        "n": n,
        "grid_raw": enc["grid"].view(t_plus, n, NUM_CELLS, -1),
        "depth": enc["depth"].view(t_plus, n, NUM_CELLS),
        "fade": enc["fade"].view(t_plus, n).numpy(),
        "occl": enc["occl"].view(t_plus, n).numpy(),
        "openness": openness,
        "action": np.asarray(tr["action"], dtype=np.int64) if "action" in tr.files else np.zeros(n, dtype=np.int64),
        "is_camera_arm": np.asarray(tr["is_camera_arm"], dtype=bool) if "is_camera_arm" in tr.files else np.zeros(n, dtype=bool),
    }


def _load_archive_fine(clip_paths: list[tuple[str, Path]], encoder: FineVisualEncoder, batch_size: int = 128) -> list[dict]:
    out = []
    for tag, path in clip_paths:
        if not path.exists():
            continue
        arr = np.load(path, mmap_mode="r")
        t_len, n = arr.shape[:2]
        ks = list(range(max(0, t_len // 2), t_len, 4))
        frames = np.array(arr[ks], copy=True).reshape(-1, 240, 320, 3)
        enc = encoder.encode_frames(frames, batch_size=batch_size)
        d56 = enc["depth"].view(-1, 5, 6) * math.sqrt(NUM_CELLS)
        openness = (d56[:, 3:, :].mean(dim=(1, 2)) - d56[:, :2, :].mean(dim=(1, 2))).numpy()
        for bi in range(n):
            idx = np.arange(len(ks)) * n + bi
            out.append(
                {
                    "launch_id": f"arch_{tag}_b{bi:02d}",
                    "tag": tag,
                    "path": str(path),
                    "body": bi,
                    "ks": ks,
                    "grid_raw": enc["grid"][idx],
                    "depth": enc["depth"][idx],
                    "fade": enc["fade"][idx].numpy(),
                    "occl": enc["occl"][idx].numpy(),
                    "openness": openness[idx],
                }
            )
    return out


def _discover_fine_places(
    bodies: list[dict],
    archives: list[dict],
    cell_mean: torch.Tensor,
    device: torch.device,
    joint_norm: bool = True,
    dedup_sim: float = 0.68,
    settle_sim: float = 0.68,
    neighbor_sim: float = 0.48,
    cover_sim: float = 0.45,
    min_launches: int = 6,
    max_places: int = 24,
    num_protos: int = 6,
) -> tuple[list[dict], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discover visually tight landmark-weighted 5x6 cross-launch places strictly from training rollouts + archives."""
    cm = cell_mean.to(device)
    kf_g, kf_d, kf_l, kf_meta = [], [], [], []
    for binfo in bodies:
        g = center_norm_fine(binfo["grid_raw"].to(device), cm, joint_norm=joint_norm)
        d = binfo["depth"].to(device)
        fade, occl = binfo["fade"], binfo["occl"]
        L = binfo["length"]
        t_rel = binfo["t_onset"] - binfo["k0"]
        kept_g, kept_d = [], []
        for i in range(max(2, t_rel), L, 2):
            if fade[i] or fade[i - 1] or fade[i - 2] or occl[i]:
                continue
            s1 = float(fine_spatial_depth_sim(g[i : i + 1], d[i : i + 1], g[i - 1 : i], d[i - 1 : i], joint_norm=joint_norm).item())
            if s1 < settle_sim:
                continue
            if kept_g:
                pg = torch.stack(kept_g, dim=0)
                pd = torch.stack(kept_d, dim=0)
                if float(fine_spatial_depth_sim(g[i : i + 1], d[i : i + 1], pg, pd, joint_norm=joint_norm).max().item()) >= dedup_sim:
                    continue
            kept_g.append(g[i])
            kept_d.append(d[i])
            kf_g.append(g[i].cpu().to(torch.float16))
            kf_d.append(binfo["depth"][i])
            kf_l.append(binfo["launch_id"])
            kf_meta.append(
                {
                    "kind": "c1",
                    "source": binfo["source"],
                    "rgb_path": binfo["rgb_path"],
                    "body": binfo["body"],
                    "k": int(binfo["k0"] + i),
                    "is_r0": binfo["is_r0"],
                    "openness": float(binfo["openness"][i]),
                }
            )

    for ainfo in archives:
        g = center_norm_fine(ainfo["grid_raw"].to(device), cm, joint_norm=joint_norm)
        d = ainfo["depth"].to(device)
        fade, occl = ainfo["fade"], ainfo["occl"]
        kept_g, kept_d = [], []
        for idx in range(len(ainfo["ks"])):
            if fade[idx] or occl[idx]:
                continue
            if kept_g:
                pg = torch.stack(kept_g, dim=0)
                pd = torch.stack(kept_d, dim=0)
                if float(fine_spatial_depth_sim(g[idx : idx + 1], d[idx : idx + 1], pg, pd, joint_norm=joint_norm).max().item()) >= dedup_sim:
                    continue
            kept_g.append(g[idx])
            kept_d.append(d[idx])
            kf_g.append(g[idx].cpu().to(torch.float16))
            kf_d.append(ainfo["depth"][idx])
            kf_l.append(ainfo["launch_id"])
            kf_meta.append(
                {
                    "kind": "archive",
                    "source": ainfo["tag"],
                    "rgb_path": ainfo["path"],
                    "body": ainfo["body"],
                    "k": int(ainfo["ks"][idx]),
                    "is_r0": False,
                    "openness": float(ainfo["openness"][idx]),
                }
            )

    grid = torch.stack(kf_g, dim=0).to(device)
    depth = torch.stack(kf_d, dim=0).to(device)
    K = len(grid)
    sim = torch.empty((K, K), dtype=torch.float32, device=device)
    for i in range(0, K, 256):
        sim[i : i + 256] = fine_spatial_depth_sim(grid[i : i + 256], depth[i : i + 256], grid, depth, joint_norm=joint_norm)
    sim_np = sim.cpu().numpy()
    tri = sim_np[np.triu_indices(K, k=1)]
    print(f"[trans_bank] joint-norm 5x6 sim quantiles (p50/90/95/98/99): {[round(float(x), 3) for x in np.percentile(tri, [50, 90, 95, 98, 99])]} (K={K})", flush=True)

    launches = np.array(kf_l)
    is_r0 = np.array([m["is_r0"] for m in kf_meta], dtype=bool)
    is_c1 = np.array([m["kind"] == "c1" for m in kf_meta], dtype=bool)
    avail = np.ones(K, dtype=bool)
    clusters = []
    for _ in range(max_places):
        a_idx = np.flatnonzero(avail)
        if len(a_idx) < min_launches:
            break
        nb = sim_np[a_idx][:, a_idx] >= neighbor_sim
        best_i, best_c = -1, 0
        for r, ki in enumerate(a_idx):
            nbrs = a_idx[nb[r]]
            c1_l = len(set(launches[nbrs[is_c1[nbrs]]]))
            r0_l = len(set(launches[nbrs[is_r0[nbrs]]]))
            tot_l = len(set(launches[nbrs]))
            sc = tot_l if (c1_l >= 4 and r0_l >= 2) else 0
            if sc > best_c:
                best_c, best_i = sc, int(ki)
        if best_i < 0 or best_c < min_launches:
            break
        members = a_idx[sim_np[best_i, a_idx] >= neighbor_sim]
        sel = [best_i]
        used = {launches[best_i]}
        for _ in range(num_protos - 1):
            cand = [m for m in members if launches[m] not in used]
            if not cand:
                break
            mm = sim_np[cand][:, members].mean(axis=1)
            sm = sim_np[cand][:, sel].max(axis=1)
            pick = cand[int(np.argmax(mm - 0.25 * np.maximum(0.0, sm - 0.78)))]
            sel.append(int(pick))
            used.add(launches[pick])
        avail[sim_np[:, sel].max(axis=1) >= cover_sim] = False
        clusters.append(
            {
                "proto_indices": sel,
                "proto_launches": [str(launches[i]) for i in sel],
                "proto_meta": [kf_meta[i] for i in sel],
                "distinct_launches": int(best_c),
                "mean_openness": round(float(np.mean([kf_meta[i]["openness"] for i in sel])), 3),
            }
        )

    V = len(clusters)
    M = num_protos
    p_grid = torch.zeros((V, M, NUM_CELLS, 768), dtype=torch.float16)
    p_depth = torch.zeros((V, M, NUM_CELLS), dtype=torch.float32)
    p_valid = torch.zeros((V, M), dtype=torch.bool)
    for vi, cl in enumerate(clusters):
        for mi, idx in enumerate(cl["proto_indices"]):
            p_grid[vi, mi] = kf_g[idx]
            p_depth[vi, mi] = kf_d[idx]
            p_valid[vi, mi] = True
    return clusters, p_grid, p_depth, p_valid


def _fit_svd_basis(bodies: list[dict], cell_mean: torch.Tensor, z_dim: int = 96, device: torch.device = torch.device("cuda:0"), joint_norm: bool = True) -> torch.Tensor:
    """Fit compact PCA/SVD basis strictly on non-fade training frames (memory-lean subsample of 4000 frames)."""
    rng = np.random.default_rng(123)
    cm = cell_mean.to(device)
    vecs = []
    for binfo in bodies:
        ok = np.flatnonzero((~binfo["fade"]) & (~binfo["occl"]))
        if not len(ok):
            continue
        pick = rng.choice(ok, size=min(45, len(ok)), replace=False)
        g = center_norm_fine(binfo["grid_raw"][pick].to(device), cm, joint_norm=joint_norm)
        d = binfo["depth"][pick].to(device)
        flat = torch.cat([g.flatten(1) * (1.0 / math.sqrt(NUM_CELLS)), d * 0.35], dim=-1)
        vecs.append(flat.cpu())
    X = torch.cat(vecs, dim=0).to(device)  # [~4000, 23070]
    X = X - X.mean(dim=0, keepdim=True)
    _, _, V = torch.svd_lowrank(X, q=z_dim, niter=4)
    return V[:, :z_dim].cpu().float()  # [23070, z_dim]


def _score_fine_places_bodies(
    bodies: list[dict],
    p_grid: torch.Tensor,
    p_depth: torch.Tensor,
    p_valid: torch.Tensor,
    proto_launches: list[list[str]] | None,
    cell_mean: torch.Tensor,
    basis: torch.Tensor,
    device: torch.device,
    joint_norm: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    V, M = p_grid.shape[:2]
    pg = p_grid.view(V * M, NUM_CELLS, -1).to(device)
    pd = p_depth.view(V * M, -1).to(device)
    pv_base = p_valid.to(device)
    cm = cell_mean.to(device)
    bs = basis.to(device)
    k_use = min(2, M)

    scores_list, z_list = [], []
    for binfo in bodies:
        pv = pv_base.clone()
        if proto_launches is not None:
            lid = binfo["launch_id"]
            for vi in range(V):
                for mi, pl in enumerate(proto_launches[vi]):
                    if pl == lid:
                        pv[vi, mi] = False
        vc = pv.sum(dim=-1).clamp(min=1, max=k_use).float()
        tm = torch.arange(k_use, device=device).view(1, 1, k_use) < vc.view(1, V, 1)

        qg = center_norm_fine(binfo["grid_raw"].to(device), cm, joint_norm=joint_norm)
        qd = binfo["depth"].to(device)
        L = len(qg)
        sc = np.empty((L, V), dtype=np.float32)
        zs = np.empty((L, bs.shape[1]), dtype=np.float32)
        for i in range(0, L, 512):
            sim = fine_spatial_depth_sim(qg[i : i + 512], qd[i : i + 512], pg, pd, joint_norm=joint_norm).view(-1, V, M)
            sim = sim.masked_fill(~pv.unsqueeze(0), -2.0)
            tv = torch.topk(sim, k=k_use, dim=-1).values
            sc[i : i + 512] = ((tv * tm).sum(dim=-1) / vc.view(1, V)).cpu().numpy()
            flat = torch.cat([qg[i : i + 512].flatten(1) * (1.0 / math.sqrt(NUM_CELLS)), qd[i : i + 512] * 0.35], dim=-1)
            zs[i : i + 512] = F.normalize(flat @ bs, dim=-1).cpu().numpy()
        scores_list.append(sc)
        z_list.append(zs)
    return scores_list, z_list


def _score_fine_places_probe(
    probe: dict,
    p_grid: torch.Tensor,
    p_depth: torch.Tensor,
    p_valid: torch.Tensor,
    cell_mean: torch.Tensor,
    basis: torch.Tensor,
    device: torch.device,
    joint_norm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    V, M = p_grid.shape[:2]
    pg = p_grid.view(V * M, NUM_CELLS, -1).to(device)
    pd = p_depth.view(V * M, -1).to(device)
    pv = p_valid.to(device)
    cm = cell_mean.to(device)
    bs = basis.to(device)
    k_use = min(2, M)
    vc = pv.sum(dim=-1).clamp(min=1, max=k_use).float()
    tm = torch.arange(k_use, device=device).view(1, 1, k_use) < vc.view(1, V, 1)

    t_plus, n = probe["t_plus"], probe["n"]
    qg_all = center_norm_fine(probe["grid_raw"].view(t_plus * n, NUM_CELLS, -1).to(device), cm, joint_norm=joint_norm)
    qd_all = probe["depth"].view(t_plus * n, NUM_CELLS).to(device)
    sc = np.empty((t_plus * n, V), dtype=np.float32)
    zs = np.empty((t_plus * n, bs.shape[1]), dtype=np.float32)
    for i in range(0, t_plus * n, 512):
        sim = fine_spatial_depth_sim(qg_all[i : i + 512], qd_all[i : i + 512], pg, pd, joint_norm=joint_norm).view(-1, V, M)
        sim = sim.masked_fill(~pv.unsqueeze(0), -2.0)
        tv = torch.topk(sim, k=k_use, dim=-1).values
        sc[i : i + 512] = ((tv * tm).sum(dim=-1) / vc.view(1, V)).cpu().numpy()
        flat = torch.cat([qg_all[i : i + 512].flatten(1) * (1.0 / math.sqrt(NUM_CELLS)), qd_all[i : i + 512] * 0.35], dim=-1)
        zs[i : i + 512] = F.normalize(flat @ bs, dim=-1).cpu().numpy()
    return sc.reshape(t_plus, n, V), zs.reshape(t_plus, n, bs.shape[1])


def _causal_hits_1d(sc: np.ndarray, bad: np.ndarray, tau: float, hold: int = 3) -> np.ndarray:
    raw = (sc >= tau) & (~bad)
    out = np.zeros(len(raw), dtype=bool)
    r = 0
    for t in range(len(raw)):
        r = min(r + 1, hold) if raw[t] else 0
        out[t] = r >= hold
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-dir", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212"))
    ap.add_argument("--out", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212/transition_bank_v1"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--train-folders", nargs="+", default=["pilot1", "train01", "train02", "train03"])
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    encoder = FineVisualEncoder(device=device)

    # 1. Encode ONLY training rollouts (pilot1, train01..03)
    train_bodies = []
    for name in args.train_folders:
        print(f"[trans_bank] encoding train folder {name}...", flush=True)
        train_bodies.extend(_load_c1_fine(args.c1_dir / name, encoder, R0_SHA256))

    # Mean-center 5x6 spatial cells strictly on non-fade training frames
    msum = torch.zeros((NUM_CELLS, 768), dtype=torch.float64)
    mcnt = 0
    for b in train_bodies:
        ok = (~b["fade"]) & (~b["occl"])
        if ok.any():
            msum += b["grid_raw"][ok].double().sum(dim=0)
            mcnt += int(ok.sum())
    cell_mean = (msum / max(1, mcnt)).float()
    basis = _fit_svd_basis(train_bodies, cell_mean, z_dim=96, device=device)

    # 2. Load live adversarial challenges (split strictly 50% train / 50% HELD-OUT by launch!)
    cam_probe = _load_probe_fine(args.c1_dir / "camera_challenge", encoder)
    inp_path = args.c1_dir / "inplace_challenge"
    inp_probe = _load_probe_fine(inp_path, encoder) if (inp_path / "rgb.npy").exists() else None
    print(f"[trans_bank] loaded camera_challenge (N={cam_probe['n']}) and inplace_challenge (N={inp_probe['n'] if inp_probe else 0})", flush=True)

    # 2b. Load strictly-training G7/G11 archive clips (per Astra [0089], ZERO exam!)
    root_lab = Path("/home/yezus/agent/runs/lab")
    arch_specs = [
        (f"g7_leg{i:03d}", root_lab / f"G7-practice/20261212/survey/cycle000/leg{i:03d}/next/clips.npy")
        for i in range(6)
    ] + [
        ("g11_joined", root_lab / "G11-hypotheses/20261212/joined/verify/clips.npy"),
        ("g11_site1", root_lab / "G11-hypotheses/20261212/sites/leg001/next/clips.npy"),
        ("g11_site2", root_lab / "G11-hypotheses/20261212/sites/leg002/next/clips.npy"),
        ("g11_site3", root_lab / "G11-hypotheses/20261212/sites/leg003/next/clips.npy"),
        ("g11_adv0", root_lab / "G11-hypotheses/20261212/advance/leg000/next/clips.npy"),
    ]
    archives = _load_archive_fine(arch_specs, encoder)

    # 3. Discover fine landmark-weighted 5x6 cross-launch places strictly on training launches + archives
    places, p_grid, p_depth, p_valid = _discover_fine_places(train_bodies, archives, cell_mean, device=device, joint_norm=True)
    V = len(places)
    p_launches = [c["proto_launches"] for c in places]
    print(f"[trans_bank] discovered {V} fine landmark-weighted 5x6 places ({time.time()-t0:.1f}s)", flush=True)

    # LOLO scores & z descriptors on training bodies
    tr_sc, tr_z = _score_fine_places_bodies(train_bodies, p_grid, p_depth, p_valid, p_launches, cell_mean, basis, device, joint_norm=True)
    cam_sc, cam_z = _score_fine_places_probe(cam_probe, p_grid, p_depth, p_valid, cell_mean, basis, device, joint_norm=True)
    inp_sc, inp_z = (_score_fine_places_probe(inp_probe, p_grid, p_depth, p_valid, cell_mean, basis, device, joint_norm=True) if inp_probe else (None, None))

    # Split camera_challenge & inplace_challenge 50/50 by launch (even indices = train neg, odd indices = STRICTLY HELD-OUT!)
    cam_tr_b = np.arange(0, cam_probe["n"], 2)
    cam_ho_b = np.arange(1, cam_probe["n"], 2)
    inp_tr_b = np.arange(0, inp_probe["n"], 2) if inp_probe else np.array([], dtype=int)
    inp_ho_b = np.arange(1, inp_probe["n"], 2) if inp_probe else np.array([], dtype=int)

    # Calibrate tight per-place threshold tau_v in 5x6 centered scale (p99=0.518!) using ONLY train launches + train split of camera/inplace!
    place_taus = np.full(V, 0.50, dtype=np.float32)
    for vi in range(V):
        for cand in [0.46, 0.48, 0.50, 0.52, 0.55, 0.58, 0.62]:
            # Check train-split camera_challenge post-coast flips
            flips = 0
            for b in cam_tr_b:
                hb = _causal_hits_1d(cam_sc[:, b, vi], cam_probe["fade"][:, b] | cam_probe["occl"][:, b], cand, 3)
                if not hb[3:13].any() and hb[13:].any():
                    flips += 1
            if inp_probe is not None:
                for b in inp_tr_b:
                    hb = _causal_hits_1d(inp_sc[:, b, vi], inp_probe["fade"][:, b] | inp_probe["occl"][:, b], cand, 3)
                    if not hb[3:13].any() and hb[13:].any():
                        flips += 1
            tot_f = sum(len(s) for s in tr_sc)
            hit_f = sum(int(_causal_hits_1d(s[:, vi], b["fade"] | b["occl"], cand, 3).sum()) for b, s in zip(train_bodies, tr_sc))
            place_taus[vi] = cand
            if flips == 0 and (hit_f / max(1, tot_f)) <= 0.08:
                break

    # Compute place-to-place prototype similarity [V, V]
    pg_mean = F.normalize(p_grid.float().mean(dim=1), dim=-1).to(device)
    pd_mean = F.normalize(p_depth.float().mean(dim=1), dim=-1).to(device)
    p_sim = fine_spatial_depth_sim(pg_mean, pd_mean, pg_mean, pd_mean, joint_norm=True).cpu().numpy()

    # 4. Discover genuine directed transition destinations B_k (real visible before->after change * -> B_k)
    #    PLUS specific directed pairs (A -> B) where sim(A, B) < 0.35 and forward launches >= 5!
    #    For every fine place v, count training launches with genuine arrival (started visually far z_cos < 0.45 -> arrived at v within 100t!)
    tr_place_hits = []
    for binfo, sc in zip(train_bodies, tr_sc):
        bad = binfo["fade"] | binfo["occl"]
        h = np.stack([_causal_hits_1d(sc[:, vi], bad, float(place_taus[vi]), 3) for vi in range(V)], axis=-1)
        tr_place_hits.append(h)

    # Filter out wall/pit places (low depth openness < +0.85 or high pre-arrival hurt > 0.12) from primary transitions,
    # keeping ALL genuine open/navigable destinations that have real cross-launch before->after transitions!
    dest_candidates = []
    for vi in range(V):
        l_arr = set()
        r0_arr = set()
        hurts = []
        pos_pairs = []  # (z_pre, z_post, s_pre, s_post, launch_id)
        for binfo, sc, zs, h in zip(train_bodies, tr_sc, tr_z, tr_place_hits):
            hv = h[:, vi]
            L = len(hv)
            t0_b = binfo["t_onset"] - binfo["k0"]
            hit_ts = np.flatnonzero(hv[t0_b:]) + t0_b
            if not len(hit_ts):
                continue
            # Find genuine arrivals where an earlier frame t_pre in [t_hit-95, t_hit-8] was visually distant (cos < 0.48) and NOT in place vi!
            found_l = False
            for th in hit_ts[::4]:
                # Exclude post-hurt knockback arrivals from positive transitions!
                if binfo["hurt"][max(0, th - 15) : min(len(binfo["hurt"]), th + 1)].sum() > 0:
                    continue
                for dt in (16, 40, 72):
                    tp = th - dt
                    if tp < max(0, t0_b - 3):
                        continue
                    if binfo["fade"][tp] or binfo["occl"][tp] or hv[tp] or sc[tp, vi] >= place_taus[vi] - 0.08:
                        continue
                    z_cos = float(np.dot(zs[tp], zs[th]))
                    if z_cos < 0.48:
                        pos_pairs.append((zs[tp], zs[th], sc[tp], sc[th], binfo["launch_id"]))
                        found_l = True
            if found_l:
                l_arr.add(binfo["launch_id"])
                if binfo["is_r0"]:
                    r0_arr.add(binfo["launch_id"])
                f_h = int(hit_ts[0])
                hs = binfo["hurt"][max(0, f_h - 15) : min(len(binfo["hurt"]), f_h)]
                hurts.append(1.0 if (len(hs) and hs.sum() > 0) else 0.0)

        mean_hurt = float(np.mean(hurts)) if hurts else 0.0
        open_v = places[vi]["mean_openness"]
        # Exclude wall-facing/enclosed pit traps (negative/tiny openness) from transition targets
        if len(l_arr) >= 6 and len(r0_arr) >= 3 and open_v >= 0.35 and mean_hurt <= 0.20 and len(pos_pairs) >= 16:
            dest_candidates.append(
                {
                    "dst_idx": vi,
                    "launches_all": len(l_arr),
                    "launches_r0": len(r0_arr),
                    "mean_openness": open_v,
                    "pre15_hurt": round(mean_hurt, 3),
                    "pos_pairs": pos_pairs,
                }
            )

    # Keep ALL discovered navigable transitions (up to 24 — no [:12] truncation!)
    dest_candidates = sorted(dest_candidates, key=lambda d: (-d["launches_r0"], -d["launches_all"]))[:24]
    K = len(dest_candidates)
    trans_keys = [f"tr_{i:02d}" for i in range(K)]
    trans_pairs = [(d["dst_idx"], d["dst_idx"]) for d in dest_candidates]  # src=dst index marks real-change arrival into dst!
    print(f"[trans_bank] selected {K} navigable transition targets (from {V} fine places) for learned verifier training", flush=True)

    # 5. Build training dataset for TransitionVerifierNet with ALL 4 explicit H6 hard-negative classes!
    rng = np.random.default_rng(20261212)
    X_zp, X_zt, X_sp, X_st, Y = [], [], [], [], []
    W_sample = []  # higher weight on adversarial negatives (camera, inplace, reversal, trench/wall)!

    # (a) Positives: real forward transitions (z_pre -> z_post) for each transition k
    for ki, dc in enumerate(dest_candidates):
        pairs = dc["pos_pairs"]
        if len(pairs) > 450:
            idxs = rng.choice(len(pairs), size=450, replace=False)
            pairs = [pairs[i] for i in idxs]
        for zp, zt, sp, st, _ in pairs:
            y = np.zeros(K, dtype=np.float32)
            y[ki] = 1.0
            X_zp.append(zp); X_zt.append(zt); X_sp.append(sp); X_st.append(st); Y.append(y); W_sample.append(2.0)
            # (b) EXPLICIT HARD NEGATIVE 1: exact TIME REVERSAL (z_post -> z_pre) -> ALL ZEROS!
            X_zp.append(zt); X_zt.append(zp); X_sp.append(st); X_st.append(sp); Y.append(np.zeros(K, dtype=np.float32)); W_sample.append(2.5)

    # (c) EXPLICIT HARD NEGATIVE 2: stationary / no-change pairs (z_t -> z_{t+dt} with high cos > 0.65)
    for binfo, sc, zs in zip(train_bodies, tr_sc, tr_z):
        L = len(zs)
        t0_b = binfo["t_onset"] - binfo["k0"]
        for _ in range(12):
            tp = int(rng.integers(max(0, t0_b), max(1, L - 10)))
            tt = min(L - 1, tp + int(rng.integers(2, 12)))
            if float(np.dot(zs[tp], zs[tt])) > 0.65:
                X_zp.append(zs[tp]); X_zt.append(zs[tt]); X_sp.append(sc[tp]); X_st.append(sc[tt])
                Y.append(np.zeros(K, dtype=np.float32)); W_sample.append(2.0)

    # (d) EXPLICIT HARD NEGATIVE 3: real live passive-idle + camera sweeps (TRAIN split ONLY!) + inplace jumps (TRAIN split ONLY!)
    for b in cam_tr_b:
        for tt in range(12, cam_probe["t_plus"], 3):
            if cam_probe["fade"][tt, b] or cam_probe["fade"][3, b]:
                continue
            X_zp.append(cam_z[3, b]); X_zt.append(cam_z[tt, b]); X_sp.append(cam_sc[3, b]); X_st.append(cam_sc[tt, b])
            Y.append(np.zeros(K, dtype=np.float32)); W_sample.append(3.0)
    if inp_probe is not None:
        for b in inp_tr_b:
            for tt in range(12, inp_probe["t_plus"], 3):
                if inp_probe["fade"][tt, b] or inp_probe["fade"][3, b]:
                    continue
                X_zp.append(inp_z[3, b]); X_zt.append(inp_z[tt, b]); X_sp.append(inp_sc[3, b]); X_st.append(inp_sc[tt, b])
                Y.append(np.zeros(K, dtype=np.float32)); W_sample.append(3.0)

    # (e) EXPLICIT HARD NEGATIVE 4: real agent wall-facing / low-openness / post-hurt fall pairs!
    for binfo, sc, zs in zip(train_bodies, tr_sc, tr_z):
        L = len(zs)
        t0_b = binfo["t_onset"] - binfo["k0"]
        bad_wall = np.flatnonzero(binfo["openness"][t0_b:] < 0.25) + t0_b
        hurt_ts = np.flatnonzero(binfo["hurt"][t0_b:] > 0) + t0_b
        adv_ts = np.unique(np.concatenate([bad_wall[::8], hurt_ts]))
        for th in adv_ts[:20]:
            tp = max(0, int(th) - int(rng.integers(15, 60)))
            X_zp.append(zs[tp]); X_zt.append(zs[th]); X_sp.append(sc[tp]); X_st.append(sc[th])
            Y.append(np.zeros(K, dtype=np.float32)); W_sample.append(2.5)

    # Train lightweight TransitionVerifierNet on GPU 0 (~4 seconds!)
    T_zp = torch.tensor(np.array(X_zp), dtype=torch.float32, device=device)
    T_zt = torch.tensor(np.array(X_zt), dtype=torch.float32, device=device)
    T_sp = torch.tensor(np.array(X_sp), dtype=torch.float32, device=device)
    T_st = torch.tensor(np.array(X_st), dtype=torch.float32, device=device)
    T_y = torch.tensor(np.array(Y), dtype=torch.float32, device=device)
    T_w = torch.tensor(np.array(W_sample), dtype=torch.float32, device=device).unsqueeze(-1)
    print(f"[trans_bank] training TransitionVerifierNet on {len(T_y)} pairs ({int(T_y.sum().item())} pos, {len(T_y)-int(T_y.sum().item())} hard neg)...", flush=True)

    ver = TransitionVerifierNet(z_dim=basis.shape[1], num_places=V, num_transitions=K).to(device)
    opt = torch.optim.AdamW(ver.parameters(), lr=2e-3, weight_decay=2e-2)
    N_ds = len(T_y)
    bs_tr = 512
    for ep in range(28):
        perm = torch.randperm(N_ds, device=device)
        ver.train()
        for i in range(0, N_ds, bs_tr):
            idx = perm[i : i + bs_tr]
            logits = ver(T_zp[idx], T_zt[idx], T_sp[idx], T_st[idx])
            loss_raw = F.binary_cross_entropy_with_logits(logits, T_y[idx], reduction="none")
            # Upweight positive class slightly so precision & recall balance cleanly
            pw = torch.where(T_y[idx] > 0.5, 4.0, 1.0)
            loss = (loss_raw * pw * T_w[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    ver.eval()

    # Calibrate probability threshold trans_taus strictly on TRAIN split of camera_challenge + inplace_challenge!
    trans_taus = np.full(K, 0.70, dtype=np.float32)
    with torch.inference_mode():
        # Evaluate train-split camera & inplace negatives
        def _max_adv_prob(probe_d, p_sc, p_z, b_idx):
            mx = np.zeros(K, dtype=np.float32)
            for b in b_idx:
                za = torch.from_numpy(np.repeat(p_z[3:4, b], len(p_z) - 12, axis=0)).to(device)
                sa = torch.from_numpy(np.repeat(p_sc[3:4, b], len(p_sc) - 12, axis=0)).to(device)
                zt = torch.from_numpy(p_z[12:, b]).to(device)
                st = torch.from_numpy(p_sc[12:, b]).to(device)
                pr = torch.sigmoid(ver(za, zt, sa, st)).cpu().numpy()  # [L-12, K]
                # Require 3-consecutive frames!
                for ki in range(K):
                    # Sliding min over 3 consecutive frames
                    if len(pr) >= 3:
                        run3 = np.minimum(np.minimum(pr[:-2, ki], pr[1:-1, ki]), pr[2:, ki])
                        mx[ki] = max(mx[ki], float(run3.max()))
            return mx

        mx_cam_tr = _max_adv_prob(cam_probe, cam_sc, cam_z, cam_tr_b)
        mx_inp_tr = _max_adv_prob(inp_probe, inp_sc, inp_z, inp_tr_b) if inp_probe else np.zeros(K, dtype=np.float32)
        for ki in range(K):
            trans_taus[ki] = float(np.clip(max(0.65, float(max(mx_cam_tr[ki], mx_inp_tr[ki])) + 0.05), 0.65, 0.92))

    bank = TransitionBank(
        place_keys=[f"p_{i:02d}" for i in range(V)],
        trans_keys=trans_keys,
        trans_pairs=trans_pairs,
        proto_grid=p_grid,
        proto_depth=p_depth,
        proto_valid=p_valid,
        place_taus=torch.tensor(place_taus, dtype=torch.float32),
        cell_mean=cell_mean,
        svd_basis=basis,
        verifier_state=ver.state_dict(),
        trans_taus=torch.tensor(trans_taus, dtype=torch.float32),
        max_self_sim=0.52,
        hold_frames=3,
        trim_k=26,
        depth_w=0.15,
        top_m=2,
        joint_norm=True,
    )

    # 6. STRICTLY HELD-OUT ADVERSARIAL & COVERAGE AUDIT!
    #    (a) HELD-OUT half of camera_challenge (odd launches, never seen in training!)
    #    (b) HELD-OUT half of inplace_challenge (odd launches, never seen in training!)
    #    (c) STRICTLY HELD-OUT isolate0 (108 single-probe launches: index-3 coverage, control-arm 100t rate,
    #        EXACT time-reversed isolate0 clips, trench-fall / wall-facing FP check, BEFORE->AFTER contact sheet!)
    print("[trans_bank] running strictly HELD-OUT audit on isolate0 + held-out camera & inplace challenges...", flush=True)
    iso_batches = sorted((args.c1_dir / "isolate0").glob("batch*"))

    # Helper to run bank.score_rollout on an rgb array
    def _eval_probe_folder(rgb_arr, first_arr, anchor_t=3):
        return bank.score_rollout(rgb_arr, first_arr, encoder, anchor_tick=anchor_t)

    # (a) Held-out camera_challenge (odd launches)
    cam_rgb_ho = np.load(args.c1_dir / "camera_challenge/rgb.npy", mmap_mode="r")[:, cam_ho_b]
    cam_f_ho = np.zeros(cam_rgb_ho.shape[:2], dtype=bool); cam_f_ho[0] = True
    cam_ho_res = _eval_probe_folder(cam_rgb_ho, cam_f_ho, anchor_t=3)
    # (b) Held-out inplace_challenge (odd launches)
    inp_ho_res = None
    if inp_probe is not None:
        inp_rgb_ho = np.load(inp_path / "rgb.npy", mmap_mode="r")[:, inp_ho_b]
        inp_f_ho = np.zeros(inp_rgb_ho.shape[:2], dtype=bool); inp_f_ho[0] = True
        inp_ho_res = _eval_probe_folder(inp_rgb_ho, inp_f_ho, anchor_t=3)

    # (c) Held-out isolate0 (forward AND exact time-reversed!)
    iso_elig_all = np.zeros(K, dtype=np.int64)
    iso_pos_all = np.zeros(K, dtype=np.int64)
    iso_elig_r0 = np.zeros(K, dtype=np.int64)
    iso_pos_r0 = np.zeros(K, dtype=np.int64)
    iso_rev_pos = np.zeros(K, dtype=np.int64)
    iso_rev_elig = np.zeros(K, dtype=np.int64)
    iso_wall_fp = np.zeros(K, dtype=np.int64)
    iso_hurt_fp = np.zeros(K, dtype=np.int64)
    iso_total = 0
    iso_r0_total = 0
    vis_examples = [[] for _ in range(K)]  # (bdir_name, b, t_hit, rgb_path)

    for bdir in iso_batches:
        rgb_b = np.load(bdir / "rgb.npy", mmap_mode="r")
        tr_b = np.load(bdir / "transitions.npz")
        ev_b = np.load(bdir / "events.npy") if (bdir / "events.npy").exists() else None
        first_b = np.asarray(tr_b["first"], dtype=bool)
        act_b = np.asarray(tr_b["action"], dtype=np.int64)
        n_b = rgb_b.shape[1]
        iso_total += n_b
        iso_r0_total += int((act_b == 0).sum())

        res_fwd = _eval_probe_folder(rgb_b, first_b, anchor_t=3)
        th_fwd = res_fwd["trans_hits"]  # [104, 36, K]
        ph_fwd = res_fwd["place_hits"]  # [104, 36, V]
        # Exact time-reversed isolate0! (Reverses entire 104-frame trajectory -> tests learned verifier physically!)
        rgb_rev = np.array(rgb_b[::-1], copy=True)
        res_rev = _eval_probe_folder(rgb_rev, first_b, anchor_t=3)
        th_rev = res_rev["trans_hits"]

        # Precompute openness for wall-facing check on isolate0
        pr_info = _load_probe_fine(bdir, encoder)

        for b in range(n_b):
            is_c = act_b[b] == 0
            for ki in range(K):
                dst_v = trans_pairs[ki][1]
                # Eligible at index 3 iff NOT already in destination place dst_v at t=3!
                already_dst = bool(ph_fwd[3, b, dst_v])
                if not already_dst:
                    iso_elig_all[ki] += 1
                    hit_post = bool(th_fwd[4:, b, ki].any())
                    iso_pos_all[ki] += int(hit_post)
                    if is_c:
                        iso_elig_r0[ki] += 1
                        iso_pos_r0[ki] += int(hit_post)
                    if hit_post:
                        t_hit = int(4 + np.argmax(th_fwd[4:, b, ki]))
                        vis_examples[ki].append((bdir.name, b, t_hit, str(bdir / "rgb.npy")))
                        if pr_info["openness"][t_hit, b] < 0.25:
                            iso_wall_fp[ki] += 1
                        if ev_b is not None and ev_b[max(3, t_hit - 12) : t_hit, b, 3].sum() > 0:
                            iso_hurt_fp[ki] += 1

                # Reversed check (not already in dst at reversed t=3)
                if not res_rev["place_hits"][3, b, dst_v]:
                    iso_rev_elig[ki] += 1
                    iso_rev_pos[ki] += int(bool(th_rev[4:, b, ki].any()))

    # Render side-by-side BEFORE (t=3) -> AFTER (t_hit) contact sheet on strictly held-out isolate0!!
    cw, ch = 150, 112
    max_pairs = 5
    row_h = ch + 18
    sheet = Image.new("RGB", (cw * 2 * max_pairs, row_h * max(1, K)), (18, 18, 18))
    dr = ImageDraw.Draw(sheet)
    rcache = {}
    for ki in range(K):
        exs = vis_examples[ki][:max_pairs]
        for ci, (bn, b, t_hit, rp) in enumerate(exs):
            if rp not in rcache:
                rcache[rp] = np.load(rp, mmap_mode="r")
            fr_pre = np.array(rcache[rp][3, b])
            fr_post = np.array(rcache[rp][t_hit, b])
            x0 = ci * (cw * 2)
            y0 = ki * row_h
            sheet.paste(Image.fromarray(fr_pre).resize((cw, ch)), (x0, y0 + 16))
            sheet.paste(Image.fromarray(fr_post).resize((cw, ch)), (x0 + cw, y0 + 16))
            dr.text((x0 + 2, y0 + 2), f"{trans_keys[ki]} {bn[-2:]}b{b} t=3 -> t={t_hit}", fill=(120, 255, 120))
        if not exs:
            dr.text((4, ki * row_h + 40), f"{trans_keys[ki]}: 0 held-out isolate0 hits", fill=(255, 100, 100))
    sheet.save(args.out / "isolate0_before_after_audit.jpg", quality=92)

    # Save metadata & print crisp audit table!
    trans_meta = []
    print(f"\n[trans_bank_v1] HELD-OUT AUDIT ({time.time()-t0:.1f}s, isolate0 N={iso_total}, R0_ctrl={iso_r0_total}):")
    print(
        f"{'KEY':6s} {'TAU':5s} {'COV@3':7s} {'ISO_R0':12s} {'FWD/REV':11s} "
        f"{'HO_CAM':7s} {'HO_INP':7s} {'WALL':5s} {'HURT':5s} {'OPEN'}"
    )
    for ki, dc in enumerate(dest_candidates):
        cov3 = iso_elig_all[ki] / max(1, iso_total)
        r0_r = iso_pos_r0[ki] / max(1, iso_elig_r0[ki])
        fwd_r = iso_pos_all[ki] / max(1, iso_elig_all[ki])
        rev_r = iso_rev_pos[ki] / max(1, iso_rev_elig[ki])
        ho_cam_f = int(cam_ho_res["trans_hits"][12:, :, ki].any(axis=0).sum())
        ho_cam_n = len(cam_ho_b)
        ho_inp_f = int(inp_ho_res["trans_hits"][12:, :, ki].any(axis=0).sum()) if inp_ho_res else 0
        ho_inp_n = len(inp_ho_b)
        print(
            f"{trans_keys[ki]:6s} {trans_taus[ki]:.2f}  {100*cov3:5.1f}%  "
            f"{iso_pos_r0[ki]:2d}/{iso_elig_r0[ki]:2d}({100*r0_r:4.1f}%) "
            f"{100*fwd_r:4.1f}/{100*rev_r:4.1f}% "
            f"{ho_cam_f:2d}/{ho_cam_n:2d}   {ho_inp_f:2d}/{ho_inp_n:2d}   "
            f"{iso_wall_fp[ki]:2d}/{max(1,iso_pos_all[ki]):2d} {iso_hurt_fp[ki]:2d}/{max(1,iso_pos_all[ki]):2d} {dc['mean_openness']:+.2f}"
        )
        trans_meta.append(
            {
                "key": trans_keys[ki],
                "dst_place_idx": dc["dst_idx"],
                "prob_threshold": round(float(trans_taus[ki]), 4),
                "place_threshold": round(float(place_taus[dc["dst_idx"]]), 4),
                "train_arrivals_all": dc["launches_all"],
                "train_arrivals_r0": dc["launches_r0"],
                "mean_openness": dc["mean_openness"],
                "held_out_isolate0": {
                    "index3_coverage": round(float(cov3), 4),
                    "elig_all": int(iso_elig_all[ki]),
                    "pos_all": int(iso_pos_all[ki]),
                    "fwd_rate": round(float(fwd_r), 4),
                    "rev_rate": round(float(rev_r), 4),
                    "r0_control_pos": int(iso_pos_r0[ki]),
                    "r0_control_elig": int(iso_elig_r0[ki]),
                    "r0_control_rate": round(float(r0_r), 4),
                    "r0_control_wilson95": _wilson_ci(int(iso_pos_r0[ki]), int(iso_elig_r0[ki])),
                    "wall_facing_hits": int(iso_wall_fp[ki]),
                    "post_hurt_hits": int(iso_hurt_fp[ki]),
                },
                "held_out_camera_challenge": {
                    "flips_post_coast": ho_cam_f,
                    "n": ho_cam_n,
                    "wilson95": _wilson_ci(ho_cam_f, ho_cam_n),
                },
                "held_out_inplace_challenge": {
                    "flips_post_coast": ho_inp_f,
                    "n": ho_inp_n,
                    "wilson95": _wilson_ci(ho_inp_f, ho_inp_n),
                },
            }
        )

    sig = hashlib.sha256(json.dumps([t["prob_threshold"] for t in trans_meta]).encode()).hexdigest()[:16]
    meta_json = {
        "bank_version": "transition_bank_v1_fine5x6_learned",
        "bank_sha256": sig,
        "num_places": V,
        "num_transitions": K,
        "trans_keys": trans_keys,
        "criteria": {
            "backbone": "frozen DINOv3-ViT-B/16 (mean-centered 5x6=30 fine cells, mild top-26/30 trim) + 5x6 Depth-Anything-V2",
            "verifier": "TransitionVerifierNet(z_pre, z_post, s_pre, s_post) trained on train rollouts + 4 explicit H6 hard-negatives (stationary, time-reversal, live camera-sweep/idle, live jump-in-place, wall-facing/hurt)",
            "causal_gate": "prob >= tau_k AND z_cos(z_t, z_anchor) < 0.52 AND dst_place match AND hold=3 consecutive causal non-fade frames (zero future peeking!)",
        },
        "transitions": trans_meta,
        "wall_s": round(time.time() - t0, 2),
    }
    bank.save(args.out, meta_json)
    print(f"[trans_bank_v1] SAVED to {args.out} (sha={sig})")


if __name__ == "__main__":
    main()
