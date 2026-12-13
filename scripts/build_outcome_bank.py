"""Discover, calibrate, and adversarially falsify a frozen pure-pixel (H1/H6) cross-launch outcome bank (v1).

Fixes per Astra [0096] + v0 visual audit:
1. Mean-center & L2-normalize 3x4 DINOv3 spatial cells (eliminates ViT mean-cone anisotropy!).
2. Proper pad decoding via couch.adapter.base.STICK['center'] (12) + action buttons A/B/Z == 0, with explicit
   assertion that camera-only/idle windows > 0.
3. Empirical live falsification on camera_challenge (36 live SM64 launches: 18 passive idle + 18 active camera
   sweeps after R0 spread starts; measured strictly post-coast t=12..103!).
4. Match R0 strictly via recorded config.json['sha256'], never directory substrings.
5. Exclude dark camera-clipped occlusions (>42% pitch black) from outcome prototypes.
6. Strictly uses ONLY training sources (pilot1, train01..03, G7/G11 training archives, camera_challenge).
   NEVER touches valid01, valid02, isolate0, sample, trial, frozen, test, or any exam!
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from couch.adapter.base import STICK
from couch.brain.outcome_bank import (
    BlindVisualEncoder,
    OutcomeBank,
    center_normalize_grid,
    infer_controls_from_manual,
    is_fade_frames,
    is_occluded_frames,
    trimmed_spatial_depth_sim,
)

R0_SHA256 = "eb1b96adec04423cba9574c39b3e0853e9733b8bbfbe035e6cb7748f8edf00fa"
STICK_CENTER = int(STICK["center"])  # 12


def _extract_camera_idle_mask(pad: np.ndarray, buttons: list[str], action_meta_buttons: list[str]) -> np.ndarray:
    """True on ticks with neutral stick (STICK['center']=12) AND zero non-camera action/meta buttons (inferred from manual)."""
    stick_neutral = pad[:, 0] == STICK_CENTER
    non_cam_cols = [buttons.index(b) + 1 for b in action_meta_buttons if b in buttons]
    no_action = (pad[:, non_cam_cols] == 0).all(axis=1) if non_cam_cols else np.ones(len(pad), dtype=bool)
    return stick_neutral & no_action


def _load_c1_active_rollout(
    folder: Path, encoder: BlindVisualEncoder, r0_sha: str, action_meta_buttons: list[str], batch_size: int = 128
) -> dict:
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    tr = np.load(folder / "transitions.npz")
    ready = np.asarray(tr["ready"], dtype=bool)
    pad = np.asarray(tr["pad"], dtype=np.uint8)
    ev = np.load(folder / "events.npy") if (folder / "events.npy").exists() else None
    cfg = json.loads((folder / "config.json").read_text())
    buttons = list(cfg["buttons"])
    is_r0 = cfg.get("sha256", "") == r0_sha

    t_plus, n = rgb.shape[:2]
    t_starts = [int(np.where(ready[:, b])[0][0]) if ready[:, b].any() else t_plus for b in range(n)]
    slices, frame_list = [], []
    for b in range(n):
        t0 = t_starts[b]
        if t0 >= t_plus:
            slices.append((0, 0, 0))
            continue
        k0 = max(0, t0 - 3)
        arr = np.array(rgb[k0:t_plus, b], copy=True)
        frame_list.append(arr)
        slices.append((k0, t0, len(arr)))

    flat_frames = np.concatenate(frame_list, axis=0)
    fade_flat = is_fade_frames(flat_frames)
    occl_flat = is_occluded_frames(flat_frames)
    enc = encoder.encode_frames(flat_frames, batch_size=batch_size)

    bodies = []
    off = 0
    for b in range(n):
        k0, t0, length = slices[b]
        if length == 0:
            continue
        sl = slice(off, off + length)
        off += length
        hurt_b = ev[k0 : t_plus - 1, b, 3] if ev is not None else np.zeros(length - 1, dtype=np.float32)
        dead_b = ev[k0 : t_plus - 1, b, 4] if ev is not None else np.zeros(length - 1, dtype=np.float32)
        pad_b = pad[k0 : t_plus - 1, b]
        bodies.append(
            {
                "source": folder.name,
                "body": b,
                "launch_id": f"{folder.name}_b{b:02d}",
                "is_r0": is_r0,
                "k0": k0,
                "t_onset": t0,
                "length": length,
                "grid_raw": enc["grid"][sl],          # [L, 12, 768] f16 (pre-centering)
                "depth_grid": enc["depth_grid"][sl],  # [L, 12] f32
                "depth_stats": enc["depth_stats"][sl],
                "fade": fade_flat[sl],
                "occl": occl_flat[sl],
                "pad": pad_b,
                "buttons": buttons,
                "action_meta_buttons": action_meta_buttons,
                "hurt": hurt_b,
                "dead": dead_b,
                "rgb_path": str(folder / "rgb.npy"),
            }
        )
    return {"name": folder.name, "is_r0": is_r0, "bodies": bodies}


def _load_camera_challenge(folder: Path, encoder: BlindVisualEncoder, batch_size: int = 128) -> dict:
    """Encode live passive-idle + camera-only sweep challenge [T+1, N, 240, 320, 3]."""
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    tr = np.load(folder / "transitions.npz")
    is_cam = np.asarray(tr["is_camera_arm"], dtype=bool)
    t_plus, n, h, w, c = rgb.shape
    flat = np.array(rgb, copy=True).reshape(t_plus * n, h, w, c)
    fade = is_fade_frames(flat).reshape(t_plus, n)
    enc = encoder.encode_frames(flat, batch_size=batch_size)
    return {
        "t_plus": t_plus,
        "n": n,
        "is_camera_arm": is_cam,
        "grid_raw": enc["grid"].view(t_plus, n, 12, -1),
        "depth_grid": enc["depth_grid"].view(t_plus, n, 12),
        "fade": fade,
    }


def _load_archive_clips(clip_paths: list[tuple[str, Path]], encoder: BlindVisualEncoder, batch_size: int = 128) -> list[dict]:
    out = []
    for tag, path in clip_paths:
        if not path.exists():
            continue
        arr = np.load(path, mmap_mode="r")
        t_len, n = arr.shape[:2]
        ks = list(range(max(0, t_len // 2), t_len, 4))
        frames = np.array(arr[ks], copy=True).reshape(-1, 240, 320, 3)
        fade = is_fade_frames(frames)
        occl = is_occluded_frames(frames)
        enc = encoder.encode_frames(frames, batch_size=batch_size)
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
                    "depth_grid": enc["depth_grid"][idx],
                    "depth_stats": enc["depth_stats"][idx],
                    "fade": fade[idx],
                    "occl": occl[idx],
                }
            )
    return out


def _extract_dedup_keyframes(
    bodies: list[dict],
    archives: list[dict],
    cell_mean: torch.Tensor,
    device: torch.device,
    dedup_sim: float = 0.72,
    settle_sim: float = 0.74,
) -> dict:
    """Temporally deduplicate settled, non-occluded frames within each launch (mean-centered space)."""
    kf_grid, kf_depth, kf_dstats = [], [], []
    kf_launch, kf_meta = [], []
    cm = cell_mean.to(device)

    for binfo in bodies:
        g = center_normalize_grid(binfo["grid_raw"].to(device), cm)
        d = binfo["depth_grid"].to(device)
        fade, occl = binfo["fade"], binfo["occl"]
        L = binfo["length"]
        t_rel = binfo["t_onset"] - binfo["k0"]
        kept_g, kept_d = [], []
        for i in range(max(2, t_rel), L, 2):
            if fade[i] or fade[i - 1] or fade[i - 2] or occl[i]:
                continue
            s1 = float(trimmed_spatial_depth_sim(g[i : i + 1], d[i : i + 1], g[i - 1 : i], d[i - 1 : i]).item())
            s2 = float(trimmed_spatial_depth_sim(g[i : i + 1], d[i : i + 1], g[i - 2 : i - 1], d[i - 2 : i - 1]).item())
            if s1 < settle_sim or s2 < settle_sim - 0.05:
                continue
            if kept_g:
                pg = torch.stack(kept_g, dim=0)
                pd = torch.stack(kept_d, dim=0)
                if float(trimmed_spatial_depth_sim(g[i : i + 1], d[i : i + 1], pg, pd).max().item()) >= dedup_sim:
                    continue
            kept_g.append(g[i])
            kept_d.append(d[i])
            kf_grid.append(g[i].cpu().to(torch.float16))
            kf_depth.append(binfo["depth_grid"][i])
            kf_dstats.append(binfo["depth_stats"][i])
            kf_launch.append(binfo["launch_id"])
            kf_meta.append(
                {
                    "kind": "c1",
                    "source": binfo["source"],
                    "rgb_path": binfo["rgb_path"],
                    "body": binfo["body"],
                    "k": int(binfo["k0"] + i),
                    "dt_onset": int(binfo["k0"] + i - binfo["t_onset"]),
                    "is_r0": binfo["is_r0"],
                }
            )

    for ainfo in archives:
        g = center_normalize_grid(ainfo["grid_raw"].to(device), cm)
        d = ainfo["depth_grid"].to(device)
        fade, occl = ainfo["fade"], ainfo["occl"]
        kept_g, kept_d = [], []
        for idx in range(len(ainfo["ks"])):
            if fade[idx] or occl[idx]:
                continue
            if kept_g:
                pg = torch.stack(kept_g, dim=0)
                pd = torch.stack(kept_d, dim=0)
                if float(trimmed_spatial_depth_sim(g[idx : idx + 1], d[idx : idx + 1], pg, pd).max().item()) >= dedup_sim:
                    continue
            kept_g.append(g[idx])
            kept_d.append(d[idx])
            kf_grid.append(g[idx].cpu().to(torch.float16))
            kf_depth.append(ainfo["depth_grid"][idx])
            kf_dstats.append(ainfo["depth_stats"][idx])
            kf_launch.append(ainfo["launch_id"])
            kf_meta.append(
                {
                    "kind": "archive",
                    "source": ainfo["tag"],
                    "rgb_path": ainfo["path"],
                    "body": ainfo["body"],
                    "k": int(ainfo["ks"][idx]),
                    "dt_onset": None,
                    "is_r0": False,
                }
            )

    return {
        "grid": torch.stack(kf_grid, dim=0),  # already centered & normalized!
        "depth": torch.stack(kf_depth, dim=0),
        "dstats": torch.stack(kf_dstats, dim=0),
        "launch": kf_launch,
        "meta": kf_meta,
    }


def _discover_medoid_clusters(
    kf: dict,
    device: torch.device,
    neighbor_sim: float = 0.56,
    cover_sim: float = 0.54,
    min_launches: int = 6,
    max_clusters: int = 24,
    num_protos: int = 6,
) -> list[dict]:
    """Greedy cross-launch density + diversity medoid discovery in centered spatial+depth space."""
    grid = kf["grid"].to(device)
    depth = kf["depth"].to(device)
    K = len(grid)
    sim = torch.empty((K, K), dtype=torch.float32, device=device)
    for i in range(0, K, 256):
        sim[i : i + 256] = trimmed_spatial_depth_sim(grid[i : i + 256], depth[i : i + 256], grid, depth)
    sim_np = sim.cpu().numpy()

    # Diagnostic quantiles of pairwise centered similarity
    tri = sim_np[np.triu_indices(K, k=1)]
    qs = np.percentile(tri, [50, 80, 90, 95, 98, 99])
    print(f"[build_bank] centered pairwise sim quantiles (p50/80/90/95/98/99): {[round(float(x), 3) for x in qs]}", flush=True)

    launches = np.array(kf["launch"])
    is_c1 = np.array([m["kind"] == "c1" for m in kf["meta"]], dtype=bool)
    is_r0 = np.array([m["is_r0"] for m in kf["meta"]], dtype=bool)
    available = np.ones(K, dtype=bool)

    clusters = []
    for _ in range(max_clusters):
        avail_idx = np.flatnonzero(available)
        if len(avail_idx) < min_launches:
            break
        nb = sim_np[avail_idx][:, avail_idx] >= neighbor_sim
        best_idx, best_cnt = -1, 0
        for row_i, k_idx in enumerate(avail_idx):
            nbrs = avail_idx[nb[row_i]]
            c1_l = len(set(launches[nbrs[is_c1[nbrs]]]))
            r0_l = len(set(launches[nbrs[is_r0[nbrs]]]))
            uniq_l = len(set(launches[nbrs]))
            # Require at least 4 distinct C1 launches (and >=2 R0 launches) so discovered places are genuinely reachable
            score_l = uniq_l if (c1_l >= 4 and r0_l >= 2) else 0
            if score_l > best_cnt:
                best_cnt = score_l
                best_idx = int(k_idx)
        if best_idx < 0 or best_cnt < min_launches:
            break

        members = avail_idx[sim_np[best_idx, avail_idx] >= neighbor_sim]
        selected = [best_idx]
        used_launches = {launches[best_idx]}
        for _ in range(num_protos - 1):
            cand = [m for m in members if launches[m] not in used_launches]
            if not cand:
                break
            mem_mean = sim_np[cand][:, members].mean(axis=1)
            sel_max = sim_np[cand][:, selected].max(axis=1)
            rank_score = mem_mean - 0.25 * np.maximum(0.0, sel_max - 0.78)
            pick = cand[int(np.argmax(rank_score))]
            selected.append(int(pick))
            used_launches.add(launches[pick])

        covered = sim_np[:, selected].max(axis=1) >= cover_sim
        available[covered] = False

        clusters.append(
            {
                "seed_idx": best_idx,
                "proto_indices": selected,
                "proto_launches": [str(launches[i]) for i in selected],
                "member_count": int(len(members)),
                "distinct_launches": int(best_cnt),
                "proto_meta": [kf["meta"][i] for i in selected],
            }
        )
    return clusters


def _score_bodies_with_lolo(
    bodies: list[dict],
    proto_grid: torch.Tensor,
    proto_depth: torch.Tensor,
    proto_valid: torch.Tensor,
    proto_launches: list[list[str]],
    cell_mean: torch.Tensor,
    device: torch.device,
    top_m: int = 2,
) -> list[np.ndarray]:
    G, M = proto_grid.shape[:2]
    p_g = proto_grid.view(G * M, 12, -1).to(device)
    p_d = proto_depth.view(G * M, 12).to(device)
    p_v_base = proto_valid.to(device)
    cm = cell_mean.to(device)
    k_use = min(top_m, M)

    all_scores = []
    for binfo in bodies:
        lid = binfo["launch_id"]
        lolo_mask = p_v_base.clone()
        for g_i in range(G):
            for m_i, pl in enumerate(proto_launches[g_i]):
                if pl == lid:
                    lolo_mask[g_i, m_i] = False
        valid_cnt = lolo_mask.sum(dim=-1).clamp(min=1, max=k_use).float()
        top_mask = torch.arange(k_use, device=device).view(1, 1, k_use) < valid_cnt.view(1, G, 1)

        qg = center_normalize_grid(binfo["grid_raw"].to(device), cm)
        qd = binfo["depth_grid"].to(device)
        L = len(qg)
        sc_b = np.empty((L, G), dtype=np.float32)
        for i in range(0, L, 512):
            sim = trimmed_spatial_depth_sim(qg[i : i + 512], qd[i : i + 512], p_g, p_d).view(-1, G, M)
            sim = sim.masked_fill(~lolo_mask.unsqueeze(0), -2.0)
            tv = torch.topk(sim, k=k_use, dim=-1).values
            sc_b[i : i + 512] = ((tv * top_mask).sum(dim=-1) / valid_cnt.view(1, G)).cpu().numpy()
        all_scores.append(sc_b)
    return all_scores


def _score_camera_challenge(
    cam_data: dict,
    proto_grid: torch.Tensor,
    proto_depth: torch.Tensor,
    proto_valid: torch.Tensor,
    cell_mean: torch.Tensor,
    device: torch.device,
    top_m: int = 2,
) -> np.ndarray:
    """Return scores [T+1, N, G] on live camera_challenge."""
    G, M = proto_grid.shape[:2]
    p_g = proto_grid.view(G * M, 12, -1).to(device)
    p_d = proto_depth.view(G * M, 12).to(device)
    p_v = proto_valid.to(device)
    cm = cell_mean.to(device)
    k_use = min(top_m, M)
    valid_cnt = p_v.sum(dim=-1).clamp(min=1, max=k_use).float()
    top_mask = torch.arange(k_use, device=device).view(1, 1, k_use) < valid_cnt.view(1, G, 1)

    t_plus, n = cam_data["t_plus"], cam_data["n"]
    qg_all = center_normalize_grid(cam_data["grid_raw"].view(t_plus * n, 12, -1).to(device), cm)
    qd_all = cam_data["depth_grid"].view(t_plus * n, 12).to(device)
    out = np.empty((t_plus * n, G), dtype=np.float32)
    for i in range(0, t_plus * n, 512):
        sim = trimmed_spatial_depth_sim(qg_all[i : i + 512], qd_all[i : i + 512], p_g, p_d).view(-1, G, M)
        sim = sim.masked_fill(~p_v.unsqueeze(0), -2.0)
        tv = torch.topk(sim, k=k_use, dim=-1).values
        out[i : i + 512] = ((tv * top_mask).sum(dim=-1) / valid_cnt.view(1, G)).cpu().numpy()
    return out.reshape(t_plus, n, G)


def _causal_hits_1d(scores_1d: np.ndarray, fade: np.ndarray, tau: float, hold: int = 3) -> np.ndarray:
    raw = (scores_1d >= tau) & (~fade)
    hits = np.zeros(len(raw), dtype=bool)
    run = 0
    for t in range(len(raw)):
        run = min(run + 1, hold) if raw[t] else 0
        hits[t] = run >= hold
    return hits


def _eval_live_cam_fp(cam_scores_g: np.ndarray, cam_fade: np.ndarray, is_cam_arm: np.ndarray, tau: float, post_coast_t: int = 12, hold: int = 3) -> dict:
    """Measure live False->True triggers on passive idle & camera-only sweep arms strictly after coasting stops (t>=12)."""
    t_plus, n = cam_scores_g.shape
    idle_elig = idle_flip = cam_elig = cam_flip = 0
    for b in range(n):
        hb = _causal_hits_1d(cam_scores_g[:, b], cam_fade[:, b], tau, hold)
        # Only count launches NOT already in outcome g at post_coast_t (and not in g during coasting t=3..post_coast_t)
        if not hb[3 : post_coast_t + 1].any():
            flipped = bool(hb[post_coast_t + 1 :].any())
            if is_cam_arm[b]:
                cam_elig += 1
                cam_flip += int(flipped)
            else:
                idle_elig += 1
                idle_flip += int(flipped)
    tot_elig = idle_elig + cam_elig
    tot_flip = idle_flip + cam_flip
    return {
        "total_fp_rate": round(tot_flip / max(1, tot_elig), 4),
        "total_flips": int(tot_flip),
        "total_elig": int(tot_elig),
        "idle_flips": int(idle_flip),
        "idle_elig": int(idle_elig),
        "cam_sweep_flips": int(cam_flip),
        "cam_sweep_elig": int(cam_elig),
    }


def _evaluate_outcome_metrics(
    bodies: list[dict],
    body_scores: list[np.ndarray],
    cam_data: dict,
    cam_scores: np.ndarray,
    thresholds: np.ndarray,
    hold: int = 3,
    horizon: int = 100,
) -> tuple[list[dict], np.ndarray]:
    G = len(thresholds)
    body_hits = []
    all_hits_concat = []
    for binfo, sc in zip(bodies, body_scores):
        h = np.zeros_like(sc, dtype=bool)
        for g in range(G):
            h[:, g] = _causal_hits_1d(sc[:, g], binfo["fade"], float(thresholds[g]), hold)
        body_hits.append(h)
        all_hits_concat.append(h)

    concat_hits = np.concatenate(all_hits_concat, axis=0)
    inter = concat_hits.astype(np.float32).T @ concat_hits.astype(np.float32)
    sums = concat_hits.sum(axis=0, dtype=np.float32)
    union = sums[:, None] + sums[None, :] - inter
    jaccard = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)

    rng = np.random.default_rng(20261212)
    metrics = []
    for g in range(G):
        r0_l, g11_l, all_l = set(), set(), set()
        r0_elig = r0_pos = fwd_elig = fwd_pos = rev_elig = rev_pos = 0
        tr_cam_win = tr_cam_flip = shuf_frames = shuf_hits = 0
        arrival_hurts, hit_openness = [], []

        for binfo, sc, h in zip(bodies, body_scores, body_hits):
            hg = h[:, g]
            L = len(hg)
            t0 = binfo["t_onset"] - binfo["k0"]
            if hg[t0:].any():
                all_l.add(binfo["launch_id"])
                (r0_l if binfo["is_r0"] else g11_l).add(binfo["launch_id"])
                first_idx = int(t0 + np.argmax(hg[t0:]))
                h_slice = binfo["hurt"][max(0, first_idx - 15) : min(len(binfo["hurt"]), first_idx)]
                arrival_hurts.append(1.0 if (len(h_slice) and h_slice.sum() > 0) else 0.0)
                hit_openness.append(float(binfo["depth_stats"][hg, 3].mean()))

            for t in range(max(t0, 3), L - horizon, 20):
                if not hg[t]:
                    dw = binfo["dead"][t : t + horizon]
                    fd = int(np.argmax(dw > 0)) if (dw > 0).any() else horizon
                    reached = bool(hg[t + 1 : t + 1 + fd].any())
                    fwd_elig += 1
                    fwd_pos += int(reached)
                    if binfo["is_r0"]:
                        r0_elig += 1
                        r0_pos += int(reached)

            # Reversed trajectory check
            hg_rev = _causal_hits_1d(sc[::-1, g], binfo["fade"][::-1], float(thresholds[g]), hold)
            for t in range(3, L - horizon, 20):
                if not hg_rev[t]:
                    rev_elig += 1
                    rev_pos += int(bool(hg_rev[t + 1 : t + 1 + horizon].any()))

            # Proper neutral-stick & no-action-button windows in training rollouts (manual-inferred action/meta buttons!)
            cam_m = _extract_camera_idle_mask(binfo["pad"], binfo["buttons"], binfo["action_meta_buttons"])
            rc = 0
            for t in range(t0, len(cam_m)):
                if cam_m[t]:
                    rc += 1
                    if rc == 4:
                        ts = t - 3
                        te = min(len(cam_m), t + 10)
                        if not hg[ts]:
                            tr_cam_win += 1
                            if hg[ts + 1 : te + 1].any():
                                tr_cam_flip += 1
                else:
                    rc = 0

            # Shuffled frame check
            perm = rng.permutation(L)
            hg_shuf = _causal_hits_1d(sc[perm, g], binfo["fade"][perm], float(thresholds[g]), hold)
            shuf_frames += L
            shuf_hits += int(hg_shuf.sum())

        assert tr_cam_win > 0, "Expected nonzero neutral-stick/no-action camera-idle windows in training rollouts!"
        live_cam = _eval_live_cam_fp(
            cam_scores[:, :, g], cam_data["fade"], cam_data["is_camera_arm"], float(thresholds[g]), post_coast_t=12, hold=hold
        )
        frame_hit_rate = float(concat_hits[:, g].mean())
        shuf_rate = shuf_hits / max(1, shuf_frames)
        metrics.append(
            {
                "tau": round(float(thresholds[g]), 4),
                "launches_all": len(all_l),
                "launches_r0_noisy": len(r0_l),
                "launches_g11_noisy": len(g11_l),
                "frame_hit_pct": round(100.0 * frame_hit_rate, 2),
                "train_noisy_r0_100t_rate": round(r0_pos / max(1, r0_elig), 4),
                "train_noisy_r0_denom": int(r0_elig),
                "fwd_100t_rate": round(fwd_pos / max(1, fwd_elig), 4),
                "rev_100t_rate": round(rev_pos / max(1, rev_elig), 4),
                "train_neutral_pad_fp_rate": round(tr_cam_flip / max(1, tr_cam_win), 4),
                "train_neutral_pad_windows": int(tr_cam_win),
                "live_camera_challenge": live_cam,
                "shuffle_hit_rate": round(float(shuf_rate), 5),
                "shuffle_to_real_ratio": round(float(shuf_rate / max(1e-6, frame_hit_rate)), 4),
                "pre15_hurt_rate": round(float(np.mean(arrival_hurts)), 3) if arrival_hurts else 0.0,
                "depth_openness": round(float(np.mean(hit_openness)), 3) if hit_openness else 0.0,
            }
        )
    return metrics, jaccard


def _render_exemplars_sheet(clusters: list[dict], keys: list[str], save_path: Path):
    G = len(clusters)
    M = max(len(c["proto_meta"]) for c in clusters)
    cw, ch = 160, 120
    row_h = ch + 18
    img = Image.new("RGB", (cw * M, row_h * G), (18, 18, 18))
    dr = ImageDraw.Draw(img)
    cache = {}
    for r, (key, cl) in enumerate(zip(keys, clusters)):
        for c, pm in enumerate(cl["proto_meta"]):
            path = pm["rgb_path"]
            if path not in cache:
                cache[path] = np.load(path, mmap_mode="r")
            fr = np.array(cache[path][pm["k"], pm["body"]])
            img.paste(Image.fromarray(fr).resize((cw, ch)), (c * cw, r * row_h + 16))
            dr.text((c * cw + 2, r * row_h + 2), f"{key} {pm['source']} b{pm['body']} k={pm['k']}", fill=(255, 255, 0))
    img.save(save_path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-dir", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212"))
    ap.add_argument("--out", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212/outcome_bank_v1"))
    ap.add_argument("--camera-challenge", type=Path, default=Path("/home/yezus/agent/runs/lab/C1-effects/20261212/camera_challenge"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--r0-sha", default=R0_SHA256)
    ap.add_argument("--train-folders", nargs="+", default=["pilot1", "train01", "train02", "train03"])
    ap.add_argument("--neighbor-sim", type=float, default=0.55)
    ap.add_argument("--cover-sim", type=float, default=0.52)
    ap.add_argument("--max-clusters", type=int, default=24)
    ap.add_argument("--min-launches", type=int, default=6)
    ap.add_argument("--max-live-cam-fp", type=float, default=0.04)  # <= 1/35 live passive/camera-sweep triggers!
    ap.add_argument("--max-jaccard", type=float, default=0.20)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    encoder = BlindVisualEncoder(device=device)

    # 1. Load ONLY training rollouts (ZERO valid*, isolate*, sample*, trial*, frozen*, test*, exam*!)
    first_cfg = json.loads((args.c1_dir / args.train_folders[0] / "config.json").read_text())
    inferred_ctrl = infer_controls_from_manual(first_cfg.get("game", "sm64"), list(first_cfg["buttons"]))
    action_meta_btns = inferred_ctrl["action_meta_buttons"]
    train_bodies = []
    for name in args.train_folders:
        print(f"[build_bank_v1] encoding training folder {name}...", flush=True)
        res = _load_c1_active_rollout(args.c1_dir / name, encoder, r0_sha=args.r0_sha, action_meta_buttons=action_meta_btns)
        train_bodies.extend(res["bodies"])
    n_r0_b = sum(1 for b in train_bodies if b["is_r0"])
    print(f"[build_bank_v1] loaded {len(train_bodies)} training launches (R0 sha matches={n_r0_b}) in {time.time()-t0:.1f}s", flush=True)
    assert n_r0_b > 0, f"No training folders matched R0 sha256 {args.r0_sha}!"

    # Compute training spatial cell mean [12, 768] strictly on non-fade training frames (eliminates ViT cone anisotropy!)
    mean_sum = torch.zeros((12, 768), dtype=torch.float64)
    mean_cnt = 0
    for binfo in train_bodies:
        ok = (~binfo["fade"]) & (~binfo["occl"])
        if ok.any():
            mean_sum += binfo["grid_raw"][ok].double().sum(dim=0)
            mean_cnt += int(ok.sum())
    cell_mean = (mean_sum / max(1, mean_cnt)).float()
    print(f"[build_bank_v1] computed training spatial cell_mean over {mean_cnt} non-fade frames", flush=True)

    # 2. Load live camera-only & passive-idle falsification challenge
    print(f"[build_bank_v1] encoding live camera_challenge...", flush=True)
    cam_data = _load_camera_challenge(args.camera_challenge, encoder)

    # 3. Load strictly-training G7/G11 archive clips (per Astra [0089], ZERO exam!)
    root = Path("/home/yezus/agent/runs/lab")
    arch_specs = [
        (f"g7_leg{i:03d}", root / f"G7-practice/20261212/survey/cycle000/leg{i:03d}/next/clips.npy")
        for i in range(6)
    ] + [
        ("g11_joined", root / "G11-hypotheses/20261212/joined/verify/clips.npy"),
        ("g11_site1", root / "G11-hypotheses/20261212/sites/leg001/next/clips.npy"),
        ("g11_site2", root / "G11-hypotheses/20261212/sites/leg002/next/clips.npy"),
        ("g11_site3", root / "G11-hypotheses/20261212/sites/leg003/next/clips.npy"),
        ("g11_adv0", root / "G11-hypotheses/20261212/advance/leg000/next/clips.npy"),
    ]
    archives = _load_archive_clips(arch_specs, encoder)

    # 4. Extract per-launch temporally deduplicated settled non-occluded keyframes
    kf = _extract_dedup_keyframes(train_bodies, archives, cell_mean=cell_mean, device=device)
    print(f"[build_bank_v1] extracted {len(kf['grid'])} settled non-occluded deduplicated keyframes", flush=True)

    # 5. Discover cross-launch medoid clusters in centered space
    raw_clusters = _discover_medoid_clusters(
        kf,
        device=device,
        neighbor_sim=args.neighbor_sim,
        cover_sim=args.cover_sim,
        min_launches=args.min_launches,
        max_clusters=args.max_clusters,
        num_protos=6,
    )
    print(f"[build_bank_v1] discovered {len(raw_clusters)} raw cross-launch clusters", flush=True)
    if not raw_clusters:
        raise RuntimeError("No clusters discovered — check neighbor_sim scale!")

    G_raw = len(raw_clusters)
    M = 6
    p_grid = torch.zeros((G_raw, M, 12, 768), dtype=torch.float16)
    p_depth = torch.zeros((G_raw, M, 12), dtype=torch.float32)
    p_valid = torch.zeros((G_raw, M), dtype=torch.bool)
    p_launches = []
    for gi, cl in enumerate(raw_clusters):
        for mi, idx in enumerate(cl["proto_indices"]):
            p_grid[gi, mi] = kf["grid"][idx]
            p_depth[gi, mi] = kf["depth"][idx]
            p_valid[gi, mi] = True
        p_launches.append(cl["proto_launches"])

    # 6. Leave-one-launch-out scoring on training bodies + scoring on live camera_challenge
    lolo_scores = _score_bodies_with_lolo(train_bodies, p_grid, p_depth, p_valid, p_launches, cell_mean, device=device, top_m=2)
    cam_scores = _score_camera_challenge(cam_data, p_grid, p_depth, p_valid, cell_mean, device=device, top_m=2)

    # Calibrate tau per cluster: lowest threshold in [0.54..0.72] where live passive+camera-sweep FP <= max_live_cam_fp
    # AND frame_hit_pct <= 14% (specific place, not half the level!)
    thresholds = np.full(G_raw, 0.58, dtype=np.float32)
    for gi in range(G_raw):
        best_tau = 0.72
        for cand_tau in [0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68, 0.72]:
            lc = _eval_live_cam_fp(cam_scores[:, :, gi], cam_data["fade"], cam_data["is_camera_arm"], cand_tau, post_coast_t=12, hold=3)
            # Check frame hit pct on LOLO training
            tot_h = sum(int(_causal_hits_1d(sc[:, gi], b["fade"], cand_tau, 3).sum()) for b, sc in zip(train_bodies, lolo_scores))
            tot_f = sum(len(sc) for sc in lolo_scores)
            h_pct = tot_h / max(1, tot_f)
            best_tau = cand_tau
            if lc["total_fp_rate"] <= args.max_live_cam_fp and h_pct <= 0.12:
                break
        thresholds[gi] = best_tau

    raw_metrics, raw_jacc = _evaluate_outcome_metrics(train_bodies, lolo_scores, cam_data, cam_scores, thresholds, hold=3, horizon=100)

    # 7. Filter & deduplicate
    keep, dropped = [], []
    order = sorted(
        range(G_raw),
        key=lambda i: (
            raw_metrics[i]["live_camera_challenge"]["total_fp_rate"],
            -raw_metrics[i]["launches_all"],
        ),
    )
    for gi in order:
        m = raw_metrics[gi]
        lc_fp = m["live_camera_challenge"]["total_fp_rate"]
        reason = None
        if m["launches_all"] < args.min_launches:
            reason = f"low_launches({m['launches_all']})"
        elif lc_fp > args.max_live_cam_fp:
            reason = f"live_cam_fp({lc_fp:.3f})"
        elif m["shuffle_hit_rate"] > 0.01 or m["shuffle_to_real_ratio"] > 0.15:
            reason = f"shuffle_fp({m['shuffle_hit_rate']:.4f},ratio={m['shuffle_to_real_ratio']:.2f})"
        elif m["frame_hit_pct"] > 18.0:
            reason = f"too_broad({m['frame_hit_pct']:.1f}%)"
        else:
            for kj in keep:
                if raw_jacc[gi, kj] > args.max_jaccard:
                    reason = f"duplicate_of_raw{kj}(jaccard={raw_jacc[gi, kj]:.2f})"
                    break
        if reason is None:
            keep.append(gi)
        else:
            dropped.append({"raw_id": gi, "reason": reason, "metrics": m})

    # Stable deterministic ordering by R0 noisy launch frequency descending
    keep = sorted(keep, key=lambda i: (-raw_metrics[i]["launches_r0_noisy"], -raw_metrics[i]["launches_all"]))
    G = len(keep)
    keys = [f"g_{i:02d}" for i in range(G)]
    kept_clusters = [raw_clusters[i] for i in keep]
    kept_metrics = [raw_metrics[i] for i in keep]
    kept_jacc = raw_jacc[np.ix_(keep, keep)] if G > 0 else np.zeros((0, 0))
    if G > 0:
        np.fill_diagonal(kept_jacc, 0.0)

    bank = OutcomeBank(
        keys=keys,
        proto_grid=p_grid[keep],
        proto_depth=p_depth[keep],
        proto_valid=p_valid[keep],
        thresholds=torch.tensor(thresholds[keep], dtype=torch.float32),
        cell_mean=cell_mean,
        hold_frames=3,
        trim_k=9,
        depth_w=0.15,
        top_m=2,
    )

    outcomes_list = []
    for i, (key, cl, m) in enumerate(zip(keys, kept_clusters, kept_metrics)):
        outcomes_list.append(
            {
                "key": key,
                "index": i,
                "threshold": m["tau"],
                "max_pairwise_jaccard": round(float(kept_jacc[i].max()), 3) if G > 1 else 0.0,
                "proto_launches": cl["proto_launches"],
                "proto_sources": [pm["source"] for pm in cl["proto_meta"]],
                "train_lolo_metrics": m,
            }
        )

    bank_sig = hashlib.sha256(
        json.dumps([o["proto_launches"] + [o["threshold"]] for o in outcomes_list], sort_keys=True).encode()
    ).hexdigest()[:16]

    outcomes_json = {
        "bank_version": "v1_centered_live_cam_filtered",
        "bank_sha256": bank_sig,
        "r0_sha256": args.r0_sha,
        "num_outcomes": G,
        "keys": keys,
        "criteria": {
            "backbone": "frozen TriEye DINOv3-ViT-B/16 (mean-centered 3x4 spatial cells, top-9 trimmed cosine) + Depth-Anything-V2-Small (3x4 depth cosine, w=0.15)",
            "multi_exemplar": "mean of top-2 distinct-launch prototypes (M<=6 per outcome)",
            "causal_persistence": "hold_frames=3 consecutive non-fade frames [t-2, t-1, t], zero future peeking, reset on first[t]",
            "filters": {
                "min_distinct_train_launches": args.min_launches,
                "max_live_camera_challenge_fp_rate": args.max_live_cam_fp,
                "max_pairwise_jaccard": args.max_jaccard,
                "max_shuffle_hit_rate": 0.01,
                "camera_challenge_post_coast_t": 12,
                "pad_neutral_decode": "pad[:,0] == STICK['center'](12) & A=B=Z=START=0",
            },
        },
        "training_sources": {
            "c1_folders": args.train_folders,
            "c1_launches": len(train_bodies),
            "r0_sha_matched_launches": n_r0_b,
            "live_camera_challenge": str(args.camera_challenge),
            "archive_sources": [t for t, p in arch_specs if p.exists()],
            "held_out_excluded": ["valid01", "valid02", "isolate0", "sample", "trial", "frozen", "test", "all exam*"],
        },
        "outcomes": outcomes_list,
        "dropped_candidates": dropped,
        "wall_s": round(time.time() - t0, 2),
    }

    bank.save(args.out, outcomes_json)
    if G > 0:
        _render_exemplars_sheet(kept_clusters, keys, args.out / "train_exemplars.jpg")

    print(f"\n[build_bank_v1] SAVED {G} outcomes to {args.out} (dropped {len(dropped)}, sha={bank_sig}, {time.time()-t0:.1f}s)")
    print(f"{'KEY':5s} {'TAU':5s} {'L_ALL':5s} {'L_R0':4s} {'HIT%':5s} {'NOISY_R0':8s} {'LIVE_CAM':10s} {'PAD_FP':7s} {'SHUF':6s} {'HURT':5s} {'OPEN':5s}")
    for o in outcomes_list:
        m = o["train_lolo_metrics"]
        lc = m["live_camera_challenge"]
        lc_s = f"{lc['total_flips']}/{lc['total_elig']}({lc['idle_flips']}+{lc['cam_sweep_flips']})"
        print(
            f"{o['key']:5s} {m['tau']:.2f}  {m['launches_all']:4d}  {m['launches_r0_noisy']:3d}  "
            f"{m['frame_hit_pct']:5.2f} {m['train_noisy_r0_100t_rate']:8.3f} {lc_s:10s} "
            f"{m['train_neutral_pad_fp_rate']:7.4f} {m['shuffle_hit_rate']:6.4f} {m['pre15_hurt_rate']:5.2f} {m['depth_openness']:+5.2f}"
        )
    if dropped:
        print("Dropped:")
        for d in dropped:
            m = d["metrics"]
            lc = m["live_camera_challenge"]
            print(f"  raw{d['raw_id']:2d}: {d['reason']} (L={m['launches_all']}, hit%={m['frame_hit_pct']}, live_cam={lc['total_flips']}/{lc['total_elig']})")


if __name__ == "__main__":
    main()
