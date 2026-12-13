"""Pure-pixel (H1/H6) Learned Directed Temporal Transition Detector (transition_bank_v1).

Requires a GENUINE VISIBLE BEFORE->AFTER PHYSICAL TRANSITION (A -> B), never a stationary state match:
1. Fine 5x6 spatial DINOv3-ViT-B/16 grid (30 cells, mean-centered, mild top-26/30 trim = 13% HUD/avatar
   tolerance so landmark walls/ramps/bridges/blocks cannot be dropped!) + 5x6 Depth-Anything-V2 geometry.
2. Unsupervised cross-launch directed transition discovery strictly from training launches:
   - Discovers tight, visually distinct cross-launch places P_0..P_{V-1}.
   - Extracts directed cross-launch transitions (A_k -> B_k) with large visual separation sim(A_k, B_k) < 0.30,
     strong directional asymmetry forward >> reverse, cross-launch repeatability, and zero camera-sweep flips.
3. Learned Causal Before->After Verifier MLP f_theta(z_pre, z_post, z_post - z_pre):
   - Compact PCA/SVD projection of centered 5x6 DINOv3 + 5x6 Depth -> 128-d general frame descriptor z.
   - Trained strictly on training launches with 4 explicit H6 hard-negative classes:
       (a) stationary / no-change pairs (z_pre ~ z_post),
       (b) live passive-idle & camera-sweep pairs (training split of camera_challenge),
       (c) exact time-reversed pairs (z_post -> z_pre),
       (d) cross-place / mismatched / frame-shuffled pairs.
4. Strictly causal blind scoring (rgb.npy + transitions.npz:first ONLY, zero future peeking, zero telemetry):
   - For single-probe or episodic rollouts, anchor z_pre at causal onset (e.g. t_anchor=min(t, anchor_idx)
     or causal rolling pre-state), verify BOTH learned transition probability >= tau_k AND explicit
     before-after separation sim(z_post, z_pre) < max_self_sim over hold=3 consecutive non-fade frames!
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation

DINO_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DEPTH_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
GRID_H, GRID_W = 15, 20
FINE_H, FINE_W = 5, 6  # 30 fine spatial cells (each pools 3x3 patches + mild horizontal overlap)
NUM_CELLS = FINE_H * FINE_W
DEPTH_HW = (210, 280)

_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def center_norm_fine(grid: torch.Tensor, cell_mean: torch.Tensor | None, joint_norm: bool = False) -> torch.Tensor:
    """Mean-center 5x6 spatial cells. When joint_norm=True, L2-normalize the whole 30xD tensor jointly so
    unique landmark cells (high residual from dataset mean) automatically outweigh repetitive grass/sky!"""
    g = grid.float()
    if cell_mean is not None:
        g = g - cell_mean.to(g.device, dtype=torch.float32)
    if joint_norm:
        flat = g.flatten(-2)
        nrm = flat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return (flat / nrm).view_as(g) * math.sqrt(NUM_CELLS)
    return F.normalize(g, dim=-1)


def fine_spatial_depth_sim(
    q_grid: torch.Tensor,   # [B, 30, D] centered & normalized
    q_depth: torch.Tensor,  # [B, 30] normalized
    p_grid: torch.Tensor,   # [P, 30, D] centered & normalized
    p_depth: torch.Tensor,  # [P, 30] normalized
    trim_k: int = 26,
    depth_w: float = 0.15,
    joint_norm: bool = False,
) -> torch.Tensor:
    """Fine 5x6 spatial-cell similarity + 5x6 depth cosine."""
    if joint_norm:
        # Exact joint cosine across all 30 landmark-weighted cells (scale back by 1/NUM_CELLS)
        qf = q_grid.float().flatten(1) * (1.0 / math.sqrt(NUM_CELLS))
        pf = p_grid.float().flatten(1) * (1.0 / math.sqrt(NUM_CELLS))
        vis_cos = qf @ pf.T
    else:
        cell_cos = torch.einsum("bcd,pcd->bpc", q_grid.float(), p_grid.float())
        vis_cos = torch.topk(cell_cos, k=min(trim_k, cell_cos.shape[-1]), dim=-1).values.mean(dim=-1)
    dep_cos = q_depth.float() @ p_depth.float().T
    return (1.0 - depth_w) * vis_cos + depth_w * dep_cos


class FineVisualEncoder:
    """Frozen H2-clean fine-grid (5x6) DINOv3 + Depth-Anything-V2 encoder (streaming O(batch) RAM)."""

    def __init__(self, device: str | torch.device = "cuda:0"):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.mean = _MEAN.to(self.device)
        self.std = _STD.to(self.device)
        self.dino = AutoModel.from_pretrained(DINO_NAME, dtype=self.dtype).to(self.device).eval().requires_grad_(False)
        self.depth = (
            AutoModelForDepthEstimation.from_pretrained(DEPTH_NAME, dtype=self.dtype)
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )

    @torch.inference_mode()
    def encode_batch(self, frames: np.ndarray) -> dict[str, torch.Tensor]:
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device, non_blocking=True)
        if x.ndim == 3:
            x = x[None]
        x_f = x.float()
        lum = x_f.mean(dim=(1, 2, 3))
        lum_std = x_f.std(dim=(1, 2, 3))
        is_fade = (lum < 14.0) | (lum > 232.0) | (lum_std < 18.0)
        dark_frac = (x_f.mean(dim=-1) < 20.0).float().mean(dim=(1, 2))
        is_occl = dark_frac > 0.42

        x_norm = (x_f.permute(0, 3, 1, 2).div_(255.0) - self.mean) / self.std
        d_all = self.dino(pixel_values=x_norm.to(self.dtype)).last_hidden_state
        patches = d_all[:, -(GRID_H * GRID_W) :, :].float()  # [B, 300, 768]
        cls_tok = F.normalize(d_all[:, 0, :].float(), dim=-1)
        p_map = patches.view(-1, GRID_H, GRID_W, patches.shape[-1]).permute(0, 3, 1, 2)  # [B, 768, 15, 20]
        g_fine = F.adaptive_avg_pool2d(p_map, (FINE_H, FINE_W)).flatten(2).transpose(1, 2)  # [B, 30, 768]
        g_fine = F.normalize(g_fine, dim=-1)

        x_dep = F.interpolate(x_norm, DEPTH_HW, mode="bilinear", align_corners=False).to(self.dtype)
        dep_raw = self.depth(pixel_values=x_dep).predicted_depth.float()
        dep_15x20 = F.interpolate(dep_raw.unsqueeze(1), (GRID_H, GRID_W), mode="bilinear", align_corners=False).squeeze(1)
        flat_d = dep_15x20.flatten(1)
        d_mean = flat_d.mean(dim=-1, keepdim=True)
        d_std = flat_d.std(dim=-1, keepdim=True).clamp(min=1e-4)
        d_norm = ((dep_15x20 - d_mean.view(-1, 1, 1)) / d_std.view(-1, 1, 1)).unsqueeze(1)
        d_fine = F.adaptive_avg_pool2d(d_norm, (FINE_H, FINE_W)).flatten(1)  # [B, 30]
        d_fine = F.normalize(d_fine, dim=-1)

        return {
            "grid": g_fine.to(torch.float16),      # [B, 30, 768]
            "cls": cls_tok.to(torch.float16),      # [B, 768]
            "depth": d_fine.to(torch.float32),     # [B, 30]
            "fade": is_fade,                       # [B] bool
            "occl": is_occl,                       # [B] bool
        }

    @torch.inference_mode()
    def encode_frames(self, frames: np.ndarray, batch_size: int = 128) -> dict[str, torch.Tensor]:
        gs, cs, ds, fds, ocs = [], [], [], [], []
        for i in range(0, len(frames), batch_size):
            o = self.encode_batch(frames[i : i + batch_size])
            gs.append(o["grid"].cpu())
            cs.append(o["cls"].cpu())
            ds.append(o["depth"].cpu())
            fds.append(o["fade"].cpu())
            ocs.append(o["occl"].cpu())
        return {
            "grid": torch.cat(gs, dim=0),
            "cls": torch.cat(cs, dim=0),
            "depth": torch.cat(ds, dim=0),
            "fade": torch.cat(fds, dim=0),
            "occl": torch.cat(ocs, dim=0),
        }


class TransitionVerifierNet(nn.Module):
    """Lightweight regularized before->after transition classifier on compact visual descriptors.

    Input: (z_pre [B, D], z_post [B, D], proto_scores_pre [B, V], proto_scores_post [B, V])
    Output: logits [B, K] for K discovered directed physical transitions (A_k -> B_k).
    """

    def __init__(self, z_dim: int, num_places: int, num_transitions: int, hidden: int = 192):
        super().__init__()
        in_dim = z_dim * 3 + num_places * 3 + 1  # [z_pre, z_post, z_post-z_pre, s_pre, s_post, s_post-s_pre, cos_pre_post]
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden // 2, num_transitions),
        )

    def forward(
        self,
        z_pre: torch.Tensor,
        z_post: torch.Tensor,
        s_pre: torch.Tensor,
        s_post: torch.Tensor,
    ) -> torch.Tensor:
        cos_pp = (F.normalize(z_pre, dim=-1) * F.normalize(z_post, dim=-1)).sum(dim=-1, keepdim=True)
        feat = torch.cat([z_pre, z_post, z_post - z_pre, s_pre, s_post, s_post - s_pre, cos_pp], dim=-1)
        return self.net(feat)


class TransitionBank:
    """Frozen fine-grid place prototypes + learned causal before->after transition verifier."""

    def __init__(
        self,
        place_keys: list[str],
        trans_keys: list[str],
        trans_pairs: list[tuple[int, int]],  # (src_place_idx, dst_place_idx)
        proto_grid: torch.Tensor,            # [V, M, 30, 768] f16 centered & norm
        proto_depth: torch.Tensor,           # [V, M, 30] f32
        proto_valid: torch.Tensor,           # [V, M] bool
        place_taus: torch.Tensor,            # [V] f32
        cell_mean: torch.Tensor,             # [30, 768] f32
        svd_basis: torch.Tensor,             # [30*768 + 30, Z] f32 -> compact frame descriptor z
        verifier_state: dict,
        trans_taus: torch.Tensor,            # [K] f32 probability thresholds
        max_self_sim: float = 0.50,          # require visible before->after change: sim(f_t, f_pre) < max_self_sim
        hold_frames: int = 3,
        trim_k: int = 26,
        depth_w: float = 0.15,
        top_m: int = 2,
        joint_norm: bool = False,
        meta: dict | None = None,
    ):
        self.place_keys = list(place_keys)
        self.trans_keys = list(trans_keys)
        self.trans_pairs = [(int(a), int(b)) for a, b in trans_pairs]
        self.proto_grid = proto_grid
        self.proto_depth = proto_depth
        self.proto_valid = proto_valid
        self.place_taus = place_taus.float()
        self.cell_mean = cell_mean.float()
        self.svd_basis = svd_basis.float()
        self.verifier_state = verifier_state
        self.trans_taus = trans_taus.float()
        self.max_self_sim = float(max_self_sim)
        self.hold_frames = int(hold_frames)
        self.trim_k = int(trim_k)
        self.depth_w = float(depth_w)
        self.top_m = int(top_m)
        self.joint_norm = bool(joint_norm)
        self.meta = meta or {}

        self.z_dim = int(self.svd_basis.shape[1])
        self.verifier = TransitionVerifierNet(self.z_dim, len(self.place_keys), len(self.trans_keys))
        self.verifier.load_state_dict(self.verifier_state)
        self.verifier.eval()

    def project_z(self, g_norm: torch.Tensor, d_norm: torch.Tensor, basis_dev: torch.Tensor) -> torch.Tensor:
        """Project centered 5x6 grid [B, 30, 768] + depth [B, 30] -> normalized z [B, Z]."""
        flat = torch.cat([g_norm.float().flatten(1) * (1.0 / np.sqrt(NUM_CELLS)), d_norm.float() * 0.35], dim=-1)
        return F.normalize(flat @ basis_dev, dim=-1)

    def save(self, bank_dir: Path, meta_json: dict):
        bank_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "place_keys": self.place_keys,
                "trans_keys": self.trans_keys,
                "trans_pairs": self.trans_pairs,
                "proto_grid": self.proto_grid.cpu(),
                "proto_depth": self.proto_depth.cpu(),
                "proto_valid": self.proto_valid.cpu(),
                "place_taus": self.place_taus.cpu(),
                "cell_mean": self.cell_mean.cpu(),
                "svd_basis": self.svd_basis.cpu(),
                "verifier_state": {k: v.cpu() for k, v in self.verifier.state_dict().items()},
                "trans_taus": self.trans_taus.cpu(),
                "max_self_sim": self.max_self_sim,
                "hold_frames": self.hold_frames,
                "trim_k": self.trim_k,
                "depth_w": self.depth_w,
                "top_m": self.top_m,
                "joint_norm": self.joint_norm,
            },
            bank_dir / "transition_bank.pt",
        )
        (bank_dir / "transitions.json").write_text(json.dumps(meta_json, indent=2) + "\n")

    @classmethod
    def load(cls, bank_dir: Path) -> "TransitionBank":
        ck = torch.load(bank_dir / "transition_bank.pt", map_location="cpu", weights_only=False)
        meta = json.loads((bank_dir / "transitions.json").read_text()) if (bank_dir / "transitions.json").exists() else {}
        return cls(
            place_keys=ck["place_keys"],
            trans_keys=ck["trans_keys"],
            trans_pairs=ck["trans_pairs"],
            proto_grid=ck["proto_grid"],
            proto_depth=ck["proto_depth"],
            proto_valid=ck["proto_valid"],
            place_taus=ck["place_taus"],
            cell_mean=ck["cell_mean"],
            svd_basis=ck["svd_basis"],
            verifier_state=ck["verifier_state"],
            trans_taus=ck["trans_taus"],
            max_self_sim=ck["max_self_sim"],
            hold_frames=ck["hold_frames"],
            trim_k=ck["trim_k"],
            depth_w=ck["depth_w"],
            top_m=ck["top_m"],
            joint_norm=ck.get("joint_norm", False),
            meta=meta,
        )

    @torch.inference_mode()
    def score_rollout(
        self,
        rgb: np.ndarray,          # [T+1, N, H, W, 3] uint8 (mmap safe!)
        first: np.ndarray,        # [T+1, N] bool
        encoder: FineVisualEncoder,
        anchor_tick: int = 3,     # causal pre-decision anchor for single-probe windows (never uses >t!)
        batch_size: int = 128,
    ) -> dict[str, np.ndarray]:
        """Strictly causal blind scoring -> trans_hits [T+1,N,K], pre_A [T+1,N,K], place_hits [T+1,N,V], trans_probs [T+1,N,K]."""
        t_plus, n, h, w, c = rgb.shape
        V, M = self.proto_grid.shape[:2]
        K = len(self.trans_keys)
        dev = encoder.device

        p_grid = self.proto_grid.view(V * M, NUM_CELLS, -1).to(dev)
        p_depth = self.proto_depth.view(V * M, -1).to(dev)
        p_valid = self.proto_valid.to(dev)
        c_mean = self.cell_mean.to(dev)
        basis = self.svd_basis.to(dev)
        ver = self.verifier.to(dev).eval()
        k_use = min(self.top_m, M)
        valid_cnt = p_valid.sum(dim=-1).clamp(min=1, max=k_use).float()
        top_mask = torch.arange(k_use, device=dev).view(1, 1, k_use) < valid_cnt.view(1, V, 1)

        place_scores = np.empty((t_plus, n, V), dtype=np.float32)
        z_all = np.empty((t_plus, n, self.z_dim), dtype=np.float32)
        fade = np.empty((t_plus, n), dtype=bool)
        occl = np.empty((t_plus, n), dtype=bool)

        t_step = max(1, batch_size // max(1, n))
        for t0 in range(0, t_plus, t_step):
            t1 = min(t_plus, t0 + t_step)
            chunk = np.array(rgb[t0:t1], copy=True).reshape((t1 - t0) * n, h, w, c)
            ps_l, z_l, f_l, o_l = [], [], [], []
            for j in range(0, len(chunk), batch_size):
                enc = encoder.encode_batch(chunk[j : j + batch_size])
                qg = center_norm_fine(enc["grid"], c_mean, joint_norm=self.joint_norm)
                sim = fine_spatial_depth_sim(
                    qg, enc["depth"], p_grid, p_depth, self.trim_k, self.depth_w, joint_norm=self.joint_norm
                ).view(-1, V, M)
                sim = sim.masked_fill(~p_valid.unsqueeze(0), -2.0)
                tv = torch.topk(sim, k=k_use, dim=-1).values
                sc = (tv * top_mask).sum(dim=-1) / valid_cnt.view(1, V)
                z = self.project_z(qg, enc["depth"], basis)
                ps_l.append(sc.cpu().numpy())
                z_l.append(z.cpu().numpy())
                f_l.append(enc["fade"].cpu().numpy())
                o_l.append(enc["occl"].cpu().numpy())
            place_scores[t0:t1] = np.concatenate(ps_l, axis=0).reshape(t1 - t0, n, V)
            z_all[t0:t1] = np.concatenate(z_l, axis=0).reshape(t1 - t0, n, self.z_dim)
            fade[t0:t1] = np.concatenate(f_l, axis=0).reshape(t1 - t0, n)
            occl[t0:t1] = np.concatenate(o_l, axis=0).reshape(t1 - t0, n)

        # Causal place hits (hold_frames consecutive non-fade, non-occl frames)
        p_tau = self.place_taus.cpu().numpy().reshape(1, 1, V)
        p_raw = (place_scores >= p_tau) & (~fade[:, :, None]) & (~occl[:, :, None])
        place_hits = np.zeros((t_plus, n, V), dtype=bool)
        run_p = np.zeros((n, V), dtype=np.int16)
        for t in range(t_plus):
            if first[t].any():
                run_p[first[t]] = 0
            run_p = np.where(p_raw[t], np.minimum(run_p + 1, self.hold_frames), 0)
            place_hits[t] = run_p >= self.hold_frames

        # Strictly causal pre-anchor state per body: at episode start, lock anchor when age == anchor_tick (or rolling before that)
        # Never peeks into > t! For long episodes, also track latest verified source place A_k per body!
        trans_probs = np.zeros((t_plus, n, K), dtype=np.float32)
        trans_hits = np.zeros((t_plus, n, K), dtype=bool)
        pre_A = np.zeros((t_plus, n, K), dtype=bool)
        src_idx = np.array([a for a, _ in self.trans_pairs], dtype=np.int64)
        dst_idx = np.array([b for _, b in self.trans_pairs], dtype=np.int64)
        t_tau = self.trans_taus.cpu().numpy().reshape(1, K)

        # Per-body causal anchor z_anchor [N, Z], s_anchor [N, V], and per-transition seen_src_z [N, K, Z]
        ep_age = np.zeros(n, dtype=np.int32)
        z_anc = np.zeros((n, self.z_dim), dtype=np.float32)
        s_anc = np.zeros((n, V), dtype=np.float32)
        run_t = np.zeros((n, K), dtype=np.int16)
        seen_src = np.zeros((n, K), dtype=bool)

        for t in range(t_plus):
            f_t = first[t]
            if f_t.any():
                ep_age[f_t] = 0
                z_anc[f_t] = z_all[t, f_t]
                s_anc[f_t] = place_scores[t, f_t]
                run_t[f_t] = 0
                seen_src[f_t] = False

            # Update causal anchor up through anchor_tick (strictly <= t!)
            upd = ep_age <= anchor_tick
            if upd.any():
                z_anc[upd] = z_all[t, upd]
                s_anc[upd] = place_scores[t, upd]

            # Track source-place precondition observable at <= t (2-frame causal match of src_idx)
            in_src = place_scores[t][:, src_idx] >= p_tau[0, 0, src_idx][None, :]
            in_src &= (~fade[t, :, None]) & (~occl[t, :, None])
            pre_A[t] = in_src
            # Only lock seen_src from strictly earlier frames (not the destination frame itself!)
            prev_seen_src = seen_src.copy()

            # Compute learned transition probability p(z_anc -> z_t) strictly causally!
            zt_t = torch.from_numpy(z_all[t]).to(dev)
            za_t = torch.from_numpy(z_anc).to(dev)
            st_t = torch.from_numpy(place_scores[t]).to(dev)
            sa_t = torch.from_numpy(s_anc).to(dev)
            logits = ver(za_t, zt_t, sa_t, st_t)
            probs = torch.sigmoid(logits).cpu().numpy()  # [N, K]
            trans_probs[t] = probs

            # Explicit visible before->after change check in z-space
            z_cos = (z_all[t] * z_anc).sum(axis=-1, keepdims=True)  # [N, 1]
            changed = z_cos < self.max_self_sim
            # Destination place match + learned transition verifier + visible change + strictly after anchor_tick
            dst_ok = place_scores[t][:, dst_idx] >= (p_tau[0, 0, dst_idx][None, :] - 0.04)
            raw_t = (
                (probs >= t_tau)
                & changed
                & dst_ok
                & (ep_age[:, None] > anchor_tick)
                & (~fade[t, :, None])
                & (~occl[t, :, None])
            )
            run_t = np.where(raw_t, np.minimum(run_t + 1, self.hold_frames), 0)
            trans_hits[t] = run_t >= self.hold_frames

            # Update seen_src for future ticks
            seen_src |= in_src
            ep_age += 1

        return {
            "trans_hits": trans_hits,      # [T+1, N, K] bool (primary directed before->after transition hits!)
            "pre_A": pre_A,                # [T+1, N, K] bool (source precondition observable at <= t!)
            "place_hits": place_hits,      # [T+1, N, V] bool (fine 5x6 places)
            "trans_probs": trans_probs,    # [T+1, N, K] f32
        }
