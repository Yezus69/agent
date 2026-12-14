"""Subproblem B: Compiled Information-Theoretic Subgoal Brain + Async Grounded System 2 (H1-H7 strict).

Two-timescale general embodied architecture (zero telemetry, zero SM64 logic, >= 10 Hz non-blocking):
  1. `SubgoalBrainNet` (< 1 ms GPU): Deep-Ensemble (K=5) with Osband randomized frozen priors scoring
     all 3D-grounded affordance candidates extracted from SpatialEye3D + SpatialMemory3D. Predicts
     multi-step Bellman Q-value, causal progress probability, causal failure/hazard probability, and
     BALD epistemic mutual information I(Y; theta | s, c).
  2. `AsyncSystem2VLM`: Non-blocking background local VLM (Qwen4-35B on GPU 2, $0 cost) grounded via
     3D Set-of-Mark (SoM) overlays + game manual brief + negative causal memory. Replies are latency-
     compensated by anchoring chosen candidates to their exact 3D world coordinates from request time.
  3. `EmbodiedBrainArm`: Unified 10 Hz real-time arm combining SpatialEye3D, Gate 1.5 Motor,
     SpatialMemory3D, ModalAndCausalMonitor (pure-pixel Indicators + modal freeze), SubgoalBrainNet,
     and epistemic-gated AsyncSystem2VLM. Supports `solo` (0 VLM), `epistemic`, and `explore` modes.
"""

from __future__ import annotations

import base64
import io
import json
import math
import queue
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from couch.adapter.base import STICK
from couch.brain.dynamic_actors import DynamicActorTracker3D
from couch.brain.local_map3d import LocalSpatialMap3D, TraversabilityNet3D, load_traversability_net
from couch.brain.motor.arm import Gate1MotorArm
from couch.brain.motor.tracker3d import EGO_DIM, GRID_H, GRID_W, _lift_uv_to_grav, extract_ego_vec
from couch.brain.spatial3d import SpatialEye3D, SpatialState3D, grav_to_world, world_to_grav
from couch.brain.spatial_memory import (
    Candidate3D,
    ModalAndCausalMonitor,
    SpatialMemory3D,
    _patch_at_uv,
    extract_3d_affordances,
    verify_subgoal_outcome,
)
from couch.configs import load as load_cfg

CTX_DIM = 8
EGO_CTX_DIM = EGO_DIM + CTX_DIM  # 24
CAND_DIM = 44
EXEC_MODES = ("goto", "enter", "interact")
EXEC_MODE_IDX = {m: i for i, m in enumerate(EXEC_MODES)}


def _binary_entropy(p: torch.Tensor) -> torch.Tensor:
    pc = p.clamp(1e-5, 1.0 - 1e-5)
    return -(pc * pc.log() + (1.0 - pc) * (1.0 - pc).log())


class _EnsembleMLP(nn.Module):
    """Vectorized K-member MLP executing all ensemble heads in one fused GPU matmul."""

    def __init__(self, k_ens: int, d_in: int, d_hid: int, d_out: int):
        super().__init__()
        self.k_ens = int(k_ens)
        self.w1 = nn.Parameter(torch.empty(k_ens, d_in, d_hid))
        self.b1 = nn.Parameter(torch.zeros(k_ens, d_hid))
        self.w2 = nn.Parameter(torch.empty(k_ens, d_hid, d_out))
        self.b2 = nn.Parameter(torch.zeros(k_ens, d_out))
        for k in range(k_ens):
            nn.init.kaiming_uniform_(self.w1[k], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[k], a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, d_in) -> (B, K_ens, N, d_out)."""
        h = torch.einsum("bni,kid->bknd", x, self.w1) + self.b1[None, :, None, :]
        h = F.silu(h)
        return torch.einsum("bknd,kdo->bkno", h, self.w2) + self.b2[None, :, None, :]


class SubgoalBrainNet(nn.Module):
    """Fast (< 1 ms) Deep-Ensemble 3D Affordance Value, Semantic Preference & Causal Safety Brain (Osband Priors).

    v3 (out_dim=4) factorizes local physics from structural task value & semantic preference:
      - ch 0: sem_logit  (Causal-filtered ListNet S2/breakthrough preference)
      - ch 1: fail_logit (Local physical blockage / hazard / backtrack / locked probability)
      - ch 2: q_val      (Structural task value Q_task via conservative Bellman stitching + structural MC)
      - ch 3: prog_logit (Local executability / reachability)
    Legacy v1/v2 (out_dim=3) checkpoints remain loadable seamlessly.
    """

    def __init__(
        self,
        dino_dim: int = 12,
        k_ens: int = 5,
        prior_scale: float = 0.45,
        hidden: int = 128,
        cand_dim: int = CAND_DIM,
        out_dim: int = 4,
    ):
        super().__init__()
        self.dino_dim = int(dino_dim)
        self.k_ens = int(k_ens)
        self.prior_scale = float(prior_scale)
        self.hidden = int(hidden)
        self.cand_dim = int(cand_dim)
        self.out_dim = int(out_dim)

        self.register_buffer("pca_mean", torch.zeros(768))
        self.register_buffer("pca_proj", torch.zeros(768, self.dino_dim))
        self.register_buffer("pca_ready", torch.tensor(False))
        self.register_buffer("trained_updates", torch.tensor(0, dtype=torch.long))
        # Conformal / Empirical-Bayes epistemic calibration thresholds (auto-fit on held-out val during training!)
        self.register_buffer("calib_q_std", torch.tensor(0.32))
        self.register_buffer("calib_bald", torch.tensor(0.06))
        self.register_buffer("calib_evoi", torch.tensor(0.14))
        self.register_buffer("calib_choice_bald", torch.tensor(0.10))

        # 2D spatial encoder preserving 15x20 geometry for exact bilinear sampling at candidate (u, v)
        self.geo_enc = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.sem_drop = nn.Dropout2d(0.35)
        self.sem_enc = nn.Sequential(
            nn.Conv2d(self.dino_dim, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
        )
        self.ctx_enc = nn.Sequential(
            nn.Linear(EGO_CTX_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        # Global scene summary (mean + max pool of 48-ch map -> 96 + 64 = 160 -> 128)
        self.global_proj = nn.Sequential(
            nn.Linear(48 * 2 + 64, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        # Candidate joint embedding: global(128) + local_bilinear(48) + cand_feat(cand_dim)
        self.cand_proj = nn.Sequential(
            nn.Linear(128 + 48 + self.cand_dim, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        # True Osband et al. (2018) raw-input randomized prior: operates directly on non-collapsed raw
        # [ego_ctx (24), local raw (grid_12 + dino_pca), cand_feats (cand_dim)] so OOD scenes CANNOT
        # collapse through LayerNorm/shared trunk bottlenecks!
        self.raw_prior_dim = EGO_CTX_DIM + 12 + self.dino_dim + self.cand_dim
        self.use_raw_prior = bool(self.out_dim >= 4)
        ens_in = (self.hidden + self.raw_prior_dim) if self.use_raw_prior else self.hidden
        pr_in = self.raw_prior_dim if self.use_raw_prior else self.hidden

        # K-member trainable ensemble + frozen Osband randomized prior heads
        self.ens_head = _EnsembleMLP(self.k_ens, ens_in, 96, self.out_dim)
        self.prior_head = _EnsembleMLP(self.k_ens, pr_in, 64, self.out_dim)
        for p in self.prior_head.parameters():
            p.requires_grad_(False)

        self.mode_head = nn.Sequential(
            nn.Linear(self.hidden, 64),
            nn.SiLU(),
            nn.Linear(64, len(EXEC_MODES)),
        )

    @torch.no_grad()
    def copy_pca_from(self, mean: torch.Tensor, proj: torch.Tensor):
        self.pca_mean.copy_(mean.to(self.pca_mean.device))
        self.pca_proj.copy_(proj.to(self.pca_proj.device))
        self.pca_ready.fill_(True)

    @torch.no_grad()
    def project_dino(self, dino_patches: torch.Tensor) -> torch.Tensor:
        if not bool(self.pca_ready.item()):
            shape = dino_patches.shape[:-3] + (self.dino_dim, GRID_H, GRID_W)
            return torch.zeros(shape, device=dino_patches.device, dtype=torch.float32)
        x = dino_patches.float() - self.pca_mean
        z = torch.matmul(x, self.pca_proj).clamp(-4.0, 4.0)
        return z.movedim(-1, -3).contiguous()

    def forward(
        self,
        grid_15x20: torch.Tensor,
        dino_pca: torch.Tensor,
        ego_ctx: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_uv: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward pass over B scenes x N candidate 3D affordances."""
        g_map = self.geo_enc(grid_15x20)  # (B, 32, 15, 20)
        s_in = self.sem_drop(dino_pca) if self.training else dino_pca
        if self.training:
            s_in = s_in + 0.08 * torch.randn_like(s_in)
        s_map = self.sem_enc(s_in)  # (B, 16, 15, 20)
        f_map = torch.cat([g_map, s_map], dim=1)  # (B, 48, 15, 20)

        f_mean = f_map.mean(dim=(-2, -1))
        f_max = f_map.amax(dim=(-2, -1))
        c_emb = self.ctx_enc(ego_ctx)
        z_glob = self.global_proj(torch.cat([f_mean, f_max, c_emb], dim=-1))  # (B, 128)

        # Bilinearly sample exact local 3D + semantic features at each candidate's (u, v)
        B, N, _ = cand_uv.shape
        uv_grid = (cand_uv * 2.0 - 1.0).clamp(-1.0, 1.0).unsqueeze(2)  # (B, N, 1, 2)
        f_loc = F.grid_sample(f_map, uv_grid, mode="bilinear", padding_mode="border", align_corners=False)
        f_loc = f_loc.squeeze(-1).transpose(1, 2)  # (B, N, 48)

        z_exp = z_glob.unsqueeze(1).expand(B, N, -1)
        h_c = self.cand_proj(torch.cat([z_exp, f_loc, cand_feats], dim=-1))  # (B, N, hidden)

        if self.use_raw_prior:
            raw_map = torch.cat([grid_15x20, dino_pca], dim=1)  # (B, 12 + dino_dim, 15, 20)
            raw_loc = F.grid_sample(raw_map, uv_grid, mode="bilinear", padding_mode="border", align_corners=False)
            raw_loc = raw_loc.squeeze(-1).transpose(1, 2)  # (B, N, 12 + dino_dim)
            ctx_exp = ego_ctx.unsqueeze(1).expand(B, N, -1)
            x_raw = torch.cat([ctx_exp, raw_loc, cand_feats], dim=-1)  # (B, N, raw_prior_dim)
            ens_raw = self.ens_head(torch.cat([h_c, x_raw], dim=-1))
            with torch.no_grad():
                pr_raw = self.prior_head(x_raw)
        else:
            ens_raw = self.ens_head(h_c)  # (B, K, N, out_dim)
            with torch.no_grad():
                pr_raw = self.prior_head(h_c.detach())
        out = ens_raw + self.prior_scale * pr_raw

        if self.out_dim >= 4:
            return dict(
                sem_logits=out[..., 0],  # (B, K, N)
                fail_logits=out[..., 1],  # (B, K, N)
                q_vals=out[..., 2],  # (B, K, N)
                prog_logits=out[..., 3],  # (B, K, N)
                mode_logits=self.mode_head(h_c),  # (B, N, 3)
            )
        return dict(
            sem_logits=None,
            prog_logits=out[..., 0],  # (B, K, N)
            fail_logits=out[..., 1],  # (B, K, N)
            q_vals=out[..., 2],  # (B, K, N)
            mode_logits=self.mode_head(h_c),  # (B, N, 3)
        )

    @torch.inference_mode()
    def score_candidates(
        self,
        grid_15x20: torch.Tensor,
        dino_pca: torch.Tensor,
        ego_ctx: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_uv: torch.Tensor,
        cands: list[Candidate3D],
        q_std_thr: float | None = None,
        bald_thr: float | None = None,
        evoi_thr: float | None = None,
        choice_bald_thr: float | None = None,
    ) -> dict:
        """Compute decomposed ensemble utility, Choice-BALD I(C*; theta | s), EVOI, and conformal epistemic gate."""
        if q_std_thr is None:
            q_std_thr = float(self.calib_q_std.item())
        if bald_thr is None:
            bald_thr = float(self.calib_bald.item())
        if evoi_thr is None:
            evoi_thr = float(self.calib_evoi.item())
        if choice_bald_thr is None:
            choice_bald_thr = float(self.calib_choice_bald.item())

        out = self.forward(grid_15x20, dino_pca, ego_ctx, cand_feats, cand_uv)
        p_prog_k = torch.sigmoid(out["prog_logits"][0])  # (K, N)
        p_fail_k = torch.sigmoid(out["fail_logits"][0])  # (K, N)
        q_k = out["q_vals"][0]  # (K, N)
        mode_probs = F.softmax(out["mode_logits"][0], dim=-1)  # (N, 3)

        p_prog = p_prog_k.mean(dim=0)  # (N,)
        p_fail = p_fail_k.mean(dim=0)  # (N,)
        q_mean = q_k.mean(dim=0)  # (N,)
        q_std = q_k.std(dim=0, unbiased=False)  # (N,)
        bald_mi = (_binary_entropy(p_prog) - _binary_entropy(p_prog_k).mean(dim=0)).clamp_min(0.0)

        is_trained = int(self.trained_updates.item()) >= 100
        n = len(cands)
        nov_bonus = torch.tensor(
            [min(c.novelty_m / 6.0, 1.0) if c.is_spatial else 0.0 for c in cands],
            device=q_mean.device,
            dtype=torch.float32,
        )
        fail_pen = torch.tensor(
            [
                2.5 * c.fail_count
                + (1.8 if c.is_entry_portal else 0.0)
                + (1.35 if c.path_blocked else 0.0)
                + 0.25 * max(0.0, float(c.detour_ratio) - 1.5)
                for c in cands
            ],
            device=q_mean.device,
            dtype=torch.float32,
        )
        kind_prior = torch.tensor(
            [
                dict(
                    opening=0.85,
                    wall_feature=0.65,
                    ledge=0.55,
                    path=0.40,
                    object=0.35,
                    back=0.20,
                    look_l=-0.10,
                    look_r=-0.10,
                    confirm=-0.50,
                    recover=-0.30,
                ).get(c.kind, 0.0)
                for c in cands
            ],
            device=q_mean.device,
            dtype=torch.float32,
        )

        has_sem = out["sem_logits"] is not None
        if has_sem:
            sem_k = out["sem_logits"][0]  # (K, N)
            sem_logp_k = F.log_softmax(sem_k, dim=-1)
            sem_prob = F.softmax(sem_k, dim=-1).mean(dim=0)  # (N,)
        else:
            sem_logp_k = torch.zeros_like(q_k)
            sem_prob = torch.full((n,), 1.0 / max(n, 1), device=q_mean.device)

        if is_trained:
            if has_sem:
                # Decomposed decision utility per ensemble head k: structural Q + semantic prior - failure risk
                util_k = q_k + 0.90 * sem_logp_k - 2.0 * p_fail_k + 0.10 * nov_bonus[None, :] - fail_pen[None, :]
            else:
                util_k = q_k + 1.2 * p_prog_k - 1.8 * p_fail_k + 0.20 * nov_bonus[None, :] - fail_pen[None, :]
            util = util_k.mean(dim=0)
        else:
            util = kind_prior + 0.35 * nov_bonus - fail_pen
            util_k = util[None, :].expand(self.k_ens, -1)

        best_i = int(torch.argmax(util).item()) if n > 0 else 0
        best_q = float(q_mean[best_i].item())
        best_q_std = float(q_std[best_i].item())
        best_bald = float(bald_mi[best_i].item())
        best_prog = float(p_prog[best_i].item())
        best_fail = float(p_fail[best_i].item())
        best_sem_prob = float(sem_prob[best_i].item())

        # Exact Information-Theoretic Decision Epistemics across K ensemble heads:
        # 1) Choice-BALD I(C*; theta | s) = H(E_k[pi_k]) - E_k[H(pi_k)]  (nats of info about optimal choice)
        # 2) Howard EVOI(s) = E_k[max_c U_k(c) - U_k(c*)] >= 0            (expected decision regret of acting now)
        pi_k = F.softmax(1.5 * util_k, dim=-1).clamp(1e-6, 1.0)  # (K, N)
        pi_bar = pi_k.mean(dim=0).clamp(1e-6, 1.0)
        h_bar = -(pi_bar * pi_bar.log()).sum()
        h_k = -(pi_k * pi_k.log()).sum(dim=-1).mean()
        choice_bald = float((h_bar - h_k).clamp_min(0.0).item())
        evoi = float((util_k.max(dim=-1).values - util_k[:, best_i]).mean().clamp_min(0.0).item())

        if has_sem:
            is_confident = bool(
                is_trained
                and evoi <= evoi_thr
                and choice_bald <= choice_bald_thr
                and best_q_std < q_std_thr
                and best_fail <= 0.35
                and (best_sem_prob >= 0.28 or best_q >= 0.35)
                and cands[best_i].fail_count == 0
            )
        else:
            is_confident = bool(
                is_trained
                and best_q_std < q_std_thr
                and best_bald < bald_thr
                and best_prog >= 0.45
                and best_fail <= 0.38
                and cands[best_i].fail_count == 0
            )

        best_mode = cands[best_i].default_mode
        if is_trained and cands[best_i].is_spatial:
            m_idx = int(torch.argmax(mode_probs[best_i]).item())
            if float(mode_probs[best_i, m_idx].item()) > 0.60:
                best_mode = EXEC_MODES[m_idx]

        return dict(
            best_idx=best_i,
            best_mode=best_mode,
            utility=util.cpu().numpy(),
            q_mean=q_mean.cpu().numpy(),
            q_std=q_std.cpu().numpy(),
            p_prog=p_prog.cpu().numpy(),
            p_fail=p_fail.cpu().numpy(),
            sem_prob=sem_prob.cpu().numpy(),
            bald_mi=bald_mi.cpu().numpy(),
            best_q=best_q,
            best_q_std=best_q_std,
            best_bald=best_bald,
            best_prog=best_prog,
            best_fail=best_fail,
            best_sem_prob=best_sem_prob,
            evoi=evoi,
            choice_bald=choice_bald,
            is_trained=is_trained,
            is_confident=is_confident,
        )


def save_subgoal_brain(path: str | Path, net: SubgoalBrainNet, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            version="subgoal_brain_v3" if net.out_dim >= 4 else "subgoal_brain_v2",
            dino_dim=net.dino_dim,
            cand_dim=net.cand_dim,
            out_dim=net.out_dim,
            k_ens=net.k_ens,
            prior_scale=net.prior_scale,
            hidden=net.hidden,
            state_dict=net.state_dict(),
            meta=meta or {},
        ),
        path,
    )


def load_subgoal_brain(path: str | Path, device: str | torch.device = "cuda:0") -> tuple[SubgoalBrainNet, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    sd = ckpt["state_dict"]
    # Infer cand_dim & out_dim cleanly from checkpoint weight shapes for seamless v1/v2/v3 compatibility
    inferred_cd = int(sd["cand_proj.0.weight"].shape[1] - 176) if "cand_proj.0.weight" in sd else 40
    inferred_od = int(sd["ens_head.b2"].shape[-1]) if "ens_head.b2" in sd else 3
    net = SubgoalBrainNet(
        dino_dim=int(ckpt.get("dino_dim", 12)),
        k_ens=int(ckpt.get("k_ens", 5)),
        prior_scale=float(ckpt.get("prior_scale", 0.45)),
        hidden=int(ckpt.get("hidden", 128)),
        cand_dim=int(ckpt.get("cand_dim", inferred_cd)),
        out_dim=int(ckpt.get("out_dim", inferred_od)),
    ).to(device)
    net.load_state_dict(sd, strict=False)
    net.eval()
    return net, ckpt


def render_som_image(frame_rgb: np.ndarray, spatial_cands: list[Candidate3D], scale: int = 2) -> Image.Image:
    """Overlay crisp numbered 3D Set-of-Mark affordance circles ONLY on genuinely in-view 3D targets."""
    H, W = frame_rgb.shape[:2]
    im = Image.fromarray(frame_rgb).resize((W * scale, H * scale), Image.Resampling.BILINEAR)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    colors = {
        "opening": (0, 255, 128),
        "wall_feature": (255, 90, 255),
        "object": (255, 175, 0),
        "ledge": (80, 210, 255),
        "path": (255, 255, 80),
        "back": (255, 110, 110),
    }
    for c in spatial_cands:
        if not getattr(c, "in_view", True):
            continue
        x = int(np.clip(c.uv[0], 0.04, 0.96) * W * scale)
        y = int(np.clip(c.uv[1], 0.06, 0.94) * H * scale)
        col = (140, 140, 140) if c.fail_count > 0 else colors.get(c.kind, (255, 255, 255))
        r = 12
        dr.ellipse([x - r, y - r, x + r, y + r], fill=(0, 0, 0), outline=col, width=2)
        dr.text((x - 4, y - 8), str(c.cid), fill=col, font=font)
    return im


class AsyncSystem2VLM:
    """Non-blocking background local VLM strategist (H5/H7 strict: localhost only, $0 cost, never blocks 10 Hz)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8792",
        model: str = "Qwen/Qwen4-35B-A3B-FP8",
        brief: str = "",
        timeout_s: float = 12.0,
    ):
        host = urlparse(url).hostname
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"H7 violation: AsyncSystem2VLM requires localhost URL, got {url!r}")
        self.endpoint = url.rstrip("/") + "/v1/chat/completions"
        self.model = str(model)
        self.brief = str(brief)[:2000]
        self.timeout_s = float(timeout_s)

        self._in_q: queue.Queue = queue.Queue(maxsize=1)
        self._out_q: queue.Queue = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._busy = threading.Event()
        self._req_seq = 0
        self.total_calls = 0
        self.parse_errors = 0
        self.latencies_ms: list[float] = []

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        return self._busy.is_set()

    def request(
        self,
        body_idx: int,
        frame_rgb: np.ndarray,
        cands: list[Candidate3D],
        memory_text: str,
        modal_info: dict,
        scene_cut_seq: int,
        st_ref: SpatialState3D | None = None,
    ) -> int | None:
        """Non-blocking dispatch (< 0.5 ms); drops cleanly if a request is already in flight."""
        if self._busy.is_set():
            return None
        spatial = [c for c in cands if c.is_spatial]
        self._req_seq += 1
        req_id = self._req_seq
        payload = dict(
            req_id=req_id,
            body_idx=body_idx,
            frame_rgb=frame_rgb.copy(),
            spatial=spatial,
            all_cands=list(cands),
            st_ref=st_ref,
            memory_text=memory_text,
            modal_info=dict(
                is_menu=modal_info.get("is_menu", False),
                is_modal=modal_info.get("is_modal", False),
                in_fluid=modal_info.get("in_fluid", False),
                health_alert=modal_info.get("health_alert", False),
                resource_visible=modal_info.get("resource_visible", False),
            ),
            scene_cut_seq=scene_cut_seq,
        )
        try:
            self._busy.set()
            self._in_q.put_nowait(payload)
            return req_id
        except queue.Full:
            self._busy.clear()
            return None

    def poll(self) -> dict | None:
        try:
            return self._out_q.get_nowait()
        except queue.Empty:
            return None

    def _build_prompt(self, spatial: list[Candidate3D], memory_text: str, modal_info: dict) -> str:
        lines = []
        for c in spatial:
            tags = []
            if c.is_entry_portal:
                tags.append("ENTRY_EXIT_DOOR_AVOID")
            if c.fail_count > 0:
                tags.append(f"FAILED_BEFORE:{c.fail_reason}x{c.fail_count}")
            if c.success_count > 0:
                tags.append(f"SUCCEEDED_BEFORE:x{c.success_count}")
            if c.path_blocked:
                tags.append("BEHIND_BARRIER")
            elif not c.los_clear or c.detour_ratio > 1.25:
                tags.append(f"DETOUR_{c.detour_ratio:.1f}x")
            else:
                tags.append("CLEAR_PATH")
            if c.is_memory_frontier:
                tags.append("REMEMBERED_FRONTIER")
            if not getattr(c, "in_view", True):
                ang = math.degrees(math.atan2(float(c.rel_grav[0]), float(c.rel_grav[2])))
                if abs(ang) > 130.0:
                    tags.append("OFF_SCREEN_BEHIND")
                elif ang < 0.0:
                    tags.append("OFF_SCREEN_LEFT")
                else:
                    tags.append("OFF_SCREEN_RIGHT")
            if c.novelty_m >= 3.5:
                tags.append(f"UNEXPLORED+{c.novelty_m:.0f}m")
            tag_s = (" [" + ", ".join(tags) + "]") if tags else ""
            lines.append(f"  [{c.cid}] {c.kind} dist={c.dist_m:.1f}m height={c.dy_m:+.1f}m{tag_s}")
        cand_block = "\n".join(lines) if lines else "  (no spatial targets visible — use look or confirm)"
        alerts = []
        if modal_info.get("is_menu") or modal_info.get("is_modal"):
            alerts.append("MODAL_DIALOG_OR_MENU_ACTIVE -> use confirm!")
        if modal_info.get("in_fluid"):
            alerts.append("IN_WATER_OR_HAZARD -> steer to nearest dry ground/ledge!")
        alert_line = ("ALERTS: " + " ; ".join(alerts) + "\n") if alerts else ""

        return f"""You are the strategic 3D visual planner for a general embodied agent playing a game from pixels.
GAME MANUAL:
{self.brief}

EPISODIC 3D MEMORY: {memory_text}
{alert_line}Numbered 3D candidates overlaid on the image:
{cand_block}

Rules:
- Prioritize major landmarks and entrances (large buildings, bridges, main doors, paintings,
  paths climbing upward) over reading random outdoor signs or empty side corners!
- DETOUR_x means our 3D local router found an obstacle-free detour around walls/fences/moats — SAFE to pick!
- If a landmark is tagged BEHIND_BARRIER (no detour found yet), DO NOT walk straight into the barrier:
  pick a CLEAR_PATH / REMEMBERED_FRONTIER leading laterally around the fence/moat onto a bridge or opening, OR point
  directly to the bridge/opening entrance using "target":0 and "point":[u,v] (normalized 0..1)!
- Never pick candidates tagged ENTRY_EXIT_DOOR_AVOID or FAILED_BEFORE unless no other option exists.
- If inside a room facing the door you just entered, pick "back" or "look" to face INTO the room!
- If inside a course (resource counter visible), explore forward/upward paths, bridges, ramps,
  and enemies — NOT hub doors.
- To enter a doorway, closed wooden door, painting on a wall, or portal, ALWAYS use action="enter" on its number
  (or point) — closed doors and paintings require walking/jumping directly into them.
- To talk to a character, read a sign, or grab/attack an object/enemy, use action="interact" on its number.
- On a dialog box or selection menu, use action="confirm" with target=0.
- If the path forward is off-screen, use action="look" with target=0 and param=-90 (left) or +90 (right).

Reply with STRICT JSON only:
{{"action":"goto|enter|interact|confirm|look|recover","target":1,"point":null,"param":0,"reason":"short reason"}}"""

    def _worker(self):
        while not self._stop.is_set():
            try:
                job = self._in_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                im = render_som_image(job["frame_rgb"], job["spatial"], scale=2)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=88)
                b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                prompt = self._build_prompt(job["spatial"], job["memory_text"], job["modal_info"])
                body = dict(
                    model=self.model,
                    temperature=0.0,
                    max_tokens=110,
                    chat_template_kwargs=dict(enable_thinking=False),
                    messages=[
                        dict(
                            role="user",
                            content=[
                                dict(type="text", text=prompt),
                                dict(type="image_url", image_url=dict(url=b64)),
                            ],
                        )
                    ],
                )
                t0 = time.perf_counter()
                req = urllib.request.Request(
                    self.endpoint,
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as res:
                    raw = json.loads(res.read().decode())
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.total_calls += 1
                self.latencies_ms.append(dt_ms)

                txt = raw["choices"][0]["message"]["content"].strip()
                clean = txt.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                try:
                    ans = json.loads(clean)
                    if not isinstance(ans, dict):
                        ans = {}
                except Exception:
                    self.parse_errors += 1
                    ans = {}

                pt = ans.get("point")
                point_uv = None
                if (
                    isinstance(pt, (list, tuple))
                    and len(pt) == 2
                    and all(isinstance(v, (int, float)) for v in pt)
                    and 0.04 <= float(pt[0]) <= 0.96
                    and 0.14 <= float(pt[1]) <= 0.88
                ):
                    point_uv = [float(pt[0]), float(pt[1])]

                reply = dict(
                    req_id=job["req_id"],
                    body_idx=job["body_idx"],
                    scene_cut_seq=job["scene_cut_seq"],
                    all_cands=job["all_cands"],
                    st_ref=job.get("st_ref"),
                    action=str(ans.get("action", "goto")).lower(),
                    target=int(ans.get("target", 0)) if str(ans.get("target", "0")).lstrip("-").isdigit() else 0,
                    point_uv=point_uv,
                    param=float(ans.get("param", 0.0)) if isinstance(ans.get("param", 0), (int, float)) else 0.0,
                    reason=str(ans.get("reason", ""))[:160],
                    lat_ms=dt_ms,
                )
                try:
                    self._out_q.put_nowait(reply)
                except queue.Full:
                    pass
            except Exception as err:
                self.parse_errors += 1
                try:
                    self._out_q.put_nowait(
                        dict(
                            req_id=job["req_id"],
                            body_idx=job["body_idx"],
                            scene_cut_seq=job["scene_cut_seq"],
                            all_cands=job["all_cands"],
                            action="error",
                            target=0,
                            param=0.0,
                            reason=str(err)[:120],
                            lat_ms=0.0,
                        )
                    )
                except queue.Full:
                    pass
            finally:
                self._busy.clear()

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


def build_ego_ctx(st: SpatialState3D, mem: SpatialMemory3D, mod: dict) -> np.ndarray:
    """Assemble standardized 24-d (ego_16 + memory/modal/HUD_8) scene context vector."""
    node = mem.current_room
    ctx = np.array(
        [
            float(np.clip(node.depth / 4.0, 0.0, 2.0)),
            float(np.clip(mem.ticks_in_room / 120.0, 0.0, 2.0)),
            float(np.clip(len(node.visited_pts) / 30.0, 0.0, 2.0)),
            float(np.clip(node.max_y / 5.0, -1.0, 3.0)),
            1.0 if node.has_resource_hud else 0.0,
            1.0 if mod.get("health_alert", False) else 0.0,
            1.0 if mod.get("is_modal", False) else 0.0,
            1.0 if (mem._has_entered_via_cut and mem.ticks_in_room < 40 and node.depth >= 1) else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([extract_ego_vec(st), ctx], axis=0)


class EmbodiedBrainArm:
    """10 Hz General Embodied Agent (Gate 0 + Gate 1.5 + SpatialMemory3D + SubgoalBrainNet + Async System 2)."""

    def __init__(
        self,
        ckpt: str | None = None,
        buttons: tuple[str, ...] = (),
        allowed: np.ndarray | None = None,
        device: str = "cuda:0",
        seed: int = 0,
        game: str = "sm64",
        motor_ckpt: str | None = None,
        brain_ckpt: str | None = None,
        trav_ckpt: str | None = None,
        indicators_path: str | None = None,
        profile: str = "rt",
        planner_mode: str = "hybrid",
        s2_mode: str = "epistemic",  # "solo" | "epistemic" | "explore"
        s2_url: str = "http://127.0.0.1:8792",
        s2_model: str = "Qwen/Qwen4-35B-A3B-FP8",
        record_experience: bool = False,
        eye: SpatialEye3D | None = None,
    ):
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.allowed = np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.game = str(game)
        self.s2_mode = str(s2_mode)
        self.record_experience = bool(record_experience)
        self.rng = np.random.default_rng(self.seed + 709)

        # Resolve checkpoint paths: `ckpt` can be a SubgoalBrain checkpoint that embeds `motor_ckpt`, or a Gate1 ckpt!
        resolved_motor = motor_ckpt
        resolved_brain = brain_ckpt
        if ckpt is not None and Path(ckpt).is_file():
            raw = torch.load(Path(ckpt), map_location="cpu", weights_only=False)
            ver = str(raw.get("version", ""))
            if ver.startswith("subgoal_brain"):
                resolved_brain = ckpt
                if resolved_motor is None:
                    resolved_motor = raw.get("meta", {}).get("motor_ckpt")
            else:
                resolved_motor = ckpt

        self._owns_eye = eye is None
        self.eye = SpatialEye3D(profile=profile, device=self.device) if eye is None else eye
        self.motor = Gate1MotorArm(
            ckpt=resolved_motor,
            buttons=self.buttons,
            allowed=self.allowed,
            device=str(self.device),
            seed=self.seed,
            profile=profile,
            planner_mode=planner_mode,
            eye=self.eye,
        )

        if resolved_brain is not None and Path(resolved_brain).is_file():
            self.brain, self.brain_meta = load_subgoal_brain(resolved_brain, device=self.device)
        else:
            self.brain = SubgoalBrainNet(dino_dim=self.motor.policy.dino_dim).to(self.device).eval()
            self.brain.copy_pca_from(self.motor.policy.pca_mean, self.motor.policy.pca_proj)
            self.brain_meta = {}

        self._pca_mean_np = self.brain.pca_mean.detach().cpu().numpy().astype(np.float32)
        self._pca_proj_np = self.brain.pca_proj.detach().cpu().numpy().astype(np.float32)

        # Load self-discovered indicators & self-supervised TraversabilityNet3D automatically if available
        if indicators_path is None:
            cand_ind = Path(__file__).resolve().parents[2] / "runs/lab/C3-observe/20261212/refit/indicators.pt"
            if cand_ind.is_file():
                indicators_path = str(cand_ind)
        self._indicators_path = indicators_path

        if trav_ckpt is None:
            for rel_tr in (
                "runs/lab/G5-evoi/20261213/traversability_v5/traversability_net.pt",
                "runs/lab/G2-nav/20261213/traversability_v4/traversability_net.pt",
                "runs/lab/G2-nav/20261213/traversability_v3/traversability_net.pt",
            ):
                cand_tr = Path(__file__).resolve().parents[2] / rel_tr
                if cand_tr.is_file():
                    trav_ckpt = str(cand_tr)
                    break
        self.trav_net: TraversabilityNet3D | None = (
            load_traversability_net(trav_ckpt, device=self.device)[0]
            if (trav_ckpt is not None and Path(trav_ckpt).is_file())
            else None
        )

        brief = load_cfg(self.game)["brief"]
        self.s2 = (
            AsyncSystem2VLM(url=s2_url, model=s2_model, brief=brief)
            if self.s2_mode in ("epistemic", "explore")
            else None
        )

        self.n = 1
        self._memories: list[SpatialMemory3D] = []
        self._local_maps: list[LocalSpatialMap3D] = []
        self._monitors: list[ModalAndCausalMonitor] = []
        self._actors: list[DynamicActorTracker3D] = []
        self._last_mod: list[dict] = []
        self._last_st: list[SpatialState3D | None] = []
        self._fluid_phase: list[int] = []
        self._fluid_ticks: list[int] = []
        self._was_in_fluid: list[bool] = []
        self._post_fluid_cd: list[int] = []
        self._just_cleared_modal: list[bool] = []
        self._pre_modal_sg: list[tuple[Candidate3D, str, int] | None] = []
        self._active_sg: list[dict | None] = []
        self._s2_cd: list[int] = []
        self._consec_fails: list[int] = []
        self.s1_decisions = 0
        self.s2_decisions = 0
        self.experience_log: list[dict] = []
        self.reset(1)

    def reset(self, n: int):
        self.n = int(n)
        self.motor.reset(self.n)
        j_btn = int(self.motor.dynamics.disc_jump_btn.item())
        cr_btn = int(self.motor.dynamics.disc_cam_right_btn.item())
        cl_btn = int(self.motor.dynamics.disc_cam_left_btn.item())
        self._memories = [SpatialMemory3D() for _ in range(self.n)]
        self._local_maps = [LocalSpatialMap3D() for _ in range(self.n)]
        self._monitors = [
            ModalAndCausalMonitor(
                self.nb,
                self.allowed,
                disc_jump_btn=j_btn,
                disc_cam_right_btn=cr_btn,
                disc_cam_left_btn=cl_btn,
                indicators_path=self._indicators_path,
                device=self.device,
            )
            for _ in range(self.n)
        ]
        self._actors = [DynamicActorTracker3D() for _ in range(self.n)]
        self._last_mod = [{} for _ in range(self.n)]
        self._last_st = [None] * self.n
        self._fluid_phase = [0] * self.n
        self._fluid_ticks = [0] * self.n
        self._was_in_fluid = [False] * self.n
        self._post_fluid_cd = [0] * self.n
        self._just_cleared_modal = [False] * self.n
        self._pre_modal_sg = [None] * self.n
        self._active_sg = [None] * self.n
        self._s2_cd = [0] * self.n
        self._consec_fails = [0] * self.n

    def _adapt_cand_feats(self, c_feats: np.ndarray) -> np.ndarray:
        """Align candidate feature width with loaded SubgoalBrainNet (supports both v1 40-d & v2 44-d)."""
        d = c_feats.shape[-1]
        want = self.brain.cand_dim
        if d == want:
            return c_feats
        if d == 44 and want == 40:
            return np.concatenate([c_feats[..., :18], c_feats[..., 22:]], axis=-1)
        if d == 40 and want == 44:
            pad = np.broadcast_to(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (*c_feats.shape[:-1], 4))
            return np.concatenate([c_feats[..., :18], pad, c_feats[..., 18:]], axis=-1)
        return c_feats[..., :want]

    def warm(self, frames: np.ndarray):
        self.motor.warm(frames)
        # Warm SubgoalBrainNet, TraversabilityNet3D, Indicators, LocalSpatialMap3D & affordances BEFORE RT clock starts!
        if not getattr(self, "_brain_warmed", False):
            g = torch.zeros((1, 12, GRID_H, GRID_W), device=self.device)
            d = torch.zeros((1, self.brain.dino_dim, GRID_H, GRID_W), device=self.device)
            ec = torch.zeros((1, EGO_CTX_DIM), device=self.device)
            cf = torch.zeros((1, 4, self.brain.cand_dim), device=self.device)
            uv = torch.full((1, 4, 2), 0.5, device=self.device)
            with torch.inference_mode():
                self.brain(g, d, ec, cf, uv)
                fr0 = np.asarray(frames[0] if np.asarray(frames).ndim == 4 else frames)
                if self._monitors and self._monitors[0].indicators is not None:
                    self._monitors[0].indicators.measure(fr0[None])
                if self.motor._last_states[0] is not None:
                    st0 = self.motor._last_states[0]
                    if self.trav_net is not None:
                        self.trav_net.predict_probs(st0, self.device)
                    tmp_map = LocalSpatialMap3D()
                    tmp_map.update(st0)
                    tmp_map.solve_geodesic()
                    extract_3d_affordances(st0, frame_rgb=fr0, memory=None, local_map=tmp_map, include_meta=True)
            torch.cuda.synchronize(self.device)
            self._brain_warmed = True

    def observe(self, executed_pad: np.ndarray):
        self.motor.observe(executed_pad)

    def _finish_subgoal(self, i: int, st: SpatialState3D, mem_step: dict, arrived: bool, forced_reason: str = ""):
        sg = self._active_sg[i]
        if sg is None:
            return
        mem = self._memories[i]
        ticks = max(1, sg["ticks"])
        mean_blk = sg["blk_sum"] / ticks
        reason, reward, is_prog = verify_subgoal_outcome(
            start_pos_w=sg["start_pos_w"],
            end_pos_w=st.ego_pos_world,
            max_dist_from_start=sg["max_dist"],
            start_room_depth=sg["start_room_depth"],
            end_room_depth=mem.current_room.depth,
            transition=mem_step.get("transition", ""),
            ticks_elapsed=ticks,
            mean_blk=mean_blk,
            had_hazard=sg["had_hazard"],
            had_resource=sg["had_resource"],
            had_objective=sg["had_objective"],
            cleared_modal=sg["cleared_modal"],
            novelty_gain=sg["nov_gain"],
            arrived=arrived,
            mode=sg["mode"],
        )
        if forced_reason:
            reason = forced_reason
            if forced_reason == "modal_interrupt":
                is_prog = True
                reward = 0.0
            elif forced_reason == "locked_modal":
                is_prog = False
                reward = -0.8
            elif forced_reason == "look_incomplete":
                is_prog = False
                reward = -0.2

        cand: Candidate3D = sg["cand"]
        # Clear stale previous-intent arrival flag so a newly activated subgoal NEVER terminates in 1 tick!
        self.motor._last_intents[i] = None
        if cand.is_spatial and reason != "modal_interrupt":
            mem.record_outcome(
                cand.target_world,
                cand.dino_feat,
                cand.kind,
                success=is_prog,
                reason=reason,
                room_id=sg["start_room_id"],
            )
        if not is_prog and reason in ("blocked", "slid_back", "hazard"):
            self._local_maps[i].stamp_outcome(
                cand.target_world if cand.is_spatial else st.ego_pos_world,
                reason,
            )
        if sg["mode"] == "confirm" and reason == "no_modal_effect" and forced_reason == "no_modal_effect":
            # Only suppress closeup when confirm_live proved movement (never between multi-page dialog pages)
            self._monitors[i].suppress_closeup(45)
        if is_prog:
            self._consec_fails[i] = 0
        else:
            self._consec_fails[i] += 1

        if self.record_experience and sg.get("snapshot") is not None:
            snap = sg["snapshot"]
            snap["reward"] = float(reward)
            snap["is_progress"] = bool(is_prog)
            snap["is_fail"] = bool(reward <= -0.8)
            snap["reason"] = reason
            snap["end_room_id"] = int(mem.current_room_id)
            snap["end_room_depth"] = int(mem.current_room.depth)
            snap["ticks_elapsed"] = int(ticks)
            self.experience_log.append(snap)

        self._active_sg[i] = None

    def _activate_candidate(
        self,
        i: int,
        st: SpatialState3D,
        cands: list[Candidate3D],
        chosen_idx: int,
        mode: str,
        source: str,
        snap_tensors: dict | None = None,
    ):
        cand = cands[chosen_idx]
        mem = self._memories[i]
        # Clear stale previous-intent arrival flag so a newly activated subgoal NEVER terminates in 1 tick!
        self.motor._last_intents[i] = None
        if cand.is_spatial:
            elev_portal = bool(mode == "enter" and cand.kind == "wall_feature" and float(cand.dy_m) > 0.72)
            self.motor.set_intent(
                mode,
                target_world=cand.target_world,
                target_feat=cand.dino_feat,
                param=cand.param,
                mask=np.arange(self.n) == i,
                elevated_portal=elev_portal,
            )
            # Re-anchor immediately on current state if needed
            self.motor._trackers[i].mode = mode
        else:
            self.motor.set_intent(
                mode,
                param=cand.param,
                mask=np.arange(self.n) == i,
            )

        max_ticks = dict(confirm=20, look=26, recover=28, interact=45, enter=52, goto=48).get(mode, 45)
        snapshot = None
        if self.record_experience and snap_tensors is not None:
            snapshot = dict(
                body_idx=int(i),
                room_id=int(mem.current_room_id),
                room_depth=int(mem.current_room.depth),
                source=source,
                chosen_idx=int(chosen_idx),
                chosen_mode=str(mode),
                chosen_kind=str(cand.kind),
                **snap_tensors,
            )

        self._active_sg[i] = dict(
            cand=cand,
            mode=mode,
            source=source,
            start_pos_w=st.ego_pos_world.copy(),
            start_room_id=mem.current_room_id,
            start_room_depth=mem.current_room.depth,
            max_dist=0.0,
            ticks=0,
            max_ticks=max_ticks,
            blk_sum=0.0,
            had_hazard=False,
            had_resource=False,
            had_objective=False,
            cleared_modal=False,
            nov_gain=0.0,
            was_modal_start=bool(snap_tensors and snap_tensors.get("started_modal", False)),
            snapshot=snapshot,
        )
        if source == "s2":
            self.s2_decisions += 1
        else:
            self.s1_decisions += 1

    def _apply_s2_reply(self, reply: dict, st: SpatialState3D):
        i = reply["body_idx"]
        if i < 0 or i >= self.n:
            return
        mem = self._memories[i]
        # Discard stale reply if a room cut happened while VLM was thinking!
        if reply["scene_cut_seq"] != mem.scene_cut_seq or reply["action"] == "error":
            return
        all_cands: list[Candidate3D] = list(reply["all_cands"])
        action = reply["action"]
        target = reply["target"]
        point_uv = reply.get("point_uv")
        st_ref: SpatialState3D | None = reply.get("st_ref")
        param = reply["param"]

        chosen_idx = -1
        mode = action if action in ("goto", "enter", "interact", "confirm", "look", "recover") else "goto"
        if mode in ("goto", "enter", "interact"):
            if target > 0:
                for idx, c in enumerate(all_cands):
                    if c.is_spatial and c.cid == target:
                        chosen_idx = idx
                        break
            if chosen_idx < 0 and point_uv is not None and st_ref is not None and not st_ref.is_fade:
                # Direct System-2 pixel-pointing escape hatch: lift (u, v) to exact 3D world point!
                u_p, v_p = float(point_uv[0]), float(point_uv[1])
                feet_ref = st_ref.ego_feet_grav if st_ref.ego_feet_grav is not None else np.zeros(3, dtype=np.float32)
                rg = _lift_uv_to_grav(st_ref, u_p, v_p) - feet_ref
                d_xz = math.hypot(float(rg[0]), float(rg[2]))
                if np.isfinite(rg).all() and d_xz >= 0.8:
                    if d_xz > 10.5:
                        sc_r = 10.5 / d_xz
                        rg = np.array([rg[0] * sc_r, float(np.clip(rg[1] * sc_r, -2.5, 2.5)), rg[2] * sc_r], np.float32)
                    tw = (st_ref.ego_pos_world + grav_to_world(st_ref, rg)).astype(np.float32)
                    fc, fr = _patch_at_uv(st_ref, u_p, v_p)
                    c_pt = Candidate3D(
                        cid=len(all_cands) + 1,
                        kind="opening" if mode == "enter" else ("object" if mode == "interact" else "path"),
                        default_mode=mode,
                        uv=np.array([u_p, v_p], dtype=np.float32),
                        rel_grav=rg.astype(np.float32),
                        target_world=tw,
                        dist_m=round(d_xz, 1),
                        dy_m=round(float(rg[1]), 1),
                        dino_feat=fc,
                        dino_raw=fr,
                        salience=2.6,
                        is_spatial=True,
                    )
                    mem.annotate_candidate(c_pt, st_ref)
                    q = self._local_maps[i].query_target(st, tw, allow_wall_endpoint=(mode in ("enter", "interact")))
                    c_pt.detour_ratio = float(q["detour_ratio"])
                    c_pt.los_clear = bool(q["los_clear"])
                    c_pt.path_blocked = bool(q["path_blocked"])
                    c_pt.geodesic_cost = float(q["geodesic_cost"])
                    all_cands.append(c_pt)
                    chosen_idx = len(all_cands) - 1
            if chosen_idx < 0:
                sp_idxs = [idx for idx, c in enumerate(all_cands) if c.is_spatial]
                chosen_idx = sp_idxs[0] if sp_idxs else 0
        elif mode == "look":
            want = "look_l" if param < 0 else "look_r"
            for idx, c in enumerate(all_cands):
                if c.kind == want:
                    chosen_idx = idx
                    break
        elif mode == "confirm":
            for idx, c in enumerate(all_cands):
                if c.kind == "confirm":
                    chosen_idx = idx
                    break
        elif mode == "recover":
            for idx, c in enumerate(all_cands):
                if c.kind == "recover":
                    chosen_idx = idx
                    break

        if chosen_idx < 0:
            chosen_idx = 0
            mode = all_cands[0].default_mode

        # Build snapshot aligned to the EXACT frame `st_ref` System 2 evaluated (zero async-latency misalignment!)
        snap = None
        if self.record_experience:
            st_snap = st_ref if st_ref is not None else st
            ego_ctx = build_ego_ctx(st_snap, mem, {})
            d_pca = (
                self.brain.project_dino(torch.from_numpy(st_snap.dino_patches[None]).to(self.device))[0].cpu().numpy()
                if st_snap.dino_patches is not None
                else np.zeros((self.brain.dino_dim, GRID_H, GRID_W), dtype=np.float32)
            )
            c_feats = np.stack([c.feature_vec(self._pca_mean_np, self._pca_proj_np) for c in all_cands], axis=0)
            c_uvs = np.stack([c.uv for c in all_cands], axis=0)
            snap = dict(
                grid=st_snap.grid_15x20.astype(np.float16),
                dino_pca=d_pca.astype(np.float16),
                ego_ctx=ego_ctx.astype(np.float32),
                cand_feats=c_feats.astype(np.float32),
                cand_uv=c_uvs.astype(np.float32),
                started_modal=(mode == "confirm"),
            )
        self._activate_candidate(i, st, all_cands, chosen_idx, mode, source="s2", snap_tensors=snap)

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray | None = None) -> np.ndarray:
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        first_m = np.zeros(self.n, dtype=bool) if first is None else np.asarray(first, dtype=bool)

        # Poll any completed async System-2 reply without ever blocking!
        pending_replies = []
        if self.s2 is not None:
            while True:
                rep = self.s2.poll()
                if rep is None:
                    break
                pending_replies.append(rep)

        pads = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pads[:, 0] = STICK["center"]

        for i in range(self.n):
            if first_m[i]:
                self.motor._reset_body(i)
                self._memories[i].reset()
                self._local_maps[i].reset()
                self._monitors[i].reset_episode()
                self._actors[i].reset()
                self._fluid_phase[i] = 0
                self._fluid_ticks[i] = 0
                self._was_in_fluid[i] = False
                self._post_fluid_cd[i] = 0
                self._just_cleared_modal[i] = False
                self._pre_modal_sg[i] = None
                self._active_sg[i] = None
                self._s2_cd[i] = 0
                self._consec_fails[i] = 0

            # 1. Single SpatialEye3D pass (~40 ms rt / ~29 ms fast — shared with Gate 1.5 motor!)
            self.motor._restore_eye(self.motor._body_eye_states[i])
            st = self.eye.step(frames[i], time_gpu=False)
            self.motor._body_eye_states[i] = self.motor._snapshot_eye()
            self._last_st[i] = st

            # 2. Pure-pixel modal / HUD-indicator / fluid check + 3D dynamic actor tracking (< 2 ms total)
            mod = self._monitors[i].step(frames[i], st, prev_pad=self.motor._prev_pad[i])
            self._last_mod[i] = mod
            self._actors[i].step(st)

            # 2b. Gate 2 Persistent Local 3D Traversability Map update (< 0.7 ms total: TravNet + rolling 64x64 grid!)
            # Skip map writes during modal dialogs or scripted cutscenes so camera flybys never corrupt ground memory.
            in_cut = bool(mod.get("in_cutscene", False))
            if not mod["is_modal"] and not in_cut:
                p_haz, p_blk = (
                    self.trav_net.predict_probs(st, self.device) if self.trav_net is not None else (None, None)
                )
                self._local_maps[i].update(
                    st,
                    trav_haz_15x20=p_haz,
                    trav_blk_15x20=p_blk,
                    mod=mod,
                    prev_pad=self.motor._prev_pad[i],
                    actors=self._actors[i].tracks,
                )

            # Track fluid duration & fluid -> dry shoreline exit so we surface cleanly and push inland!
            if mod["in_fluid"] and not st.is_fade:
                self._fluid_ticks[i] += 1
            elif not st.is_fade:
                self._fluid_ticks[i] = 0
            if self._was_in_fluid[i] and not mod["in_fluid"] and not st.is_fade:
                self._post_fluid_cd[i] = 16
            self._was_in_fluid[i] = bool(mod["in_fluid"])
            if self._post_fluid_cd[i] > 0:
                self._post_fluid_cd[i] -= 1

            # 3. 3D Metric-Topological Spatial Memory update
            act_feat = self._active_sg[i]["cand"].dino_feat if self._active_sg[i] is not None else None
            mem_step = self._memories[i].step(st, has_resource_hud=mod["resource_visible"], active_target_feat=act_feat)

            if st.is_fade:
                pads[i, 0] = STICK["center"]
                continue

            # Apply any freshly arrived async System-2 reply for this body (with exact 3D odometry compensation!)
            # Discard stale pre-dialog/pre-fluid replies so modal confirms and fluid escapes are never hijacked.
            for rep in pending_replies:
                if rep["body_idx"] == i:
                    if mod["is_modal"] or mod["in_fluid"] or mod["post_modal_cd"] >= 14:
                        continue
                    cur_sg = self._active_sg[i]
                    if cur_sg is not None:
                        # A short provisional S1 bridge (< 16 ticks) interrupted by async S2 is NOT a motor failure!
                        # Only finalize & log if it ran substantially OR achieved a real causal event.
                        has_real_evt = bool(
                            cur_sg["had_hazard"]
                            or cur_sg["had_resource"]
                            or cur_sg["had_objective"]
                            or mem_step.get("transition")
                        )
                        if cur_sg["ticks"] >= 16 or has_real_evt:
                            self._finish_subgoal(i, st, mem_step, arrived=False)
                        else:
                            self._active_sg[i] = None
                    self._apply_s2_reply(rep, st)

            # Update active subgoal progress stats & check termination
            sg = self._active_sg[i]
            need_new = sg is None
            if sg is not None:
                # Pause subgoal timer & blockage integration during scripted cutscenes (preserves landmark credit!)
                if in_cut and sg["cand"].is_spatial and sg["mode"] in ("goto", "enter"):
                    if self._pre_modal_sg[i] is None:
                        self._pre_modal_sg[i] = (sg["cand"], sg["mode"], self._memories[i].scene_cut_seq)
                else:
                    sg["ticks"] += 1
                    sg["blk_sum"] += float(st.blocked_score)
                sg["nov_gain"] += float(mem_step["novelty_gain"])
                d_s = math.hypot(
                    float(st.ego_pos_world[0] - sg["start_pos_w"][0]),
                    float(st.ego_pos_world[2] - sg["start_pos_w"][2]),
                )
                if d_s > sg["max_dist"]:
                    sg["max_dist"] = d_s
                if mod["health_event"] or (mod["in_fluid"] and sg["ticks"] >= 8):
                    sg["had_hazard"] = True
                if mod["resource_event"]:
                    sg["had_resource"] = True
                if mod["objective_event"]:
                    sg["had_objective"] = True
                if sg["was_modal_start"] and not mod["is_modal"]:
                    sg["cleared_modal"] = True

                # Check completion / cut / failure triggers (never trigger arrival/modal/fluid before >= 3 ticks,
                # and hold active subgoal while a room cut is settling so the triggering action gets exact room credit!)
                settling_cut = bool(self._memories[i]._pending_cut_settle > 0)
                prev_arrived = bool(
                    not settling_cut
                    and sg["ticks"] >= 3
                    and self.motor._last_intents[i]
                    and self.motor._last_intents[i].get("arrived", False)
                )
                cut_done = bool(mem_step["transition"])
                modal_interrupt = bool(not settling_cut and mod["is_modal"] and sg["mode"] != "confirm")
                confirm_live = bool(
                    not settling_cut
                    and sg["mode"] == "confirm"
                    and (float(st.ego_airborne_prob) >= 0.35 or abs(float(st.ego_dy_world)) >= 0.12)
                )
                modal_done = bool(
                    not settling_cut
                    and sg["mode"] == "confirm"
                    and not mod["is_modal"]
                    and not confirm_live
                    and sg["ticks"] >= 2
                )
                fluid_interrupt = bool(
                    not settling_cut and mod["in_fluid"] and sg["source"] != "fluid" and sg["ticks"] >= 6
                )
                stalled_out = bool(
                    not settling_cut
                    and sg["mode"] not in ("look", "confirm")
                    and sg["ticks"] >= 22
                    and sg["max_dist"] < 0.85
                    and (sg["blk_sum"] / sg["ticks"]) > 0.62
                )
                timeout_done = bool(not settling_cut and sg["ticks"] >= sg["max_ticks"])
                if (
                    cut_done
                    or prev_arrived
                    or confirm_live
                    or modal_done
                    or modal_interrupt
                    or fluid_interrupt
                    or stalled_out
                    or timeout_done
                ):
                    entry_freeze_int = bool(
                        modal_interrupt and self._memories[i].ticks_in_room < 35 and sg["ticks"] < 14
                    )
                    is_rep_modal = False
                    if modal_interrupt and sg["cand"].is_spatial and sg["mode"] in ("goto", "enter"):
                        if entry_freeze_int:
                            # Scripted room-entry freeze (e.g. boss laugh / intro): preserve goal, never stamp blocked!
                            self._pre_modal_sg[i] = (sg["cand"], sg["mode"], self._memories[i].scene_cut_seq)
                        else:
                            is_rep_modal = self._memories[i].record_modal_trigger(
                                sg["cand"].target_world,
                                sg["cand"].dino_feat,
                                sg["cand"].kind,
                                room_id=sg["start_room_id"],
                            )
                            if is_rep_modal:
                                # Repeated non-progressing modal at same spot -> locked door / already-read sign!
                                self._local_maps[i].stamp_outcome(sg["cand"].target_world, "blocked")
                                self._pre_modal_sg[i] = None
                            else:
                                self._pre_modal_sg[i] = (sg["cand"], sg["mode"], self._memories[i].scene_cut_seq)
                    # Clean long-range approach timeout toward a major landmark -> allow immediate S2 re-grounding!
                    if (
                        timeout_done
                        and sg["cand"].is_spatial
                        and sg["cand"].dist_m > 12.0
                        and sg["cand"].kind in ("opening", "wall_feature", "ledge")
                        and sg["max_dist"] >= 4.5
                        and (sg["blk_sum"] / max(1, sg["ticks"])) < 0.35
                    ):
                        self._s2_cd[i] = 0
                    if confirm_live:
                        self._monitors[i].suppress_closeup(45)
                        mod["is_modal"] = False
                        self._finish_subgoal(i, st, mem_step, arrived=False, forced_reason="no_modal_effect")
                    elif entry_freeze_int:
                        self.motor._last_intents[i] = None
                        self._active_sg[i] = None
                    elif modal_interrupt:
                        self._finish_subgoal(
                            i,
                            st,
                            mem_step,
                            arrived=False,
                            forced_reason="locked_modal" if is_rep_modal else "modal_interrupt",
                        )
                    elif (
                        sg["mode"] == "look"
                        and self.motor._last_intents[i]
                        and self.motor._last_intents[i].get("look_saturated", False)
                    ):
                        # Camera yaw hit physical wall/dialog limit: exit as look_incomplete (never fake success!)
                        self._finish_subgoal(i, st, mem_step, arrived=False, forced_reason="look_incomplete")
                    else:
                        self._finish_subgoal(i, st, mem_step, arrived=prev_arrived or modal_done)
                    if modal_done:
                        self._s2_cd[i] = 0
                        self._just_cleared_modal[i] = True
                    need_new = True

            if self._s2_cd[i] > 0:
                self._s2_cd[i] -= 1

            # Wait 1-4 ticks if a post-dialog cutscene camera is actively whip-panning before anchoring a 3D subgoal
            if need_new and mod["post_modal_cd"] >= 10 and abs(float(st.cam_dyaw_deg)) > 10.0:
                pads[i, 0] = STICK["center"]
                pads[i, 1:] = 0
                self.motor._prev_pad[i] = pads[i]
                continue

            # 4. Choose next 3D subgoal when needed (instant < 1 ms System 1.5 + optional non-blocking async System 2!)
            waiting_cold_s2 = bool(
                self._active_sg[i] is None
                and self.s2 is not None
                and self.s2.is_busy
                and not int(self.brain.trained_updates.item())
            )
            if need_new and not waiting_cold_s2:
                cands = extract_3d_affordances(
                    st,
                    frame_rgb=frames[i],
                    memory=self._memories[i],
                    local_map=self._local_maps[i],
                    include_meta=True,
                    allow_confirm=mod["is_modal"],
                )
                resumed_modal = False
                if (
                    not mod["is_modal"]
                    and self._just_cleared_modal[i]
                    and self._pre_modal_sg[i] is not None
                    and self._pre_modal_sg[i][2] == self._memories[i].scene_cut_seq
                    and not mod["in_fluid"]
                ):
                    # Re-anchor pre-cutscene goal visually first (immune to cutscene odometry drift!)
                    prev_c, prev_m, _ = self._pre_modal_sg[i]
                    self._pre_modal_sg[i] = None
                    self._just_cleared_modal[i] = False
                    best_vis_idx, best_cos = -1, 0.58
                    if prev_c.dino_feat is not None:
                        for idx, c in enumerate(cands):
                            if not c.is_spatial or c.path_blocked or c.fail_reason == "hazard" or c.dino_feat is None:
                                continue
                            cs = float(np.dot(prev_c.dino_feat, c.dino_feat))
                            if cs > best_cos:
                                best_cos = cs
                                best_vis_idx = idx
                    if best_vis_idx >= 0:
                        self._activate_candidate(i, st, cands, best_vis_idx, prev_m, source="s1")
                        resumed_modal = True
                    else:
                        # Cutscenes (e.g. NPC flyby on a narrow bridge) often leave the camera rotated 90-180 deg!
                        # Instead of stalling on a camera-buzz LOOK and forgetting the landmark, resume directly
                        # toward the odometry-tracked 3D landmark (MotorPolicy3D + active cam alignment swing
                        # the follow-camera back around while walking straight through the corridor!).
                        rel_r = world_to_grav(st, prev_c.target_world - st.ego_pos_world)
                        d_r = math.hypot(float(rel_r[0]), float(rel_r[2]))
                        q_prev = self._local_maps[i].query_target(
                            st, prev_c.target_world, allow_wall_endpoint=(prev_m == "enter")
                        )
                        if (
                            not q_prev["path_blocked"]
                            and q_prev["detour_ratio"] < 3.0
                            and 1.2 < d_r < 22.0
                        ):
                            prev_c.rel_grav = rel_r
                            self._activate_candidate(i, st, [prev_c], 0, prev_m, source="s1")
                            resumed_modal = True
                        elif prev_m == "enter" and d_r <= 1.2:
                            # Odometry drifted close during cutscene; push 4m past anchor to clear doorway
                            fwd_w = prev_c.target_world - st.ego_pos_world
                            fn = math.hypot(float(fwd_w[0]), float(fwd_w[2]))
                            if fn > 0.2:
                                prev_c.target_world = prev_c.target_world + np.array(
                                    [4.0 * fwd_w[0] / fn, 0.0, 4.0 * fwd_w[2] / fn], dtype=np.float32
                                )
                                prev_c.rel_grav = world_to_grav(st, prev_c.target_world - st.ego_pos_world)
                                self._activate_candidate(i, st, [prev_c], 0, prev_m, source="s1")
                                resumed_modal = True
                else:
                    self._just_cleared_modal[i] = False

                if resumed_modal:
                    pass
                elif mod["is_modal"]:
                    # Immediate modal confirm without wasting 10 ticks waiting for VLM (and post-dialog cooldown!)
                    c_idx = next((idx for idx, c in enumerate(cands) if c.kind == "confirm"), len(cands) - 1)
                    self._activate_candidate(i, st, cands, c_idx, "confirm", source="s1")
                elif mod["in_fluid"]:
                    # Gate 2 Dry-Shore Fluid Escape: while submerged (low walkable surface), ALWAYS include the
                    # causally-discovered vertical rise direction (NEVER push into dive direction!) while steering
                    # laterally toward the nearest wall-free sloped dry bank!
                    ph = self._fluid_phase[i] % 3
                    self._fluid_phase[i] += 1
                    shore_w = self._local_maps[i].nearest_dry_shore(st)
                    z_rise = -4.0 if mod.get("fluid_escape_dir", 0) == 0 else 4.0
                    submerged = bool(self._fluid_ticks[i] <= 4 or mod["walk_frac"] < 0.38)
                    if submerged:
                        lat_x = 0.0
                        if shore_w is not None:
                            s_rel = world_to_grav(st, shore_w - st.ego_pos_world)
                            lat_x = float(np.clip(s_rel[0], -2.4, 2.4))
                        elif ph == 2:
                            lat_x = 2.6 if ((self._fluid_phase[i] // 3) % 2 == 0) else -2.6
                        rel_esc = np.array([lat_x, 1.8, z_rise], dtype=np.float32)
                        tw_esc = (st.ego_pos_world + grav_to_world(st, rel_esc)).astype(np.float32)
                    elif shore_w is not None and ph != 2:
                        tw_esc = shore_w
                        rel_esc = world_to_grav(st, tw_esc - st.ego_pos_world)
                        rel_esc[1] = max(float(rel_esc[1]), 1.0)
                    elif ph == 2:
                        side = 3.8 if ((self._fluid_phase[i] // 3) % 2 == 0) else -3.8
                        rel_esc = np.array([side, 1.5, 0.55 * z_rise], dtype=np.float32)
                        tw_esc = (st.ego_pos_world + grav_to_world(st, rel_esc)).astype(np.float32)
                    else:
                        rel_esc = np.array([0.0, 1.5, z_rise], dtype=np.float32)
                        tw_esc = (st.ego_pos_world + grav_to_world(st, rel_esc)).astype(np.float32)
                    c_esc = Candidate3D(
                        cid=0,
                        kind="recover",
                        default_mode="goto",
                        uv=np.array([0.5, 0.5], np.float32),
                        rel_grav=rel_esc,
                        target_world=tw_esc,
                        dist_m=round(math.hypot(float(rel_esc[0]), float(rel_esc[2])), 1),
                        dy_m=round(float(rel_esc[1]), 1),
                        is_spatial=False,
                    )
                    self.motor.set_intent("goto", target_world=tw_esc, mask=np.arange(self.n) == i)
                    self.motor._last_intents[i] = None
                    self._active_sg[i] = dict(
                        cand=c_esc,
                        mode="goto",
                        source="fluid",
                        start_pos_w=st.ego_pos_world.copy(),
                        start_room_id=self._memories[i].current_room_id,
                        start_room_depth=self._memories[i].current_room.depth,
                        max_dist=0.0,
                        ticks=0,
                        max_ticks=14,
                        blk_sum=0.0,
                        had_hazard=True,
                        had_resource=False,
                        had_objective=False,
                        cleared_modal=False,
                        nov_gain=0.0,
                        was_modal_start=False,
                        snapshot=None,
                    )
                elif (
                    self._post_fluid_cd[i] >= 12
                    and (inland_w := self._local_maps[i].inland_away_from_hazard(st)) is not None
                ):
                    # Just climbed out of water/hazard: walk 3-4m safely inland away from shoreline before replanning!
                    self._fluid_phase[i] = 0
                    rel_in = world_to_grav(st, inland_w - st.ego_pos_world)
                    c_in = Candidate3D(
                        cid=0,
                        kind="recover",
                        default_mode="goto",
                        uv=np.array([0.5, 0.5], np.float32),
                        rel_grav=rel_in,
                        target_world=inland_w,
                        dist_m=round(math.hypot(float(rel_in[0]), float(rel_in[2])), 1),
                        dy_m=round(float(rel_in[1]), 1),
                        is_spatial=False,
                    )
                    self.motor.set_intent("goto", target_world=inland_w, mask=np.arange(self.n) == i)
                    self.motor._last_intents[i] = None
                    self._active_sg[i] = dict(
                        cand=c_in,
                        mode="goto",
                        source="inland",
                        start_pos_w=st.ego_pos_world.copy(),
                        start_room_id=self._memories[i].current_room_id,
                        start_room_depth=self._memories[i].current_room.depth,
                        max_dist=0.0,
                        ticks=0,
                        max_ticks=14,
                        blk_sum=0.0,
                        had_hazard=False,
                        had_resource=False,
                        had_objective=False,
                        cleared_modal=False,
                        nov_gain=0.0,
                        was_modal_start=False,
                        snapshot=None,
                    )
                elif (threat := self._actors[i].incoming_threat(st, ttc_thr_s=1.1, dist_thr_m=4.5)) is not None and mod[
                    "resource_visible"
                ]:
                    self._fluid_phase[i] = 0
                    d_vec = self._actors[i].dodge_vector_grav(st, threat)
                    tw_dg = (st.ego_pos_world + grav_to_world(st, d_vec)).astype(np.float32)
                    c_dg = Candidate3D(
                        cid=0,
                        kind="recover",
                        default_mode="goto",
                        uv=np.array([0.5, 0.5], np.float32),
                        rel_grav=d_vec,
                        target_world=tw_dg,
                        dist_m=3.5,
                        dy_m=0.0,
                        is_spatial=False,
                    )
                    self.motor.set_intent("goto", target_world=tw_dg, mask=np.arange(self.n) == i)
                    self.motor._last_intents[i] = None
                    self._active_sg[i] = dict(
                        cand=c_dg,
                        mode="goto",
                        source="dodge",
                        start_pos_w=st.ego_pos_world.copy(),
                        start_room_id=self._memories[i].current_room_id,
                        start_room_depth=self._memories[i].current_room.depth,
                        max_dist=0.0,
                        ticks=0,
                        max_ticks=10,
                        blk_sum=0.0,
                        had_hazard=False,
                        had_resource=False,
                        had_objective=False,
                        cleared_modal=False,
                        nov_gain=0.0,
                        was_modal_start=False,
                        snapshot=None,
                    )
                else:
                    self._fluid_phase[i] = 0
                    # Suppress interact right after closing a dialog (prevents infinite sign reopen loops!)
                    if mod["post_modal_cd"] > 0:
                        for c in cands:
                            if c.kind == "object":
                                c.default_mode = "goto"

                    ego_ctx = build_ego_ctx(st, self._memories[i], mod)
                    grid_t = torch.from_numpy(st.grid_15x20[None]).to(self.device)
                    if st.dino_patches is not None:
                        dp_t = torch.from_numpy(st.dino_patches[None]).to(self.device)
                        dino_t = self.brain.project_dino(dp_t)
                    else:
                        dino_t = torch.zeros((1, self.brain.dino_dim, GRID_H, GRID_W), device=self.device)
                    ctx_t = torch.from_numpy(ego_ctx[None]).to(self.device)
                    c_feats_np = np.stack([c.feature_vec(self._pca_mean_np, self._pca_proj_np) for c in cands], axis=0)
                    c_uv_np = np.stack([c.uv for c in cands], axis=0)
                    cf_t = torch.from_numpy(self._adapt_cand_feats(c_feats_np)[None]).to(self.device)
                    uv_t = torch.from_numpy(c_uv_np[None]).to(self.device)

                    sc = self.brain.score_candidates(grid_t, dino_t, ctx_t, cf_t, uv_t, cands)
                    best_i = sc["best_idx"]
                    best_mode = sc["best_mode"]
                    # If repeated failures and System 1 picks a spatial target, insert clean recovery/look
                    if self._consec_fails[i] >= 3 and self.s2 is None:
                        alt = "recover" if (self._consec_fails[i] % 2 == 1) else "look_r"
                        best_i = next((idx for idx, c in enumerate(cands) if c.kind == alt), best_i)
                        best_mode = cands[best_i].default_mode
                        self._consec_fails[i] = 0

                    snap = (
                        dict(
                            grid=st.grid_15x20.astype(np.float16),
                            dino_pca=dino_t[0].cpu().numpy().astype(np.float16),
                            ego_ctx=ego_ctx.astype(np.float32),
                            cand_feats=c_feats_np.astype(np.float32),
                            cand_uv=c_uv_np.astype(np.float32),
                            started_modal=False,
                        )
                        if self.record_experience
                        else None
                    )
                    # Epistemic Information-Theoretic Gate for Async System 2 (GPU 2, $0 cost, non-blocking!)
                    want_s2 = False
                    if self.s2 is not None and self._s2_cd[i] <= 0 and not self.s2.is_busy:
                        if self.s2_mode == "explore":
                            want_s2 = True
                        elif self.s2_mode == "epistemic":
                            fresh_deep_room = bool(
                                self._memories[i].current_room.depth >= 1 and self._memories[i].ticks_in_room < 20
                            )
                            want_s2 = (
                                (not sc["is_confident"])
                                or (self._consec_fails[i] >= 2)
                                or bool(mem_step["transition"])
                                or fresh_deep_room
                                or self._just_cleared_modal[i]
                            )
                    self._just_cleared_modal[i] = False
                    dispatched = False
                    if want_s2:
                        rid = self.s2.request(
                            body_idx=i,
                            frame_rgb=frames[i],
                            cands=cands,
                            memory_text=self._memories[i].summary_text(),
                            modal_info=mod,
                            scene_cut_seq=self._memories[i].scene_cut_seq,
                            st_ref=st,
                        )
                        if rid is not None:
                            self._s2_cd[i] = 16
                            dispatched = True

                    if dispatched and not sc["is_trained"]:
                        # On cold start before SubgoalBrainNet is compiled, wait briefly (~0.8s) for System 2's
                        # grounded 3D target instead of sprinting blindly off spawn/bridges in a random direction!
                        self.motor.set_intent("goto", rel_3d=np.zeros(3, dtype=np.float32), mask=np.arange(self.n) == i)
                        self._active_sg[i] = None
                    else:
                        # System 1.5 ALWAYS acts immediately so H5 (>= 10 Hz) is NEVER blocked!
                        self._activate_candidate(i, st, cands, best_i, best_mode, source="s1", snap_tensors=snap)

            # 5. Execute active 3D motor intent at 10 Hz via Gate 1.5 (reusing `st` with ZERO duplicate vision!)
            if (
                self._active_sg[i] is None
                and self.s2 is not None
                and self.s2.is_busy
                and not self.brain.trained_updates.item()
            ):
                # Cold-start non-blocking brief pause (~7 ticks) while System 2's first grounded 3D target arrives
                pads[i, 0] = STICK["center"]
                pads[i, 1:] = 0
                self.motor._prev_pad[i] = pads[i]
            else:
                chosen, _ = self.motor.act_on_state(
                    i,
                    st,
                    interact_btn=mod["interact_btn"],
                    confirm_btn=mod["confirm_btn"],
                    in_fluid=mod["in_fluid"],
                    local_map=self._local_maps[i],
                    enable_cam_align=True,
                )
                pads[i] = chosen

        return pads

    def stats(self) -> dict:
        s2_calls = self.s2.total_calls if self.s2 is not None else 0
        s2_lat = float(np.median(self.s2.latencies_ms)) if (self.s2 is not None and self.s2.latencies_ms) else 0.0
        return dict(
            s1_decisions=self.s1_decisions,
            s2_decisions=self.s2_decisions,
            s2_vlm_calls=s2_calls,
            s2_vlm_p50_ms=round(s2_lat, 1),
            s2_parse_errors=self.s2.parse_errors if self.s2 is not None else 0,
            rooms_discovered=[len(m.rooms) for m in self._memories],
            max_room_depth=[max((r.depth for r in m.rooms.values()), default=0) for m in self._memories],
            experience_count=len(self.experience_log),
        )

    def close(self):
        if self.s2 is not None:
            self.s2.close()
        self.motor.close()
        if self._owns_eye and self.eye is not None:
            del self.eye
            self.eye = None
            torch.cuda.empty_cache()


class EmbodiedSoloArm(EmbodiedBrainArm):
    """Compiled System 1 + 1.5 SOLO (0 VLM calls at test time, 10 Hz RT, H3/H5/H7 strict)."""

    def __init__(self, **kw):
        kw["s2_mode"] = "solo"
        super().__init__(**kw)


class EmbodiedEpistemicArm(EmbodiedBrainArm):
    """Compiled System 1 + 1.5 + Epistemic-Gated Async Local System 2 ($0 local GPU 2, 10 Hz RT)."""

    def __init__(self, **kw):
        kw["s2_mode"] = "epistemic"
        super().__init__(**kw)


class EmbodiedExploreArm(EmbodiedBrainArm):
    """Cold-start / Frontier Async Local System 2 + Gate 1.5 ($0 local GPU 2, 10 Hz RT)."""

    def __init__(self, **kw):
        kw["s2_mode"] = "explore"
        super().__init__(**kw)
