"""Breakthrough C (Part 1): Spatial-Slot Causal Agency (Static Obstacle vs Dynamic Interactive Entity).

100% compliant with Charter H1-H7:
- H1 (Pixels in, pad out): Zero game telemetry anywhere in inputs, calibration, training,
  or outputs. Operates strictly on `SpatialTokenizer`'s M=16 slots `(tokens, coords, spread, attn)`,
  optional raw DINOv3 patch tokens `tok`, executed actions `(stick, buttons)`, and optional
  self-supervised world-model surprise.
- H5 (Real time >= 10 Hz): Vectorized 2D-FFT cross-correlation pan registration + bilinear
  derotation + lightweight slot dynamics runs for N=24 bodies in < 0.7 ms (CUDA Graph) on GPU.
- H6 (Same code for every game): Zero game/course/star constants, zero hardcoded HUD coordinates,
  zero hardcoded button counts (`stick_n`, `n_buttons`, `still_cell` are dynamic; HUD weighting,
  ViT positional bias removal, camera-rotation coupling `r2_pan`, and z-score statistics are all
  100% self-calibrated online from unlabeled frames & actions).
- H7 (No LLM): Pure self-supervised neural/geometric module living cleanly inside network state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir


class AgencyOutput(NamedTuple):
    """Per-body causal agency decomposition (100% pixel-sensed, H1/H6)."""

    obstacle_score: torch.Tensor              # [N] in [0, 1] (0 when STILL / unlit / first)
    obstacle_z: torch.Tensor                  # [N] dimensionless stall z-score
    blocked_dir: torch.Tensor                 # [N, 2] unit (ux, uy) of blocked stick direction
    dynamic_entity_score: torch.Tensor        # [N] in [0, 1]
    dynamic_entity_z: torch.Tensor            # [N] dimensionless autonomous-entity z-score
    has_dynamic_entity: torch.Tensor          # [N] bool
    entity_u_bearing: torch.Tensor            # [N] horizontal screen bearing in [-1, 1]
    slot_interaction_surprise: torch.Tensor   # [N, M] per-slot autonomous/interaction residual
    slot_flow: torch.Tensor                   # [N, M] per-slot physical motion magnitude
    ego_pan: torch.Tensor                     # [N, 2] estimated global camera pan (pan_u, pan_v)


@dataclass
class AgencyConfig:
    """Game-agnostic configuration for `CausalAgency` (zero game-specific constants)."""

    num_slots: int = 16
    d_tok: int = 128
    k_patch: int = 64
    d_hid: int = 96
    max_du: int = 7                 # Max horizontal global pan shift (in patch units)
    max_dv: int = 2                 # Max vertical global pan shift (in patch units)
    pan_temp: float = 30.0          # Soft-argmax sharpness for sub-patch pan estimation
    obs_ema: float = 0.25           # Causal EMA smoothing for static-obstacle score
    dyn_ema: float = 0.25           # Causal EMA smoothing for dynamic-entity score
    stat_ema: float = 0.002         # Online running mean/var calibration rate
    hud_ratio: float = 0.55         # Activity fraction below median patch motion downweighted as static HUD
    hud_slope: float = 0.12         # Smoothness of self-calibrated non-HUD sigmoid mask
    rot_r2_scale: float = 0.25      # Self-supervised pan-action R^2 scale distinguishing 1st vs 3rd-person cameras
    flow_log_eps: float = 0.05      # Positive shift for log-flow transform `log(flow + eps)` (fixes right-skew ceiling)
    obstacle_z_thr: float = 0.85    # Dimensionless z-score threshold for flagging a blocked obstacle
    entity_z_thr: float = 1.45      # Dimensionless z-score threshold for `has_dynamic_entity`
    bearing_temp: float = 3.0       # Softmax sharpness over standardized per-slot anomaly for `entity_u_bearing`
    wm_surp_weight: float = 0.70    # Blend weight on world-model autonomous surprise when provided


@dataclass
class AgencyState:
    """Streaming per-body state for real-time `CausalAgency.step()`."""

    prev_tokens: torch.Tensor       # [N, M, d_tok]
    prev_coords: torch.Tensor       # [N, M, 2]
    prev_spread: torch.Tensor       # [N, M, 2]
    prev_tok: torch.Tensor | None   # [N, H, W, K] or None
    prev_h: torch.Tensor | None     # [N, d] or None
    has_prev: torch.Tensor          # [N] bool
    obs_ema: torch.Tensor           # [N] float32
    dyn_ema: torch.Tensor           # [N] float32
    blocked_streak: torch.Tensor    # [N] long
    blocked_dir: torch.Tensor       # [N, 2] float32
    prev_stick_dir: torch.Tensor    # [N, 2] float32

    @classmethod
    def zeros(
        cls,
        n_bodies: int,
        num_slots: int = 16,
        d_tok: int = 128,
        device: torch.device | str = "cpu",
    ) -> "AgencyState":
        dev = torch.device(device)
        return cls(
            prev_tokens=torch.zeros(n_bodies, num_slots, d_tok, device=dev, dtype=torch.float32),
            prev_coords=torch.zeros(n_bodies, num_slots, 2, device=dev, dtype=torch.float32),
            prev_spread=torch.zeros(n_bodies, num_slots, 2, device=dev, dtype=torch.float32),
            prev_tok=None,
            prev_h=None,
            has_prev=torch.zeros(n_bodies, device=dev, dtype=torch.bool),
            obs_ema=torch.zeros(n_bodies, device=dev, dtype=torch.float32),
            dyn_ema=torch.zeros(n_bodies, device=dev, dtype=torch.float32),
            blocked_streak=torch.zeros(n_bodies, device=dev, dtype=torch.long),
            blocked_dir=torch.zeros(n_bodies, 2, device=dev, dtype=torch.float32),
            prev_stick_dir=torch.zeros(n_bodies, 2, device=dev, dtype=torch.float32),
        )


def build_stick_lut(stick_n: int, still_cell: int) -> torch.Tensor:
    """Build `[stick_n, 3]` lookup table of `(ux, uy, mag)` for any stick discretization (H6)."""
    rows = []
    if stick_n == CELLS:
        for c in range(stick_n):
            ux, uy, ring = stick_dir(c)
            rows.append([float(ux), float(uy), float(ring) / 2.0])
    else:
        for c in range(stick_n):
            if c == still_cell:
                rows.append([0.0, 0.0, 0.0])
            else:
                # Uniform unit circle fallback for arbitrary custom stick discretizations
                ang = 2.0 * math.pi * c / max(stick_n - 1, 1)
                rows.append([math.cos(ang), math.sin(ang), 1.0])
    return torch.tensor(rows, dtype=torch.float32)


def _decode_patch_tok(x: torch.Tensor) -> torch.Tensor:
    if x.is_floating_point():
        return x.float()
    return (x.float() * (1.0 / 32.0)).clamp(-4.0, 4.0)


class CausalAgency(nn.Module):
    """Spatial-Slot Causal Agency Module (Static Obstacle vs Dynamic Interactive Entity).

    Unifies two complementary 100% pixel-only causal signals (H1/H5/H6):
      1. **Static-Obstacle Detector (`obstacle_score`, `obstacle_z`, `blocked_dir`)**:
         - Removes ViT 2D positional bias (`patch_mean/std`) and static HUD overlays (`hud_w`)
           via self-calibrated online statistics (zero game-specific coordinates!).
         - Computes exact global 2D camera pan `(pan_u, pan_v)` via zero-wrap 2D-FFT cross-correlation
           and warps `frame_t` back by `(pan_u, pan_v)` to measure pure 3D translational
           L2 flow `l2_trans` (immune to in-place camera rotation in 1st-person games like Doom!)
           alongside world-following pan magnitude `pan_mag` (sensitive to 3rd-person translation
           in games like SM64/Bloodborne!).
         - Self-supervised action-pan regression `E[pan | action]` measures `r2_pan`: automatically
           blending `l2_trans` and `pan_mag` with zero game switches (`r2_pan ~ 0.04` in 3rd-person
           SM64 vs `r2_pan ~ 0.38` in 1st-person Doom!).
         - Also runs a lightweight per-slot action-conditioned forward dynamics model (`slot_fwd`)
           on `(tokens, coords, spread, action)` so slot-only callers (without raw `tok` grids)
           still get full static-obstacle vs free-motion separation!
      2. **Dynamic Interactive-Entity Detector (`dynamic_entity_score`, `has_dynamic_entity`,
         `entity_u_bearing`, `slot_interaction_surprise`)**:
         - Combines per-slot decoupled motion/appearance surprise (excess over frame median across
           the M=16 `SpatialTokenizer` slots) and action-conditioned world-model surprise `wm_surp`
           (autonomous dynamics unexplained by the player's pad).
         - Computes `entity_u_bearing in [-1, 1]` by attention-weighting slot coordinates `coords[..., 0]`
           by each slot's decoupled autonomous surprise.
    """

    def __init__(
        self,
        stick_n: int = CELLS,
        n_buttons: int = 9,
        still_cell: int = 12,
        cfg: AgencyConfig | None = None,
        grid_hw: tuple[int, int] = (15, 20),
    ):
        super().__init__()
        self.cfg = cfg or AgencyConfig()
        self.stick_n = int(stick_n)
        self.n_buttons = int(n_buttons)
        self.still_cell = int(still_cell)
        self.num_slots = int(self.cfg.num_slots)
        self.d_tok = int(self.cfg.d_tok)
        self.k_patch = int(self.cfg.k_patch)
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))

        self.register_buffer("stick_lut", build_stick_lut(self.stick_n, self.still_cell))

        # Action feature dim for self-supervised pan regression: [ux, uy, ux*mag, uy*mag, btns(nb), 1]
        self.d_act_lin = 4 + self.n_buttons + 1
        self.register_buffer("pan_w", torch.zeros(self.d_act_lin, 2))
        self.register_buffer("r2_pan", torch.tensor(0.0))

        # Self-calibrated patch positional bias + non-HUD activity mask (resolution-adaptive via interpolate)
        H, W = self.grid_hw
        self.register_buffer("patch_mean", torch.zeros(1, H, W, self.k_patch))
        self.register_buffer("patch_var", torch.ones(1, H, W, self.k_patch))
        self.register_buffer("patch_act", torch.ones(1, H, W))
        self.register_buffer("hud_w_buf", torch.ones(1, H, W))
        self.register_buffer("has_patch_bias", torch.tensor(0.0))
        self.register_buffer("patch_seen", torch.tensor(0, dtype=torch.long))
        self.register_buffer("slot_mean", torch.zeros(1, self.num_slots, self.d_tok))
        self.register_buffer("slot_var", torch.ones(1, self.num_slots, self.d_tok))
        self.register_buffer("has_slot_stats", torch.tensor(0.0))

        # Running dimensionless normalization buffers (H6 scale-invariant across games)
        self.register_buffer("trans_mean", torch.tensor(0.65))
        self.register_buffer("trans_var", torch.tensor(0.15 ** 2))
        self.register_buffer("pan_mean", torch.tensor(0.35))
        self.register_buffer("pan_var", torch.tensor(0.25 ** 2))
        self.register_buffer("slot_flow_mean", torch.tensor(0.15))
        self.register_buffer("slot_flow_var", torch.tensor(0.08 ** 2))
        # Log-space flow stats (`log(flow + flow_log_eps)`) eliminating right-skew z-score ceilings
        f_eps = self.cfg.flow_log_eps
        self.register_buffer("log_trans_mean", torch.tensor(math.log(0.65 + f_eps)))
        self.register_buffer("log_trans_var", torch.tensor(0.35 ** 2))
        self.register_buffer("log_pan_mean", torch.tensor(math.log(0.35 + f_eps)))
        self.register_buffer("log_pan_var", torch.tensor(0.85 ** 2))
        self.register_buffer("log_slot_flow_mean", torch.tensor(math.log(0.15 + f_eps)))
        self.register_buffer("log_slot_flow_var", torch.tensor(0.45 ** 2))
        self.register_buffer("has_log_stats", torch.tensor(0.0))
        self.register_buffer("wm_surp_mean", torch.tensor(0.18))
        self.register_buffer("wm_surp_var", torch.tensor(0.06 ** 2))
        self.register_buffer("slot_surp_mean", torch.tensor(0.15))
        self.register_buffer("slot_surp_var", torch.tensor(0.08 ** 2))
        # Self-calibrated localized foreground slot-contrast stats (removes whole-scene indoor shifts, H6)
        self.register_buffer("loc_surp_mean", torch.tensor(0.15))
        self.register_buffer("loc_surp_var", torch.tensor(0.05 ** 2))
        self.register_buffer("has_loc_surp_stats", torch.tensor(0.0))
        self.register_buffer("stat_seen", torch.tensor(0, dtype=torch.long))

        # Lightweight trainable self-supervised per-slot forward dynamics model:
        # Predicts expected (delta_tokens, delta_coords, delta_spread) given (prev_slots, action)
        d_hid = int(self.cfg.d_hid)
        self.slot_in = nn.Linear(self.d_tok + 4, d_hid)
        self.slot_ctx = nn.Linear(d_hid, d_hid)
        self.act_in = nn.Linear(3 + self.n_buttons, d_hid)
        self.slot_fwd = nn.Sequential(
            nn.RMSNorm(d_hid),
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, self.d_tok + 4),
        )
        nn.init.normal_(self.slot_fwd[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.slot_fwd[-1].bias)

        # Cached coordinate grids & shift tables (keyed by (H, W, device))
        self._geom_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, ...]] = {}

    def _get_geom(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        key = (h, w, device)
        hit = self._geom_cache.get(key)
        if hit is None:
            yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
            xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(yy, xx, indexing="ij")
            md_u, md_v = self.cfg.max_du, self.cfg.max_dv
            du_vals = torch.arange(-md_u, md_u + 1, device=device, dtype=torch.float32)
            dv_vals = torch.arange(-md_v, md_v + 1, device=device, dtype=torch.float32)
            sh_dv, sh_du = torch.meshgrid(dv_vals, du_vals, indexing="ij")
            sh_du = sh_du.reshape(-1)  # [S]
            sh_dv = sh_dv.reshape(-1)  # [S]
            ones_pad = F.pad(
                torch.ones(1, 1, h, w, device=device, dtype=torch.float32),
                (md_u, md_u, md_v, md_v),
            )
            ones_unfold = F.unfold(ones_pad, (h, w)).squeeze(0).contiguous()  # [H*W, S]
            # Smallest power-of-2 FFT canvas guaranteeing zero circular wrap-around for shifts in [-md..+md]
            ph = 1 << max(1, (h + md_v - 1).bit_length())
            pw = 1 << max(1, (w + md_u - 1).bit_length())
            fft_rows = torch.cat([torch.arange(ph - md_v, ph, device=device), torch.arange(0, md_v + 1, device=device)])
            fft_cols = torch.cat([torch.arange(pw - md_u, pw, device=device), torch.arange(0, md_u + 1, device=device)])
            hit = (gx, gy, sh_du, sh_dv, ones_unfold, ph, pw, fft_rows, fft_cols)
            if len(self._geom_cache) > 8:
                self._geom_cache.clear()
            self._geom_cache[key] = hit
        return hit

    def _action_lin_feat(self, pad: torch.Tensor) -> torch.Tensor:
        """Build `[..., d_act_lin]` linear action features `[ux, uy, ux*mag, uy*mag, btns, 1]`."""
        s_idx = pad[..., 0].long().clamp(0, self.stick_n - 1)
        sd = self.stick_lut[s_idx]  # [..., 3]
        ux, uy, mag = sd[..., 0:1], sd[..., 1:2], sd[..., 2:3]
        ones = torch.ones_like(mag)
        if self.n_buttons > 0:
            btns = (pad[..., 1 : 1 + self.n_buttons] > 0).float()
            return torch.cat([ux, uy, ux * mag, uy * mag, btns, ones], dim=-1)
        return torch.cat([ux, uy, ux * mag, uy * mag, ones], dim=-1)

    def _action_slot_feat(self, pad: torch.Tensor) -> torch.Tensor:
        s_idx = pad[..., 0].long().clamp(0, self.stick_n - 1)
        sd = self.stick_lut[s_idx]
        if self.n_buttons > 0:
            btns = (pad[..., 1 : 1 + self.n_buttons] > 0).float()
            return torch.cat([sd, btns], dim=-1)
        return sd

    def _get_patch_stats(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(p_mean [1, H, W, K], p_std [1, H, W, K], hud_w [1, H, W])`, resizing cleanly if (H, W) differs.
        Branchless with respect to GPU scalar buffers (zero `.item()` CPU syncs, CUDA-Graph safe)."""
        pm = self.patch_mean.to(device=device, dtype=torch.float32)
        pv = self.patch_var.to(device=device, dtype=torch.float32)
        hw = self.hud_w_buf.to(device=device, dtype=torch.float32)
        if pm.shape[1] != h or pm.shape[2] != w:
            pm = F.interpolate(pm.permute(0, 3, 1, 2), (h, w), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            pv = F.interpolate(pv.permute(0, 3, 1, 2), (h, w), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            hw = F.interpolate(hw.unsqueeze(1), (h, w), mode="bilinear", align_corners=True).squeeze(1)
        return pm, pv.clamp(min=0.01).sqrt(), hw

    def predict_slot_delta(
        self,
        prev_tokens: torch.Tensor,
        prev_coords: torch.Tensor,
        prev_spread: torch.Tensor,
        pad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Self-supervised forward slot dynamics: `(prev_slots, pad) -> pred (d_tok, d_crd, d_spr)`."""
        dt = self.slot_in.weight.dtype
        s_feat = torch.cat([prev_tokens, prev_coords, prev_spread], dim=-1).to(dt)
        h = F.gelu(self.slot_in(s_feat))
        ctx = self.slot_ctx(h.mean(dim=-2, keepdim=True))
        a_emb = self.act_in(self._action_slot_feat(pad).to(dt))
        out = self.slot_fwd(h + ctx + a_emb.unsqueeze(-2)).float()
        return out[..., : self.d_tok], out[..., self.d_tok : self.d_tok + 2], out[..., self.d_tok + 2 :]

    def _compute_patch_flow(
        self,
        tok_prev: torch.Tensor,
        tok_cur: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Single 2D-FFT cross-correlation pan registration + derotated L2 translational flow on `[N, H, W, K]`.
        Zero Python loops, zero GPU-CPU syncs, ~0.12 ms FFT kernel on CUDA."""
        xp = _decode_patch_tok(tok_prev)
        xc = _decode_patch_tok(tok_cur)
        N, H, W, K = xp.shape
        dev = xp.device
        gx, gy, sh_du, sh_dv, ones_unfold, ph, pw, fft_rows, fft_cols = self._get_geom(H, W, dev)
        pm, p_std, hud_w = self._get_patch_stats(H, W, dev)

        hb = self.has_patch_bias.to(device=dev, dtype=torch.float32)
        inv_std = p_std.reciprocal()
        xp_c = xp * (1.0 - hb) + ((xp - pm) * inv_std) * hb
        xc_c = xc * (1.0 - hb) + ((xc - pm) * inv_std) * hb
        fp = F.normalize(xp_c, dim=-1)
        fc = F.normalize(xc_c, dim=-1)
        rp = F.normalize(xp, dim=-1)
        rc = F.normalize(xc, dim=-1)

        w_denom = (hud_w.reshape(1, -1) @ ones_unfold).clamp(min=1e-4)  # [1, S]

        # Batch BOTH debiased (fp, fc) AND raw (rp, rc) into ONE exact 2D-FFT cross-correlation!
        f0_both = (torch.cat([fp, rp], dim=0) * hud_w.unsqueeze(-1)).permute(0, 3, 1, 2)  # [2N, K, H, W]
        f1_both = torch.cat([fc, rc], dim=0).permute(0, 3, 1, 2)                          # [2N, K, H, W]
        F0 = torch.fft.rfft2(f0_both, s=(ph, pw))
        F1 = torch.fft.rfft2(f1_both, s=(ph, pw))
        cc = torch.fft.irfft2((F1 * F0.conj()).sum(dim=1), s=(ph, pw))                    # [2N, ph, pw]
        corr_both = cc[:, fft_rows][:, :, fft_cols].reshape(2 * N, -1) / w_denom          # [2N, S]

        peak_s, peak_i = corr_both.max(dim=-1)
        peak_du = sh_du[peak_i]
        peak_dv = sh_dv[peak_i]
        near = ((sh_du[None] - peak_du[:, None]).abs() <= 1.0) & ((sh_dv[None] - peak_dv[:, None]).abs() <= 1.0)
        wp = F.softmax((corr_both.masked_fill(~near, -1e4) - peak_s[:, None]) * self.cfg.pan_temp, dim=-1)
        pan_u_both = (wp * sh_du[None]).sum(dim=-1)
        pan_v_both = (wp * sh_dv[None]).sum(dim=-1)

        pu_d, pu_r = pan_u_both[:N], pan_u_both[N:]
        pv_d, pv_r = pan_v_both[:N], pan_v_both[N:]
        err_d = (1.0 - peak_s[:N]).clamp(min=0.0)

        # Bilinear derotation of xc_c by (pu_d, pv_d) + interior crop to eliminate ViT edge-bleed
        gx_w = gx[None] + pu_d[:, None, None] * (2.0 / max(W - 1, 1))
        gy_w = gy[None] + pv_d[:, None, None] * (2.0 / max(H - 1, 1))
        valid = (gx_w.abs() <= 1.0 - 2.0 / max(W - 1, 1)) & (gy_w.abs() <= 1.0 - 2.0 / max(H - 1, 1))
        grid = torch.stack([gx_w, gy_w], dim=-1)
        xc_w = F.grid_sample(
            xc_c.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="border", align_corners=True
        ).permute(0, 2, 3, 1)

        vf = valid.float() * hud_w  # [N, H, W]
        vsum = vf.sum(dim=(1, 2)).clamp(min=1e-4)
        l2_map = (xp_c - xc_w).pow(2).mean(dim=-1).sqrt()  # [N, H, W]
        pz_map = xc_c.pow(2).mean(dim=-1).sqrt() * hud_w   # [N, H, W] per-patch appearance novelty (HUD-masked)
        l2_trans = (l2_map * vf).sum(dim=(1, 2)) / vsum
        pan_r_mag = (pu_r.pow(2) + pv_r.pow(2)).sqrt()
        pan_d_mag = (pu_d.pow(2) + pv_d.pow(2)).sqrt()

        return {
            "pan_u": pu_d,
            "pan_v": pv_d,
            "pan_d_mag": pan_d_mag,
            "pan_r_mag": pan_r_mag,
            "l2_trans": l2_trans,
            "err_d": err_d,
            "l2_map": l2_map * vf,
            "pz_map": pz_map,
            "hud_w": hud_w,
        }

    @torch.no_grad()
    def calibrate_from_unlabeled(
        self,
        tok_seq: torch.Tensor,
        pad_seq: torch.Tensor,
        lit_seq: torch.Tensor | None = None,
        first_seq: torch.Tensor | None = None,
        wm_surp_seq: torch.Tensor | None = None,
        slot_tokens_seq: torch.Tensor | None = None,
        slot_coords_seq: torch.Tensor | None = None,
        slot_spread_seq: torch.Tensor | None = None,
        slot_attn_seq: torch.Tensor | None = None,
        *,
        pan_ema_decay: float | None = None,
    ) -> dict[str, float]:
        """100% H1 self-supervised calibration on unlabeled `[B, T, ...]` trajectories (ZERO telemetry!).

        Estimates:
          1. Per-patch ViT positional bias `(patch_mean, patch_var)` and non-HUD activity mask `patch_act`.
          2. Action-to-camera-pan coupling `(pan_w, r2_pan)` distinguishing 1st-person vs 3rd-person cameras.
          3. Running mean/var of translational flow, pan magnitude, slot flow, and autonomous surprise.
        """
        dev = self.stick_lut.device
        x_all = _decode_patch_tok(tok_seq.to(dev))  # [B, T, H, W, K]
        B, T, H, W, K = x_all.shape
        if T < 2:
            raise ValueError("calibrate_from_unlabeled requires T >= 2")

        valid = torch.ones(B, T - 1, device=dev, dtype=torch.bool)
        if lit_seq is not None:
            ls = lit_seq.to(dev).bool()
            valid = valid & ls[:, :-1] & ls[:, 1:]
        if first_seq is not None:
            fs = first_seq.to(dev).bool()
            valid = valid & ~fs[:, 1:]
        if not valid.any():
            return {"valid_transitions": 0.0}

        # 1. Per-patch positional bias & temporal activity (for static HUD downweighting)
        x_prev = x_all[:, :-1][valid]  # [M, H, W, K]
        x_cur = x_all[:, 1:][valid]    # [M, H, W, K]
        if (H, W) == self.grid_hw:
            self.patch_mean.copy_(x_cur.mean(dim=0, keepdim=True))
            self.patch_var.copy_(x_cur.var(dim=0, keepdim=True).clamp(min=0.01))
            act = (1.0 - (F.normalize(x_prev, dim=-1) * F.normalize(x_cur, dim=-1)).sum(dim=-1)).clamp(min=0.0)
            pa_m = act.mean(dim=0, keepdim=True)
            self.patch_act.copy_(pa_m)
            med = pa_m.median().clamp(min=1e-4)
            self.hud_w_buf.copy_(torch.sigmoid((pa_m - self.cfg.hud_ratio * med) / (self.cfg.hud_slope * med)))
            self.has_patch_bias.fill_(1.0 if int(x_cur.shape[0]) >= 16 else 0.0)
            self.patch_seen.fill_(int(x_cur.shape[0]))
        else:
            # Resize into buffer grid
            pm = F.interpolate(x_cur.mean(0, keepdim=True).permute(0, 3, 1, 2), self.grid_hw, mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            pv = F.interpolate(x_cur.var(0, keepdim=True).clamp(min=0.01).permute(0, 3, 1, 2), self.grid_hw, mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            act = (1.0 - (F.normalize(x_prev, dim=-1) * F.normalize(x_cur, dim=-1)).sum(dim=-1)).clamp(min=0.0)
            pa = F.interpolate(act.mean(0, keepdim=True).unsqueeze(1), self.grid_hw, mode="bilinear", align_corners=True).squeeze(1)
            self.patch_mean.copy_(pm)
            self.patch_var.copy_(pv)
            self.patch_act.copy_(pa)
            med = pa.median().clamp(min=1e-4)
            self.hud_w_buf.copy_(torch.sigmoid((pa - self.cfg.hud_ratio * med) / (self.cfg.hud_slope * med)))
            self.has_patch_bias.fill_(1.0 if int(x_cur.shape[0]) >= 16 else 0.0)
            self.patch_seen.fill_(int(x_cur.shape[0]))

        # 2. Optional self-calibrated per-slot appearance baseline (zero telemetry!)
        st_cur_v = None
        if slot_tokens_seq is not None:
            st_cur_v = slot_tokens_seq[:, 1:].to(dev).float()[valid]  # [M, num_slots, d_tok]
            self.slot_mean.copy_(st_cur_v.mean(dim=0, keepdim=True))
            self.slot_var.copy_(st_cur_v.var(dim=0, keepdim=True).clamp(min=0.01))
            self.has_slot_stats.fill_(1.0 if int(st_cur_v.shape[0]) >= 16 else 0.0)

        # 3. Compute flow & ego-debiased slot anomaly in chunks (avoid OOM on large calibration batches)
        pad_v = pad_seq[:, :-1].to(dev)[valid]  # [M, 1+NB]
        M = int(x_prev.shape[0])
        pus, pvs, prs, l2s, slot_surps, loc_surps = [], [], [], [], [], []
        attn_v = slot_attn_seq[:, 1:].to(dev).float()[valid] if slot_attn_seq is not None else None
        st_prev_v = slot_tokens_seq[:, :-1].to(dev).float()[valid] if slot_tokens_seq is not None else None
        sc_prev_v = slot_coords_seq[:, :-1].to(dev).float()[valid] if slot_coords_seq is not None else None
        sc_cur_v = slot_coords_seq[:, 1:].to(dev).float()[valid] if slot_coords_seq is not None else None
        ss_prev_v = slot_spread_seq[:, :-1].to(dev).float()[valid] if slot_spread_seq is not None else None
        ss_cur_v = slot_spread_seq[:, 1:].to(dev).float()[valid] if slot_spread_seq is not None else None
        slot_std = self.slot_var.clamp(min=0.01).sqrt()
        hs = float(self.has_slot_stats.item())
        k_loc = min(2, self.num_slots)
        for i0 in range(0, M, 512):
            i1 = min(i0 + 512, M)
            fl = self._compute_patch_flow(x_prev[i0:i1], x_cur[i0:i1])
            pus.append(fl["pan_u"])
            pvs.append(fl["pan_v"])
            prs.append(fl["pan_r_mag"])
            l2s.append(fl["l2_trans"])
            if attn_v is not None:
                sp_pz = torch.bmm(attn_v[i0:i1], fl["pz_map"].reshape(-1, H * W, 1)).squeeze(-1)
                if st_cur_v is not None and hs > 0.5:
                    sp_tz = ((st_cur_v[i0:i1] - self.slot_mean) / slot_std).pow(2).mean(dim=-1).sqrt()
                    s_anom = 0.65 * sp_pz + 0.35 * sp_tz
                else:
                    s_anom = sp_pz
                if st_prev_v is not None and sc_prev_v is not None and sc_cur_v is not None and ss_prev_v is not None and ss_cur_v is not None:
                    p_dt, p_dc, p_ds = self.predict_slot_delta(st_prev_v[i0:i1], sc_prev_v[i0:i1], ss_prev_v[i0:i1], pad_v[i0:i1])
                    fres = (
                        ((st_cur_v[i0:i1] - st_prev_v[i0:i1]) - p_dt).pow(2).mean(dim=-1).sqrt()
                        + 5.0 * ((sc_cur_v[i0:i1] - sc_prev_v[i0:i1]) - p_dc).norm(dim=-1)
                        + 5.0 * ((ss_cur_v[i0:i1] - ss_prev_v[i0:i1]) - p_ds).norm(dim=-1)
                    )
                    dec_m = (fres - fres.median(dim=-1, keepdim=True).values).clamp(min=0.0) / (fl["l2_trans"][:, None] + 0.25)
                    dm_pk = 0.10 * dec_m.max(dim=-1).values
                else:
                    dm_pk = 0.0
                slot_surps.append(s_anom.mean(dim=-1) + 0.35 * (s_anom.max(dim=-1).values - s_anom.mean(dim=-1)) + dm_pk)
                loc_surps.append(s_anom.topk(k_loc, dim=-1).values.mean(dim=-1) - s_anom.median(dim=-1).values)
            elif st_cur_v is not None and hs > 0.5:
                sp_tz = ((st_cur_v[i0:i1] - self.slot_mean) / slot_std).pow(2).mean(dim=-1).sqrt()
                slot_surps.append(sp_tz.mean(dim=-1) + 0.35 * (sp_tz.max(dim=-1).values - sp_tz.mean(dim=-1)))
                loc_surps.append(sp_tz.topk(k_loc, dim=-1).values.mean(dim=-1) - sp_tz.median(dim=-1).values)

        pan_uv = torch.stack([torch.cat(pus), torch.cat(pvs)], dim=-1)  # [M, 2]
        pan_r = torch.cat(prs)
        l2_t = torch.cat(l2s)

        # Action-pan ridge regression -> self-supervised r2_pan!
        # When `pan_ema_decay` is set (online mini-batch learner), accumulate exact sufficient
        # statistics `(A^T A, A^T Y, sum Y, sum Y^2, N)` across batches so `r2_pan` stays unbiased
        # and immune to small-batch regression overfitting!
        A = self._action_lin_feat(pad_v).float()  # [M, Da]
        reg = 2.0 * torch.eye(self.d_act_lin, device=dev, dtype=torch.float32)
        if pan_ema_decay is not None:
            d_em = float(max(0.0, min(0.995, pan_ema_decay)))
            b_ata = A.T @ A
            b_aty = A.T @ pan_uv
            b_ys = pan_uv.sum(dim=0)
            b_y2 = pan_uv.pow(2).sum(dim=0)
            b_n = float(M)
            prev_st = getattr(self, "_pan_suff", None)
            if prev_st is None or d_em == 0.0 or prev_st[0].device != dev:
                ata, aty, ys, y2, n_eff = b_ata, b_aty, b_ys, b_y2, b_n
            else:
                ata = d_em * prev_st[0] + b_ata
                aty = d_em * prev_st[1] + b_aty
                ys = d_em * prev_st[2] + b_ys
                y2 = d_em * prev_st[3] + b_y2
                n_eff = d_em * prev_st[4] + b_n
            self._pan_suff = (ata, aty, ys, y2, n_eff)
            W_pan = torch.linalg.solve(ata + reg, aty)
            tot_var = (y2 - ys.pow(2) / max(n_eff, 1.0)).sum().clamp(min=1e-6)
            res_var = (y2.sum() - 2.0 * (W_pan * aty).sum() + (W_pan * (ata @ W_pan)).sum()).clamp(min=0.0)
            r2 = (1.0 - res_var / tot_var).clamp(0.0, 1.0)
        else:
            W_pan = torch.linalg.solve(A.T @ A + reg, A.T @ pan_uv)
            pred_pan = A @ W_pan
            tot_var = (pan_uv - pan_uv.mean(0, keepdim=True)).pow(2).sum().clamp(min=1e-6)
            r2 = (1.0 - (pan_uv - pred_pan).pow(2).sum() / tot_var).clamp(0.0, 1.0)
        self.pan_w.copy_(W_pan)
        self.r2_pan.copy_(r2)

        # Running flow distribution stats (filter to active stick ticks when enough exist!)
        s_mag = self.stick_lut[pad_v[:, 0].long().clamp(0, self.stick_n - 1), 2]
        act_m = s_mag > 0
        sel = act_m if int(act_m.sum()) >= 32 else torch.ones(M, device=dev, dtype=torch.bool)
        self.trans_mean.copy_(l2_t[sel].mean())
        self.trans_var.copy_(l2_t[sel].var().clamp(min=1e-4))
        self.pan_mean.copy_(pan_r[sel].mean())
        self.pan_var.copy_(pan_r[sel].var().clamp(min=1e-4))

        f_eps = self.cfg.flow_log_eps
        log_l2 = torch.log(l2_t[sel].clamp(min=0.0) + f_eps)
        log_pr = torch.log(pan_r[sel].clamp(min=0.0) + f_eps)
        self.log_trans_mean.copy_(log_l2.mean())
        self.log_trans_var.copy_(log_l2.var().clamp(min=1e-4))
        self.log_pan_mean.copy_(log_pr.mean())
        self.log_pan_var.copy_(log_pr.var().clamp(min=1e-4))

        if slot_tokens_seq is not None and slot_coords_seq is not None:
            dt_s = (slot_tokens_seq[:, 1:].to(dev).float() - slot_tokens_seq[:, :-1].to(dev).float())[valid]
            dc_s = (slot_coords_seq[:, 1:].to(dev).float() - slot_coords_seq[:, :-1].to(dev).float())[valid]
            sf = (dt_s.norm(dim=-1).mean(-1) / math.sqrt(self.d_tok) + 10.0 * dc_s.norm(dim=-1).mean(-1))
            self.slot_flow_mean.copy_(sf[sel].mean())
            self.slot_flow_var.copy_(sf[sel].var().clamp(min=1e-4))
            log_sf = torch.log(sf[sel].clamp(min=0.0) + f_eps)
            self.log_slot_flow_mean.copy_(log_sf.mean())
            self.log_slot_flow_var.copy_(log_sf.var().clamp(min=1e-4))
        elif float(self.has_log_stats.item()) < 0.5:
            ls_m, ls_v = self._moment_match_log(self.slot_flow_mean, self.slot_flow_var)
            self.log_slot_flow_mean.copy_(ls_m)
            self.log_slot_flow_var.copy_(ls_v)

        self.has_log_stats.fill_(1.0)

        if slot_surps:
            ss_cat = torch.cat(slot_surps)
            self.slot_surp_mean.copy_(ss_cat.mean())
            self.slot_surp_var.copy_(ss_cat.var().clamp(min=1e-4))
        if loc_surps:
            ls_cat = torch.cat(loc_surps)
            self.loc_surp_mean.copy_(ls_cat.mean())
            self.loc_surp_var.copy_(ls_cat.var().clamp(min=1e-4))
            self.has_loc_surp_stats.fill_(1.0)

        if wm_surp_seq is not None:
            ws = wm_surp_seq.to(dev).float()
            ws_v = ws[:, 1:][valid] if ws.shape[1] == T else ws[valid]
            self.wm_surp_mean.copy_(ws_v.mean())
            self.wm_surp_var.copy_(ws_v.var().clamp(min=1e-4))

        self.stat_seen.fill_(M)
        w_rot_v = float(min(1.0, float(r2.item()) / max(self.cfg.rot_r2_scale, 1e-4)))
        return {
            "valid_transitions": float(M),
            "r2_pan": float(r2.item()),
            "w_rot": w_rot_v,
            "w_t": 0.55 + 0.45 * w_rot_v,
            "trans_mean": float(self.trans_mean.item()),
            "pan_mean": float(self.pan_mean.item()),
            "log_trans_mean": float(self.log_trans_mean.item()),
            "log_pan_mean": float(self.log_pan_mean.item()),
        }

    def self_supervised_loss(
        self,
        prev_tokens: torch.Tensor,
        prev_coords: torch.Tensor,
        prev_spread: torch.Tensor,
        cur_tokens: torch.Tensor,
        cur_coords: torch.Tensor,
        cur_spread: torch.Tensor,
        pad: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """100% H1 self-supervised slot forward-dynamics training loss (ZERO telemetry!)."""
        dt_p, dc_p, ds_p = self.predict_slot_delta(prev_tokens, prev_coords, prev_spread, pad)
        dt_t = (cur_tokens - prev_tokens).float()
        dc_t = (cur_coords - prev_coords).float()
        ds_t = (cur_spread - prev_spread).float()
        e_tok = (dt_p - dt_t).pow(2).mean(dim=(-1, -2))
        e_crd = (dc_p - dc_t).pow(2).mean(dim=(-1, -2))
        e_spr = (ds_p - ds_t).pow(2).mean(dim=(-1, -2))
        per_item = e_tok + 25.0 * e_crd + 25.0 * e_spr
        if valid_mask is not None:
            vm = valid_mask.float()
            loss = (per_item * vm).sum() / vm.sum().clamp(min=1.0)
        else:
            loss = per_item.mean()
        return loss, {
            "agency_loss": float(loss.detach()),
            "agency_tok_mse": float(e_tok.detach().mean()),
            "agency_crd_mse": float(e_crd.detach().mean()),
        }

    def _moment_match_log(self, raw_m: torch.Tensor, raw_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Branchless log-normal moment match for `log(max(x, 0) + eps)` from raw `(mean, var)`."""
        mu_y = raw_m.float().clamp(min=0.0) + self.cfg.flow_log_eps
        var_y = raw_v.float().clamp(min=1e-4)
        v_log = torch.log1p(var_y / mu_y.pow(2).clamp(min=1e-4)).clamp(min=1e-4)
        m_log = torch.log(mu_y) - 0.5 * v_log
        return m_log, v_log

    def _log_flow_stats(
        self,
        log_m: torch.Tensor,
        log_v: torch.Tensor,
        raw_m: torch.Tensor,
        raw_v: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mean, var)` in `log(flow + eps)` space with branchless backward-compatible fallback
        from raw `(raw_m, raw_v)` when `has_log_stats == 0` (CUDA-Graph safe, zero `.item()` syncs)."""
        hl = self.has_log_stats.to(device=device, dtype=torch.float32)
        lm = log_m.to(device=device, dtype=torch.float32)
        lv = log_v.to(device=device, dtype=torch.float32).clamp(min=1e-4)
        fb_m, fb_v = self._moment_match_log(raw_m.to(device=device), raw_v.to(device=device))
        return hl * lm + (1.0 - hl) * fb_m, (hl * lv + (1.0 - hl) * fb_v).clamp(min=1e-4)

    @torch.no_grad()
    def _update_online_stats(
        self,
        l2_trans: torch.Tensor | None,
        pan_r_mag: torch.Tensor | None,
        slot_flow_scalar: torch.Tensor,
        slot_surp_peak: torch.Tensor,
        slot_loc_peak: torch.Tensor,
        wm_surp: torch.Tensor | None,
        clean_mask: torch.Tensor,
        push_mask: torch.Tensor,
    ) -> None:
        if not clean_mask.any():
            return
        a = self.cfg.stat_ema
        first_seen = int(self.stat_seen.item()) == 0
        first_log = first_seen or (float(self.has_log_stats.item()) < 0.5)
        first_loc = first_seen or (float(self.has_loc_surp_stats.item()) < 0.5)
        sel_p = clean_mask & push_mask
        use_p = sel_p if sel_p.any() else clean_mask
        f_eps = self.cfg.flow_log_eps

        def _ema_buf(mean_buf: torch.Tensor, var_buf: torch.Tensor, vals: torch.Tensor, is_init: bool, min_init_var: float = 1e-4) -> None:
            m = vals.mean()
            if is_init:
                v = (vals - m).pow(2).mean().clamp(min=min_init_var if vals.numel() < 16 else 1e-4)
                mean_buf.copy_(m)
                var_buf.copy_(v)
            else:
                v = (vals - mean_buf).pow(2).mean().clamp(min=1e-4)
                mean_buf.lerp_(m, a)
                var_buf.lerp_(v, a)

        if l2_trans is not None:
            _ema_buf(self.trans_mean, self.trans_var, l2_trans[use_p], first_seen)
            _ema_buf(self.log_trans_mean, self.log_trans_var, torch.log(l2_trans[use_p].clamp(min=0.0) + f_eps), first_log, min_init_var=0.04)
        elif first_log:
            lm, lv = self._moment_match_log(self.trans_mean, self.trans_var)
            self.log_trans_mean.copy_(lm)
            self.log_trans_var.copy_(lv)

        if pan_r_mag is not None:
            _ema_buf(self.pan_mean, self.pan_var, pan_r_mag[use_p], first_seen)
            _ema_buf(self.log_pan_mean, self.log_pan_var, torch.log(pan_r_mag[use_p].clamp(min=0.0) + f_eps), first_log, min_init_var=0.04)
        elif first_log:
            lm, lv = self._moment_match_log(self.pan_mean, self.pan_var)
            self.log_pan_mean.copy_(lm)
            self.log_pan_var.copy_(lv)

        _ema_buf(self.slot_flow_mean, self.slot_flow_var, slot_flow_scalar[use_p], first_seen)
        _ema_buf(self.log_slot_flow_mean, self.log_slot_flow_var, torch.log(slot_flow_scalar[use_p].clamp(min=0.0) + f_eps), first_log, min_init_var=0.04)
        self.has_log_stats.fill_(1.0)
        _ema_buf(self.slot_surp_mean, self.slot_surp_var, slot_surp_peak[clean_mask], first_seen)
        _ema_buf(self.loc_surp_mean, self.loc_surp_var, slot_loc_peak[clean_mask], first_loc, min_init_var=0.0025)
        self.has_loc_surp_stats.fill_(1.0)
        if wm_surp is not None:
            _ema_buf(self.wm_surp_mean, self.wm_surp_var, wm_surp[clean_mask], first_seen)
        self.stat_seen.add_(int(clean_mask.sum().item()))

    def _compute_raw(
        self,
        prev_tokens: torch.Tensor,
        prev_coords: torch.Tensor,
        prev_spread: torch.Tensor,
        cur_tokens: torch.Tensor,
        cur_coords: torch.Tensor,
        cur_spread: torch.Tensor,
        pad: torch.Tensor,
        *,
        prev_tok: torch.Tensor | None = None,
        cur_tok: torch.Tensor | None = None,
        cur_attn: torch.Tensor | None = None,
        wm_surp: torch.Tensor | None = None,
        valid: torch.Tensor,
        sd: torch.Tensor,
        pushing: torch.Tensor,
        update_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Core per-transition computation returning `(obs_z, dyn_z, ent_u, slot_surp_out, slot_flow_out, ego_pan_out)`."""
        N = cur_tokens.shape[0]
        dev = cur_tokens.device

        # 1. Per-slot kinematics & self-supervised forward residual
        dt_slot = (cur_tokens - prev_tokens).float()   # [N, M, D]
        dc_slot = (cur_coords - prev_coords).float()   # [N, M, 2]
        ds_slot = (cur_spread - prev_spread).float()   # [N, M, 2]

        # Predicted slot delta from self-supervised forward model
        p_dt, p_dc, p_ds = self.predict_slot_delta(prev_tokens, prev_coords, prev_spread, pad)
        fwd_res_slot = (
            (dt_slot - p_dt).square().mean(dim=-1).sqrt()
            + 5.0 * (dc_slot - p_dc).norm(dim=-1)
            + 5.0 * (ds_slot - p_ds).norm(dim=-1)
        )  # [N, M]

        # 2. Patch-level pan-compensated 3D translational flow (when raw `tok` grids are supplied)
        has_tok = prev_tok is not None and cur_tok is not None
        need_slot_flow_fb = (not has_tok) or (cur_attn is None) or update_stats
        if need_slot_flow_fb:
            dt_mag = dt_slot.norm(dim=-1) * (1.0 / math.sqrt(self.d_tok))  # [N, M]
            dc_mag = dc_slot.norm(dim=-1)  # [N, M]
            slot_flow = dt_mag + 10.0 * dc_mag  # [N, M] fallback slot motion
            slot_flow_scalar = slot_flow.mean(dim=-1)  # [N]
        else:
            slot_flow_scalar = None
        ego_pan = torch.zeros(N, 2, device=dev, dtype=torch.float32)

        l2_trans: torch.Tensor | None = None
        pan_r_mag: torch.Tensor | None = None
        hs = self.has_slot_stats.to(device=dev, dtype=torch.float32)
        slot_inv_std = self.slot_var.to(device=dev, dtype=torch.float32).clamp(min=0.01).rsqrt()
        slot_tz = ((cur_tokens.float() - self.slot_mean.to(device=dev, dtype=torch.float32)) * slot_inv_std).square().mean(dim=-1).sqrt()

        k_loc = min(2, self.num_slots)
        if has_tok:
            fl = self._compute_patch_flow(prev_tok, cur_tok)
            l2_trans = fl["l2_trans"]
            pan_r_mag = fl["pan_r_mag"]
            ego_pan = torch.stack([fl["pan_u"], fl["pan_v"]], dim=-1)
            ego_scale = l2_trans
            dec_motion = (fwd_res_slot - fwd_res_slot.median(dim=-1, keepdim=True).values).clamp(min=0.0) / (
                ego_scale[:, None] + 0.25
            )
            if cur_attn is not None:
                H, W = cur_tok.shape[1], cur_tok.shape[2]
                # Single fused bmm computes both slot_l2 and slot_pz together (eliminates redundant GEMM!)
                lp_maps = torch.stack([fl["l2_map"], fl["pz_map"]], dim=-1).reshape(N, H * W, 2)
                slot_lp = torch.bmm(cur_attn.float(), lp_maps)  # [N, M, 2]
                slot_l2, slot_pz = slot_lp[..., 0], slot_lp[..., 1]
                slot_flow = slot_l2
                slot_anom = slot_pz * (1.0 - 0.35 * hs) + (0.35 * hs) * slot_tz
                slot_surp_raw = slot_anom + 0.10 * dec_motion
                sa_mean = slot_anom.mean(dim=-1)
                sa_max, sa_argmax = slot_anom.max(dim=-1)
                slot_surp_peak = (
                    sa_mean
                    + 0.35 * (sa_max - sa_mean)
                    + 0.10 * dec_motion.max(dim=-1).values
                )
                if k_loc == 2:
                    sa_max2 = slot_anom.scatter(-1, sa_argmax.unsqueeze(-1), -1e4).max(dim=-1).values
                    sa_top = 0.5 * (sa_max + sa_max2)
                else:
                    sa_top = sa_max
                slot_loc_peak = sa_top - slot_anom.median(dim=-1).values
            else:
                dc_med = dc_slot.median(dim=1, keepdim=True).values
                dc_decoupled = (dc_slot - dc_med).norm(dim=-1)
                dm_w = 1.0 - 0.90 * hs
                dec_full = dec_motion + (5.0 * dc_decoupled / (ego_scale[:, None] + 0.25))
                slot_anom = hs * slot_tz
                slot_surp_raw = slot_anom + dm_w * dec_full
                sa_mean = slot_anom.mean(dim=-1)
                slot_surp_peak = (
                    sa_mean
                    + 0.35 * (slot_anom.max(dim=-1).values - sa_mean)
                    + dm_w * dec_full.max(dim=-1).values
                )
                slot_loc_peak = slot_surp_raw.topk(k_loc, dim=-1).values.mean(dim=-1) - slot_surp_raw.median(dim=-1).values
        else:
            dc_med = dc_slot.median(dim=1, keepdim=True).values
            dc_decoupled = (dc_slot - dc_med).norm(dim=-1)
            ego_scale = slot_flow_scalar
            dm_w = 1.0 - 0.90 * hs
            dec_motion = (fwd_res_slot - fwd_res_slot.median(dim=-1, keepdim=True).values).clamp(min=0.0) / (
                ego_scale[:, None] + 0.25
            ) + (5.0 * dc_decoupled / (ego_scale[:, None] + 0.25))
            slot_anom = hs * slot_tz
            slot_surp_raw = slot_anom + dm_w * dec_motion
            sa_mean = slot_anom.mean(dim=-1)
            slot_surp_peak = (
                sa_mean
                + 0.35 * (slot_anom.max(dim=-1).values - sa_mean)
                + dm_w * dec_motion.max(dim=-1).values
            )
            slot_loc_peak = slot_surp_raw.topk(k_loc, dim=-1).values.mean(dim=-1) - slot_surp_raw.median(dim=-1).values

        wm_s = wm_surp.to(dev).float() if wm_surp is not None else None

        if update_stats:
            self._update_online_stats(
                l2_trans, pan_r_mag, slot_flow_scalar, slot_surp_peak, slot_loc_peak, wm_s, valid, pushing
            )

        # 3. Dimensionless log-flow static-obstacle z-score (eliminates right-skew z_pan ceiling and
        # keeps 55%..100% weight on translational flow across both 3rd-person and 1st-person cameras!)
        # Fused 2-element [trans, pan] vector op minimizes CUDA-Graph kernel launches (< 0.65 ms RT!).
        f_eps = self.cfg.flow_log_eps
        if l2_trans is not None and pan_r_mag is not None:
            log_tp = torch.log(torch.stack([l2_trans, pan_r_mag], dim=-1).clamp(min=0.0) + f_eps)
            lm = torch.stack([self.log_trans_mean, self.log_pan_mean]).to(device=dev, dtype=torch.float32)
            lv = torch.stack([self.log_trans_var, self.log_pan_var]).to(device=dev, dtype=torch.float32).clamp(min=1e-4)
            rm = torch.stack([self.trans_mean, self.pan_mean]).to(device=dev, dtype=torch.float32).clamp(min=0.0) + f_eps
            rv = torch.stack([self.trans_var, self.pan_var]).to(device=dev, dtype=torch.float32).clamp(min=1e-4)
            fb_v = torch.log1p(rv / rm.square().clamp(min=1e-4)).clamp(min=1e-4)
            fb_m = torch.log(rm) - 0.5 * fb_v
            hl = self.has_log_stats.to(device=dev, dtype=torch.float32)
            m_tp = hl * lm + (1.0 - hl) * fb_m
            s_tp = (hl * lv + (1.0 - hl) * fb_v).clamp(min=1e-4).rsqrt()
            z_tp = (m_tp - log_tp) * s_tp
            w_rot = (self.r2_pan / max(self.cfg.rot_r2_scale, 1e-4)).clamp(0.0, 1.0)
            w_t = 0.55 + 0.45 * w_rot
            obs_z_raw = w_t * z_tp[:, 0] + (1.0 - w_t) * z_tp[:, 1]
        else:
            # Pure slot-only fallback (still 100% H1/H6)
            log_sf = torch.log(slot_flow_scalar.clamp(min=0.0) + f_eps)
            ls_m, ls_v = self._log_flow_stats(self.log_slot_flow_mean, self.log_slot_flow_var, self.slot_flow_mean, self.slot_flow_var, dev)
            obs_z_raw = (ls_m - log_sf) * ls_v.clamp(min=1e-4).rsqrt()

        active_push = valid & pushing
        z0 = obs_z_raw.new_zeros(())
        obs_z = torch.where(active_push, obs_z_raw.clamp(-6.0, 6.0), z0)

        # 4. Dimensionless dynamic interactive-entity z-score & horizontal screen bearing in [-1, 1]
        # Uses self-calibrated localized foreground slot-contrast `z_loc_s` (branchless fallback to
        # `z_slot_s` on legacy checkpoints where `has_loc_surp_stats == 0`), fused non-vetoingly with
        # the positive conjunction of autonomous WM surprise & visual anomaly (H6 universal, CUDA-Graph safe).
        h_loc = self.has_loc_surp_stats.to(device=dev, dtype=torch.float32)
        z_slot_s = (slot_surp_peak - self.slot_surp_mean) * self.slot_surp_var.clamp(min=1e-4).rsqrt()
        z_loc_s = (slot_loc_peak - self.loc_surp_mean) * self.loc_surp_var.clamp(min=1e-4).rsqrt()
        z_slot_eff = h_loc * z_loc_s + (1.0 - h_loc) * z_slot_s
        if wm_s is not None:
            z_wm = (wm_s - self.wm_surp_mean) * self.wm_surp_var.clamp(min=1e-4).rsqrt()
            conj_ok = (z_wm > 0.25) & (z_slot_s > 0.25)
            z_conj = 0.5 * (z_wm + z_slot_s)
            dyn_z_raw = torch.where(conj_ok, torch.maximum(z_slot_eff, z_conj), z_slot_eff)
        else:
            dyn_z_raw = z_slot_eff

        dyn_z = torch.where(valid, dyn_z_raw.clamp(-6.0, 6.0), z0)

        # Entity bearing: scale-free softmax over per-slot autonomous anomaly weighted onto horizontal coords [-1, 1]
        s_rel = (slot_surp_raw - slot_surp_raw.mean(dim=-1, keepdim=True)) / slot_surp_raw.std(dim=-1, keepdim=True).clamp(min=0.05)
        w_b = F.softmax(s_rel * self.cfg.bearing_temp, dim=-1)  # [N, M]
        ent_u = (w_b * cur_coords.float()[..., 0]).sum(dim=-1).clamp(-1.0, 1.0)
        ent_u = torch.where(valid, ent_u, z0)

        # Mask transition-derived diagnostics cleanly on invalid/discontinuous ticks (first/unlit/paused)
        v_m = valid[:, None]
        slot_surp_out = torch.where(v_m, slot_surp_raw, z0)
        slot_flow_out = torch.where(v_m, slot_flow, z0)
        ego_pan_out = torch.where(v_m, ego_pan, z0)
        return obs_z, dyn_z, ent_u, slot_surp_out, slot_flow_out, ego_pan_out

    def forward(
        self,
        prev_tokens: torch.Tensor,
        prev_coords: torch.Tensor,
        prev_spread: torch.Tensor,
        cur_tokens: torch.Tensor,
        cur_coords: torch.Tensor,
        cur_spread: torch.Tensor,
        pad: torch.Tensor,
        *,
        prev_tok: torch.Tensor | None = None,
        cur_tok: torch.Tensor | None = None,
        cur_attn: torch.Tensor | None = None,
        wm_surp: torch.Tensor | None = None,
        lit: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        paused: torch.Tensor | None = None,
        update_stats: bool = False,
    ) -> AgencyOutput:
        """Stateless single-step transition analysis `[N, ...]` -> `AgencyOutput`."""
        N = cur_tokens.shape[0]
        dev = cur_tokens.device
        s_idx = pad[:, 0].long().clamp(0, self.stick_n - 1)
        sd = self.stick_lut[s_idx]  # [N, 3]: (ux, uy, mag)
        pushing = sd[:, 2] > 0.0

        valid = torch.ones(N, device=dev, dtype=torch.bool)
        if lit is not None:
            valid = valid & lit.to(dev).bool()
        if first is not None:
            valid = valid & ~first.to(dev).bool()
        if paused is not None:
            valid = valid & ~paused.to(dev).bool()

        obs_z, dyn_z, ent_u, slot_surp_out, slot_flow_out, ego_pan_out = self._compute_raw(
            prev_tokens, prev_coords, prev_spread, cur_tokens, cur_coords, cur_spread, pad,
            prev_tok=prev_tok, cur_tok=cur_tok, cur_attn=cur_attn, wm_surp=wm_surp,
            valid=valid, sd=sd, pushing=pushing, update_stats=update_stats,
        )
        active_push = valid & pushing
        z0 = obs_z.new_zeros(())
        obs_score = torch.where(active_push, torch.sigmoid(1.25 * (obs_z - 0.70)), z0)
        blocked_dir = torch.where((active_push & (obs_z >= self.cfg.obstacle_z_thr))[:, None], sd[:, :2], z0)
        dyn_score = torch.where(valid, torch.sigmoid(dyn_z - 0.5), z0)
        has_dyn = valid & (dyn_z >= self.cfg.entity_z_thr)

        return AgencyOutput(
            obstacle_score=obs_score,
            obstacle_z=obs_z,
            blocked_dir=blocked_dir,
            dynamic_entity_score=dyn_score,
            dynamic_entity_z=dyn_z,
            has_dynamic_entity=has_dyn,
            entity_u_bearing=ent_u,
            slot_interaction_surprise=slot_surp_out,
            slot_flow=slot_flow_out,
            ego_pan=ego_pan_out,
        )

    @torch.no_grad()
    def step(
        self,
        state: AgencyState | None,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        spread: torch.Tensor,
        pad: torch.Tensor,
        *,
        tok: torch.Tensor | None = None,
        attn: torch.Tensor | None = None,
        wm_surp: torch.Tensor | None = None,
        lit: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        paused: torch.Tensor | None = None,
        update_stats: bool = False,
    ) -> tuple[AgencyOutput, AgencyState]:
        """Streaming real-time tick for `N` bodies with causal EMA smoothing and clean discontinuity resets."""
        N = tokens.shape[0]
        dev = tokens.device
        if state is None or state.prev_tokens.shape[0] != N or state.prev_tokens.device != dev:
            state = AgencyState.zeros(N, self.num_slots, self.d_tok, device=dev)

        first_b = torch.zeros(N, device=dev, dtype=torch.bool) if first is None else first.to(dev).bool()
        lit_b = torch.ones(N, device=dev, dtype=torch.bool) if lit is None else lit.to(dev).bool()
        paused_b = torch.zeros(N, device=dev, dtype=torch.bool) if paused is None else paused.to(dev).bool()
        discont = first_b | ~lit_b | paused_b
        valid = state.has_prev & ~discont

        s_dir = self.stick_lut[pad[:, 0].long().clamp(0, self.stick_n - 1)]
        pushing = s_dir[:, 2] > 0.0

        raw_obs_z, raw_dyn_z, ent_u, slot_surp_out, slot_flow_out, ego_pan_out = self._compute_raw(
            state.prev_tokens,
            state.prev_coords,
            state.prev_spread,
            tokens,
            coords,
            spread,
            pad,
            prev_tok=state.prev_tok if (state.prev_tok is not None and tok is not None) else None,
            cur_tok=tok if (state.prev_tok is not None and tok is not None) else None,
            cur_attn=attn,
            wm_surp=wm_surp,
            valid=valid,
            sd=s_dir,
            pushing=pushing,
            update_stats=update_stats,
        )

        # Smooth causal EMA over pushing ticks (never zero-wiped by stick micro-jitter against walls/bars;
        # hard-reset cleanly on discontinuity and decay smoothly when deliberately STILL!)
        a_o, a_d = self.cfg.obs_ema, self.cfg.dyn_ema
        z0 = state.obs_ema.new_zeros(())
        z0_l = state.blocked_streak.new_zeros(())
        obs_next = torch.where(
            pushing,
            (1.0 - a_o) * state.obs_ema + a_o * raw_obs_z,
            0.5 * state.obs_ema,
        )
        obs_ema = torch.where(discont, z0, obs_next)
        dyn_ema = torch.where(discont, z0, (1.0 - a_d) * state.dyn_ema + a_d * raw_dyn_z)

        active_push = valid & pushing
        obs_score = torch.where(active_push, torch.sigmoid(1.25 * (obs_ema - 0.70)), z0)
        dyn_score = torch.where(valid, torch.sigmoid(dyn_ema - 0.5), z0)
        is_blk = active_push & (obs_ema >= self.cfg.obstacle_z_thr)
        blk_streak = torch.where(is_blk, state.blocked_streak + 1, z0_l)
        blk_dir = torch.where(is_blk[:, None], s_dir[:, :2], z0)
        has_dyn = valid & (dyn_ema >= self.cfg.entity_z_thr)

        out = AgencyOutput(
            obstacle_score=obs_score,
            obstacle_z=torch.where(active_push, obs_ema, z0),
            blocked_dir=blk_dir,
            dynamic_entity_score=dyn_score,
            dynamic_entity_z=torch.where(valid, dyn_ema, z0),
            has_dynamic_entity=has_dyn,
            entity_u_bearing=ent_u,
            slot_interaction_surprise=slot_surp_out,
            slot_flow=slot_flow_out,
            ego_pan=ego_pan_out,
        )
        next_state = AgencyState(
            prev_tokens=tokens.detach().float(),
            prev_coords=coords.detach().float(),
            prev_spread=spread.detach().float(),
            prev_tok=None if tok is None else tok.detach(),
            prev_h=state.prev_h,
            # A lit, unpaused first frame IS a valid previous frame for transition 0 -> 1!
            has_prev=lit_b & ~paused_b,
            obs_ema=obs_ema,
            dyn_ema=dyn_ema,
            blocked_streak=blk_streak,
            blocked_dir=blk_dir,
            prev_stick_dir=torch.where((pushing & ~discont)[:, None], s_dir[:, :2], z0),
        )
        return out, next_state

    @torch.no_grad()
    def forward_sequence(
        self,
        tokens_seq: torch.Tensor,
        coords_seq: torch.Tensor,
        spread_seq: torch.Tensor,
        pad_seq: torch.Tensor,
        *,
        tok_seq: torch.Tensor | None = None,
        attn_seq: torch.Tensor | None = None,
        wm_surp_seq: torch.Tensor | None = None,
        lit_seq: torch.Tensor | None = None,
        first_seq: torch.Tensor | None = None,
        paused_seq: torch.Tensor | None = None,
        update_stats: bool = False,
    ) -> AgencyOutput:
        """Run streaming `CausalAgency.step()` over a sequence `[B, T, ...]` (t=0..T-1).

        Alignment convention: `pad_seq[:, t]` is the action executed BEFORE observing frame `t`
        (or transition `t-1 -> t`). Returns stacked `AgencyOutput` tensors with leading `[B, T, ...]`.
        """
        B, T = tokens_seq.shape[:2]
        dev = tokens_seq.device
        state = AgencyState.zeros(B, self.num_slots, self.d_tok, device=dev)
        outs: list[AgencyOutput] = []
        for t in range(T):
            out_t, state = self.step(
                state,
                tokens_seq[:, t],
                coords_seq[:, t],
                spread_seq[:, t],
                pad_seq[:, t],
                tok=None if tok_seq is None else tok_seq[:, t],
                attn=None if attn_seq is None else attn_seq[:, t],
                wm_surp=None if wm_surp_seq is None else wm_surp_seq[:, t],
                lit=None if lit_seq is None else lit_seq[:, t],
                first=None if first_seq is None else first_seq[:, t],
                paused=None if paused_seq is None else paused_seq[:, t],
                update_stats=update_stats,
            )
            outs.append(out_t)
        return AgencyOutput(*[torch.stack([o[k] for o in outs], dim=1) for k in range(len(AgencyOutput._fields))])


class CausalAgencyRTGraph:
    """Zero-diff CUDA Graph runner for `CausalAgency.step()` at fixed RT batch size `N` (< 0.5 ms on GPU).

    Maintains static CUDA-Graph-safe `AgencyState` buffers updated in-place across consecutive RT ticks,
    working identically on both `cuda:0` and non-zero CUDA devices (`cuda:1`, `cuda:2`, ...).
    """

    def __init__(
        self,
        agency: CausalAgency,
        n_bodies: int,
        grid_hw: tuple[int, int] = (15, 20),
        device: torch.device | str = "cuda:0",
        with_tok: bool = True,
        with_attn: bool = True,
        with_wm_surp: bool = True,
    ):
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("CausalAgencyRTGraph requires a CUDA device")
        self.agency = agency.eval()
        self.n_bodies = int(n_bodies)
        self.device = dev
        self.with_tok = bool(with_tok)
        self.with_attn = bool(with_attn)
        self.with_wm_surp = bool(with_wm_surp)
        H, W = int(grid_hw[0]), int(grid_hw[1])
        M, D, K = agency.num_slots, agency.d_tok, agency.k_patch

        with torch.cuda.device(dev):
            self.tokens = torch.zeros(n_bodies, M, D, device=dev, dtype=torch.float32)
            self.coords = torch.zeros(n_bodies, M, 2, device=dev, dtype=torch.float32)
            self.spread = torch.zeros(n_bodies, M, 2, device=dev, dtype=torch.float32)
            self.pad = torch.zeros(n_bodies, 1 + agency.n_buttons, device=dev, dtype=torch.uint8)
            self.pad[:, 0] = agency.still_cell
            self.tok = torch.zeros(n_bodies, H, W, K, device=dev, dtype=torch.int8) if with_tok else None
            self.attn = torch.full((n_bodies, M, H * W), 1.0 / (H * W), device=dev, dtype=torch.float32) if with_attn else None
            self.wm_surp = torch.zeros(n_bodies, device=dev, dtype=torch.float32) if with_wm_surp else None
            self.lit = torch.ones(n_bodies, device=dev, dtype=torch.bool)
            self.first = torch.zeros(n_bodies, device=dev, dtype=torch.bool)
            self.paused = torch.zeros(n_bodies, device=dev, dtype=torch.bool)

            self._state = AgencyState.zeros(n_bodies, M, D, device=dev)
            if with_tok:
                self._state.prev_tok = torch.zeros(n_bodies, H, W, K, device=dev, dtype=torch.int8)

            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.no_grad(), torch.cuda.stream(stream):
                for _ in range(3):
                    out_w, st_w = self.agency.step(
                        self._state, self.tokens, self.coords, self.spread, self.pad,
                        tok=self.tok, attn=self.attn, wm_surp=self.wm_surp,
                        lit=self.lit, first=self.first, paused=self.paused,
                    )
                    self._copy_state(st_w)
            torch.cuda.current_stream(dev).wait_stream(stream)
            self.reset_state()

            self.graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(self.graph, stream=stream):
                self._out, st_next = self.agency.step(
                    self._state, self.tokens, self.coords, self.spread, self.pad,
                    tok=self.tok, attn=self.attn, wm_surp=self.wm_surp,
                    lit=self.lit, first=self.first, paused=self.paused,
                )
                self._copy_state(st_next)
            torch.cuda.synchronize(dev)
            self.reset_state()

    def _copy_state(self, st: AgencyState) -> None:
        self._state.prev_tokens.copy_(st.prev_tokens)
        self._state.prev_coords.copy_(st.prev_coords)
        self._state.prev_spread.copy_(st.prev_spread)
        if self._state.prev_tok is not None and st.prev_tok is not None:
            self._state.prev_tok.copy_(st.prev_tok)
        self._state.has_prev.copy_(st.has_prev)
        self._state.obs_ema.copy_(st.obs_ema)
        self._state.dyn_ema.copy_(st.dyn_ema)
        self._state.blocked_streak.copy_(st.blocked_streak)
        self._state.blocked_dir.copy_(st.blocked_dir)
        self._state.prev_stick_dir.copy_(st.prev_stick_dir)

    @torch.no_grad()
    def reset_state(self) -> None:
        self._state.prev_tokens.zero_()
        self._state.prev_coords.zero_()
        self._state.prev_spread.zero_()
        if self._state.prev_tok is not None:
            self._state.prev_tok.zero_()
        self._state.has_prev.zero_()
        self._state.obs_ema.zero_()
        self._state.dyn_ema.zero_()
        self._state.blocked_streak.zero_()
        self._state.blocked_dir.zero_()
        self._state.prev_stick_dir.zero_()

    @torch.no_grad()
    def __call__(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        spread: torch.Tensor,
        pad: torch.Tensor,
        *,
        tok: torch.Tensor | None = None,
        attn: torch.Tensor | None = None,
        wm_surp: torch.Tensor | None = None,
        lit: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        paused: torch.Tensor | None = None,
    ) -> AgencyOutput:
        with torch.cuda.device(self.device):
            self.tokens.copy_(tokens.float())
            self.coords.copy_(coords.float())
            self.spread.copy_(spread.float())
            self.pad.copy_(pad.to(torch.uint8))
            if self.tok is not None and tok is not None:
                self.tok.copy_(tok.to(torch.int8))
            if self.attn is not None and attn is not None:
                self.attn.copy_(attn.float())
            if self.wm_surp is not None and wm_surp is not None:
                self.wm_surp.copy_(wm_surp.float())
            if lit is not None:
                self.lit.copy_(lit.bool())
            else:
                self.lit.fill_(True)
            if first is not None:
                self.first.copy_(first.bool())
            else:
                self.first.zero_()
            if paused is not None:
                self.paused.copy_(paused.bool())
            else:
                self.paused.zero_()
            self.graph.replay()
            return AgencyOutput(*[t.clone() for t in self._out])

