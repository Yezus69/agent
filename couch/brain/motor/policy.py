"""Gate 1 Goal-Conditioned 10 Hz Visuomotor Policy ('the 8-year-old's hands', H1/H5/H6 strict).

Trained via 3D gravity-aligned hindsight relabeling on own play (and self-practiced active goals):
  - Stream 1: Metric 3D geometry (grid_15x20, 12 ch) + 3D Target Grounding Canvas (6 ch) = 18 ch
  - Stream 2: Self-fitted DINOv3 PCA context (12 ch) with heavy spatial Dropout2d(0.40) so the policy
              cannot memorize training scenes and must steer from 3D geometry & goal grounding
  - Working memory: LayerNorm-GRU (256-d) + direct 3D-intent skip path into categorical 41-cell stick
              head and stick-conditioned Bernoulli button head (< 1.2 ms GPU inference at B=1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.motor.tracker3d import EGO_DIM, GOAL_DIM, GRID_H, GRID_W, TARGET_CH

GEO_CH = 12


class _ResBlock(nn.Module):
    def __init__(self, c: int, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Dropout2d(drop) if drop > 0 else nn.Identity(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class MotorPolicy3D(nn.Module):
    """Unified 10 Hz goal-conditioned 3D visuomotor controller."""

    def __init__(self, nb: int = 8, dino_dim: int = 12, hidden: int = 256):
        super().__init__()
        self.nb = int(nb)
        self.dino_dim = int(dino_dim)
        self.hidden = int(hidden)
        self.prop_dim = EGO_DIM + GOAL_DIM + 3 + self.nb

        # Self-fitted orthogonal PCA basis (strictly from own play; zero telemetry)
        self.register_buffer("pca_mean", torch.zeros(768))
        self.register_buffer("pca_proj", torch.zeros(768, self.dino_dim))
        self.register_buffer("pca_ready", torch.tensor(False))

        # Stream 1: Crisp 3D metric geometry (12 ch) + 3D Target Grounding Canvas (6 ch) = 18 ch
        self.geo_net = nn.Sequential(
            nn.Conv2d(GEO_CH + TARGET_CH, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            _ResBlock(48),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),  # 8x10
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            _ResBlock(64),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),  # 4x5
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.geo_reduce = nn.Conv2d(64, 16, 1)  # 16*4*5 = 320

        # Stream 2: Heavily regularized DINOv3 semantic context (surface/affordance cues, anti-memorization)
        self.sem_drop = nn.Dropout2d(0.40)
        self.sem_net = nn.Sequential(
            nn.Conv2d(self.dino_dim, 24, 3, stride=2, padding=1),
            nn.GroupNorm(8, 24),
            nn.SiLU(),
            nn.Dropout2d(0.25),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.sem_reduce = nn.Conv2d(32, 8, 1)  # 8*4*5 = 160

        self.sp_proj = nn.Sequential(
            nn.Linear(320 + 64 + 160 + 32, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.10),
        )

        # Proprioception + Metric 3D Goal encoder
        self.prop_net = nn.Sequential(
            nn.Linear(self.prop_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        self.fuse_ln = nn.LayerNorm(320)
        self.gru = nn.GRU(320, self.hidden, batch_first=True)
        self.post_ln = nn.LayerNorm(self.hidden)
        self.skip_proj = nn.Linear(320, self.hidden)

        # Action heads receive recurrent memory + direct 3D-intent skip features
        head_in = self.hidden + 128
        self.stick_head = nn.Sequential(
            nn.Linear(head_in, 160),
            nn.SiLU(),
            nn.Linear(160, CELLS),
        )
        self.stick_emb = nn.Embedding(CELLS, 32)
        self.btn_head = nn.Sequential(
            nn.Linear(head_in + 32, 128),
            nn.SiLU(),
            nn.Linear(128, self.nb),
        )
        self.arrive_head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.btn_head[-1].bias, -2.0)

    @torch.no_grad()
    def copy_pca_from(self, src_mean: torch.Tensor, src_proj: torch.Tensor):
        self.pca_mean.copy_(src_mean.to(self.pca_mean.device))
        self.pca_proj.copy_(src_proj.to(self.pca_proj.device))
        self.pca_ready.fill_(True)

    @torch.no_grad()
    def project_dino(self, dino_patches: torch.Tensor) -> torch.Tensor:
        if not bool(self.pca_ready.item()):
            shape = dino_patches.shape[:-3] + (self.dino_dim, GRID_H, GRID_W)
            return torch.zeros(shape, device=dino_patches.device, dtype=torch.float32)
        x = dino_patches.float() - self.pca_mean
        z = torch.matmul(x, self.pca_proj).clamp(-4.0, 4.0)
        return z.movedim(-1, -3).contiguous()

    def encode_frames(
        self,
        grid_15x20: torch.Tensor,
        target_canvas: torch.Tensor,
        dino_pca: torch.Tensor,
        prop_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode flattened (N, ...) frames -> (fused_320, prop_128)."""
        g_feat = self.geo_net(torch.cat([grid_15x20, target_canvas], dim=1))
        g_flat = self.geo_reduce(g_feat).flatten(1)
        g_pool = g_feat.mean(dim=(-2, -1))

        s_in = self.sem_drop(dino_pca) if self.training else dino_pca
        if self.training:
            s_in = s_in + 0.08 * torch.randn_like(s_in)
        s_feat = self.sem_net(s_in)
        s_flat = self.sem_reduce(s_feat).flatten(1)
        s_pool = s_feat.mean(dim=(-2, -1))

        sp = self.sp_proj(torch.cat([g_flat, g_pool, s_flat, s_pool], dim=-1))
        pr = self.prop_net(prop_vec)
        fused = self.fuse_ln(torch.cat([sp, pr], dim=-1))
        return fused, pr

    def forward(
        self,
        grid_15x20: torch.Tensor,
        target_canvas: torch.Tensor,
        dino_pca: torch.Tensor,
        prop_vec: torch.Tensor,
        h: torch.Tensor | None = None,
        stick_for_btn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on sequences (B, T, ...) or single ticks (B, ...)."""
        squeeze = grid_15x20.ndim == 4
        if squeeze:
            grid_15x20 = grid_15x20.unsqueeze(1)
            target_canvas = target_canvas.unsqueeze(1)
            dino_pca = dino_pca.unsqueeze(1)
            prop_vec = prop_vec.unsqueeze(1)
            if stick_for_btn is not None:
                stick_for_btn = stick_for_btn.unsqueeze(1)

        B, T = grid_15x20.shape[:2]
        fused, pr = self.encode_frames(
            grid_15x20.reshape(B * T, GEO_CH, GRID_H, GRID_W),
            target_canvas.reshape(B * T, TARGET_CH, GRID_H, GRID_W),
            dino_pca.reshape(B * T, self.dino_dim, GRID_H, GRID_W),
            prop_vec.reshape(B * T, self.prop_dim),
        )
        fused = fused.view(B, T, 320)
        pr = pr.view(B, T, 128)

        gru_out, h_next = self.gru(fused, h)
        mem = self.post_ln(gru_out + self.skip_proj(fused))
        head_in = torch.cat([mem, pr], dim=-1)

        stick_logits = self.stick_head(head_in)  # (B, T, CELLS)
        if stick_for_btn is None:
            s_idx = stick_logits.argmax(dim=-1)
        else:
            s_idx = stick_for_btn.long()
        btn_logits = self.btn_head(torch.cat([head_in, self.stick_emb(s_idx)], dim=-1))  # (B, T, nb)
        arrive_logit = self.arrive_head(head_in).squeeze(-1)  # (B, T)
        value = self.value_head(head_in).squeeze(-1)  # (B, T)

        if squeeze:
            return dict(
                stick_logits=stick_logits[:, 0],
                btn_logits=btn_logits[:, 0],
                arrive_logit=arrive_logit[:, 0],
                value=value[:, 0],
                h=h_next,
            )
        return dict(
            stick_logits=stick_logits,
            btn_logits=btn_logits,
            arrive_logit=arrive_logit,
            value=value,
            h=h_next,
        )
