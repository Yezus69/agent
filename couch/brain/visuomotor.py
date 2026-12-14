from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID_H, GRID_W = 15, 20
DINO_DIM, DEPTH_CH, VJEPA_DIM = 768, 4, 1024


@dataclass
class BrainConfig:
    cont_dim: int
    btn_dim: int = 0
    hist_len: int = 8
    chunk_len: int = 8
    exec_steps: int = 2
    d_model: int = 256
    n_keypoints: int = 32
    use_vjepa: bool = False
    use_prev_act: bool = False
    ode_steps: int = 6
    n_samples: int = 16
    gamma: float = 0.988
    iql_tau: float = 0.75
    awr_beta: float = 0.25
    wm_ens: int = 3
    judge_ens: int = 5

    def __post_init__(self):
        if self.cont_dim < 1:
            raise ValueError(f"cont_dim must be >= 1, got {self.cont_dim}")
        if self.btn_dim < 0:
            raise ValueError(f"btn_dim must be >= 0, got {self.btn_dim}")
        if self.hist_len < 1 or self.chunk_len < 1:
            raise ValueError("hist_len and chunk_len must be >= 1")
        if not (1 <= self.exec_steps <= self.chunk_len):
            raise ValueError(f"exec_steps ({self.exec_steps}) must be in [1, {self.chunk_len}]")
        if self.wm_ens < 1 or self.judge_ens < 1:
            raise ValueError("wm_ens and judge_ens must be >= 1")

    @property
    def act_dim(self) -> int:
        return self.cont_dim + self.btn_dim

    @property
    def cont_flat_dim(self) -> int:
        return self.chunk_len * self.cont_dim

    @property
    def chunk_flat_dim(self) -> int:
        return self.chunk_len * self.act_dim


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


def _nonneg_weights(weights: torch.Tensor | None, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if weights is None:
        return torch.ones(batch, device=device, dtype=dtype)
    w = weights.to(device=device, dtype=dtype).reshape(-1)
    if w.shape[0] != batch:
        raise ValueError(f"weights length {w.shape[0]} != batch size {batch}")
    if bool((w < 0).any()):
        raise ValueError("weights must be strictly >= 0")
    return w


class _ResConvBlock(nn.Module):
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.gn2(self.conv2(F.silu(self.gn1(self.conv1(x))))))


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.ln(x))))


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, resid_scale: float):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.resid_scale = float(resid_scale)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        with torch.no_grad():
            self.out_proj.weight.mul_(self.resid_scale)
            self.fc2.weight.mul_(self.resid_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, t, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.nhead, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.resid_scale * self.out_proj(attn)
        return x + self.resid_scale * self.fc2(F.silu(self.fc1(self.ln2(x))))


class VisualSpatialEncoder(nn.Module):
    def __init__(self, cfg: BrainConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_keypoints = cfg.n_keypoints
        self.use_vjepa = bool(cfg.use_vjepa)

        self.dino_proj = nn.Sequential(nn.Linear(DINO_DIM, 96), nn.LayerNorm(96), nn.SiLU())
        self.vj_proj = (
            nn.Sequential(nn.Conv2d(VJEPA_DIM, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.SiLU())
            if self.use_vjepa
            else None
        )
        c_in = 96 + DEPTH_CH + 2 + (32 if self.use_vjepa else 0)
        self.stem = nn.Sequential(nn.Conv2d(c_in, 128, 1, bias=False), nn.GroupNorm(8, 128), nn.SiLU())
        self.res1 = _ResConvBlock(128, groups=8)
        self.res2 = _ResConvBlock(128, groups=8)

        self.kp_conv = nn.Conv2d(128, self.n_keypoints, 1, bias=False)
        self.sem_conv = nn.Conv2d(128, 16, 1)
        self.kp_sem_proj = nn.Sequential(nn.Linear(self.n_keypoints * 16, 96), nn.LayerNorm(96), nn.SiLU())
        self.global_proj = nn.Sequential(nn.Linear(256, 96), nn.LayerNorm(96), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(self.n_keypoints * 3 + 192, self.d_model), nn.LayerNorm(self.d_model), nn.SiLU())

        u = torch.linspace(-1.0, 1.0, GRID_W).view(1, 1, 1, GRID_W).expand(1, 1, GRID_H, GRID_W)
        v = torch.linspace(-1.0, 1.0, GRID_H).view(1, 1, GRID_H, 1).expand(1, 1, GRID_H, GRID_W)
        self.register_buffer("coords", torch.cat([u, v], dim=1))

    def forward(self, dino_p: torch.Tensor, depth_map: torch.Tensor, vj_grid: torch.Tensor | None = None) -> torch.Tensor:
        b = dino_p.shape[0]
        dtype = self.dino_proj[0].weight.dtype
        p_map = self.dino_proj(dino_p.to(dtype)).view(b, GRID_H, GRID_W, 96).permute(0, 3, 1, 2).contiguous()
        dep = depth_map.to(dtype)
        coords = self.coords.to(dtype).expand(b, -1, -1, -1)

        parts = [p_map, dep, coords]
        if self.use_vjepa:
            if vj_grid is None:
                raise ValueError("vj_grid is required when use_vjepa=True")
            vj = F.interpolate(self.vj_proj(vj_grid.to(dtype)), size=(GRID_H, GRID_W), mode="bilinear", align_corners=False)
            parts.append(vj)

        feat = self.res2(self.res1(self.stem(torch.cat(parts, dim=1))))
        attn = F.softmax(self.kp_conv(feat).flatten(2), dim=-1)
        uvd = torch.cat([coords, dep[:, 0:1]], dim=1).flatten(2).transpose(1, 2)
        kp_uvd = torch.bmm(attn, uvd).reshape(b, self.n_keypoints * 3)
        sem_tok = self.sem_conv(feat).flatten(2).transpose(1, 2)
        kp_sem = self.kp_sem_proj(torch.bmm(attn, sem_tok).reshape(b, self.n_keypoints * 16))
        glob = self.global_proj(torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=-1))
        return self.fuse(torch.cat([kp_uvd, kp_sem, glob], dim=-1))


class CausalHistoryEncoder(nn.Module):
    def __init__(self, cfg: BrainConfig, n_layers: int = 2, nhead: int = 4, d_ff: int = 512):
        super().__init__()
        self.hist_len = cfg.hist_len
        self.d_model = cfg.d_model
        self.use_prev_act = bool(cfg.use_prev_act)
        self.act_proj = nn.Linear(cfg.act_dim, cfg.d_model) if self.use_prev_act else None
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.hist_len, cfg.d_model) * 0.02)
        scale = 1.0 / math.sqrt(2.0 * n_layers)
        self.blocks = nn.ModuleList([_CausalBlock(cfg.d_model, nhead, d_ff, scale) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(cfg.d_model)

    def forward(self, z_seq: torch.Tensor, prev_act_seq: torch.Tensor) -> torch.Tensor:
        t = z_seq.shape[1]
        if t > self.hist_len:
            raise ValueError(f"Sequence length {t} exceeds hist_len {self.hist_len}")
        x = z_seq + self.pos_emb[:, :t]
        if self.act_proj is not None:
            x = x + self.act_proj(prev_act_seq.to(z_seq.dtype))
        for blk in self.blocks:
            x = blk(x)
        return self.ln_out(x[:, -1])


class FlowChunkPolicy(nn.Module):
    def __init__(self, cfg: BrainConfig):
        super().__init__()
        self.cont_dim = cfg.cont_dim
        self.btn_dim = cfg.btn_dim
        self.chunk_len = cfg.chunk_len
        self.cont_flat_dim = cfg.cont_flat_dim
        self.d_model = cfg.d_model

        t_half = 32
        freqs = torch.exp(-math.log(1000.0) * torch.arange(t_half, dtype=torch.float32) / max(t_half - 1, 1)) * 100.0
        self.register_buffer("time_freqs", freqs)
        self.time_mlp = nn.Sequential(nn.Linear(t_half * 2, 128), nn.SiLU(), nn.Linear(128, 128))

        hidden = max(cfg.d_model, 256)
        self.in_proj = nn.Sequential(nn.Linear(self.cont_flat_dim + 128 + cfg.d_model, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden), _ResMLPBlock(hidden)])
        self.out_ln = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, self.cont_flat_dim)
        self.btn_head = (
            nn.Sequential(nn.Linear(cfg.d_model + self.cont_flat_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, self.chunk_len * self.btn_dim))
            if self.btn_dim > 0
            else None
        )

    def _time_embed(self, s: torch.Tensor) -> torch.Tensor:
        ang = s.unsqueeze(-1) * self.time_freqs.to(s.dtype)
        return self.time_mlp(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))

    def velocity(self, x_s: torch.Tensor, s: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        lead = x_s.shape[:-2]
        h = self.in_proj(torch.cat([x_s.reshape(*lead, self.cont_flat_dim), self._time_embed(s), h_t], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_ln(h)).reshape(*lead, self.chunk_len, self.cont_dim)

    def flow_loss(self, h_t: torch.Tensor, target_cont: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        b = h_t.shape[0]
        w = _nonneg_weights(weights, b, h_t.device, h_t.dtype)
        tgt = target_cont.to(h_t.dtype)
        s = torch.rand(b, device=h_t.device, dtype=h_t.dtype)
        x0 = torch.randn_like(tgt)
        sv = s.view(b, 1, 1)
        x_s = (1.0 - sv) * x0 + sv * tgt
        v_pred = self.velocity(x_s, s, h_t)
        return ((v_pred - (tgt - x0)).pow(2).mean(dim=(1, 2)) * w).mean()

    def btn_logits(self, h_t: torch.Tensor, cont_chunks: torch.Tensor) -> torch.Tensor:
        if self.btn_head is None:
            return h_t.new_empty(*cont_chunks.shape[:-1], 0)
        lead = cont_chunks.shape[:-2]
        a_flat = cont_chunks.reshape(*lead, self.cont_flat_dim)
        return self.btn_head(torch.cat([h_t, a_flat], dim=-1)).reshape(*lead, self.chunk_len, self.btn_dim)

    def btn_loss(
        self, h_t: torch.Tensor, target_cont: torch.Tensor, target_btn: torch.Tensor, weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.btn_head is None:
            return h_t.new_zeros(())
        b = h_t.shape[0]
        w = _nonneg_weights(weights, b, h_t.device, h_t.dtype)
        logits = self.btn_logits(h_t, target_cont.to(h_t.dtype))
        bce = F.binary_cross_entropy_with_logits(logits, target_btn.to(logits.dtype), reduction="none")
        return (bce.mean(dim=(1, 2)) * w).mean()

    def sample_chunks(
        self, h_t: torch.Tensor, n_samples: int = 16, ode_steps: int = 6, noise_scale: float = 1.0, stochastic_btn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, m, steps = h_t.shape[0], int(n_samples), max(1, int(ode_steps))
        h_exp = h_t.unsqueeze(1).expand(b, m, self.d_model).reshape(b * m, self.d_model)
        x = torch.randn(b * m, self.chunk_len, self.cont_dim, device=h_t.device, dtype=h_t.dtype) * float(noise_scale)
        dt = 1.0 / steps
        for i in range(steps):
            s = torch.full((b * m,), i * dt, device=h_t.device, dtype=h_t.dtype)
            x = x + dt * self.velocity(x, s, h_exp)
        cont_chunks = x.clamp(-1.0, 1.0).view(b, m, self.chunk_len, self.cont_dim)
        if self.btn_head is None:
            empty = cont_chunks.new_empty(b, m, self.chunk_len, 0)
            return cont_chunks, empty, empty
        logits = self.btn_logits(h_exp, cont_chunks.reshape(b * m, self.chunk_len, self.cont_dim))
        btn_probs = torch.sigmoid(logits).view(b, m, self.chunk_len, self.btn_dim)
        btn_bin = torch.bernoulli(btn_probs) if stochastic_btn else (btn_probs > 0.5).to(btn_probs.dtype)
        return cont_chunks, btn_probs, btn_bin


class TwinQChunkCritic(nn.Module):
    def __init__(self, cfg: BrainConfig):
        super().__init__()
        self.gamma = float(cfg.gamma)
        self.chunk_len = int(cfg.chunk_len)
        self.iql_tau = float(cfg.iql_tau)
        in_q, hidden = cfg.d_model + cfg.chunk_flat_dim, max(cfg.d_model, 256)
        self.q1 = _mlp(in_q, hidden, 1)
        self.q2 = _mlp(in_q, hidden, 1)
        self.v = _mlp(cfg.d_model, hidden, 1)
        self.q1_tgt = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_tgt = copy.deepcopy(self.q2).requires_grad_(False)

    def q_values(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([h_t, chunk_flat.to(h_t.dtype)], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_min(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.q_values(h_t, chunk_flat)
        return torch.minimum(q1, q2)

    @torch.no_grad()
    def q_target_min(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_t, chunk_flat.to(h_t.dtype)], dim=-1)
        return torch.minimum(self.q1_tgt(x).squeeze(-1), self.q2_tgt(x).squeeze(-1))

    def value(self, h_t: torch.Tensor) -> torch.Tensor:
        return self.v(h_t).squeeze(-1)

    def forward(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q1, q2 = self.q_values(h_t, chunk_flat)
        return q1, q2, self.value(h_t)

    @staticmethod
    def expectile_loss(diff: torch.Tensor, tau: float = 0.75) -> torch.Tensor:
        return (torch.where(diff > 0, tau, 1.0 - tau) * diff.pow(2)).mean()

    def iql_losses(
        self, h_t: torch.Tensor, chunk_flat: torch.Tensor, reward: torch.Tensor, next_h_t: torch.Tensor, done: torch.Tensor,
        discount: float | None = None, tau: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        disc = (self.gamma ** self.chunk_len) if discount is None else float(discount)
        tau_val = self.iql_tau if tau is None else float(tau)
        q1, q2 = self.q_values(h_t, chunk_flat)
        v = self.value(h_t)
        with torch.no_grad():
            q_tgt = self.q_target_min(h_t, chunk_flat)
            y = reward.to(h_t.dtype) + disc * (1.0 - done.to(h_t.dtype)) * self.value(next_h_t)
        q_loss = 0.5 * (F.mse_loss(q1, y) + F.mse_loss(q2, y))
        v_loss = self.expectile_loss(q_tgt - v, tau=tau_val)
        return q_loss, v_loss

    @torch.no_grad()
    def soft_update(self, tau_ema: float = 0.005):
        t = float(tau_ema)
        for p, pt in zip(self.q1.parameters(), self.q1_tgt.parameters()):
            pt.lerp_(p, t)
        for p, pt in zip(self.q2.parameters(), self.q2_tgt.parameters()):
            pt.lerp_(p, t)


class LatentChunkWorldModel(nn.Module):
    def __init__(self, cfg: BrainConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.wm_ens = cfg.wm_ens
        in_dim, hidden = cfg.d_model + cfg.chunk_flat_dim, max(cfg.d_model, 256)
        self.heads = nn.ModuleList([_mlp(in_dim, hidden, cfg.d_model + 2) for _ in range(cfg.wm_ens)])
        self.register_buffer("dz_rms", torch.ones(cfg.d_model))
        self.register_buffer("dz_rms_init", torch.tensor(False))

    @torch.no_grad()
    def update_rms(self, dz_target: torch.Tensor, momentum: float = 0.05) -> torch.Tensor:
        rms = dz_target.detach().float().reshape(-1, self.d_model).pow(2).mean(dim=0).sqrt().clamp_min(0.05)
        if not bool(self.dz_rms_init.item()):
            self.dz_rms.copy_(rms)
            self.dz_rms_init.fill_(True)
        else:
            self.dz_rms.lerp_(rms, float(momentum)).clamp_min_(0.05)
        return self.dz_rms

    def forward(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([h_t, chunk_flat.to(h_t.dtype)], dim=-1)
        outs = torch.stack([head(x) for head in self.heads], dim=-2)
        return outs[..., : self.d_model], outs[..., self.d_model], outs[..., self.d_model + 1]

    def predict(
        self, h_t: torch.Tensor, chunk_flat: torch.Tensor, z_t: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dz_norm, r_hat, done_logit = self.forward(h_t, chunk_flat)
        base = h_t if z_t is None else z_t
        z_next_mean = base + (dz_norm * self.dz_rms.to(dz_norm.dtype)).mean(dim=-2)
        r_mean = r_hat.mean(dim=-1)
        r_std = r_hat.std(dim=-1, unbiased=False)
        p_done_mean = torch.sigmoid(done_logit).mean(dim=-1)
        dz_std = dz_norm.std(dim=-2, unbiased=False).mean(dim=-1)
        return z_next_mean, r_mean, r_std, p_done_mean, dz_std

    def loss(
        self, h_t: torch.Tensor, chunk_flat: torch.Tensor, z_t: torch.Tensor, z_next: torch.Tensor,
        reward: torch.Tensor, done: torch.Tensor, update_rms: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dz_target = (z_next - z_t).detach()
        if update_rms:
            self.update_rms(dz_target)
        dz_norm_tgt = (dz_target / self.dz_rms.to(dz_target.dtype)).clamp(-10.0, 10.0)
        dz_norm, r_hat, done_logit = self.forward(h_t, chunk_flat)
        l_dz = F.mse_loss(dz_norm, dz_norm_tgt.unsqueeze(1).expand_as(dz_norm))
        l_r = F.mse_loss(r_hat, reward.to(r_hat.dtype).unsqueeze(1).expand_as(r_hat))
        l_done = F.binary_cross_entropy_with_logits(done_logit, done.to(done_logit.dtype).unsqueeze(1).expand_as(done_logit))
        return l_dz + l_r + l_done, {"dz": l_dz.detach(), "r": l_r.detach(), "done": l_done.detach()}


class OutcomeJudgeNet(nn.Module):
    def __init__(self, cfg: BrainConfig, prior_scale: float = 1.0):
        super().__init__()
        self.judge_ens = cfg.judge_ens
        self.prior_scale = float(prior_scale)
        self.raw_dim = 5 * DINO_DIM + 2 * (DEPTH_CH * 12) + 4

        def _head() -> nn.Sequential:
            return nn.Sequential(nn.Linear(self.raw_dim, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 2))

        self.heads = nn.ModuleList([_head() for _ in range(cfg.judge_ens)])
        self.priors = nn.ModuleList([_head().requires_grad_(False) for _ in range(cfg.judge_ens)])

    def _raw_features(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor
    ) -> torch.Tensor:
        b, dtype = dino_p.shape[0], self.heads[0][0].weight.dtype
        p, p0 = dino_p.to(dtype), dino_p_0.to(dtype)
        d, d0 = depth_map.to(dtype), depth_map_0.to(dtype)
        p_cur_2x2 = F.adaptive_avg_pool2d(p.view(b, GRID_H, GRID_W, DINO_DIM).permute(0, 3, 1, 2), (2, 2)).flatten(1)
        p_diff_mean = p.mean(dim=1) - p0.mean(dim=1)
        d_cur = F.adaptive_avg_pool2d(d, (3, 4)).flatten(1)
        d_diff = F.adaptive_avg_pool2d(d - d0, (3, 4)).flatten(1)
        cos_map = (F.normalize(p, dim=-1) * F.normalize(p0, dim=-1)).sum(dim=-1).view(b, 1, GRID_H, GRID_W)
        cos_2x2 = F.adaptive_avg_pool2d(cos_map, (2, 2)).flatten(1)
        return torch.cat([p_cur_2x2, p_diff_mean, d_cur, d_diff, cos_2x2], dim=-1)

    def predict_members(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._raw_features(dino_p, depth_map, dino_p_0, depth_map_0)
        outs = []
        for head, prior in zip(self.heads, self.priors):
            with torch.no_grad():
                p_out = prior(x)
            outs.append(head(x) + self.prior_scale * p_out)
        stacked = torch.stack(outs, dim=1)
        succ_logits = stacked[..., 0]
        return succ_logits, torch.sigmoid(succ_logits), stacked[..., 1]

    def forward(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, p_succ, prog = self.predict_members(dino_p, depth_map, dino_p_0, depth_map_0)
        return p_succ.mean(dim=-1), p_succ.std(dim=-1, unbiased=False), prog.mean(dim=-1), prog.std(dim=-1, unbiased=False)

    def loss(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor,
        target_succ: torch.Tensor, target_prog: torch.Tensor, boot_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        succ_logits, _, prog = self.predict_members(dino_p, depth_map, dino_p_0, depth_map_0)
        t_succ = target_succ.to(succ_logits.dtype).unsqueeze(1).expand_as(succ_logits)
        t_prog = target_prog.to(prog.dtype).unsqueeze(1).expand_as(prog)
        l_succ = F.binary_cross_entropy_with_logits(succ_logits, t_succ, reduction="none")
        l_prog = F.mse_loss(prog, t_prog, reduction="none")
        if boot_mask is not None:
            m = boot_mask.to(succ_logits.dtype)
            denom = m.sum().clamp_min(1.0)
            l_succ, l_prog = (l_succ * m).sum() / denom, (l_prog * m).sum() / denom
        else:
            l_succ, l_prog = l_succ.mean(), l_prog.mean()
        return l_succ + l_prog, {"succ": l_succ.detach(), "prog": l_prog.detach()}


class VisuoMotorBrain(nn.Module):
    def __init__(self, cfg: BrainConfig):
        super().__init__()
        self.cfg = cfg
        self.vis_enc = VisualSpatialEncoder(cfg)
        self.hist_enc = CausalHistoryEncoder(cfg)
        self.policy = FlowChunkPolicy(cfg)
        self.critic = TwinQChunkCritic(cfg)
        self.world_model = LatentChunkWorldModel(cfg)
        self.judge = OutcomeJudgeNet(cfg)

    def encode_obs(self, dino_p: torch.Tensor, depth_map: torch.Tensor, vj_grid: torch.Tensor | None = None) -> torch.Tensor:
        return self.vis_enc(dino_p, depth_map, vj_grid)

    def encode_history(self, z_seq: torch.Tensor, prev_act_seq: torch.Tensor) -> torch.Tensor:
        return self.hist_enc(z_seq, prev_act_seq)

    def encode_sequence(
        self, dino_p_seq: torch.Tensor, depth_map_seq: torch.Tensor, prev_act_seq: torch.Tensor,
        vj_grid_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, h = dino_p_seq.shape[:2]
        vj_flat = None if vj_grid_seq is None else vj_grid_seq.reshape(b * h, *vj_grid_seq.shape[2:])
        z_flat = self.vis_enc(
            dino_p_seq.reshape(b * h, *dino_p_seq.shape[2:]),
            depth_map_seq.reshape(b * h, *depth_map_seq.shape[2:]),
            vj_flat,
        )
        z_seq = z_flat.view(b, h, self.cfg.d_model)
        return z_seq, self.hist_enc(z_seq, prev_act_seq)

    def select_best_chunk(
        self, h_t: torch.Tensor, M: int | None = None, use_critic: bool = True, use_wm_lookahead: bool = False,
        temp: float = 0.0, ode_steps: int | None = None, noise_scale: float = 1.0, stochastic_btn: bool = False,
        wm_bonus: float = 0.0, z_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = h_t.shape[0]
        n_cand = 1 if (not use_critic and not use_wm_lookahead) else (self.cfg.n_samples if M is None else int(M))
        steps = self.cfg.ode_steps if ode_steps is None else int(ode_steps)
        cont_c, btn_p, btn_b = self.policy.sample_chunks(
            h_t, n_samples=n_cand, ode_steps=steps, noise_scale=noise_scale, stochastic_btn=stochastic_btn
        )
        if n_cand == 1:
            return cont_c[:, 0], btn_p[:, 0], btn_b[:, 0]

        chunk_flat = torch.cat([cont_c, btn_b], dim=-1).reshape(b, n_cand, self.cfg.chunk_flat_dim)
        h_exp = h_t.unsqueeze(1).expand(b, n_cand, self.cfg.d_model)
        q_score = self.critic.q_min(h_exp, chunk_flat) if use_critic else None
        if use_wm_lookahead:
            z_exp = None if z_t is None else z_t.unsqueeze(1).expand(b, n_cand, self.cfg.d_model)
            z_next, r_mean, _, p_done, dz_std = self.world_model.predict(h_exp, chunk_flat, z_t=z_exp)
            wm_score = r_mean + (self.cfg.gamma ** self.cfg.chunk_len) * (1.0 - p_done) * self.critic.value(z_next) + float(wm_bonus) * dz_std
            scores = wm_score if q_score is None else (0.5 * q_score + 0.5 * wm_score)
        else:
            scores = q_score

        if temp > 0.0:
            idx = torch.multinomial(F.softmax(scores / float(temp), dim=-1), num_samples=1).squeeze(-1)
        else:
            idx = scores.argmax(dim=-1)
        b_idx = torch.arange(b, device=h_t.device)
        return cont_c[b_idx, idx], btn_p[b_idx, idx], btn_b[b_idx, idx]

    def policy_action_from_batch(self, z_seq: torch.Tensor, prev_act_seq: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.select_best_chunk(self.hist_enc(z_seq, prev_act_seq), z_t=z_seq[:, -1], **kwargs)

    def save(self, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": asdict(self.cfg), "state_dict": self.state_dict()}, p)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> VisuoMotorBrain:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        brain = cls(BrainConfig(**ckpt["cfg"])).to(device)
        brain.load_state_dict(ckpt["state_dict"], strict=True)
        return brain


class VisuoMotorArm:
    def __init__(
        self, brain: VisuoMotorBrain, device: str | torch.device = "cuda:0", batch_size: int = 1,
        tri_eye=None, use_cudagraph: bool = True, exec_steps: int | None = None,
    ):
        self.device = torch.device(device)
        self.brain = brain.to(self.device).eval()
        self.cfg = self.brain.cfg
        self.exec_steps = self.cfg.exec_steps if exec_steps is None else int(exec_steps)
        if not (1 <= self.exec_steps <= self.cfg.chunk_len):
            raise ValueError(f"exec_steps ({self.exec_steps}) must be in [1, {self.cfg.chunk_len}]")
        if tri_eye is None:
            from couch.brain.tri_eye import TriEye

            self.eye = TriEye(device=self.device, batch_size=int(batch_size), use_vjepa=self.cfg.use_vjepa, use_cudagraph=use_cudagraph)
        else:
            self.eye = tri_eye
        self.bs = int(batch_size)
        self.last_eye = None
        self.last_z = None
        self.reset(self.bs)

    def reset(self, n: int = 1):
        self.bs = int(n)
        self.eye.reset(self.bs)
        dtype = next(self.brain.parameters()).dtype
        self.z_hist = torch.zeros(self.bs, self.cfg.hist_len, self.cfg.d_model, device=self.device, dtype=dtype)
        self.act_hist = torch.zeros(self.bs, self.cfg.hist_len, self.cfg.act_dim, device=self.device, dtype=dtype)
        self.prev_act = torch.zeros(self.bs, self.cfg.act_dim, device=self.device, dtype=dtype)
        self.chunk_cont = torch.zeros(self.bs, self.cfg.chunk_len, self.cfg.cont_dim, device=self.device, dtype=dtype)
        self.chunk_btn = torch.zeros(self.bs, self.cfg.chunk_len, self.cfg.btn_dim, device=self.device, dtype=dtype)
        self.chunk_step = np.full(self.bs, self.exec_steps, dtype=np.int64)
        self.initialized = np.zeros(self.bs, dtype=bool)
        self.last_eye = None
        self.last_z = None

    @torch.no_grad()
    def act(
        self, frame_rgb_or_batch: np.ndarray | torch.Tensor, first: np.ndarray | bool | None = None,
        mode: str = "eval", use_critic: bool = True, use_wm_lookahead: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if mode not in ("eval", "explore"):
            raise ValueError(f"mode must be 'eval' or 'explore', got {mode!r}")
        frames = frame_rgb_or_batch.detach().cpu().numpy() if torch.is_tensor(frame_rgb_or_batch) else np.asarray(frame_rgb_or_batch)
        single = frames.ndim == 3
        if single:
            frames = frames[None]
        b = int(frames.shape[0])
        if b != self.bs:
            self.reset(b)

        if first is None:
            first_np = np.zeros(b, dtype=bool)
        elif np.ndim(first) == 0:
            first_np = np.full(b, bool(first), dtype=bool)
        else:
            first_np = np.asarray(first, dtype=bool)
        is_first = first_np | (~self.initialized)

        eye_out = self.eye.step(frames, first=is_first)
        z_t = self.brain.encode_obs(eye_out["p"], eye_out["depth_map"], eye_out["vj_grid"] if self.cfg.use_vjepa else None)
        self.last_eye, self.last_z = eye_out, z_t

        if not is_first.all():
            self.z_hist = torch.roll(self.z_hist, shifts=-1, dims=1)
            self.z_hist[:, -1] = z_t
            self.act_hist = torch.roll(self.act_hist, shifts=-1, dims=1)
            self.act_hist[:, -1] = self.prev_act
        if is_first.any():
            if is_first.all():
                self.z_hist.copy_(z_t.unsqueeze(1).expand(-1, self.cfg.hist_len, -1))
                self.act_hist.zero_()
                self.prev_act.zero_()
            else:
                rst = torch.as_tensor(is_first, device=self.device, dtype=torch.bool)
                self.z_hist[rst] = z_t[rst].unsqueeze(1).expand(-1, self.cfg.hist_len, -1)
                self.act_hist[rst] = 0.0
                self.prev_act[rst] = 0.0
            self.chunk_step[is_first] = self.exec_steps
            self.initialized[is_first] = True

        need_replan = (self.chunk_step >= self.exec_steps) | is_first
        if need_replan.any():
            explore = mode == "explore"
            kw = dict(
                M=self.cfg.n_samples, use_critic=use_critic, use_wm_lookahead=use_wm_lookahead,
                temp=0.25 if explore else 0.0, stochastic_btn=explore,
                wm_bonus=0.25 if (explore and use_wm_lookahead) else 0.0,
            )
            if need_replan.all():
                h_r = self.brain.encode_history(self.z_hist, self.act_hist)
                c_cont, _, c_btn = self.brain.select_best_chunk(h_r, z_t=z_t, **kw)
                self.chunk_cont.copy_(c_cont)
                self.chunk_btn.copy_(c_btn)
            else:
                idx_r = torch.as_tensor(np.nonzero(need_replan)[0], device=self.device, dtype=torch.long)
                h_r = self.brain.encode_history(self.z_hist[idx_r], self.act_hist[idx_r])
                c_cont, _, c_btn = self.brain.select_best_chunk(h_r, z_t=z_t[idx_r], **kw)
                self.chunk_cont[idx_r] = c_cont
                self.chunk_btn[idx_r] = c_btn
            self.chunk_step[need_replan] = 0

        if b == 1:
            s0 = int(min(self.chunk_step[0], self.cfg.chunk_len - 1))
            act_cont, act_btn = self.chunk_cont[:, s0], self.chunk_btn[:, s0]
        else:
            step_t = torch.as_tensor(np.minimum(self.chunk_step, self.cfg.chunk_len - 1), device=self.device, dtype=torch.long)
            b_idx = torch.arange(b, device=self.device)
            act_cont, act_btn = self.chunk_cont[b_idx, step_t], self.chunk_btn[b_idx, step_t]
        self.prev_act = torch.cat([act_cont, act_btn], dim=-1)
        self.chunk_step += 1

        act_np = self.prev_act.cpu().numpy().astype(np.float32)
        cont_np = act_np[:, : self.cfg.cont_dim]
        btn_np = (act_np[:, self.cfg.cont_dim :] > 0.5).astype(np.float32)
        return (cont_np[0], btn_np[0]) if single else (cont_np, btn_np)
