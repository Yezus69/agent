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
RGB_H, RGB_W = 60, 80
DINO_DIM, DEPTH_CH, VJEPA_DIM = 768, 4, 1024
_JUDGE_FINE_CH = 2 * DEPTH_CH + 1 + 3 * 3 + 2 * 12


@dataclass
class BrainConfig:
    cont_dim: int
    btn_dim: int = 0
    hist_len: int = 8
    chunk_len: int = 8
    exec_steps: int = 1
    d_model: int = 256
    n_keypoints: int = 32
    use_vjepa: bool = False
    use_prev_act: bool = False
    use_vel_delta: bool = True
    ode_steps: int = 6
    n_samples: int = 16
    gamma: float = 0.988
    iql_tau: float = 0.75
    awr_beta: float = 0.25
    wm_ens: int = 3
    judge_ens: int = 5
    use_rgb_stem: bool = True
    critic_ens: int = 4
    critic_lcb_beta: float = 1.0
    spatial_judge: bool = True
    n_milestones: int = 1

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
        if self.critic_ens < 2:
            raise ValueError(f"critic_ens must be >= 2, got {self.critic_ens}")
        if self.n_milestones < 1:
            raise ValueError(f"n_milestones must be >= 1, got {self.n_milestones}")

    @property
    def act_dim(self) -> int:
        return self.cont_dim + self.btn_dim

    @property
    def cont_flat_dim(self) -> int:
        return self.chunk_len * self.cont_dim

    @property
    def chunk_flat_dim(self) -> int:
        return self.chunk_len * self.act_dim


def extract_rgb_small(
    frames_np_or_t: np.ndarray | torch.Tensor,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    x = frames_np_or_t if torch.is_tensor(frames_np_or_t) else torch.from_numpy(np.ascontiguousarray(frames_np_or_t))
    if device is not None:
        x = x.to(device, non_blocking=True)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4:
        raise ValueError(f"Expected 3D or 4D RGB frames, got shape {tuple(x.shape)}")
    if x.shape[-1] == 3 and x.shape[1] != 3:
        x = x.permute(0, 3, 1, 2)
    elif x.shape[1] != 3:
        raise ValueError(f"Expected channel dim of size 3 in shape {tuple(x.shape)}")
    x = x.float() if x.is_floating_point() else x.float().div_(255.0)
    if tuple(x.shape[-2:]) != (RGB_H, RGB_W):
        if x.shape[-2] >= RGB_H and x.shape[-1] >= RGB_W:
            x = F.interpolate(x, size=(RGB_H, RGB_W), mode="area")
        else:
            x = F.interpolate(x, size=(RGB_H, RGB_W), mode="bilinear", align_corners=False)
    if dtype is not None and x.dtype != dtype:
        x = x.to(dtype)
    return x.contiguous()


def _prep_rgb_small(rgb_small: torch.Tensor | None, b: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if rgb_small is None:
        return torch.zeros(b, 3, RGB_H, RGB_W, device=device, dtype=dtype)
    x = rgb_small
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.shape[-1] == 3 and x.shape[1] != 3:
        x = x.permute(0, 3, 1, 2)
    if x.is_floating_point():
        x = x.to(device=device, dtype=dtype)
    else:
        x = x.to(device=device, non_blocking=True).float().div_(255.0).to(dtype)
    if tuple(x.shape[-2:]) != (RGB_H, RGB_W):
        if x.shape[-2] >= RGB_H and x.shape[-1] >= RGB_W:
            x = F.interpolate(x, size=(RGB_H, RGB_W), mode="area")
        else:
            x = F.interpolate(x, size=(RGB_H, RGB_W), mode="bilinear", align_corners=False)
    return x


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
        self.use_rgb_stem = bool(cfg.use_rgb_stem)

        self.dino_proj = nn.Sequential(nn.Linear(DINO_DIM, 96), nn.LayerNorm(96), nn.SiLU())
        self.vj_proj = (
            nn.Sequential(nn.Conv2d(VJEPA_DIM, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.SiLU())
            if self.use_vjepa
            else None
        )
        self.rgb_stem = (
            nn.Sequential(
                nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(6, 24),
                nn.SiLU(),
                nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
                nn.Conv2d(48, 48, 3, padding=1, bias=False),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
            )
            if self.use_rgb_stem
            else None
        )
        c_in = 96 + DEPTH_CH + 2 + (32 if self.use_vjepa else 0) + (48 if self.use_rgb_stem else 0)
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

    def forward(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, vj_grid: torch.Tensor | None = None,
        rgb_small: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        if self.use_rgb_stem:
            parts.append(self.rgb_stem(_prep_rgb_small(rgb_small, b, dino_p.device, dtype)))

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
        self.use_vel_delta = bool(cfg.use_vel_delta)
        self.act_proj = nn.Linear(cfg.act_dim, cfg.d_model) if self.use_prev_act else None
        if self.use_vel_delta:
            self.vel_proj: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_model)
            nn.init.zeros_(self.vel_proj.weight)
            nn.init.zeros_(self.vel_proj.bias)
        else:
            self.vel_proj = None
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.hist_len, cfg.d_model) * 0.02)
        scale = 1.0 / math.sqrt(2.0 * n_layers)
        self.blocks = nn.ModuleList([_CausalBlock(cfg.d_model, nhead, d_ff, scale) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(cfg.d_model)

    def enable_vel_delta(self) -> None:
        if self.vel_proj is None:
            dev = self.pos_emb.device
            dtype = self.pos_emb.dtype
            proj = nn.Linear(self.d_model, self.d_model, device=dev, dtype=dtype)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.vel_proj = proj
            self.use_vel_delta = True

    def forward(self, z_seq: torch.Tensor, prev_act_seq: torch.Tensor) -> torch.Tensor:
        t = z_seq.shape[1]
        if t > self.hist_len:
            raise ValueError(f"Sequence length {t} exceeds hist_len {self.hist_len}")
        x = z_seq + self.pos_emb[:, :t]
        if self.vel_proj is not None and t > 1:
            dz = torch.zeros_like(z_seq)
            dz[:, 1:] = z_seq[:, 1:] - z_seq[:, :-1]
            x = x + self.vel_proj(dz)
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
        self.critic_ens = int(cfg.critic_ens)
        self.lcb_beta = float(cfg.critic_lcb_beta)
        in_q, hidden = cfg.d_model + cfg.chunk_flat_dim, max(cfg.d_model, 256)
        self.q1 = _mlp(in_q, hidden, 1)
        self.q2 = _mlp(in_q, hidden, 1)
        self.q_extra = nn.ModuleList([_mlp(in_q, hidden, 1) for _ in range(self.critic_ens - 2)])
        self.v = _mlp(cfg.d_model, hidden, 1)
        self.q1_tgt = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_tgt = copy.deepcopy(self.q2).requires_grad_(False)
        self.q_extra_tgt = nn.ModuleList([copy.deepcopy(q).requires_grad_(False) for q in self.q_extra])

    def _q_heads(self) -> list[nn.Module]:
        return [self.q1, self.q2, *self.q_extra]

    def _q_tgt_heads(self) -> list[nn.Module]:
        return [self.q1_tgt, self.q2_tgt, *self.q_extra_tgt]

    def all_q_values(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_t, chunk_flat.to(h_t.dtype)], dim=-1)
        return torch.stack([head(x).squeeze(-1) for head in self._q_heads()], dim=-1)

    @torch.no_grad()
    def all_q_target_values(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_t, chunk_flat.to(h_t.dtype)], dim=-1)
        return torch.stack([head(x).squeeze(-1) for head in self._q_tgt_heads()], dim=-1)

    def q_values(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([h_t, chunk_flat.to(h_t.dtype)], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_min(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> torch.Tensor:
        return self.all_q_values(h_t, chunk_flat).amin(dim=-1)

    @torch.no_grad()
    def q_target_min(self, h_t: torch.Tensor, chunk_flat: torch.Tensor) -> torch.Tensor:
        return self.all_q_target_values(h_t, chunk_flat).amin(dim=-1)

    def q_lcb(self, h_t: torch.Tensor, chunk_flat: torch.Tensor, beta: float | None = None) -> torch.Tensor:
        b = self.lcb_beta if beta is None else float(beta)
        q_all = self.all_q_values(h_t, chunk_flat)
        if self.critic_ens == 2 and b == 0.0:
            return q_all.amin(dim=-1)
        return q_all.mean(dim=-1) - b * q_all.std(dim=-1, unbiased=False)

    def cql_ood_loss(
        self, h_t: torch.Tensor, data_chunk_flat: torch.Tensor, ood_chunk_flat: torch.Tensor, margin: float = 0.1
    ) -> torch.Tensor:
        q_data = self.all_q_values(h_t, data_chunk_flat)
        if ood_chunk_flat.ndim == data_chunk_flat.ndim + 1:
            m = ood_chunk_flat.shape[-2]
            h_ood = h_t.unsqueeze(-2).expand(*h_t.shape[:-1], m, h_t.shape[-1])
            q_ood = self.all_q_values(h_ood, ood_chunk_flat)
            q_ref = q_data.detach().unsqueeze(-2)
        else:
            q_ood = self.all_q_values(h_t, ood_chunk_flat)
            q_ref = q_data.detach()
        return F.relu(q_ood - q_ref + float(margin)).mean()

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
        q_all = self.all_q_values(h_t, chunk_flat)
        v = self.value(h_t)
        with torch.no_grad():
            q_tgt = self.q_target_min(h_t, chunk_flat)
            y = reward.to(h_t.dtype) + disc * (1.0 - done.to(h_t.dtype)) * self.value(next_h_t)
        q_loss = F.mse_loss(q_all, y.unsqueeze(-1).expand_as(q_all))
        v_loss = self.expectile_loss(q_tgt - v, tau=tau_val)
        return q_loss, v_loss

    @torch.no_grad()
    def soft_update(self, tau_ema: float = 0.005):
        t = float(tau_ema)
        for head, tgt in zip(self._q_heads(), self._q_tgt_heads()):
            for p, pt in zip(head.parameters(), tgt.parameters()):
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


class _SpatialJudgeMember(nn.Module):
    def __init__(self, n_milestones: int = 1):
        super().__init__()
        self.dino_p = nn.Linear(DINO_DIM, 32)
        self.dino_dp = nn.Linear(DINO_DIM, 32, bias=False)
        self.fine_conv = nn.Conv2d(_JUDGE_FINE_CH, 32, 3, padding=1)
        self.gn = nn.GroupNorm(8, 64)
        self.conv_grid = nn.Conv2d(64, 32, 5, stride=4, padding=1)
        self.fc = nn.Linear(32 * 4 * 5 + 64, 2 * int(n_milestones))

    def forward(self, pf: torch.Tensor, p0f: torch.Tensor, fine_x: torch.Tensor) -> torch.Tensor:
        b = pf.shape[0]
        sem = F.linear(pf, self.dino_p.weight + self.dino_dp.weight, self.dino_p.bias) - F.linear(p0f, self.dino_dp.weight)
        sem = sem.view(b, GRID_H, GRID_W, 32).permute(0, 3, 1, 2).contiguous()
        fine = self.fine_conv(fine_x)
        h15 = F.silu(self.gn(torch.cat([sem, fine], dim=1)))
        hg = self.conv_grid(h15)
        return self.fc(torch.cat([hg.flatten(1), h15.mean(dim=(2, 3))], dim=-1))


def _run_spatial_members(
    members: nn.ModuleList, pf: torch.Tensor, p0f: torch.Tensor, fine_x: torch.Tensor
) -> torch.Tensor:
    k, b = len(members), pf.shape[0]
    wp = torch.cat([m.dino_p.weight for m in members], dim=0)
    bp = torch.cat([m.dino_p.bias for m in members], dim=0)
    wdp = torch.cat([m.dino_dp.weight for m in members], dim=0)
    sem = F.linear(pf, wp + wdp, bp) - F.linear(p0f, wdp)
    sem = sem.view(b, GRID_H, GRID_W, k, 32).permute(0, 3, 4, 1, 2).contiguous()
    fine = F.conv2d(
        fine_x,
        torch.cat([m.fine_conv.weight for m in members], dim=0),
        torch.cat([m.fine_conv.bias for m in members], dim=0),
        padding=1,
    ).view(b, k, 32, GRID_H, GRID_W)
    h15 = torch.cat([sem, fine], dim=2).reshape(b, k * 64, GRID_H, GRID_W)
    h15 = F.silu(
        F.group_norm(
            h15,
            k * 8,
            torch.cat([m.gn.weight for m in members], dim=0),
            torch.cat([m.gn.bias for m in members], dim=0),
        )
    )
    hg = F.conv2d(
        h15,
        torch.cat([m.conv_grid.weight for m in members], dim=0),
        torch.cat([m.conv_grid.bias for m in members], dim=0),
        stride=4,
        padding=1,
        groups=k,
    )
    vec = torch.cat([hg.view(b, k, 32 * 4 * 5), h15.view(b, k, 64, -1).mean(dim=-1)], dim=-1)
    fc_w = torch.stack([m.fc.weight for m in members], dim=0)
    fc_b = torch.stack([m.fc.bias for m in members], dim=0)
    return torch.einsum("bki,koi->bko", vec, fc_w) + fc_b


def _expand_linear_out(old: nn.Linear, new_out: int, frozen: bool = False) -> nn.Linear:
    new_lin = nn.Linear(old.in_features, new_out, device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        new_lin.weight[: old.out_features].copy_(old.weight)
        new_lin.bias[: old.out_features].copy_(old.bias)
    if frozen:
        new_lin.requires_grad_(False)
    return new_lin


class OutcomeJudgeNet(nn.Module):
    def __init__(self, cfg: BrainConfig, prior_scale: float = 1.0):
        super().__init__()
        self.judge_ens = int(cfg.judge_ens)
        self.spatial_judge = bool(cfg.spatial_judge)
        self.n_milestones = int(cfg.n_milestones)
        self.prior_scale = float(prior_scale)
        self.raw_dim = 5 * DINO_DIM + 2 * (DEPTH_CH * 12) + 4

        if self.spatial_judge:
            self.heads = nn.ModuleList([_SpatialJudgeMember(self.n_milestones) for _ in range(self.judge_ens)])
            self.priors = nn.ModuleList(
                [_SpatialJudgeMember(self.n_milestones).requires_grad_(False) for _ in range(self.judge_ens)]
            )
        else:
            def _head() -> nn.Sequential:
                return nn.Sequential(
                    nn.Linear(self.raw_dim, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 2 * self.n_milestones)
                )

            self.heads = nn.ModuleList([_head() for _ in range(self.judge_ens)])
            self.priors = nn.ModuleList([_head().requires_grad_(False) for _ in range(self.judge_ens)])

    def ensure_milestones(self, n_milestones: int) -> int:
        n = int(n_milestones)
        if n < 1:
            raise ValueError(f"n_milestones must be >= 1, got {n}")
        if n <= self.n_milestones:
            return self.n_milestones
        new_out = 2 * n
        for members, frozen in ((self.heads, False), (self.priors, True)):
            for m in members:
                if self.spatial_judge:
                    m.fc = _expand_linear_out(m.fc, new_out, frozen=frozen)
                else:
                    m[-1] = _expand_linear_out(m[-1], new_out, frozen=frozen)
        self.n_milestones = n
        return self.n_milestones

    def _check_milestone_idx(self, milestone_idx: int) -> int:
        idx = int(milestone_idx)
        if idx < 0:
            idx += self.n_milestones
        if not (0 <= idx < self.n_milestones):
            raise IndexError(f"milestone_idx {milestone_idx} out of range for n_milestones={self.n_milestones}")
        return idx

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

    def _spatial_features(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor,
        rgb_small: torch.Tensor | None = None, rgb_small_0: torch.Tensor | None = None,
        rgb_small_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, device = dino_p.shape[0], dino_p.device
        dtype = self.heads[0].dino_p.weight.dtype
        p, p0 = dino_p.to(dtype), dino_p_0.to(dtype)
        dot = (p * p0).sum(dim=-1)
        n1 = (p * p).sum(dim=-1).clamp_min(1e-12).sqrt()
        n2 = (p0 * p0).sum(dim=-1).clamp_min(1e-12).sqrt()
        cos_map = (dot / (n1 * n2)).view(b, 1, GRID_H, GRID_W)

        d, d0 = depth_map.to(dtype), depth_map_0.to(dtype)
        rgb = _prep_rgb_small(rgb_small, b, device, dtype)
        rgb0 = _prep_rgb_small(rgb_small_0, b, device, dtype)
        rgb_prev = _prep_rgb_small(rgb_small_prev, b, device, dtype)
        rgb_30 = F.avg_pool2d(rgb, 2)
        rgb0_30 = F.avg_pool2d(rgb0, 2)
        rgb_15 = F.avg_pool2d(rgb_30, 2)
        rgb0_15 = F.avg_pool2d(rgb0_30, 2)
        rgb_prev_15 = F.avg_pool2d(rgb_prev, 4)
        rgb_30_sub = F.pixel_unshuffle(rgb_30, 2)
        rgb0_30_sub = F.pixel_unshuffle(rgb0_30, 2)
        fine_x = torch.cat(
            [d, d - d0, cos_map, rgb_15, rgb_15 - rgb0_15, rgb_15 - rgb_prev_15, rgb_30_sub, rgb_30_sub - rgb0_30_sub],
            dim=1,
        ).contiguous()
        return p, p0, fine_x

    def predict_members(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor,
        rgb_small: torch.Tensor | None = None, rgb_small_0: torch.Tensor | None = None,
        rgb_small_prev: torch.Tensor | None = None, milestone_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = dino_p.shape[0]
        if self.spatial_judge:
            pf, p0f, fine_x = self._spatial_features(
                dino_p, depth_map, dino_p_0, depth_map_0, rgb_small, rgb_small_0, rgb_small_prev
            )
            h_out = _run_spatial_members(self.heads, pf, p0f, fine_x)
            with torch.no_grad():
                p_out = _run_spatial_members(self.priors, pf, p0f, fine_x)
            stacked = (h_out + self.prior_scale * p_out).view(b, self.judge_ens, self.n_milestones, 2)
        else:
            x = self._raw_features(dino_p, depth_map, dino_p_0, depth_map_0)
            outs = []
            for head, prior in zip(self.heads, self.priors):
                with torch.no_grad():
                    p_out = prior(x)
                outs.append(head(x) + self.prior_scale * p_out)
            stacked = torch.stack(outs, dim=1).view(b, self.judge_ens, self.n_milestones, 2)
        succ_logits = stacked[..., 0]
        prog = stacked[..., 1]
        if milestone_idx is not None:
            m = self._check_milestone_idx(milestone_idx)
            succ_logits = succ_logits[:, :, m]
            prog = prog[:, :, m]
        return succ_logits, torch.sigmoid(succ_logits), prog

    def predict_all_milestones(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor,
        rgb_small: torch.Tensor | None = None, rgb_small_0: torch.Tensor | None = None,
        rgb_small_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, p_succ, prog = self.predict_members(
            dino_p, depth_map, dino_p_0, depth_map_0,
            rgb_small=rgb_small, rgb_small_0=rgb_small_0, rgb_small_prev=rgb_small_prev,
        )
        return p_succ.mean(dim=1), p_succ.std(dim=1, unbiased=False), prog.mean(dim=1), prog.std(dim=1, unbiased=False)

    def forward(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor,
        rgb_small: torch.Tensor | None = None, rgb_small_0: torch.Tensor | None = None,
        rgb_small_prev: torch.Tensor | None = None, milestone_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self._check_milestone_idx(milestone_idx)
        p_sm, p_ss, prog_m, prog_s = self.predict_all_milestones(
            dino_p, depth_map, dino_p_0, depth_map_0,
            rgb_small=rgb_small, rgb_small_0=rgb_small_0, rgb_small_prev=rgb_small_prev,
        )
        return p_sm[:, m], p_ss[:, m], prog_m[:, m], prog_s[:, m]

    def loss(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, dino_p_0: torch.Tensor, depth_map_0: torch.Tensor,
        target_succ: torch.Tensor, target_prog: torch.Tensor, boot_mask: torch.Tensor | None = None,
        rgb_small: torch.Tensor | None = None, rgb_small_0: torch.Tensor | None = None,
        rgb_small_prev: torch.Tensor | None = None, milestone_idx: int | None = 0,
        milestone_mask: torch.Tensor | None = None,
        focal_gamma: float = 0.0, pos_weight: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        succ_logits, _, prog = self.predict_members(
            dino_p, depth_map, dino_p_0, depth_map_0,
            rgb_small=rgb_small, rgb_small_0=rgb_small_0, rgb_small_prev=rgb_small_prev,
            milestone_idx=milestone_idx,
        )

        def _succ_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            fg = float(focal_gamma)
            pw = float(pos_weight)
            if fg > 0.0 or pw != 1.0:
                pt = torch.exp(-bce).clamp(1e-6, 1.0)
                if fg > 0.0:
                    bce = bce * (1.0 - pt).pow(fg)
                if pw != 1.0:
                    w_cls = torch.where(targets > 0.5, logits.new_full((), pw), logits.new_ones(()))
                    bce = bce * w_cls
            return bce

        if milestone_idx is not None:
            t_succ = target_succ.to(succ_logits.dtype).unsqueeze(1).expand_as(succ_logits)
            t_prog = target_prog.to(prog.dtype).unsqueeze(1).expand_as(prog)
            l_succ = _succ_bce(succ_logits, t_succ)
            l_prog = F.mse_loss(prog, t_prog, reduction="none")
            if boot_mask is not None:
                m = boot_mask.to(succ_logits.dtype)
                denom = m.sum().clamp_min(1.0)
                l_succ, l_prog = (l_succ * m).sum() / denom, (l_prog * m).sum() / denom
            else:
                l_succ, l_prog = l_succ.mean(), l_prog.mean()
            return l_succ + l_prog, {"succ": l_succ.detach(), "prog": l_prog.detach()}

        ts = target_succ.unsqueeze(-1) if target_succ.ndim == 1 else target_succ
        tp = target_prog.unsqueeze(-1) if target_prog.ndim == 1 else target_prog
        t_succ = ts.to(succ_logits.dtype).unsqueeze(1).expand_as(succ_logits)
        t_prog = tp.to(prog.dtype).unsqueeze(1).expand_as(prog)
        l_succ = _succ_bce(succ_logits, t_succ)
        l_prog = F.mse_loss(prog, t_prog, reduction="none")
        w = None
        if boot_mask is not None:
            bm = boot_mask.to(succ_logits.dtype)
            w = bm.unsqueeze(-1) if bm.ndim == 2 else bm
        if milestone_mask is not None:
            mm = milestone_mask.to(succ_logits.dtype)
            mm = mm.view(1, 1, -1) if mm.ndim == 1 else mm.unsqueeze(1)
            w = mm if w is None else (w * mm)
        if w is not None:
            w = w.expand_as(l_succ)
            denom = w.sum().clamp_min(1.0)
            l_succ, l_prog = (l_succ * w).sum() / denom, (l_prog * w).sum() / denom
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

    def encode_obs(
        self, dino_p: torch.Tensor, depth_map: torch.Tensor, vj_grid: torch.Tensor | None = None,
        rgb_small: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.vis_enc(dino_p, depth_map, vj_grid, rgb_small)

    def encode_history(self, z_seq: torch.Tensor, prev_act_seq: torch.Tensor) -> torch.Tensor:
        return self.hist_enc(z_seq, prev_act_seq)

    def encode_sequence(
        self, dino_p_seq: torch.Tensor, depth_map_seq: torch.Tensor, prev_act_seq: torch.Tensor,
        vj_grid_seq: torch.Tensor | None = None, rgb_small: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, h = dino_p_seq.shape[:2]
        vj_flat = None if vj_grid_seq is None else vj_grid_seq.reshape(b * h, *vj_grid_seq.shape[2:])
        if rgb_small is None:
            rgb_flat = None
        elif rgb_small.ndim == 5:
            rgb_flat = rgb_small.reshape(b * h, *rgb_small.shape[2:])
        elif rgb_small.ndim == 4:
            rgb_flat = rgb_small.unsqueeze(1).expand(b, h, *rgb_small.shape[1:]).reshape(b * h, *rgb_small.shape[1:])
        else:
            raise ValueError(f"Expected 4D or 5D rgb_small, got shape {tuple(rgb_small.shape)}")
        z_flat = self.vis_enc(
            dino_p_seq.reshape(b * h, *dino_p_seq.shape[2:]),
            depth_map_seq.reshape(b * h, *depth_map_seq.shape[2:]),
            vj_flat,
            rgb_flat,
        )
        z_seq = z_flat.view(b, h, self.cfg.d_model)
        return z_seq, self.hist_enc(z_seq, prev_act_seq)

    def ensure_milestones(self, n_milestones: int) -> int:
        n = self.judge.ensure_milestones(n_milestones)
        self.cfg.n_milestones = n
        return n

    def enable_vel_delta(self) -> None:
        self.hist_enc.enable_vel_delta()
        self.cfg.use_vel_delta = True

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
        q_score = self.critic.q_lcb(h_exp, chunk_flat) if use_critic else None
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
        cfg_dict = dict(ckpt["cfg"])
        cfg_dict.setdefault("use_rgb_stem", False)
        cfg_dict.setdefault("critic_ens", 2)
        cfg_dict.setdefault("spatial_judge", False)
        cfg_dict.setdefault("n_milestones", 1)
        cfg_dict.setdefault("use_vel_delta", False)
        brain = cls(BrainConfig(**cfg_dict)).to(device)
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
        rgb_small = extract_rgb_small(frames, device=self.device, dtype=torch.float32) if self.cfg.use_rgb_stem else None
        z_t = self.brain.encode_obs(
            eye_out["p"], eye_out["depth_map"], eye_out["vj_grid"] if self.cfg.use_vjepa else None, rgb_small=rgb_small
        )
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
                temp=0.25 if explore else 0.0, stochastic_btn=True,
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
