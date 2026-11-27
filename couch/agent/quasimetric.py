"""Self-Supervised Contrastive Quasimetric Reachability, Behavioral-Policy-Corrected
Hindsight Goal Policy, and Cross-Attempt In-Context Meta-RL (RL^2 / AMAGO) for One-v6.

Strictly compliant with Charter H1-H7:
- H1: Purely pixel-sensed inputs (frame tokens, pads, pixel-sensed HUD/events, own replay).
  Zero telemetry imports, zero telemetry labels/thresholds/weights.
- H2/H6: Zero human gameplay data and zero game-specific constants. Dynamic action space
  `(stick_n, n_buttons)`, resolution-agnostic `(H, W)` frame encoder, and `symlog` gauges.
- H4: Zero savestate restores or placement. Cross-attempt memory persists across natural
  deaths (`died=True, first=False`) and hard-resets ONLY on `first` (match/session start).
- H5: Real-time bf16 inference (< 0.4 ms for N=24 bodies on RTX 4090, zero CUDA syncs).
- H7: Zero LLM in training or frozen inference.

Mathematical foundations
------------------------
1. **Asymmetric Discounted Hitting-Time Quasimetric (Myers et al. 2024 CMD + Wang & Isola
   2022 IQE)**:
   For each geometric horizon `gamma_k` in `gammas`, sample positive pairs `(s_t, g = s_{t+Delta})`
   with `Delta ~ Geom(1 - gamma_k)` within the same life, and let `d_k(s, g) >= 0` be an
   Interval Quasimetric Embedding (IQE) satisfying `d_k(s, s) == 0` and the exact triangle
   inequality `d_k(s, z) <= d_k(s, y) + d_k(y, z)` identically.
   - Column-wise pure-nat InfoNCE (fixed future `g_j`, classify ancestor `s_j` among marginal
     negatives `s_i ~ p(s)`) with score `-d_k(s_i, g_j)` has Bayes optimum:
       -d_k*(s, g) = log(p_{gamma_k}(g | s) / p_{gamma_k}(g | g)) = log E[gamma_k^{T_{s -> g}}]
     because `p(s)` cancels identically in `P(s | g) / p(s)` and `d_k(g, g) = 0` pins the
     additive constant. Thus `d_k*(s, g) = -log E[gamma_k^{T_{s -> g}}]` is invariant to
     marginal state rarity `p(s), p(g)` and captures true directional asymmetry (`d_down < d_up`).
   - Row-wise pure-nat InfoNCE (fixed start `s_i`, classify future `g_i` among `g_j ~ p_future(g)`)
     with score `-d_k(s_i, g_j) + b_k(g_j)` shares the EXACT same unique Bayes optimum with
     `b_k*(g) = log(p_{gamma_k}(g | g) / p_future(g))`. (Omitting `b_k(g)` introduces a
     `log(p(g)/p(s))` bias that can invert asymmetry between rare high-altitude states and
     common ground states.)
   - Multi-timestamp same-body batching (keeping same-life past states `t_j < t_i` as hard
     negatives while masking only near-future false negatives) directly contrasts forward
     transitions against reverse transitions and eliminates static-HUD shortcuts.
   - Unified distance `d(s, g) = mean_k d_k(s, g)` is a positive linear combination of valid
     quasimetrics and therefore preserves `d(s, s) == 0`, `d >= 0`, and the triangle inequality.

2. **Exact `log pi_beta` Cancellation in `GoalPolicyHead`**:
   Naive contrastive RL `f(s, a)^T g` with uniform action negatives and naive GCBC collapse
   to `log pi_beta(a | s)` on narrow on-policy data because `log pi_beta` spans ~7 nats while
   the causal goal lift `log(p_gamma(g | s, a) / p_gamma(g | s))` is ~0.1-1.5 nats.
   We decompose the goal-conditioned policy explicitly as:
     log pi(a | s, g) = log pi_beta(a | s) + psi_tilde(s, a, g) - log Z(s, g)
   where `log pi_beta` is detached and `psi_tilde` is identically zero-centered under `pi_beta`:
     psi_tilde(s, a, g) = psi(s, a, g) - sum_{a'} pi_beta(a' | s) * psi(s, a', g).
   Both aligned pure-nat objectives share the exact same Bayes optimum
   `psi_tilde*(s, a, g) = log(p_gamma(g | s, a) / p_gamma(g | s))`:
   (a) Behavioral-prior-offset hindsight CE: `log pi_beta` cancels identically on both sides
       (and cannot cheat via state-goal reachability shortcuts because every training pair is
       a true reachable future goal).
   (b) Orthogonal quasimetric progress regression: because
       `d*(s, g) - d*(s', g) = log(p_gamma(g | s') / p_gamma(g | s))` in pure nats,
       regressing `psi_tilde(s, a, g) + v_prog(s, g)` onto `d(s, g) - d(s', g)` across both
       on-trajectory and off-trajectory goals `g_j` orthogonally splits the baseline into
       `v_prog` and the exact directional advantage into `psi_tilde`.

Phase 2 plug-in contract into `One-v6` (`couch/agent/one.py::Net`)
------------------------------------------------------------------
`Net` attaches `self.quasimetric = QuasimetricModule(d_model=d, d_mem=NMEM, stick_n=stick_n, n_buttons=n_buttons)`:
- Frame / state reachability: `u = net.quasimetric.encode(e)` (or `encode_tok(tok)`),
  `dist = net.quasimetric.distance(u_s, u_g)`.
- Goal-conditioned policy tilt: `out = net.quasimetric.goal_logits(h, u_s, u_g, base_logits=lg)`
  (where `h` is the egocentric/orientation-aware brain state and `u_g` is the yaw-invariant
  3D destination embedding).
- Cross-attempt RL^2 context: `z = z + net.quasimetric.attempt_ctx(ev_prev, died_prev, u_prev, pad_prev, g_emb, has_goal=..., attempt_idx=..., first=...)`.
- Cross-attempt memory tick: `h_out, m_next, att_state = net.quasimetric.attempt_mem.step(y, m, first, died, ev_prev, att_state)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS

DEFAULT_GAMMAS: tuple[float, ...] = (0.90, 0.965, 0.992)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def sc_features(sc: torch.Tensor) -> torch.Tensor:
    """Scale-invariant multi-frequency Fourier encoding of pixel-sensed HUD gauges `sc` (H6)."""
    s = symlog(sc.float())
    return torch.cat([s, torch.sin(math.pi * s), torch.sin(8.0 * math.pi * s)], dim=-1)


def encode_pad(pad: torch.Tensor, stick_n: int = CELLS, n_buttons: int = 9) -> torch.Tensor:
    """Convert raw uint8/int pad `[..., 1 + n_buttons]` or already one-hot `[..., stick_n + n_buttons]`
    into float feature vector `[..., stick_n + n_buttons]` for any `(stick_n, n_buttons)` (H6)."""
    if pad.shape[-1] == stick_n + n_buttons and pad.is_floating_point():
        return pad
    if pad.shape[-1] != 1 + n_buttons:
        raise ValueError(f"Expected pad last dim {1 + n_buttons} (raw) or {stick_n + n_buttons} (float), got {pad.shape[-1]}")
    stick = pad[..., 0].long().clamp(0, stick_n - 1)
    s_oh = F.one_hot(stick, stick_n).float()
    btns = (pad[..., 1:1 + n_buttons] > 0).float()
    return torch.cat([s_oh, btns], dim=-1)


class RMSNorm(nn.Module):
    """Fused Root Mean Square Layer Normalization (prevents rank/norm collapse)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, (self.dim,), w, self.eps)


def _interval_union_measure(u_sorted: torch.Tensor, b_sorted: torch.Tensor) -> torch.Tensor:
    """Exact Lebesgue measure of union_m [u_m, b_m] given intervals sorted ascending by `u_m`.

    Unrolls elementwise maximum (7x faster than `torch.cummax` on CUDA for small `m` such as
    the standard IQE block size `m=4`, with exact mathematical equivalence).
    """
    m = u_sorted.shape[-1]
    if m == 1:
        return b_sorted[..., 0] - u_sorted[..., 0]
    if m == 4:
        u0, u1, u2, u3 = u_sorted.unbind(-1)
        b0, b1, b2, b3 = b_sorted.unbind(-1)
        tot = b0 - u0
        cm = b0
        tot = tot + F.relu(b1 - torch.maximum(u1, cm))
        cm = torch.maximum(cm, b1)
        tot = tot + F.relu(b2 - torch.maximum(u2, cm))
        cm = torch.maximum(cm, b2)
        return tot + F.relu(b3 - torch.maximum(u3, cm))
    u0 = u_sorted[..., 0]
    b0 = b_sorted[..., 0]
    total = b0 - u0
    cur_max = b0
    for j in range(1, m):
        uj = u_sorted[..., j]
        bj = b_sorted[..., j]
        total = total + F.relu(bj - torch.maximum(uj, cur_max))
        if j < m - 1:
            cur_max = torch.maximum(cur_max, bj)
    return total


class IQEMetric(nn.Module):
    """Interval Quasimetric Embedding (Wang & Isola 2022; Myers et al. 2024 CMD).

    Maps latent embeddings `u, v in R^{n_components * dim_per_component}` to a provably valid
    asymmetric quasimetric `d(u, v) >= 0` satisfying:
      1. `d(u, u) == 0` identically,
      2. `d(u, v) >= 0` everywhere,
      3. Triangle inequality `d(u, w) <= d(u, v) + d(v, w)` identically,
      4. Universal asymmetry: `d(u, v) != d(v, u)` in general.
    """

    def __init__(self, n_components: int = 64, dim_per_component: int = 4, init_scale: float = 1.0):
        super().__init__()
        if n_components < 1 or dim_per_component < 1:
            raise ValueError("n_components and dim_per_component must be >= 1")
        self.n_components = n_components
        self.dim_per_component = dim_per_component
        self.dim = n_components * dim_per_component
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))
        inv_sp = math.log(math.expm1(max(init_scale, 1e-4)))
        self.log_scale = nn.Parameter(torch.tensor(inv_sp))

    def _reduce_components(self, comp_d: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.alpha_logit.float())
        scale = F.softplus(self.log_scale.float()) + 1e-4
        d = alpha * comp_d.mean(dim=-1) + (1.0 - alpha) * comp_d.max(dim=-1).values
        return scale * d

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Paired quasimetric distance `d(u, v)` for broadcastable shapes `[..., D]` -> `[...]`."""
        uf, vf = torch.broadcast_tensors(u.float(), v.float())
        lead = uf.shape[:-1]
        uk = uf.view(*lead, self.n_components, self.dim_per_component)
        vk = vf.view(*lead, self.n_components, self.dim_per_component)
        u_s, order = torch.sort(uk, dim=-1)
        v_s = torch.gather(vk, dim=-1, index=order)
        b_s = torch.maximum(u_s, v_s)
        return self._reduce_components(_interval_union_measure(u_s, b_s))

    def pairwise(self, u: torch.Tensor, v: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
        """All-pairs quasimetric distance matrix `[B1, D], [B2, D] -> [B1, B2]`."""
        uf = u.float().view(-1, self.n_components, self.dim_per_component)
        vf = v.float().view(-1, self.n_components, self.dim_per_component)
        b1, b2 = uf.shape[0], vf.shape[0]
        u_s, order = torch.sort(uf, dim=-1)
        if b1 <= chunk_size:
            v_exp = vf.unsqueeze(0).expand(b1, b2, self.n_components, self.dim_per_component)
            v_s = torch.gather(v_exp, dim=-1, index=order.unsqueeze(1).expand(b1, b2, self.n_components, self.dim_per_component))
            b_s = torch.maximum(u_s.unsqueeze(1), v_s)
            return self._reduce_components(_interval_union_measure(u_s.unsqueeze(1), b_s))
        rows = []
        for i in range(0, b1, chunk_size):
            u_c = u_s[i:i + chunk_size]
            ord_c = order[i:i + chunk_size]
            c = u_c.shape[0]
            v_exp = vf.unsqueeze(0).expand(c, b2, self.n_components, self.dim_per_component)
            v_s = torch.gather(v_exp, dim=-1, index=ord_c.unsqueeze(1).expand(c, b2, self.n_components, self.dim_per_component))
            b_s = torch.maximum(u_c.unsqueeze(1), v_s)
            rows.append(self._reduce_components(_interval_union_measure(u_c.unsqueeze(1), b_s)))
        return torch.cat(rows, dim=0)


class SymmetricL2Metric(nn.Module):
    """Symmetric Euclidean metric baseline `scale * ||u - v||_2` (falsifier control proving
    symmetric metrics fail directional asymmetry while IQE succeeds)."""

    def __init__(self, dim: int = 256, init_scale: float = 1.0):
        super().__init__()
        self.dim = dim
        inv_sp = math.log(math.expm1(max(init_scale, 1e-4)))
        self.log_scale = nn.Parameter(torch.tensor(inv_sp))

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scale = F.softplus(self.log_scale.float()) + 1e-4
        diff = (u.float() - v.float()).square().sum(dim=-1)
        return scale * (torch.sqrt(diff + 1e-12) - 1e-6).clamp(min=0.0)

    def pairwise(self, u: torch.Tensor, v: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
        del chunk_size
        scale = F.softplus(self.log_scale.float()) + 1e-4
        return scale * torch.cdist(u.float(), v.float(), p=2.0)


class PatchFrameEncoder(nn.Module):
    """Lightweight resolution-agnostic spatial patch encoder `[..., H, W, K] -> [..., d_out]`.

    Works for any `(H, W)` DINOv3 patch grid (e.g., `(15, 20)` in SM64/Doom or `(12, 16)`)
    via `AdaptiveAvgPool2d((4, 5))`. During training, optional general random spatial block +
    patch dropout (`patch_drop`) prevents static-HUD identity shortcuts in any video game (H6).
    """

    def __init__(
        self,
        k_in: int = 64,
        d_out: int = 384,
        pool_hw: tuple[int, int] = (4, 5),
        patch_drop: float = 0.0,
    ):
        super().__init__()
        self.k_in = k_in
        self.d_out = d_out
        self.pool_hw = pool_hw
        self.patch_drop = float(patch_drop)
        self.conv = nn.Sequential(
            nn.Conv2d(k_in, 96, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(pool_hw),
        )
        self.proj = nn.Linear(128 * pool_hw[0] * pool_hw[1], d_out)
        self.norm = RMSNorm(d_out)

    @staticmethod
    def decode_tok(x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.int8:
            return (x.float() / 32.0).clamp(-4.0, 4.0)
        return x

    def _apply_spatial_mask(self, z: torch.Tensor) -> torch.Tensor:
        """Game-agnostic random spatial block + patch dropout (training only, zero game coords)."""
        if not self.training or self.patch_drop <= 0.0:
            return z
        B, _, H, W = z.shape
        dev = z.device
        keep = (torch.rand(B, 1, H, W, device=dev) > self.patch_drop).to(z.dtype)
        bh = max(1, H // 3)
        bw = max(1, W // 3)
        r0 = torch.randint(0, max(1, H - bh + 1), (B, 1, 1), device=dev)
        c0 = torch.randint(0, max(1, W - bw + 1), (B, 1, 1), device=dev)
        rr = torch.arange(H, device=dev).view(1, H, 1)
        cc = torch.arange(W, device=dev).view(1, 1, W)
        in_blk = (rr >= r0) & (rr < r0 + bh) & (cc >= c0) & (cc < c0 + bw)
        keep = keep * (~in_blk).unsqueeze(1).to(z.dtype)
        return z * keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-3]
        h, w, k = x.shape[-3:]
        xf = self.decode_tok(x.reshape(-1, h, w, k))
        z = xf.permute(0, 3, 1, 2).contiguous()
        if self.training and self.patch_drop > 0.0:
            z = self._apply_spatial_mask(z)
        y = self.conv(z).flatten(1)
        return self.norm(self.proj(y)).view(*lead, self.d_out)


class _ResMLP(nn.Module):
    def __init__(self, d_in: int, d_hid: int):
        super().__init__()
        self.in_norm = RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.skip = nn.Identity() if d_in == d_hid else nn.Linear(d_in, d_hid, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.skip(x) + self.fc2(F.gelu(self.fc1(self.in_norm(x)))))


class QuasimetricReachability(nn.Module):
    """Vectorized Multi-Scale Asymmetric Quasimetric Reachability Encoder (CMD + IQE).

    Maps state representations `x` (`[..., d_in]` latent vectors OR raw patch grids
    `[..., H, W, K]` via optional `frame_enc`) into multi-scale quasimetric embeddings
    `u: [..., n_scales, D_q]` in a SINGLE fused batched forward pass (zero Python scale
    loops at inference).
    """

    def __init__(
        self,
        d_in: int = 384,
        d_hid: int = 384,
        n_components: int = 64,
        dim_per_component: int = 4,
        gammas: Sequence[float] = DEFAULT_GAMMAS,
        use_frame_enc: bool = False,
        k_tok: int = 64,
        patch_drop: float = 0.0,
        symmetric: bool = False,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_hid = d_hid
        self.n_components = n_components
        self.dim_per_component = dim_per_component
        self.d_q = n_components * dim_per_component
        self.gammas = tuple(float(g) for g in gammas)
        self.n_scales = len(self.gammas)
        self.symmetric = symmetric

        self.frame_enc = PatchFrameEncoder(k_tok, d_in, patch_drop=patch_drop) if use_frame_enc else None
        self.trunk = _ResMLP(d_in, d_hid)
        self.out_norm = RMSNorm(d_hid)
        self.scale_proj = nn.Linear(d_hid, self.n_scales * self.d_q)
        self.q_norm_weight = nn.Parameter(torch.ones(self.n_scales, self.d_q))

        self.alpha_logit = nn.Parameter(torch.zeros(self.n_scales))
        inv_sp = math.log(math.expm1(1.0))
        self.log_scale = nn.Parameter(torch.full((self.n_scales,), inv_sp))

        # Goal potential b_k(g) for row-wise CMD InfoNCE (absorbs log(p_gamma(g|g) / p_future(g)))
        self.goal_bias = nn.ModuleList(
            nn.Sequential(nn.Linear(self.d_q, 64), nn.GELU(), nn.Linear(64, 1))
            for _ in range(self.n_scales)
        )
        for gb in self.goal_bias:
            nn.init.zeros_(gb[-1].weight)
            nn.init.zeros_(gb[-1].bias)

    @property
    def flat_dim(self) -> int:
        return self.n_scales * self.d_q

    def encode_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode latent state vector `x [..., d_in]` -> `(h_q [..., d_hid], u [..., S, D_q])`."""
        lead = x.shape[:-1]
        h = self.out_norm(self.trunk(x))
        raw = self.scale_proj(h).view(*lead, self.n_scales, self.d_q)
        w = self.q_norm_weight if self.q_norm_weight.dtype == raw.dtype else self.q_norm_weight.to(raw.dtype)
        u = F.rms_norm(raw, (self.d_q,), None, 1e-6) * w
        return h, u

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode latent state `x [..., d_in]` -> quasimetric embedding `u [..., S, D_q]`."""
        return self.encode_features(x)[1]

    def encode_tok(self, tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode raw DINOv3 patch grid `tok [..., H, W, K]` -> `(h_q [..., d_hid], u [..., S, D_q])`."""
        if self.frame_enc is None:
            raise RuntimeError("QuasimetricReachability was initialized with use_frame_enc=False")
        return self.encode_features(self.frame_enc(tok))

    def _batched_scale_distance(self, u_s: torch.Tensor, u_g: torch.Tensor) -> torch.Tensor:
        """Vectorized distance across all `S` scales simultaneously: `[..., S, D_q] -> [..., S]`."""
        uf, vf = torch.broadcast_tensors(u_s.float(), u_g.float())
        scale = F.softplus(self.log_scale.float()) + 1e-4
        if self.symmetric:
            diff = (uf - vf).square().sum(dim=-1)
            return scale * (torch.sqrt(diff + 1e-12) - 1e-6).clamp(min=0.0)
        lead = uf.shape[:-2]
        uk = uf.view(*lead, self.n_scales, self.n_components, self.dim_per_component)
        vk = vf.view(*lead, self.n_scales, self.n_components, self.dim_per_component)
        u_ord, order = torch.sort(uk, dim=-1)
        v_ord = torch.gather(vk, dim=-1, index=order)
        b_ord = torch.maximum(u_ord, v_ord)
        comp_d = _interval_union_measure(u_ord, b_ord)
        alpha = torch.sigmoid(self.alpha_logit.float())
        d = alpha * comp_d.mean(dim=-1) + (1.0 - alpha) * comp_d.max(dim=-1).values
        return scale * d

    def _as_multiscale(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim >= 2 and u.shape[-2:] == (self.n_scales, self.d_q):
            return u
        if u.shape[-1] == self.flat_dim:
            return u.reshape(*u.shape[:-1], self.n_scales, self.d_q)
        raise ValueError(
            f"Expected quasimetric embedding ending in ({self.n_scales}, {self.d_q}) or ({self.flat_dim},), "
            f"got {tuple(u.shape)}"
        )

    def distance(
        self,
        u_s: torch.Tensor,
        u_g: torch.Tensor,
        return_scales: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute unified asymmetric reachability distance `d(s, g) >= 0` from embeddings
        `u_s, u_g: [..., S, D_q]` (or flattened `[..., S*D_q]`). Returns `[...]` (or `(d_mean, d_per_scale [..., S])`)."""
        per_scale = self._batched_scale_distance(self._as_multiscale(u_s), self._as_multiscale(u_g))
        mean_d = per_scale.mean(dim=-1)
        return (mean_d, per_scale) if return_scales else mean_d

    def goal_progress(
        self,
        u_now: torch.Tensor,
        u_next: torch.Tensor,
        u_g: torch.Tensor,
        *,
        normalize: bool = False,
    ) -> torch.Tensor:
        """Fast pure-nat quasimetric progress `d(u_now, u_g) - d(u_next, u_g)` for `GumbelPlanner` (< 0.1 ms).

        Fuses `u_now` and `u_next` into a SINGLE batched `_batched_scale_distance` pass (half the
        CUDA kernel launches!) for both paired `[N, S, D_q]` and multi-branch `[N, K, S, D_q]` inputs.
        """
        un = self._as_multiscale(u_now)
        ux = self._as_multiscale(u_next)
        ug = self._as_multiscale(u_g)

        extra = ux.ndim - ug.ndim
        if extra == 0:
            # Single fused pass for paired [..., S, D_q]
            u_cat = torch.stack([un, ux], dim=-3)
            d_both = self._batched_scale_distance(u_cat, ug.unsqueeze(-3)).mean(dim=-1)
            d_now, d_next = d_both[..., 0], d_both[..., 1]
            prog = d_now - d_next
            return prog / d_now.clamp(min=1.0) if normalize else prog
        if extra == 1:
            # Single fused pass for [N, K, S, D_q] candidate branches (GumbelPlanner hot path!)
            u_cat = torch.cat([un.unsqueeze(-3), ux], dim=-3)  # [..., 1+K, S, D_q]
            d_all = self._batched_scale_distance(u_cat, ug.unsqueeze(-3)).mean(dim=-1)
            d_now = d_all[..., :1]
            d_next = d_all[..., 1:]
            prog = d_now - d_next
            return prog / d_now.clamp(min=1.0) if normalize else prog

        d_now = self._batched_scale_distance(un, ug).mean(dim=-1)
        ug_b = ug.view(*ug.shape[:-2], *([1] * extra), self.n_scales, self.d_q)
        d_now_b = d_now.view(*d_now.shape, *([1] * extra))
        d_next = self._batched_scale_distance(ux, ug_b).mean(dim=-1)
        prog = d_now_b - d_next
        return prog / d_now_b.clamp(min=1.0) if normalize else prog

    def pairwise_scale_distance(self, u_sk: torch.Tensor, u_gk: torch.Tensor, scale_idx: int, chunk_size: int = 256) -> torch.Tensor:
        """All-pairs distance matrix `[B1, D_q], [B2, D_q] -> [B1, B2]` for one scale `scale_idx`."""
        scale = F.softplus(self.log_scale[scale_idx].float()) + 1e-4
        if self.symmetric:
            return scale * torch.cdist(u_sk.float(), u_gk.float(), p=2.0)
        alpha = torch.sigmoid(self.alpha_logit[scale_idx].float())
        uf = u_sk.float().view(-1, self.n_components, self.dim_per_component)
        vf = u_gk.float().view(-1, self.n_components, self.dim_per_component)
        b1, b2 = uf.shape[0], vf.shape[0]
        u_ord, order = torch.sort(uf, dim=-1)
        rows = []
        for i in range(0, b1, chunk_size):
            u_c = u_ord[i:i + chunk_size]
            ord_c = order[i:i + chunk_size]
            c = u_c.shape[0]
            v_exp = vf.unsqueeze(0).expand(c, b2, self.n_components, self.dim_per_component)
            v_ord = torch.gather(v_exp, dim=-1, index=ord_c.unsqueeze(1).expand(c, b2, self.n_components, self.dim_per_component))
            b_ord = torch.maximum(u_c.unsqueeze(1), v_ord)
            comp_d = _interval_union_measure(u_c.unsqueeze(1), b_ord)
            d = alpha * comp_d.mean(dim=-1) + (1.0 - alpha) * comp_d.max(dim=-1).values
            rows.append(scale * d)
        return rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)

    def pairwise_distance(self, u_s: torch.Tensor, u_g: torch.Tensor, scale_idx: int | None = None) -> torch.Tensor:
        """All-pairs distance matrix `[B1, S, D_q], [B2, S, D_q] -> [B1, B2]`."""
        if scale_idx is not None:
            return self.pairwise_scale_distance(u_s[:, scale_idx, :], u_g[:, scale_idx, :], scale_idx)
        mats = [self.pairwise_scale_distance(u_s[:, k, :], u_g[:, k, :], k) for k in range(self.n_scales)]
        return torch.stack(mats, dim=0).mean(dim=0)

    def contrastive_loss(
        self,
        s_in: torch.Tensor,
        g_in_per_scale: Sequence[torch.Tensor],
        *,
        from_tok: bool = False,
        false_neg_mask: Sequence[torch.Tensor | None] | None = None,
        bias_reg: float = 1e-4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Pure-nat bidirectional CMD InfoNCE loss across all geometric horizon scales."""
        if len(g_in_per_scale) != self.n_scales:
            raise ValueError(f"Expected {self.n_scales} goal tensors, got {len(g_in_per_scale)}")
        enc_fn = (lambda t: self.encode_tok(t)[1]) if from_tok else self.encode
        u_s = enc_fn(s_in)
        B = u_s.shape[0]
        labels = torch.arange(B, device=u_s.device)

        total_loss = u_s.new_zeros((), dtype=torch.float32)
        stats: dict[str, float] = {}
        asym_gaps = []

        for k in range(self.n_scales):
            u_g = enc_fn(g_in_per_scale[k])[:, k, :]
            u_sk = u_s[:, k, :]
            D_mat = self.pairwise_scale_distance(u_sk, u_g, k)
            b_g = self.goal_bias[k](u_g.float()).squeeze(-1)

            logits_col = -D_mat.T
            logits_row = -D_mat + b_g.unsqueeze(0)

            if false_neg_mask is not None and false_neg_mask[k] is not None:
                fn = false_neg_mask[k].to(device=D_mat.device, dtype=torch.bool)
                eye = torch.eye(B, device=D_mat.device, dtype=torch.bool)
                mask = fn & ~eye
                logits_row = logits_row.masked_fill(mask, -1e9)
                logits_col = logits_col.masked_fill(mask.T, -1e9)

            l_col = F.cross_entropy(logits_col, labels)
            l_row = F.cross_entropy(logits_row, labels)
            l_reg = bias_reg * b_g.square().mean()
            l_k = 0.5 * (l_col + l_row) + l_reg
            total_loss = total_loss + l_k / self.n_scales

            with torch.no_grad():
                diag = D_mat.diagonal()
                off = D_mat[~torch.eye(B, device=D_mat.device, dtype=torch.bool)]
                acc_row = float((logits_row.argmax(dim=-1) == labels).float().mean())
                acc_col = float((logits_col.argmax(dim=-1) == labels).float().mean())
                d_rev = self.pairwise_scale_distance(u_g, u_sk, k).diagonal()
                asym_gap = float((d_rev - diag).mean())
                asym_gaps.append(asym_gap)
                stats[f"q_loss_s{k}"] = float(l_k)
                stats[f"q_acc_s{k}"] = 0.5 * (acc_row + acc_col)
                stats[f"q_dpos_s{k}"] = float(diag.mean())
                stats[f"q_dneg_s{k}"] = float(off.mean()) if off.numel() else 0.0
                stats[f"q_asym_s{k}"] = asym_gap

        stats["q_loss"] = float(total_loss.detach())
        stats["q_asym_mean"] = float(sum(asym_gaps) / max(len(asym_gaps), 1))
        return total_loss, stats


class GoalPolicyHead(nn.Module):
    """Behavioral-Policy-Corrected Hindsight Goal-Conditioned Policy `pi(a | h_s, u_s, u_g)`.

    Explicitly factorizes:
        log pi(a | s, g) = log pi_beta(a | s) + psi_tilde(s, a, g) - log Z(s, g)
    with `E_{a ~ pi_beta(.|s)}[psi_tilde(s, a, g)] == 0` identically, guaranteeing exact
    mathematical cancellation of `log pi_beta(a | s)` and blocking state-only shortcuts.

    Uses a single fused output projection `(stick_n + n_buttons + 1)` and fused FiLM goal
    conditioning for low-latency real-time inference (< 0.15 ms for N=24 bodies in bf16).
    Dynamic action space `(stick_n, n_buttons)` (H6).
    """

    def __init__(
        self,
        d_state: int = 384,
        d_goal: int = 768,
        d_hid: int = 256,
        stick_n: int = CELLS,
        n_buttons: int = 9,
        logit_cap: float = 6.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_state = d_state
        self.d_goal = d_goal
        self.d_hid = d_hid
        self.stick_n = stick_n
        self.n_buttons = n_buttons
        self.logit_cap = logit_cap

        self.s_norm = RMSNorm(d_state)
        self.g_pair_norm = RMSNorm(2 * d_goal)
        self.s_proj = nn.Linear(d_state, d_hid)
        self.g_film = nn.Linear(2 * d_goal, 2 * d_hid)
        self.mid_norm = RMSNorm(d_hid)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc_hid = nn.Linear(d_hid, d_hid)
        # Single fused head for [stick_n, n_buttons, v_prog(1)] -> 1 GEMM instead of 3!
        self.out_head = nn.Linear(d_hid, stick_n + n_buttons + 1)

        # Zero-init output head so plugging into One-v6 starts as exact identity on pi_beta
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    @staticmethod
    def _flatten_goal(u: torch.Tensor, expected_dim: int) -> torch.Tensor:
        if u.shape[-1] == expected_dim:
            return u
        if u.ndim >= 2 and u.shape[-2] * u.shape[-1] == expected_dim:
            return u.reshape(*u.shape[:-2], expected_dim)
        raise ValueError(f"Goal tensor shape {tuple(u.shape)} cannot match d_goal={expected_dim}")

    def raw_advantage(
        self,
        h_s: torch.Tensor,
        u_s: torch.Tensor,
        u_g: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute uncentered `(psi_stick [..., stick_n], psi_btn [..., n_buttons], v_prog [...])`."""
        us = self._flatten_goal(u_s, self.d_goal)
        ug = self._flatten_goal(u_g, self.d_goal)
        lead = torch.broadcast_shapes(h_s.shape[:-1], us.shape[:-1], ug.shape[:-1])
        hs_b = h_s.expand(*lead, self.d_state)
        us_b = us.expand(*lead, self.d_goal)
        ug_b = ug.expand(*lead, self.d_goal)
        g_in = self.g_pair_norm(torch.cat([ug_b, ug_b - us_b], dim=-1))
        gamma, beta = self.g_film(g_in).chunk(2, dim=-1)
        h = F.gelu(self.s_proj(self.s_norm(hs_b)) * (1.0 + torch.tanh(gamma)) + beta)
        h = F.gelu(self.fc_hid(self.drop(self.mid_norm(h))))
        out = self.out_head(self.drop(h)).float()
        psi_all = out[..., :self.stick_n + self.n_buttons]
        if self.logit_cap > 0:
            psi_all = self.logit_cap * torch.tanh(psi_all / self.logit_cap)
        psi_s = psi_all[..., :self.stick_n]
        psi_b = psi_all[..., self.stick_n:]
        v = out[..., -1]
        return psi_s, psi_b, v

    def center_stick(self, raw_psi_s: torch.Tensor, pi_beta_stick: torch.Tensor) -> torch.Tensor:
        """Project stick goal-advantage onto the zero-mean subspace under `pi_beta`:
        `sum_a pi_beta(a | s) * psi_tilde(s, a, g) == 0` identically."""
        p = pi_beta_stick.detach().float().clamp(min=1e-6)
        p = p / p.sum(dim=-1, keepdim=True)
        return raw_psi_s.float() - (p * raw_psi_s.float()).sum(dim=-1, keepdim=True)

    def forward(
        self,
        h_s: torch.Tensor,
        u_s: torch.Tensor,
        u_g: torch.Tensor,
        pi_beta_probs: torch.Tensor | None = None,
        *,
        base_logits: torch.Tensor | None = None,
        tilt_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute goal-conditioned policy logits and `pi_beta`-centered directional lift."""
        raw_s, psi_b, v = self.raw_advantage(h_s, u_s, u_g)
        if pi_beta_probs is not None:
            p_s = pi_beta_probs[..., :self.stick_n].detach().float().clamp(min=1e-6)
            p_s = p_s / p_s.sum(dim=-1, keepdim=True)
            log_p_s = p_s.log()
            p_b = pi_beta_probs[..., self.stick_n:self.stick_n + self.n_buttons].detach().float().clamp(1e-5, 1.0 - 1e-5)
            logit_p_b = torch.logit(p_b)
        elif base_logits is not None:
            log_p_s = F.log_softmax(base_logits[..., :self.stick_n].detach().float(), dim=-1)
            p_s = log_p_s.exp()
            logit_p_b = base_logits[..., self.stick_n:self.stick_n + self.n_buttons].detach().float()
        else:
            p_s = torch.full_like(raw_s, 1.0 / self.stick_n)
            log_p_s = torch.full_like(raw_s, -math.log(self.stick_n))
            logit_p_b = torch.zeros_like(psi_b)

        psi_s = raw_s - (p_s * raw_s).sum(dim=-1, keepdim=True)
        stick_logits = log_p_s + tilt_scale * psi_s
        btn_logits = logit_p_b + tilt_scale * psi_b
        return {
            "stick_logits": stick_logits,
            "btn_logits": btn_logits,
            "psi_stick": psi_s,
            "psi_btn": psi_b,
            "v_prog": v,
        }

    def goal_policy_loss(
        self,
        h_s: torch.Tensor,
        u_s: torch.Tensor,
        u_g: torch.Tensor,
        pad_a: torch.Tensor,
        pi_beta_probs: torch.Tensor,
        *,
        d_s_g_mat: torch.Tensor | None = None,
        d_next_g_mat: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
        n_neg_goals: int = 16,
        w_resid: float = 1.0,
        w_adv: float = 0.5,
        w_kl: float = 0.5,
        w_shuf_kl: float = 1.5,
        psi_reg: float = 0.01,
        btn_weight: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train `GoalPolicyHead` with shortcut-free, `log pi_beta`-cancelling pure-nat objectives:
          1. Exact behavioral-prior-offset hindsight CE on `(s_i, a_i, g_i)` (strictly improves
             log-likelihood above `pi_beta` without `is_near(s, g)` negative-goal shortcuts),
          2. Orthogonal quasimetric progress regression `psi_s_taken + v_prog -> d(s, g) - d(s', g)`
             across both on-trajectory `g_i` and off-trajectory goals `g_j`,
          3. Exact H6-invariant Fisher-metric KL trust-region regularization
             `0.5 * E_{a ~ pi_beta}[psi(s, a, g)^2]` on matched goals AND Bayes-optimal zero-prior
             shrinkage on shuffled unrelated goals (scale-invariant across action-space sizes `stick_n`,
             suppressing low-SNR far-horizon variance without distorting short-horizon signal!).
        """
        B = h_s.shape[0]
        dev = h_s.device
        stick_a = pad_a[..., 0].long().clamp(0, self.stick_n - 1)
        btn_a = (pad_a[..., 1:1 + self.n_buttons] > 0).float()

        p_s = pi_beta_probs[..., :self.stick_n].detach().float().clamp(min=1e-6)
        p_s = p_s / p_s.sum(dim=-1, keepdim=True)
        log_p_s = p_s.log()
        p_b = pi_beta_probs[..., self.stick_n:self.stick_n + self.n_buttons].detach().float().clamp(1e-5, 1.0 - 1e-5)
        logit_p_b = torch.logit(p_b)

        us_flat = self._flatten_goal(u_s.detach(), self.d_goal)
        ug_flat = self._flatten_goal(u_g.detach(), self.d_goal)

        use_adv = d_s_g_mat is not None and d_next_g_mat is not None and w_adv > 0
        K_cand = min(B, 1 + n_neg_goals) if use_adv else 1
        if K_cand >= 2:
            step = max(1, (B - 1) // max(K_cand - 1, 1))
            offs = torch.cat([
                torch.zeros(1, dtype=torch.long, device=dev),
                ((torch.arange(1, K_cand, device=dev) * step) % (B - 1)) + 1,
            ])
            g_idx = (torch.arange(B, device=dev)[:, None] + offs[None, :]) % B
            ug_cand = ug_flat[g_idx]
            raw_s, psi_b, v_prog = self.raw_advantage(h_s[:, None, :], us_flat[:, None, :], ug_cand)
            psi_s = self.center_stick(raw_s, p_s[:, None, :])  # [B, K_cand, stick_n]
            psi_s_pos = psi_s[:, 0, :]
            psi_b_pos = psi_b[:, 0, :]
            psi_s_shuf = psi_s[:, 1, :]
            psi_b_shuf = psi_b[:, 1, :]
            v_pos = v_prog[:, 0]
        else:
            raw_s, psi_b_pos, v_pos = self.raw_advantage(h_s, us_flat, ug_flat)
            psi_s_pos = self.center_stick(raw_s, p_s)
            psi_s = psi_s_pos[:, None, :]
            v_prog = v_pos[:, None]
            g_idx = torch.arange(B, device=dev)[:, None]
            if B > 1 and w_shuf_kl > 0.0:
                ug_sh = torch.roll(ug_flat, shifts=1, dims=0)
                raw_sh, psi_b_shuf, _ = self.raw_advantage(h_s, us_flat, ug_sh)
                psi_s_shuf = self.center_stick(raw_sh, p_s)
            else:
                psi_s_shuf = None
                psi_b_shuf = None

        # 1. Exact behavioral-prior-offset hindsight CE on true goal g_i
        lp_pos = F.log_softmax(log_p_s + psi_s_pos, dim=-1).gather(-1, stick_a[:, None]).squeeze(-1)
        ce_s_vec = -lp_pos
        ce_b_vec = F.binary_cross_entropy_with_logits(logit_p_b + psi_b_pos, btn_a, reduction="none").sum(-1)
        if sample_weight is not None:
            sw = sample_weight.float()
            sw = sw / sw.mean().clamp(min=1e-6)
            l_resid_s = (ce_s_vec * sw).mean()
            l_resid_b = (ce_b_vec * sw).mean()
        else:
            l_resid_s = ce_s_vec.mean()
            l_resid_b = ce_b_vec.mean()
        l_resid = l_resid_s + btn_weight * l_resid_b

        # 2. Orthogonal Quasimetric Progress Advantage Regression across ALL (s_i, g_j) pairs
        if use_adv:
            psi_taken_s = psi_s.gather(-1, stick_a[:, None, None].expand(B, K_cand, 1)).squeeze(-1)
            row_idx = torch.arange(B, device=dev)[:, None].expand_as(g_idx)
            adv_tgt = (d_s_g_mat[row_idx, g_idx] - d_next_g_mat[row_idx, g_idx]).detach().float()
            l_adv = F.smooth_l1_loss(psi_taken_s + v_prog, adv_tgt)
        else:
            l_adv = l_resid.new_zeros(())

        # 3. Exact H6-invariant Fisher-metric KL trust-region regularization (in pure nats,
        #    independent of stick_n!) + Bayes-optimal zero-prior shrinkage on shuffled goals
        #    (NOTE: ZERO negative-goal CE contrast — never admits an anti-pi_beta shortcut!)
        fisher_pos = (p_s * psi_s_pos.square()).sum(dim=-1).mean()
        l_kl = 0.5 * w_kl * fisher_pos
        if psi_s_shuf is not None and w_shuf_kl > 0.0:
            fisher_sh = (p_s * psi_s_shuf.square()).sum(dim=-1).mean()
            l_kl = l_kl + 0.5 * w_shuf_kl * fisher_sh
        l_btn_reg = 0.05 * psi_b_pos.square().mean()
        if psi_b_shuf is not None and w_shuf_kl > 0.0:
            l_btn_reg = l_btn_reg + 0.15 * psi_b_shuf.square().mean()
        l_reg = l_kl + l_btn_reg + psi_reg * psi_s_pos.square().mean() + 1e-3 * v_pos.square().mean()
        loss = w_resid * l_resid + w_adv * l_adv + l_reg

        with torch.no_grad():
            log_p_taken = log_p_s.gather(-1, stick_a[:, None]).squeeze(-1)
            base_ce = (-log_p_taken * sw).mean() if sample_weight is not None else -log_p_taken.mean()
            if K_cand >= 2:
                lp_neg = F.log_softmax(log_p_s[:, None, :] + psi_s[:, 1:, :], dim=-1).gather(
                    -1, stick_a[:, None, None].expand(B, K_cand - 1, 1)
                ).squeeze(-1)
                cf_lift = float((lp_pos[:, None] - lp_neg).mean())
            elif psi_s_shuf is not None:
                lp_neg = F.log_softmax(log_p_s + psi_s_shuf, dim=-1).gather(-1, stick_a[:, None]).squeeze(-1)
                cf_lift = float((lp_pos - lp_neg).mean())
            else:
                cf_lift = 0.0
            stats = {
                "gp_loss": float(loss),
                "gp_resid_s": float(l_resid_s),
                "gp_base_ce": float(base_ce),
                "gp_gain_nats": float(base_ce - l_resid_s),
                "gp_adv": float(l_adv),
                "gp_fisher_pos": float(fisher_pos),
                "gp_cf_lift": cf_lift,
                "gp_psi_abs": float(psi_s_pos.abs().mean()),
            }
        return loss, stats

    def multi_horizon_goal_loss(
        self,
        reach: QuasimetricReachability,
        h_seq: torch.Tensor,
        pad_seq: torch.Tensor,
        mu_seq: torch.Tensor,
        lit_seq: torch.Tensor,
        fresh_seq: torch.Tensor,
        seam_seq: torch.Tensor,
        *,
        horizons_ticks: Sequence[int] = (5, 10, 15, 35, 70, 100),
        past_horizons_ticks: Sequence[int] = (),
        max_anchors: int = 256,
        n_neg_goals: int = 16,
        w_resid: float = 1.0,
        w_adv: float = 0.0,
        w_past: float = 0.0,
        w_kl: float = 0.85,
        w_shuf_kl: float = 2.5,
        psi_reg: float = 0.0,
        btn_weight: float = 0.25,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Multi-horizon (`0.5s-10s`) shortcut-free hindsight training for `GoalPolicyHead` (H1/H6-clean).

        Samples fresh, non-forced decisions across stratified horizons (`horizons_ticks`, e.g. 5..100
        ticks = 0.5s..10s at 10 Hz) within the same life (`seam_seq`), preserving exact `log pi_beta`
        cancellation and applying exact H6-invariant Fisher-metric KL trust-region regularization
        so short horizons (`0.5s-1.5s`) retain strong directional lift while low-SNR long horizons
        (`3.5s-10s`) never overfit noise or degrade `pi_beta`.
        """
        dev = h_seq.device
        B, L = lit_seq.shape
        idx = torch.arange(L, device=dev)
        same_next = F.pad(seam_seq[:, 1:] == seam_seq[:, :-1], (0, 1), value=False)
        break_pos = torch.where(~same_next, idx[None], torch.full((B, L), L - 1, device=dev))
        seam_end = break_pos.flip(1).cummin(1).values.flip(1)
        same_prev = F.pad(seam_seq[:, :-1] == seam_seq[:, 1:], (1, 0), value=False)
        seam_start = torch.where(~same_prev, idx[None], torch.zeros((B, L), dtype=torch.long, device=dev)).cummax(1).values

        mu_f = mu_seq.float()
        na = self.stick_n + self.n_buttons
        mu_ok = torch.isfinite(mu_f).all(-1) & (mu_f[..., :self.stick_n].sum(-1) > 0.5)
        if mu_f.shape[-1] > na:
            sw_p = mu_f[..., na]
            # Exclude forced exploration draws/holds (DRAWN >= 0.99 or HELD <= 0.01) while keeping normal/planned draws
            mu_ok = mu_ok & (sw_p > 0.01) & ((sw_p < 0.99) | (sw_p > 0.996))
        min_h = max(2, min(int(x) for x in horizons_ticks))
        cand = lit_seq.bool() & fresh_seq.bool() & mu_ok & ((seam_end - idx[None]) >= min_h)
        bi, ti = torch.nonzero(cand, as_tuple=True)
        n_fresh = int(bi.numel())
        if n_fresh < 4:
            return h_seq.sum() * 0.0, {"gp_mh_n": 0.0, "gp_gain_nats": 0.0, "gp_cf_lift": 0.0}

        if n_fresh > max_anchors:
            perm = torch.randperm(n_fresh, device=dev, generator=generator)[:max_anchors]
            bi, ti = bi[perm], ti[perm]
            n_fresh = int(bi.numel())

        span = (seam_end[bi, ti] - ti).clamp(min=1)
        # Stratify target horizons uniformly across `horizons_ticks` (0.5s - 10s)
        h_choices = torch.tensor([int(x) for x in horizons_ticks], device=dev, dtype=torch.long)
        pick_h = torch.randint(0, len(h_choices), (n_fresh,), device=dev, generator=generator)
        delta = torch.minimum(h_choices[pick_h].clamp(min=2), span)
        tg = (ti + delta).clamp(max=L - 1)

        k_next = torch.clamp(delta // 3, min=4, max=6)
        k_next = torch.minimum(k_next, span)
        t_next = (ti + k_next).clamp(max=L - 1)

        h_s = h_seq[bi, ti].detach().float()
        h_n = h_seq[bi, t_next].detach().float()
        h_g = h_seq[bi, tg].detach().float()
        with torch.no_grad():
            u_s = reach.encode(h_s)
            u_g = reach.encode(h_g)
            if w_adv > 0.0 or (w_past > 0.0 and past_horizons_ticks):
                u_n = reach.encode(h_n)
                d_sg = reach.pairwise_distance(u_s, u_g) if w_adv > 0.0 else None
                d_ng = reach.pairwise_distance(u_n, u_g) if w_adv > 0.0 else None
            else:
                u_n = None
                d_sg = None
                d_ng = None

        mu_sel = mu_f[bi, ti, :na].detach()
        p_s = mu_sel[:, :self.stick_n].clamp(min=1e-6)
        p_s = p_s / p_s.sum(dim=-1, keepdim=True)
        p_b = mu_sel[:, self.stick_n:na].clamp(1e-4, 1.0 - 1e-4)
        pi_beta = torch.cat([p_s, p_b], dim=-1)

        loss, stats = self.goal_policy_loss(
            h_s, u_s, u_g, pad_seq[bi, ti], pi_beta,
            d_s_g_mat=d_sg, d_next_g_mat=d_ng,
            n_neg_goals=min(n_neg_goals, n_fresh - 1),
            w_resid=w_resid, w_adv=w_adv, w_kl=w_kl, w_shuf_kl=w_shuf_kl,
            psi_reg=psi_reg, btn_weight=btn_weight,
        )

        # Optional same-life past-goal progress regression
        if w_past > 0.0 and past_horizons_ticks and u_n is not None:
            back_span = ti - seam_start[bi, ti]
            min_p = min(int(x) for x in past_horizons_ticks)
            has_past = back_span >= min_p
            if bool(has_past.any().item()):
                p_choices = torch.tensor([int(x) for x in past_horizons_ticks], device=dev, dtype=torch.long)
                pick_p = torch.randint(0, len(p_choices), (n_fresh,), device=dev, generator=generator)
                p_off = torch.minimum(p_choices[pick_p], back_span.clamp(min=1))
                tp = (ti - p_off).clamp(min=0)
                with torch.no_grad():
                    u_p = reach.encode(h_seq[bi, tp].detach().float())
                    prog_p = reach.goal_progress(u_s, u_n, u_p)
                raw_p, _, v_p = self.raw_advantage(h_s, u_s, u_p)
                psi_p = self.center_stick(raw_p, p_s)
                stick_a = pad_seq[bi, ti, 0].long().clamp(0, self.stick_n - 1)
                pred_p = psi_p.gather(-1, stick_a[:, None]).squeeze(-1) + v_p
                mask_p = has_past.float()
                l_past = (F.smooth_l1_loss(pred_p, prog_p, reduction="none") * mask_p).sum() / mask_p.sum().clamp(min=1.0)
                loss = loss + w_past * l_past
                stats["gp_past_adv"] = float(l_past.detach())

        stats["gp_mh_n"] = float(n_fresh)
        stats["gp_mh_delta_mean"] = float(delta.float().mean().item())
        return loss, stats


class SubgoalProposer(nn.Module):
    """Internal Frozen Subgoal Proposer `p_goal(z_g | h, sc)` (100% H7-Clean inside network weights!).

    Given brain state `h: [..., d_state]` and pixel-sensed HUD gauges `sc: [..., n_sc]`
    (encoded with scale-invariant `symlog` + multi-frequency Fourier features so different
    objective/star counts or loadouts naturally propose distinct subgoals), predicts a
    mixture of `K_prop` (`= 4`) on-manifold candidate forward subgoal embeddings
    `z_cands: [..., K_prop, S, D_q]` plus selection logits `[..., K_prop]`.

    Trained strictly from own replay via pure-nat Winner-Take-All Quasimetric+Cosine InfoNCE
    against advancing / high-return future states `z_{t+Delta}` (zero telemetry, zero LLM,
    zero external archive at frozen exam time).
    """

    def __init__(
        self,
        d_state: int = 384,
        n_sc: int = 8,
        n_scales: int = 3,
        d_q: int = 256,
        k_prop: int = 4,
        d_hid: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        if k_prop < 1:
            raise ValueError(f"k_prop must be >= 1, got {k_prop}")
        self.d_state = int(d_state)
        self.n_sc = int(n_sc)
        self.n_scales = int(n_scales)
        self.d_q = int(d_q)
        self.k_prop = int(k_prop)
        self.d_hid = int(d_hid)
        self.flat_dim = self.n_scales * self.d_q

        self.h_norm = RMSNorm(self.d_state)
        self.h_proj = nn.Linear(self.d_state, self.d_hid)
        self.sc_proj = nn.Linear(3 * self.n_sc, self.d_hid)
        self.mid_norm = RMSNorm(self.d_hid)
        self.fc2 = nn.Linear(self.d_hid, self.d_hid)
        self.out_norm = RMSNorm(self.d_hid)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Fused output heads: K_prop on-manifold subgoal candidates + K_prop selection logits
        self.cand_proj = nn.Linear(self.d_hid, self.k_prop * self.flat_dim)
        self.logit_proj = nn.Linear(self.d_hid, self.k_prop)
        self.out_scale = nn.Parameter(torch.ones(self.n_scales, self.d_q))
        self.res_gate = nn.Parameter(torch.tensor(1.0))  # sigmoid(1.0) ~= 0.73 on-manifold residual anchor on u_now

        # Small zero-bias init on sc_proj, cand_proj, and logit_proj for clean on-manifold warm-start
        nn.init.normal_(self.sc_proj.weight, std=0.02)
        nn.init.zeros_(self.sc_proj.bias)
        nn.init.normal_(self.cand_proj.weight, std=0.02)
        nn.init.zeros_(self.cand_proj.bias)
        nn.init.zeros_(self.logit_proj.weight)
        nn.init.zeros_(self.logit_proj.bias)

    def _encode_sc(self, sc: torch.Tensor | None, lead: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if sc is None:
            return torch.zeros(*lead, 3 * self.n_sc, device=device, dtype=dtype)
        sf = sc
        if sf.shape[-1] < self.n_sc:
            pad = torch.zeros(*sf.shape[:-1], self.n_sc - sf.shape[-1], device=sf.device, dtype=sf.dtype)
            sf = torch.cat([sf, pad], dim=-1)
        elif sf.shape[-1] > self.n_sc:
            sf = sf[..., :self.n_sc]
        return sc_features(sf).to(device=device, dtype=dtype).expand(*lead, 3 * self.n_sc)

    def forward_candidates(
        self,
        h: torch.Tensor,
        sc: torch.Tensor | None = None,
        *,
        u_now: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(z_cands [..., K_prop, S, D_q], logits [..., K_prop])` in a single fused pass.

        When `u_now` (`reach.encode(h)`) is supplied, predicts residual forward displacements
        anchored at `u_now` before per-scale manifold normalization, eliminating `u_now`
        reconstruction noise from `z_g - u_now` for both `GoalPolicyHead` and `goal_progress`!
        """
        lead = h.shape[:-1]
        dt = self.h_proj.weight.dtype
        hf = h.to(dt)
        pre = self.h_proj(self.h_norm(hf))
        if sc is not None:
            pre = pre + self.sc_proj(self._encode_sc(sc, lead, hf.device, dt))
        y = F.gelu(pre)
        y = self.drop(self.out_norm(y + F.gelu(self.fc2(self.mid_norm(y)))))
        raw = self.cand_proj(y).view(*lead, self.k_prop, self.n_scales, self.d_q)
        scale = self.out_scale if self.out_scale.dtype == raw.dtype else self.out_scale.to(raw.dtype)
        if u_now is not None:
            un = u_now.detach().to(raw.dtype).view(*lead, 1, self.n_scales, self.d_q)
            g_res = torch.sigmoid(self.res_gate).to(raw.dtype)
            raw = g_res * un + raw
        z_cands = F.rms_norm(raw, (self.d_q,), None, 1e-6) * scale
        logits = self.logit_proj(y).float()
        return z_cands, logits

    def propose_rt(
        self,
        h: torch.Tensor,
        sc: torch.Tensor | None = None,
        *,
        u_now: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-overhead CUDA-Graph-safe top-1 subgoal proposal `(z_g [..., S, D_q], logits [..., K], top_idx [...])`."""
        z_cands, logits = self.forward_candidates(h, sc, u_now=u_now)
        top_idx = logits.argmax(dim=-1)
        gather_idx = top_idx[..., None, None, None].expand(*h.shape[:-1], 1, self.n_scales, self.d_q)
        z_g = torch.gather(z_cands, dim=-3, index=gather_idx).squeeze(-3)
        return z_g, logits, top_idx

    def forward(
        self,
        h: torch.Tensor,
        sc: torch.Tensor | None = None,
        *,
        u_now: torch.Tensor | None = None,
        sample: bool = False,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Propose candidate subgoals and select active internal subgoal `z_g`."""
        z_cands, logits = self.forward_candidates(h, sc, u_now=u_now)
        temp = max(float(temperature), 1e-3)
        probs = F.softmax(logits / temp, dim=-1)
        if sample:
            lead = h.shape[:-1]
            flat_p = probs.reshape(-1, self.k_prop)
            sel = torch.multinomial(flat_p, 1, generator=generator).squeeze(-1).view(*lead)
        else:
            sel = logits.argmax(dim=-1)
        gather_idx = sel[..., None, None, None].expand(*h.shape[:-1], 1, self.n_scales, self.d_q)
        z_g = torch.gather(z_cands, dim=-3, index=gather_idx).squeeze(-3)
        return {
            "z_g": z_g,
            "z_cands": z_cands,
            "logits": logits,
            "probs": probs,
            "selected_idx": sel,
        }

    def sync_scale_from(self, reach: QuasimetricReachability) -> None:
        """Align initial output manifold scale with `reach.q_norm_weight`."""
        with torch.no_grad():
            if reach.q_norm_weight.shape == self.out_scale.shape:
                self.out_scale.copy_(reach.q_norm_weight.detach().to(self.out_scale.dtype))

    def proposer_loss(
        self,
        reach: QuasimetricReachability,
        h_s: torch.Tensor,
        sc_s: torch.Tensor | None,
        u_tgt: torch.Tensor,
        *,
        u_now: torch.Tensor | None = None,
        u_next: torch.Tensor | None = None,
        u_rad_tgt: torch.Tensor | None = None,
        u_stalled: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
        goal_policy: GoalPolicyHead | None = None,
        pad_a: torch.Tensor | None = None,
        pi_beta_probs: torch.Tensor | None = None,
        tau_d: float = 1.0,
        w_nce: float = 0.25,
        w_top: float = 1.50,
        w_best: float = 0.50,
        w_beat_id: float = 1.50,
        beat_id_margin: float = 0.30,
        w_rad: float = 1.00,
        w_prog: float = 5.00,
        w_prog_all: float = 0.75,
        w_prog_margin: float = 2.00,
        prog_margin: float = 0.15,
        sel_prog_w: float = 0.50,
        w_sel: float = 0.50,
        w_balance: float = 0.05,
        w_stalled: float = 0.0,
        w_steer: float = 0.0,
        false_neg_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train `SubgoalProposer` in pure nats against advancing/high-return future states `u_tgt` (H1/H7).

        Combines:
          1. Direct top-1 (`z_top_st`) AND Winner-Take-All (`z_best`) symmetric quasimetric matching
             against true advancing future `u_tgt` + explicit beat-identity margin
             `relu(d_sym(z_top_st, u_tgt) - d_sym(u_now, u_tgt) + margin)` guaranteeing `z_g`
             strictly beats the dummy identity baseline `z_g = u_now`!
          2. Symmetric quasimetric InfoNCE across batch futures (prevents global-mean collapse),
          3. Step-radius matching `d(u_now, z_top_st) ~ d(u_now, u_rad_tgt)` preventing inward
             collapse toward `u_now` so stalled states remain strictly farther than advancing states,
          4. Explicit multi-step quasimetric progress shaping (`goal_progress(u_now, u_next, z_top_st)`
             matching `goal_progress(u_now, u_next, u_tgt) > 0`) for `GumbelPlanner`,
          5. Selection-logit calibration toward the best-matching mode + mild marginal diversity,
          6. Optional live-path steering (`w_steer > 0`, OFF by default): STRICTLY requires BOTH
             `pi_beta_probs` AND `pad_a` so it matches the live `+pi_beta` path (`step_goal_rt`);
             the broken `pi_beta_probs=None` `KL(pi_beta || psi)` shortcut is strictly forbidden.
        """
        B = h_s.shape[0]
        dev = h_s.device
        u_tgt_m = reach._as_multiscale(u_tgt.detach()).float()
        u_now_m = None if u_now is None else reach._as_multiscale(u_now.detach()).float()
        z_cands, logits = self.forward_candidates(h_s, sc_s, u_now=u_now_m)  # [B, K, S, D_q], [B, K]
        z_f = z_cands.float()

        if sample_weight is not None:
            sw = sample_weight.detach().float().clamp(min=0.0).reshape(B)
            sw = sw / sw.mean().clamp(min=1e-6)
        else:
            sw = torch.ones(B, device=dev, dtype=torch.float32)

        # 1. Evaluate all K candidate modes against target u_tgt_m (+ forward progress when u_next supplied)
        u_tgt_exp = u_tgt_m.unsqueeze(1).expand_as(z_f)
        d_fwd_k = reach.distance(z_f, u_tgt_exp)        # [B, K]
        d_rev_k = reach.distance(u_tgt_exp, z_f)        # [B, K]
        d_sym_k = 0.5 * (d_fwd_k + d_rev_k)             # [B, K]
        cos_k = F.cosine_similarity(z_f, u_tgt_exp, dim=-1).mean(dim=-1)  # [B, K]

        if u_now_m is not None and u_next is not None and w_prog > 0.0:
            u_next_m = reach._as_multiscale(u_next.detach()).float()
            prog_tgt = reach.goal_progress(u_now_m, u_next_m, u_tgt_m).detach()
            prog_k = (
                reach.distance(u_now_m.unsqueeze(1).expand_as(z_f), z_f)
                - reach.distance(u_next_m.unsqueeze(1).expand_as(z_f), z_f)
            )
            score_k = -d_sym_k.detach() + sel_prog_w * prog_k.detach()
        else:
            u_next_m = None
            prog_tgt = None
            prog_k = None
            score_k = -d_sym_k.detach()

        k_best = score_k.argmax(dim=-1)                 # [B]
        ar = torch.arange(B, device=dev)
        d_best = d_sym_k[ar, k_best]

        # Straight-through top-1 selected subgoal so logits AND selected candidate optimize every term!
        p_sel = F.softmax(logits, dim=-1)
        top_idx = logits.argmax(dim=-1)
        oh_top = F.one_hot(top_idx, self.k_prop).float()
        st_w = oh_top - p_sel.detach() + p_sel
        z_top_st = torch.einsum("bk,bksd->bsd", st_w, z_f)
        d_top_sym = 0.5 * (reach.distance(z_top_st, u_tgt_m) + reach.distance(u_tgt_m, z_top_st))

        # 2. Pure-nat symmetric quasimetric InfoNCE on top-1 selected subgoal (masking same-trajectory false negatives!)
        D_fwd = reach.pairwise_distance(z_top_st, u_tgt_m)
        D_rev = reach.pairwise_distance(u_tgt_m, z_top_st).T
        D_sym = 0.5 * (D_fwd + D_rev)
        S_mat = -D_sym / max(tau_d, 1e-3)
        labels = ar
        if false_neg_mask is not None:
            fn_m = false_neg_mask.to(device=dev, dtype=torch.bool) & ~torch.eye(B, device=dev, dtype=torch.bool)
            S_row = S_mat.masked_fill(fn_m, -1e4)
            S_col = S_mat.T.masked_fill(fn_m.T, -1e4)
        else:
            fn_m = None
            S_row, S_col = S_mat, S_mat.T
        l_row = (F.cross_entropy(S_row, labels, reduction="none") * sw).mean()
        l_col = (F.cross_entropy(S_col, labels, reduction="none") * sw).mean()
        l_nce = 0.5 * (l_row + l_col)

        # 3. Direct top-1 + winner matching & explicit beat-identity margin (beats dummy z_g = u_now!)
        l_match = w_top * (sw * d_top_sym).mean() + w_best * (sw * d_best).mean()
        if u_now_m is not None:
            with torch.no_grad():
                d_id_sym = 0.5 * (reach.distance(u_now_m, u_tgt_m) + reach.distance(u_tgt_m, u_now_m))
            if w_beat_id > 0.0:
                l_match = l_match + w_beat_id * (sw * F.relu(d_top_sym - d_id_sym + beat_id_margin)).mean()
        else:
            d_id_sym = d_top_sym.detach()

        # 4. Step-radius matching (prevents inward collapse toward u_now!)
        if u_now_m is not None and w_rad > 0.0:
            u_rad_m = u_tgt_m if u_rad_tgt is None else reach._as_multiscale(u_rad_tgt.detach()).float()
            d_rad_tgt = reach.distance(u_now_m, u_rad_m).detach()
            d_rad_pred = reach.distance(u_now_m, z_top_st)
            l_rad = (sw * F.smooth_l1_loss(d_rad_pred, d_rad_tgt, reduction="none")).mean()
        else:
            l_rad = l_nce.new_zeros(())

        # 5. Explicit multi-step quasimetric progress shaping (+ all-K & contrastive shuffled margin) for GumbelPlanner
        if u_now_m is not None and u_next_m is not None and prog_tgt is not None and w_prog > 0.0:
            prog_top = reach.goal_progress(u_now_m, u_next_m, z_top_st)
            pos_m = (prog_tgt > 0.05).float()
            l_prog = (
                (sw * F.smooth_l1_loss(prog_top, prog_tgt, reduction="none")).mean()
                + 0.5 * (sw * pos_m * F.softplus(prog_tgt.clamp(max=0.6) - prog_top)).mean()
            )
            if w_prog_all > 0.0 and prog_k is not None:
                l_prog = l_prog + w_prog_all * (
                    sw[:, None] * pos_m[:, None] * F.softplus(prog_tgt[:, None].clamp(max=0.6) - prog_k)
                ).mean()
            if w_prog_margin > 0.0 and B >= 4:
                z_sh = torch.roll(z_top_st.detach(), shifts=max(1, B // 2), dims=0)
                prog_sh = reach.goal_progress(u_now_m, u_next_m, z_sh).detach()
                l_pm = (sw * pos_m * F.softplus((prog_sh + prog_margin) - prog_top)).mean()
            else:
                l_pm = l_nce.new_zeros(())
            sp_prog_top_val = float(prog_top.detach().mean())
        else:
            l_prog = l_nce.new_zeros(())
            l_pm = l_nce.new_zeros(())
            sp_prog_top_val = 0.0

        # 6. Selection-logit calibration + marginal mode diversity
        q_resp = F.softmax(score_k / 0.5, dim=-1)
        log_p = F.log_softmax(logits, dim=-1)
        l_sel = (sw * -(q_resp * log_p).sum(dim=-1)).mean()
        p_bar = log_p.exp().mean(dim=0).clamp(min=1e-6)
        l_bal = (p_bar * (p_bar.log() + math.log(self.k_prop))).sum()

        # 7. Optional live-path (+pi_beta) steering through locally FROZEN GoalPolicyHead.
        #    STRICT GUARD: refuses `pi_beta_probs=None` or missing `pad_a` so `log pi_beta` can NEVER
        #    be reconstructed inside `psi_stick` (which breaks live `+pi_beta` composition).
        if w_steer > 0.0:
            if goal_policy is None or u_now_m is None or pi_beta_probs is None or pad_a is None:
                raise ValueError(
                    "w_steer > 0 requires goal_policy, u_now, pi_beta_probs, AND pad_a "
                    "(pi_beta_probs=None steering is strictly forbidden because it reconstructs log pi_beta)"
                )
            gp_flags = [p.requires_grad for p in goal_policy.parameters()]
            gp_was_training = goal_policy.training
            for p in goal_policy.parameters():
                p.requires_grad_(False)
            goal_policy.eval()
            try:
                o_live = goal_policy(h_s.detach(), u_now_m, z_top_st, pi_beta_probs=pi_beta_probs)
                stick_a = pad_a[..., 0].long().clamp(0, goal_policy.stick_n - 1)
                ce_live = F.cross_entropy(o_live["stick_logits"], stick_a, reduction="none")
                p_s_beta = pi_beta_probs[..., :goal_policy.stick_n].detach().float().clamp(min=1e-6)
                p_s_beta = p_s_beta / p_s_beta.sum(dim=-1, keepdim=True)
                l_steer = (sw * ce_live).mean() + 0.5 * (p_s_beta * o_live["psi_stick"].square()).sum(dim=-1).mean()
            finally:
                for p, fl in zip(goal_policy.parameters(), gp_flags):
                    p.requires_grad_(fl)
                goal_policy.train(gp_was_training)
        else:
            l_steer = l_nce.new_zeros(())

        # 8. Optional contrast against explicit stalled/retreating states
        if u_stalled is not None and w_stalled > 0.0:
            u_st_m = reach._as_multiscale(u_stalled.detach()).float()
            d_st = 0.5 * (reach.distance(z_top_st, u_st_m) + reach.distance(u_st_m, z_top_st))
            l_st = (sw * F.softplus(d_top_sym - d_st + 0.5)).mean()
        else:
            l_st = l_nce.new_zeros(())

        loss = (
            l_match
            + w_nce * l_nce
            + w_rad * l_rad
            + w_prog * l_prog
            + w_prog_margin * l_pm
            + w_sel * l_sel
            + w_balance * l_bal
            + w_stalled * l_st
            + w_steer * l_steer
        )

        with torch.no_grad():
            d_top = d_top_sym.detach()
            d_top_fwd = d_fwd_k[ar, top_idx]
            cos_top = cos_k[ar, top_idx]
            eye = torch.eye(B, device=dev, dtype=torch.bool)
            d_shuf = D_sym[~eye].mean() if B > 1 else d_top.mean()
            acc = 0.5 * (
                float((S_mat.argmax(dim=-1) == labels).float().mean())
                + float((S_mat.T.argmax(dim=-1) == labels).float().mean())
            )
            stats = {
                "sp_loss": float(loss),
                "sp_nce": float(l_nce),
                "sp_match": float(l_match),
                "sp_rad": float(l_rad),
                "sp_prog": float(l_prog),
                "sp_prog_top": sp_prog_top_val,
                "sp_steer": float(l_steer),
                "sp_sel": float(l_sel),
                "sp_d_top": float(d_top.mean()),
                "sp_d_id": float(d_id_sym.mean()),
                "sp_beat_id": float((d_id_sym - d_top).mean()),
                "sp_d_top_fwd": float(d_top_fwd.mean()),
                "sp_d_shuf": float(d_shuf),
                "sp_gap": float(d_shuf - d_top.mean()),
                "sp_cos_top": float(cos_top.mean()),
                "sp_acc": acc,
                "sp_mode_ent": float(-(p_bar * p_bar.log()).sum()),
            }
        return loss, stats


class AttemptContextEmbed(nn.Module):
    """Cross-Attempt In-Context Meta-RL (RL^2 / AMAGO) Context Embedding.

    Feeds previous tick's own pixel-sensed outcomes `(ev_{t-1}, died_{t-1}, u_{t-1}, pad_{t-1}, g_emb)`
    plus within-session attempt count into the temporal transformer so frozen weights can adapt
    across boss / obstacle attempts in ZERO gradient steps.

    Fused single-symlog / single-mask hot path for minimal RT kernel launch overhead (H5).
    Strictly H1 (pixel-sensed only), H4 (masks feedback on `first=True`), and H6 (dynamic action spec).
    """

    def __init__(
        self,
        d_model: int = 384,
        stick_n: int = CELLS,
        n_buttons: int = 9,
        n_events: int = 3,
        d_goal: int = 768,
        d_hid: int = 192,
    ):
        super().__init__()
        self.d_model = d_model
        self.stick_n = stick_n
        self.n_buttons = n_buttons
        self.n_events = n_events
        self.d_goal = d_goal

        in_fb = n_events + 3 + stick_n + n_buttons + 1
        self.fb_proj = nn.Linear(in_fb, d_hid)
        self.goal_norm = RMSNorm(d_goal)
        self.goal_proj = nn.Linear(d_goal, d_hid)
        self.mid_norm = RMSNorm(d_hid)
        self.out = nn.Linear(d_hid, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        ev_prev: torch.Tensor,
        died_prev: torch.Tensor,
        u_prev: torch.Tensor | None,
        pad_prev: torch.Tensor,
        g_emb: torch.Tensor | None = None,
        *,
        has_goal: torch.Tensor | None = None,
        attempt_idx: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lead = ev_prev.shape[:-1]
        dev = ev_prev.device
        dt = self.fb_proj.weight.dtype
        # Single fused symlog across [ev_prev, u_prev, attempt_idx] -> 1x ops instead of 3x
        u_raw = torch.zeros(*lead, 1, device=dev, dtype=torch.float32) if u_prev is None else u_prev.float().reshape(*lead, 1)
        att_raw = torch.zeros(*lead, 1, device=dev, dtype=torch.float32) if attempt_idx is None else attempt_idx.float().reshape(*lead, 1)
        scaled = symlog(torch.cat([ev_prev.float(), u_raw, att_raw], dim=-1))
        d_f = died_prev.float().reshape(*lead, 1)
        p_f = encode_pad(pad_prev, self.stick_n, self.n_buttons).float()
        fb_prev = torch.cat([scaled, d_f, p_f], dim=-1)
        if first is not None:
            fb_prev = fb_prev * (~first.bool()).float().reshape(*lead, 1)

        if g_emb is not None:
            g_flat = g_emb.reshape(*lead, self.d_goal)
            hg = torch.ones(*lead, 1, device=dev, dtype=torch.float32) if has_goal is None else has_goal.float().reshape(*lead, 1)
            g_feat = self.goal_proj(self.goal_norm(g_flat).to(dt)) * hg.to(dt)
        else:
            hg = torch.zeros(*lead, 1, device=dev, dtype=torch.float32)
            g_feat = None

        h = self.fb_proj(torch.cat([fb_prev, hg], dim=-1).to(dt))
        if g_feat is not None:
            h = h + g_feat
        return self.out(F.gelu(self.mid_norm(h)))


@dataclass
class AttemptState:
    """Per-body cross-attempt tracking state (purely own pixel-sensed counters, H1/H4)."""
    attempt_idx: torch.Tensor  # [N] long: natural attempts since `first`
    attempt_ev: torch.Tensor   # [N, n_events] float32: cumulative pixel-sensed events in current attempt

    @classmethod
    def zeros(cls, n: int, n_events: int = 3, device: torch.device | str = "cpu") -> "AttemptState":
        return cls(
            attempt_idx=torch.zeros(n, dtype=torch.long, device=device),
            attempt_ev=torch.zeros(n, n_events, dtype=torch.float32, device=device),
        )


class CrossAttemptMemory(nn.Module):
    """Cross-Attempt Recurrent Memory & H4 Reset Policy (branchless, zero GPU-CPU syncs).

    Explicitly enforces H4 Embodied Respawn Continuity:
    - `first == True` (power-on / match end): HARD resets `mem = 0`, `attempt_idx = 0`, `attempt_ev = 0`.
    - `died == True & ~first` (natural death within session): PRESERVES `mem` and applies a
      learned gated attempt-consolidation update encoding the ended attempt's summary
      `(m, y, symlog(attempt_ev))` so frozen weights adapt across attempts in ZERO gradient steps.
    """

    def __init__(self, d_model: int = 384, d_mem: int = 256, n_events: int = 3):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.n_events = n_events

        self.gru = nn.GRUCell(d_model, d_mem)
        self.mem_out = nn.Linear(d_mem, d_model)
        self.death_proj = nn.Linear(d_mem + d_model + n_events, 2 * d_mem)
        nn.init.zeros_(self.mem_out.weight)
        nn.init.zeros_(self.mem_out.bias)
        nn.init.constant_(self.death_proj.bias[:d_mem], -2.0)

    @staticmethod
    def reset_mask(first: torch.Tensor, died: torch.Tensor | None = None) -> torch.Tensor:
        """H4 reset policy: reset memory ONLY on `first` (match/session start), NEVER on natural death."""
        del died
        return first.bool()

    def _consolidate_death(self, m: torch.Tensor, y: torch.Tensor, att_ev: torch.Tensor) -> torch.Tensor:
        dt = self.death_proj.weight.dtype
        inp = torch.cat([m.to(dt), y.to(dt), symlog(att_ev.float()).to(dt)], dim=-1)
        g_raw, c_raw = self.death_proj(inp).chunk(2, dim=-1)
        gate = torch.sigmoid(g_raw.float())
        cand = torch.tanh(c_raw.float())
        return (1.0 - gate) * m.float() + gate * cand

    def step(
        self,
        y: torch.Tensor,
        m: torch.Tensor,
        first: torch.Tensor,
        died: torch.Tensor,
        ev_prev: torch.Tensor | None = None,
        state: AttemptState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, AttemptState]:
        """Single real-time tick (`N` bodies). Branchless (zero GPU-CPU syncs)."""
        N = y.shape[0]
        dev = y.device
        f = self.reset_mask(first, died)
        d = died.bool() & ~f
        if state is None:
            state = AttemptState.zeros(N, self.n_events, device=dev)

        att_idx = torch.where(f, torch.zeros_like(state.attempt_idx), state.attempt_idx + d.long())
        keep_f = (~f[:, None]).float()
        att_ev = state.attempt_ev * keep_f
        if ev_prev is not None:
            att_ev = att_ev + ev_prev.float() * keep_f

        m_f = m.float() * keep_f
        m_cons = self._consolidate_death(m_f, y, att_ev)
        m_f = torch.where(d[:, None], m_cons, m_f)

        h_out = y + self.mem_out(m_f.to(self.mem_out.weight.dtype)).to(y.dtype)
        m_next = self.gru(y.to(self.gru.weight_ih.dtype), m_f.to(self.gru.weight_hh.dtype)).float()

        att_ev_next = att_ev * (~(f | d)[:, None]).float()
        return h_out, m_next, AttemptState(attempt_idx=att_idx, attempt_ev=att_ev_next)

    def unroll(
        self,
        y: torch.Tensor,
        m0: torch.Tensor,
        first: torch.Tensor,
        died: torch.Tensor,
        ev_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll over sequence `[B, T, d_model]` -> `(h_out [B, T, d_model], m_seq [B, T, d_mem], attempt_idx [B, T])`."""
        B, T, _ = y.shape
        dev = y.device
        m = m0.float()
        state = AttemptState.zeros(B, self.n_events, device=dev)
        if T <= 32 or dev.type != "cuda":
            hs, ms, idxs = [], [], []
            for t in range(T):
                ev_t = None if ev_prev is None else ev_prev[:, t]
                h_t, m, state = self.step(y[:, t], m, first[:, t], died[:, t], ev_t, state)
                hs.append(h_t)
                ms.append(m)
                idxs.append(state.attempt_idx)
            return torch.stack(hs, dim=1), torch.stack(ms, dim=1), torch.stack(idxs, dim=1)

        # Fused cuDNN GRU across contiguous death/reset-free chunks (identical math, ~50x faster on T=640)
        import warnings
        any_evt = (first.bool() | died.bool()).any(dim=0).cpu().tolist()
        evt_ticks = [t for t, flag in enumerate(any_evt) if flag]
        w_gru = (self.gru.weight_ih.float(), self.gru.weight_hh.float(), self.gru.bias_ih.float(), self.gru.bias_hh.float())
        hs, ms, idxs = [], [], []
        pos = 0
        for et in evt_ticks + [T]:
            if et > pos:
                y_seg = y[:, pos:et]
                seg_len = et - pos
                with torch.autocast(dev.type, enabled=False), warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    m_after, _ = torch._VF.gru(y_seg.float(), m.unsqueeze(0).contiguous(), w_gru, True, 1, 0.0, self.training, False, True)
                m_before = torch.cat([m.unsqueeze(1), m_after[:, :-1]], dim=1)
                h_seg = y_seg + self.mem_out(m_before.to(self.mem_out.weight.dtype)).to(y.dtype)
                hs.append(h_seg)
                ms.append(m_after)
                idxs.append(state.attempt_idx[:, None].expand(B, seg_len))
                m = m_after[:, -1]
                if ev_prev is not None:
                    state = AttemptState(
                        attempt_idx=state.attempt_idx,
                        attempt_ev=state.attempt_ev + ev_prev[:, pos:et].float().sum(dim=1),
                    )
            if et < T:
                ev_t = None if ev_prev is None else ev_prev[:, et]
                h_t, m, state = self.step(y[:, et], m, first[:, et], died[:, et], ev_t, state)
                hs.append(h_t.unsqueeze(1))
                ms.append(m.unsqueeze(1))
                idxs.append(state.attempt_idx.unsqueeze(1))
            pos = et + 1
        return torch.cat(hs, dim=1), torch.cat(ms, dim=1), torch.cat(idxs, dim=1)


def stitch_attempts(
    attempts: Sequence[Mapping[str, np.ndarray]],
    total_len: int,
    rng: np.random.Generator | None = None,
    *,
    tail_len: int | None = 64,
    max_attempts: int = 4,
    still_cell: int = 12,
) -> dict[str, np.ndarray]:
    """Stitch `2..max_attempts` recorded own-replay attempts into one multi-attempt meta-RL sequence
    of length `total_len` for RL^2 / AMAGO training (strictly own replay, zero savestates, H3/H4)."""
    if not attempts:
        raise ValueError("attempts must be non-empty")
    if total_len < 2:
        raise ValueError("total_len must be >= 2")
    rng = np.random.default_rng(0) if rng is None else rng

    n_pick = min(len(attempts), max(1, max_attempts))
    if len(attempts) <= n_pick:
        chosen = list(attempts)
    else:
        start = int(rng.integers(0, len(attempts) - n_pick + 1))
        chosen = list(attempts[start:start + n_pick])

    segments = []
    budget_per = max(8, total_len // len(chosen))
    cap_len = budget_per if tail_len is None else min(tail_len, budget_per)
    used_len = 0
    for idx, att in enumerate(chosen):
        L = len(att["lit"])
        if L == 0:
            continue
        if idx < len(chosen) - 1:
            sl = slice(L - cap_len, L) if L > cap_len else slice(0, L)
        else:
            rem_budget = max(8, total_len - used_len)
            sl = slice(0, min(L, rem_budget))
        seg = {k: np.asarray(v[sl]) for k, v in att.items()}
        used_len += len(seg["lit"])
        segments.append(seg)

    if not segments:
        raise ValueError("all provided attempts were empty")

    keys = list(segments[0].keys())
    stitched: dict[str, np.ndarray] = {}
    for k in keys:
        stitched[k] = np.concatenate([s[k] for s in segments], axis=0)

    L_raw = len(stitched["lit"])
    died = np.zeros(L_raw, dtype=np.bool_)
    attempt_idx = np.zeros(L_raw, dtype=np.int32)
    pos = 0
    for a_i, seg in enumerate(segments):
        seg_len = len(seg["lit"])
        attempt_idx[pos:pos + seg_len] = a_i
        if a_i > 0:
            died[pos] = True
        pos += seg_len

    first = np.zeros(L_raw, dtype=np.bool_)
    first[0] = True
    stitched["first"] = first
    stitched["died"] = died
    stitched["attempt_idx"] = attempt_idx

    if L_raw > total_len:
        stitched = {k: v[-total_len:].copy() for k, v in stitched.items()}
        stitched["first"][0] = True
        stitched["died"][0] = False
        stitched["attempt_idx"] = stitched["attempt_idx"] - stitched["attempt_idx"][0]
    elif L_raw < total_len:
        pad_n = total_len - L_raw
        padded = {}
        for k, v in stitched.items():
            fill = np.zeros((pad_n,) + v.shape[1:], dtype=v.dtype)
            if k == "pad" and fill.ndim >= 2:
                fill[..., 0] = still_cell
            elif k == "lid":
                fill[:] = -1
            elif k == "cut":
                fill[:] = True
            padded[k] = np.concatenate([fill, v], axis=0)
        padded["first"][:] = False
        padded["first"][pad_n] = True
        padded["died"][:pad_n + 1] = False
        stitched = padded
    return stitched


def extract_attempts_from_tape(
    tape,
    body: int,
    *,
    fields: Sequence[str] = ("tok", "pad", "mu", "sc", "ev", "lit", "ok", "fresh", "first", "cut", "lid"),
    min_len: int = 16,
    margin: int = 64,
) -> list[dict[str, np.ndarray]]:
    """Extract natural attempt trajectories for one body from a `Tape` (100% H1 pixel-sensed,
    splits purely on tape `lid` / `first` / `cut`, zero telemetry)."""
    lo = tape.oldest + margin
    hi = int(tape.ready()[body])
    if hi - lo < min_len:
        return []
    ts = np.arange(lo, hi)
    rows = ts % tape.c
    lid = np.asarray(tape.read("lid", rows, body))
    first = np.asarray(tape.read("first", rows, body))
    boundary = np.r_[True, (lid[1:] != lid[:-1]) | first[1:]]
    starts = np.flatnonzero(boundary)
    ends = np.r_[starts[1:], len(ts)]

    out = []
    for s, e in zip(starts, ends):
        if e - s < min_len:
            continue
        r_seg = rows[s:e]
        seg = {}
        for k in fields:
            if k == "tok":
                seg[k] = tape.frames(r_seg, body)
            else:
                seg[k] = np.asarray(tape.read(k, r_seg, body))
        out.append(seg)
    return out


class QuasimetricModule(nn.Module):
    """Unified drop-in module for `One-v6` / `One-v7` (`Net.quasimetric`).

    Bundles:
      - `reach`: `QuasimetricReachability` (vectorized multi-scale asymmetric IQE + `goal_progress`),
      - `goal_policy`: `GoalPolicyHead` (behavioral-policy-corrected multi-horizon goal steering),
      - `subgoal_proposer`: `SubgoalProposer` (H7-clean internal `p_goal(z_g | h, sc)` in frozen weights),
      - `attempt_ctx`: `AttemptContextEmbed` (RL^2 cross-attempt outcome + goal feedback),
      - `attempt_mem`: `CrossAttemptMemory` (H4 cross-attempt memory carry across deaths).
    """

    def __init__(
        self,
        d_model: int = 384,
        d_mem: int = 256,
        stick_n: int = CELLS,
        n_buttons: int = 9,
        n_events: int = 3,
        n_sc: int = 8,
        k_prop: int = 4,
        n_components: int = 64,
        dim_per_component: int = 4,
        gammas: Sequence[float] = DEFAULT_GAMMAS,
        use_frame_enc: bool = False,
        k_tok: int = 64,
        patch_drop: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.stick_n = stick_n
        self.n_buttons = n_buttons
        self.n_events = n_events
        self.n_sc = int(n_sc)
        self.k_prop = int(k_prop)

        self.reach = QuasimetricReachability(
            d_in=d_model,
            d_hid=d_model,
            n_components=n_components,
            dim_per_component=dim_per_component,
            gammas=gammas,
            use_frame_enc=use_frame_enc,
            k_tok=k_tok,
            patch_drop=patch_drop,
        )
        d_goal = self.reach.flat_dim
        self.goal_policy = GoalPolicyHead(
            d_state=d_model,
            d_goal=d_goal,
            d_hid=256,
            stick_n=stick_n,
            n_buttons=n_buttons,
        )
        self.subgoal_proposer = SubgoalProposer(
            d_state=d_model,
            n_sc=self.n_sc,
            n_scales=self.reach.n_scales,
            d_q=self.reach.d_q,
            k_prop=self.k_prop,
            d_hid=256,
            dropout=0.15,
        )
        self.attempt_ctx = AttemptContextEmbed(
            d_model=d_model,
            stick_n=stick_n,
            n_buttons=n_buttons,
            n_events=n_events,
            d_goal=d_goal,
        )
        self.attempt_mem = CrossAttemptMemory(
            d_model=d_model,
            d_mem=d_mem,
            n_events=n_events,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.reach.encode(x)

    def encode_tok(self, tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.reach.encode_tok(tok)

    def distance(self, u_s: torch.Tensor, u_g: torch.Tensor, return_scales: bool = False):
        return self.reach.distance(u_s, u_g, return_scales=return_scales)

    def goal_progress(
        self,
        u_now: torch.Tensor,
        u_next: torch.Tensor,
        u_g: torch.Tensor,
        *,
        normalize: bool = False,
    ) -> torch.Tensor:
        """Pure-nat quasimetric progress `d(u_now, u_g) - d(u_next, u_g)` for `GumbelPlanner` (< 0.1 ms)."""
        return self.reach.goal_progress(u_now, u_next, u_g, normalize=normalize)

    def goal_progress_from_h(
        self,
        h_now: torch.Tensor,
        h_next: torch.Tensor,
        u_g: torch.Tensor,
        *,
        normalize: bool = False,
    ) -> torch.Tensor:
        """Convenience wrapper for `GumbelPlanner` scoring rolled latent states `(h_0, h_k)` toward `u_g`."""
        return self.reach.goal_progress(self.reach.encode(h_now), self.reach.encode(h_next), u_g, normalize=normalize)

    def propose_subgoal(
        self,
        h: torch.Tensor,
        sc: torch.Tensor | None = None,
        *,
        u_now: torch.Tensor | None = None,
        sample: bool = False,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Propose internal subgoal `z_g` purely from frozen weights (H7-clean)."""
        un = self.reach.encode(h) if u_now is None else u_now
        return self.subgoal_proposer(h, sc, u_now=un, sample=sample, temperature=temperature, generator=generator)

    def resolve_goal(
        self,
        h: torch.Tensor,
        sc: torch.Tensor | None = None,
        *,
        u_now: torch.Tensor | None = None,
        external_goal: torch.Tensor | None = None,
        has_external: torch.Tensor | None = None,
        frozen: bool = False,
        sample: bool = False,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, str]:
        """Resolve active subgoal `z_g` with strict H7 enforcement.

        - When `frozen=True`: STRICTLY ignores any `external_goal` (zero external archive allowed
          at frozen exam time!) and returns `z_g` purely from internal `SubgoalProposer(h, sc)`.
        - When `frozen=False` and `external_goal is not None`: uses `external_goal` (e.g. from
          `FrontierMemory`) on bodies where `has_external` is True, falling back seamlessly to
          `SubgoalProposer` on bodies without an external goal.
        """
        if frozen:
            un = self.reach.encode(h) if u_now is None else u_now
            z_g, _, _ = self.subgoal_proposer.propose_rt(h, sc, u_now=un)
            return z_g, "internal_proposer"
        if external_goal is None:
            out = self.propose_subgoal(h, sc, u_now=u_now, sample=sample, temperature=temperature, generator=generator)
            return out["z_g"], "internal_proposer"
        ext = self.reach._as_multiscale(external_goal).to(device=h.device, dtype=h.dtype)
        if has_external is None:
            return ext, "external_frontier"
        mask = has_external.to(device=h.device, dtype=torch.bool)
        if bool(mask.all().item()):
            return ext, "external_frontier"
        z_int = self.propose_subgoal(h, sc, u_now=u_now, sample=sample, temperature=temperature, generator=generator)["z_g"].to(ext.dtype)
        m_exp = mask.view(*mask.shape, 1, 1)
        return torch.where(m_exp, ext, z_int), "hybrid_frontier_proposer"

    def goal_logits(
        self,
        h_s: torch.Tensor,
        u_s: torch.Tensor,
        u_g: torch.Tensor,
        *,
        pi_beta_probs: torch.Tensor | None = None,
        base_logits: torch.Tensor | None = None,
        tilt_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        return self.goal_policy(
            h_s, u_s, u_g,
            pi_beta_probs=pi_beta_probs,
            base_logits=base_logits,
            tilt_scale=tilt_scale,
        )

    def step_goal_rt(
        self,
        h: torch.Tensor,
        sc: torch.Tensor | None,
        base_logits: torch.Tensor,
        u_next: torch.Tensor | None = None,
        *,
        beta_g: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Ultra-fast H7-clean frozen RT subgoal steering path (`SubgoalProposer + GoalPolicyHead + goal_progress`).

        Returns `(z_g, stick_logits, btn_logits, psi_stick, prog)` where `prog` is `goal_progress(u_now, u_next, z_g)`
        if `u_next` is supplied, else `distance(u_now, z_g)` (`< 0.5 ms` bf16 for `N=24` bodies on GPU).
        """
        u_now = self.reach.encode(h)
        z_g, _, _ = self.subgoal_proposer.propose_rt(h, sc, u_now=u_now)
        gp = self.goal_policy(h, u_now, z_g, base_logits=base_logits, tilt_scale=beta_g)
        if u_next is not None:
            prog = self.reach.goal_progress(u_now, u_next, z_g)
        else:
            prog = self.reach.distance(u_now, z_g)
        return z_g, gp["stick_logits"], gp["btn_logits"], gp["psi_stick"], prog

    def step_rt(
        self,
        h: torch.Tensor,
        g_emb: torch.Tensor | None,
        base_logits: torch.Tensor,
        ev_prev: torch.Tensor,
        died_prev: torch.Tensor,
        u_prev: torch.Tensor,
        pad_prev: torch.Tensor,
        m: torch.Tensor,
        first: torch.Tensor,
        attempt_state: AttemptState | None = None,
        *,
        sc: torch.Tensor | None = None,
        frozen: bool = False,
        tilt_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, AttemptState]:
        """Unified single-tick real-time forward pass for `N` bodies (CUDA-Graph safe).

        Threads `attempt_state` (`attempt_idx`, `attempt_ev`) cleanly into both `attempt_ctx`
        and `attempt_mem.step`, preserving cross-attempt memory & event summaries across natural
        deaths (`died=True, first=False`) and hard-resetting only on `first=True` (H4).
        When `frozen=True` or `g_emb is None`, resolves `z_g` purely from internal `SubgoalProposer` (H7).
        """
        if attempt_state is None:
            attempt_state = AttemptState.zeros(h.shape[0], self.n_events, device=h.device)
        u_now = self.reach.encode(h)
        if frozen or g_emb is None:
            g_use, _, _ = self.subgoal_proposer.propose_rt(h, sc, u_now=u_now)
        else:
            g_use = g_emb
        f = self.attempt_mem.reset_mask(first, died_prev)
        d = died_prev.bool() & ~f
        att_idx_now = torch.where(f, torch.zeros_like(attempt_state.attempt_idx), attempt_state.attempt_idx + d.long())
        dist = self.reach.distance(u_now, g_use)
        gp = self.goal_policy(h, u_now, g_use, base_logits=base_logits, tilt_scale=tilt_scale)
        ctx = self.attempt_ctx(ev_prev, died_prev, u_prev, pad_prev, g_use, attempt_idx=att_idx_now, first=first)
        h_out, m_next, next_state = self.attempt_mem.step(h + ctx, m, first, died_prev, ev_prev, state=attempt_state)
        return dist, gp["stick_logits"], gp["btn_logits"], h_out, m_next, next_state


class QuasimetricRTGraph:
    """Zero-diff CUDA Graph runner for `QuasimetricModule.step_rt` at fixed RT batch size `N`.

    Safe on BOTH `cuda:0` AND non-zero GPUs (`cuda:1`, `cuda:2`, ...) via explicit
    `torch.cuda.device(self.device)` scoping during warmup, capture, and replay.
    Maintains static CUDA-Graph-safe `AttemptState` buffers (`attempt_idx`, `attempt_ev`) that
    accumulate across natural deaths and reset on `first=True`, matching stateful `step_rt` and
    `attempt_mem.unroll` to `< 1e-5` while running all submodules combined in `< 0.4 ms` bf16.
    """

    def __init__(
        self,
        module: QuasimetricModule,
        n_bodies: int,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        tilt_scale: float = 1.0,
        frozen: bool = False,
    ):
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("QuasimetricRTGraph requires a CUDA device")
        self.module = module.eval()
        self.n_bodies = n_bodies
        self.device = dev
        self.dtype = dtype
        self.tilt_scale = tilt_scale
        self.frozen = bool(frozen)

        with torch.cuda.device(dev):
            # Static input buffers copied into before replay
            self.h = torch.zeros(n_bodies, module.d_model, device=dev, dtype=torch.float32)
            self.sc = torch.zeros(n_bodies, module.n_sc, device=dev, dtype=torch.float32)
            self.g_emb = torch.zeros(n_bodies, module.reach.n_scales, module.reach.d_q, device=dev, dtype=torch.float32)
            self.base_logits = torch.zeros(n_bodies, module.stick_n + module.n_buttons + 1, device=dev, dtype=torch.float32)
            self.ev_prev = torch.zeros(n_bodies, module.n_events, device=dev, dtype=torch.float32)
            self.died_prev = torch.zeros(n_bodies, device=dev, dtype=torch.bool)
            self.u_prev = torch.zeros(n_bodies, device=dev, dtype=torch.float32)
            self.pad_prev = torch.zeros(n_bodies, 1 + module.n_buttons, device=dev, dtype=torch.uint8)
            self.m = torch.zeros(n_bodies, module.d_mem, device=dev, dtype=torch.float32)
            self.first = torch.zeros(n_bodies, device=dev, dtype=torch.bool)
            self.attempt_idx = torch.zeros(n_bodies, device=dev, dtype=torch.long)
            self.attempt_ev = torch.zeros(n_bodies, module.n_events, device=dev, dtype=torch.float32)
            self._in_state = AttemptState(attempt_idx=self.attempt_idx, attempt_ev=self.attempt_ev)

            use_amp = dtype in (torch.bfloat16, torch.float16)
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s), torch.no_grad(), torch.autocast("cuda", dtype, enabled=use_amp):
                for _ in range(3):
                    self.module.step_rt(
                        self.h, None if self.frozen else self.g_emb, self.base_logits, self.ev_prev, self.died_prev,
                        self.u_prev, self.pad_prev, self.m, self.first, attempt_state=self._in_state,
                        sc=self.sc if self.frozen else None, frozen=self.frozen, tilt_scale=tilt_scale,
                    )
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s), torch.no_grad(), torch.autocast("cuda", dtype, enabled=use_amp):
                self._outs = self.module.step_rt(
                    self.h, None if self.frozen else self.g_emb, self.base_logits, self.ev_prev, self.died_prev,
                    self.u_prev, self.pad_prev, self.m, self.first, attempt_state=self._in_state,
                    sc=self.sc if self.frozen else None, frozen=self.frozen, tilt_scale=tilt_scale,
                )
                # Persist updated AttemptState inside the graph so consecutive RT calls carry state seamlessly
                self.attempt_idx.copy_(self._outs[5].attempt_idx)
                self.attempt_ev.copy_(self._outs[5].attempt_ev)
            torch.cuda.synchronize(dev)
            # Ensure initial buffers start cleanly at zero after capture
            self.reset_state()

    @torch.no_grad()
    def reset_state(self) -> None:
        self.attempt_idx.zero_()
        self.attempt_ev.zero_()

    @torch.no_grad()
    def __call__(
        self,
        h: torch.Tensor,
        g_emb: torch.Tensor | None,
        base_logits: torch.Tensor,
        ev_prev: torch.Tensor,
        died_prev: torch.Tensor,
        u_prev: torch.Tensor,
        pad_prev: torch.Tensor,
        m: torch.Tensor,
        first: torch.Tensor,
        attempt_state: AttemptState | None = None,
        *,
        sc: torch.Tensor | None = None,
        clone: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, AttemptState]:
        with torch.cuda.device(self.device):
            self.h.copy_(h)
            if not self.frozen and g_emb is not None:
                self.g_emb.copy_(g_emb)
            if sc is not None:
                self.sc.copy_(sc)
            self.base_logits.copy_(base_logits)
            self.ev_prev.copy_(ev_prev)
            self.died_prev.copy_(died_prev)
            self.u_prev.copy_(u_prev)
            self.pad_prev.copy_(pad_prev)
            self.m.copy_(m)
            self.first.copy_(first)
            if attempt_state is not None:
                self.attempt_idx.copy_(attempt_state.attempt_idx)
                self.attempt_ev.copy_(attempt_state.attempt_ev)
            self.graph.replay()
            if not clone:
                return self._outs
            o = self._outs
            return (
                o[0].clone(),
                o[1].clone(),
                o[2].clone(),
                o[3].clone(),
                o[4].clone(),
                AttemptState(
                    attempt_idx=o[5].attempt_idx.clone(),
                    attempt_ev=o[5].attempt_ev.clone(),
                ),
            )


class FrozenGoalRTGraph:
    """Bit-exact CUDA Graph runner for H7-clean frozen `SubgoalProposer + GoalPolicyHead + goal_progress`.

    Safe on both `cuda:0` and non-zero GPUs (`cuda:1`, ...) and executes in `< 0.25 ms` bf16 for `N=24`.
    """

    def __init__(
        self,
        module: QuasimetricModule,
        n_bodies: int,
        n_candidates: int = 1,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        beta_g: float = 1.0,
    ):
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("FrozenGoalRTGraph requires a CUDA device")
        self.module = module.eval()
        self.n_bodies = int(n_bodies)
        self.n_candidates = int(n_candidates)
        self.device = dev
        self.dtype = dtype
        self.beta_g = float(beta_g)

        with torch.cuda.device(dev):
            self.h = torch.zeros(n_bodies, module.d_model, device=dev, dtype=torch.float32)
            self.sc = torch.zeros(n_bodies, module.n_sc, device=dev, dtype=torch.float32)
            self.base_logits = torch.zeros(n_bodies, module.stick_n + module.n_buttons + 1, device=dev, dtype=torch.float32)
            if self.n_candidates > 1:
                self.u_next = torch.zeros(n_bodies, self.n_candidates, module.reach.n_scales, module.reach.d_q, device=dev, dtype=torch.float32)
            else:
                self.u_next = torch.zeros(n_bodies, module.reach.n_scales, module.reach.d_q, device=dev, dtype=torch.float32)

            use_amp = dtype in (torch.bfloat16, torch.float16)
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s), torch.no_grad(), torch.autocast("cuda", dtype, enabled=use_amp):
                for _ in range(3):
                    self.module.step_goal_rt(self.h, self.sc, self.base_logits, self.u_next, beta_g=self.beta_g)
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s), torch.no_grad(), torch.autocast("cuda", dtype, enabled=use_amp):
                self._outs = self.module.step_goal_rt(self.h, self.sc, self.base_logits, self.u_next, beta_g=self.beta_g)
            torch.cuda.synchronize(dev)

    @torch.no_grad()
    def __call__(
        self,
        h: torch.Tensor,
        sc: torch.Tensor,
        base_logits: torch.Tensor,
        u_next: torch.Tensor,
        *,
        clone: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.cuda.device(self.device):
            self.h.copy_(h)
            self.sc.copy_(sc)
            self.base_logits.copy_(base_logits)
            self.u_next.copy_(u_next)
            self.graph.replay()
            if not clone:
                return self._outs
            o = self._outs
            return (o[0].clone(), o[1].clone(), o[2].clone(), o[3].clone(), o[4].clone())
