"""Resolution-agnostic 3D spatial geometry tokenizer for One-v6 (H1/H5/H6).

Drop-in contract for ``couch/agent/one.py`` (``Net`` integration in ~20 lines):

1. Replace ``self.enc = nn.Sequential(...)`` with:
       self.spatial_enc = SpatialTokenizer(k_in=K, d_out=d, num_slots=16, d_tok=128)
       self.spatial_dec = SpatialPatchDecoder(k_out=K, d_tok=128, d_summary=d)
       self.spatial_pi = SpatialReadout(d_query=d, d_tok=128, zero_init=True)
       self.spatial_v = SpatialReadout(d_query=d, d_tok=128, zero_init=True)

2. In ``Net.encode(x, prev=None, first=None)``:
       out = self.spatial_enc(x, prev=prev, first=first)
       return out.summary            # [B, T, d], exact drop-in for Net.embed
   Or retain full spatial tokens for downstream cross-attention:
       out = self.spatial_enc(x, prev=prev, first=first)
       # out.summary: [B, T, d]        (RMSNorm fused summary for temporal trunk)
       # out.tokens:  [B, T, M, d_tok] (RMSNorm entity/layout tokens)
       # out.coords:  [B, T, M, 2]     (spatial-softmax expected (u, v) in [-1, 1])
       # out.spread:  [B, T, M, 2]     (spatial-softmax (sigma_u, sigma_v))
       # out.attn:    [B, T, M, H*W]   (mean spatial attention over patch grid)

3. In ``Net.act`` / ``Net.value`` / ``Net.roll_in`` (optional spatial readout):
       if spatial_tokens is not None:
           h = h + self.spatial_pi(h, spatial_tokens, spatial_coords)

4. In learner step (pure-nats self-supervised auxiliary loss, zero telemetry):
       l_sp, st_sp = spatial_loss(net.spatial_enc, net.spatial_dec,
                                  bt["tok"][:, P:], bt["first"][:, P:], bt["lit"][:, P:])
"""

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialOutput(NamedTuple):
    summary: torch.Tensor
    tokens: torch.Tensor
    coords: torch.Tensor
    spread: torch.Tensor
    attn: torch.Tensor


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.d, self.eps = d, eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.d,), self.weight, self.eps)
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def decode_tok(x: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    if x.is_floating_point():
        return x if dtype is None else x.to(dtype)
    if x.dtype == torch.int8:
        dt = torch.float32 if dtype is None else dtype
        return x.to(dt) * (1.0 / 32.0)
    y = (x.float() * (1.0 / 32.0)).clamp(-4.0, 4.0)
    return y if dtype is None else y.to(dtype)


def make_grid_coords(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    u = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
    v = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu, vv], dim=-1).to(dtype)


def sinusoidal_2d(coords: torch.Tensor, num_bands: int = 6) -> torch.Tensor:
    exps = torch.linspace(0.0, 3.0, num_bands, device=coords.device, dtype=torch.float32)
    freqs = math.pi * (2.0 ** exps)
    c = coords.float()
    u = c[..., 0:1] * freqs
    v = c[..., 1:2] * freqs
    return torch.cat([c, u.sin(), u.cos(), v.sin(), v.cos()], dim=-1).to(coords.dtype)


def _init_anchors(num_slots: int) -> torch.Tensor:
    cols = max(1, int(math.ceil(math.sqrt(num_slots))))
    rows = max(1, int(math.ceil(num_slots / cols)))
    u = torch.linspace(-0.75, 0.75, cols)
    v = torch.linspace(-0.75, 0.75, rows)
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu.reshape(-1), vv.reshape(-1)], dim=-1)[:num_slots].clone()


def effective_rank(x: torch.Tensor, squared: bool = False) -> float:
    xf = x.detach().float().reshape(-1, x.shape[-1])
    if xf.shape[0] < 2:
        return 1.0
    xc = xf - xf.mean(0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    spec = s.square() if squared else s
    total = spec.sum()
    if float(total) <= 1e-12:
        return 0.0
    p = (spec / total).clamp(min=1e-12)
    return float(torch.exp(-(p * p.log()).sum()))


def iso_nats(z: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """Exact Gaussian KL divergence (nats/dim) from isotropic covariance N(0, I).

    Uses the dual Gram matrix when batch size N < D so small batches incur zero
    artificial rank-deficiency floor.
    """
    zf = z.float().reshape(-1, z.shape[-1])
    n, d = zf.shape
    if n < 2:
        return z.sum() * 0.0
    zc = zf - zf.mean(0, keepdim=True)
    var = zc.square().mean().clamp(min=1e-6)
    zn = zc / var.sqrt()
    if n >= d:
        mat = (zn.T @ zn) / n
        m = d
    else:
        mat = (zn @ zn.T) / d
        m = n
    reg = (1.0 - eps) * mat + eps * torch.eye(m, device=z.device, dtype=torch.float32)
    _, logdet = torch.linalg.slogdet(reg)
    return (-0.5 * logdet / m).clamp(min=0.0)


class SpatialTokenizer(nn.Module):
    def __init__(
        self,
        k_in: int = 64,
        d_out: int = 384,
        num_slots: int = 16,
        d_tok: int = 128,
        n_heads: int = 4,
        num_bands: int = 6,
        slot_self_attn: bool = False,
        dt_gain: float = 2.0,
    ):
        super().__init__()
        assert d_tok % n_heads == 0, "d_tok must be divisible by n_heads"
        self.k_in = k_in
        self.d_out = d_out
        self.num_slots = num_slots
        self.d_tok = d_tok
        self.n_heads = n_heads
        self.d_head = d_tok // n_heads
        self.num_bands = num_bands
        self.d_pos = 2 + 4 * num_bands
        self.slot_self_attn = slot_self_attn
        self.dt_gain = dt_gain
        self._grid_cache: dict = {}

        self.patch_proj = nn.Linear(2 * k_in, d_tok, bias=False)
        self.dw_conv = nn.Conv2d(d_tok, d_tok, 3, padding=1, groups=d_tok)
        self.pos_proj = nn.Linear(self.d_pos, d_tok, bias=False)
        self.kv_norm = RMSNorm(d_tok)
        self.kv_proj = nn.Linear(d_tok, 2 * d_tok, bias=False)

        self.q_proj = nn.Linear(d_tok, d_tok, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.slot_q = nn.Parameter(torch.empty(num_slots, d_tok))
        self._init_slots()

        self.slot_mlp = nn.Sequential(
            nn.Linear(d_tok + 4, 2 * d_tok),
            nn.GELU(),
            nn.Linear(2 * d_tok, d_tok),
        )

        if slot_self_attn:
            self.slot_sa_norm = RMSNorm(d_tok)
            self.slot_qkv = nn.Linear(d_tok, 3 * d_tok, bias=False)
            self.slot_q_norm = RMSNorm(self.d_head)
            self.slot_k_norm = RMSNorm(self.d_head)
            self.slot_o = nn.Linear(d_tok, d_tok, bias=False)
            nn.init.zeros_(self.slot_o.weight)

        self.tok_norm = RMSNorm(d_tok)
        self.out_proj = nn.Linear(num_slots * (d_tok + 4), d_out, bias=False)
        self.out_norm = RMSNorm(d_out)

    def _init_slots(self):
        anchors = _init_anchors(self.num_slots)
        with torch.no_grad():
            pe = sinusoidal_2d(anchors, self.num_bands)
            q_init = self.pos_proj(pe)
            orth = torch.empty_like(q_init)
            nn.init.orthogonal_(orth)
            self.slot_q.copy_(0.5 * q_init + 0.25 * orth)

    def _get_grid(self, h: int, w: int, device: torch.device, dtype: torch.dtype):
        key = (h, w, device, dtype)
        hit = self._grid_cache.get(key)
        if hit is None:
            c = make_grid_coords(h, w, device, dtype).reshape(1, h * w, 2)
            c4 = torch.cat([c, c * c], dim=-1)
            pe = sinusoidal_2d(c, self.num_bands)
            hit = (c4, pe)
            if len(self._grid_cache) > 16:
                self._grid_cache.clear()
            self._grid_cache[key] = hit
        return hit

    def _prep_temporal(self, x: torch.Tensor, prev: torch.Tensor | None, first: torch.Tensor | None, dtype: torch.dtype):
        has_time = x.ndim == 5
        t = decode_tok(x, dtype)
        if not has_time:
            t = t.unsqueeze(1)
            if prev is not None and prev.ndim == 4:
                prev = prev.unsqueeze(1)
            if first is not None and first.ndim == 1:
                first = first.unsqueeze(1)
        B, T, H, W, _ = t.shape
        if prev is not None:
            p = decode_tok(prev, dtype)
            if p.shape[1] == T:
                dt = t - p
            elif p.shape[1] == 1 and T > 1:
                dt = torch.cat([t[:, :1] - p, t[:, 1:] - t[:, :-1]], dim=1)
            else:
                raise ValueError(f"prev time dim {p.shape[1]} incompatible with x time dim {T}")
        elif T > 1:
            dt = F.pad(t[:, 1:] - t[:, :-1], (0, 0, 0, 0, 0, 0, 1, 0))
        else:
            dt = torch.zeros_like(t)
        if first is not None:
            dt = dt * (~first.to(dtype=torch.bool, device=t.device))[..., None, None, None]
        return t, dt, has_time, B, T, H, W

    def forward(
        self,
        x: torch.Tensor,
        prev: torch.Tensor | None = None,
        first: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        patch_mask: torch.Tensor | None = None,
    ) -> SpatialOutput:
        target_dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else self.patch_proj.weight.dtype
        t, dt, has_time, B, T, H, W = self._prep_temporal(x, prev, first, target_dtype)
        N, S, M = B * T, H * W, self.num_slots

        raw = torch.cat([t, dt * self.dt_gain], dim=-1).reshape(N, H, W, 2 * self.k_in)
        pm = None
        if patch_mask is not None:
            pm = patch_mask.reshape(N, S).to(device=x.device, dtype=torch.bool)
            raw = raw.masked_fill(pm.view(N, H, W, 1), 0.0)
        xp = self.patch_proj(raw)
        xp = (xp + self.dw_conv(F.gelu(xp).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)).reshape(N, S, self.d_tok)

        if coords is None:
            c4, pe = self._get_grid(H, W, x.device, xp.dtype)
        else:
            c = coords.to(device=x.device, dtype=xp.dtype)
            if c.ndim == 3 and c.shape[:2] == (H, W):
                c = c.reshape(1, S, 2)
            elif c.ndim == 2 and c.shape == (S, 2):
                c = c.unsqueeze(0)
            elif c.ndim >= 4:
                c = c.reshape(N, S, 2)
            c4 = torch.cat([c, c * c], dim=-1)
            pe = sinusoidal_2d(c, self.num_bands)

        kv_in = self.kv_norm(xp + self.pos_proj(pe))
        k, v = self.kv_proj(kv_in).chunk(2, dim=-1)
        k = self.k_norm(k.view(N, S, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(N, S, self.n_heads, self.d_head).transpose(1, 2)

        q = self.q_norm(self.q_proj(self.slot_q).view(1, M, self.n_heads, self.d_head).transpose(1, 2))
        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)

        if pm is not None:
            logits = logits.masked_fill(pm[:, None, None, :], -1e4)

        attn = logits.softmax(dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(N, M, self.d_tok)

        p_slot = attn.mean(dim=1)
        moments = torch.matmul(p_slot, c4)
        mu_uv, m2_uv = moments[..., :2], moments[..., 2:]
        var_uv = (m2_uv - mu_uv * mu_uv).clamp(min=1e-4).sqrt()
        geom = torch.cat([mu_uv, var_uv], dim=-1)

        tok = ctx + self.slot_mlp(torch.cat([ctx, geom], dim=-1))

        if self.slot_self_attn:
            sq, sk, sv = self.slot_qkv(self.slot_sa_norm(tok)).chunk(3, dim=-1)
            sq = self.slot_q_norm(sq.view(N, M, self.n_heads, self.d_head).transpose(1, 2))
            sk = self.slot_k_norm(sk.view(N, M, self.n_heads, self.d_head).transpose(1, 2))
            sv = sv.view(N, M, self.n_heads, self.d_head).transpose(1, 2)
            sa = F.scaled_dot_product_attention(sq, sk, sv).transpose(1, 2).reshape(N, M, self.d_tok)
            tok = tok + self.slot_o(sa)

        tokens = self.tok_norm(tok)
        sum_in = torch.cat([tokens.reshape(N, M * self.d_tok), geom.reshape(N, M * 4)], dim=-1)
        summary = self.out_norm(self.out_proj(sum_in))

        if has_time:
            return SpatialOutput(
                summary=summary.view(B, T, self.d_out),
                tokens=tokens.view(B, T, M, self.d_tok),
                coords=mu_uv.view(B, T, M, 2),
                spread=var_uv.view(B, T, M, 2),
                attn=p_slot.view(B, T, M, S),
            )
        return SpatialOutput(
            summary=summary.view(B, self.d_out),
            tokens=tokens.view(B, M, self.d_tok),
            coords=mu_uv.view(B, M, 2),
            spread=var_uv.view(B, M, 2),
            attn=p_slot.view(B, M, S),
        )

    def tokenize(self, x, prev=None, first=None, coords=None, patch_mask=None) -> SpatialOutput:
        return self.forward(x, prev=prev, first=first, coords=coords, patch_mask=patch_mask)

    def encode(self, x, prev=None, first=None) -> torch.Tensor:
        return self.forward(x, prev=prev, first=first).summary


class SpatialReadout(nn.Module):
    """Cross-attention readout from any query vector (brain, policy, critic, roll) over M spatial tokens."""

    def __init__(self, d_query: int, d_tok: int = 128, n_heads: int = 4, d_out: int | None = None, zero_init: bool = True):
        super().__init__()
        assert d_tok % n_heads == 0
        self.d_tok, self.n_heads, self.d_head = d_tok, n_heads, d_tok // n_heads
        self.d_out = d_query if d_out is None else d_out
        self.q_in_norm = RMSNorm(d_query)
        self.kv_in_norm = RMSNorm(d_tok)
        self.q_proj = nn.Linear(d_query, d_tok, bias=False)
        self.kv_proj = nn.Linear(d_tok, 2 * d_tok, bias=False)
        self.coord_proj = nn.Linear(2, d_tok, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_tok, self.d_out)
        if zero_init:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, coords: torch.Tensor | None = None) -> torch.Tensor:
        lead = query.shape[:-1]
        N = math.prod(lead)
        M = tokens.shape[-2]
        q_f = query.reshape(N, query.shape[-1])
        t_f = tokens.reshape(N, M, self.d_tok).to(q_f.dtype)
        kv_in = self.kv_in_norm(t_f)
        if coords is not None:
            kv_in = kv_in + self.coord_proj(coords.reshape(N, M, 2).to(q_f.dtype))
        q = self.q_norm(self.q_proj(self.q_in_norm(q_f)).view(N, 1, self.n_heads, self.d_head).transpose(1, 2))
        k, v = self.kv_proj(kv_in).chunk(2, dim=-1)
        k = self.k_norm(k.view(N, M, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(N, M, self.n_heads, self.d_head).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(N, self.d_tok)
        return self.out_proj(ctx).view(*lead, self.d_out)


class SpatialPatchDecoder(nn.Module):
    """Resolution-agnostic coordinate-queried decoder from M spatial tokens + fused summary."""

    def __init__(
        self,
        k_out: int = 64,
        d_tok: int = 128,
        d_dec: int = 128,
        d_summary: int = 384,
        n_heads: int = 4,
        num_bands: int = 6,
        summary_grid: tuple[int, int] = (4, 5),
    ):
        super().__init__()
        assert d_dec % n_heads == 0
        self.k_out, self.d_tok, self.d_dec = k_out, d_tok, d_dec
        self.n_heads, self.d_head, self.num_bands = n_heads, d_dec // n_heads, num_bands
        self.summary_grid = summary_grid
        d_pos = 2 + 4 * num_bands
        self.q_proj = nn.Linear(d_pos, d_dec, bias=False)
        self.kv_norm = RMSNorm(d_tok)
        self.kv_proj = nn.Linear(d_tok, 2 * d_dec, bias=False)
        self.slot_pos = nn.Linear(d_pos, d_dec, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.rel_bias = nn.Linear(3, n_heads)
        self.ffn_norm = RMSNorm(d_dec)
        self.ffn = nn.Sequential(nn.Linear(d_dec, 2 * d_dec), nn.GELU(), nn.Linear(2 * d_dec, d_dec))
        self.head_cur = nn.Linear(d_dec, k_out)
        self.head_dt = nn.Linear(d_dec, k_out)
        self.head_next = nn.Linear(d_dec, k_out)

        sg = summary_grid[0] * summary_grid[1]
        self.sum_head = nn.Sequential(
            nn.Linear(d_summary, 512),
            nn.GELU(),
            nn.Linear(512, sg * 3 * k_out),
        )

    def decode_summary(self, summary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = summary.shape[:-1]
        gh, gw = self.summary_grid
        y = self.sum_head(summary).view(*lead, gh, gw, 3, self.k_out)
        return y[..., 0, :], y[..., 1, :], y[..., 2, :]

    def forward(
        self,
        tokens: torch.Tensor,
        slot_coords: torch.Tensor,
        hw: tuple[int, int] | None = None,
        query_coords: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = tokens.shape[:-2]
        N = math.prod(lead)
        M = tokens.shape[-2]
        t_f = tokens.reshape(N, M, self.d_tok)
        sc_f = slot_coords.reshape(N, M, 2).to(t_f.dtype)
        if query_coords is None:
            assert hw is not None, "Provide hw or query_coords"
            qc = make_grid_coords(hw[0], hw[1], t_f.device, t_f.dtype).reshape(1, hw[0] * hw[1], 2)
        else:
            qc = query_coords.to(device=t_f.device, dtype=t_f.dtype)
            if qc.ndim == 2:
                qc = qc.unsqueeze(0)
            elif qc.ndim > 3:
                qc = qc.reshape(N, -1, 2)
        S = qc.shape[1]

        q_pe = sinusoidal_2d(qc, self.num_bands)
        s_pe = sinusoidal_2d(sc_f, self.num_bands)
        q = self.q_norm(self.q_proj(q_pe).view(qc.shape[0], S, self.n_heads, self.d_head).transpose(1, 2))
        k, v = self.kv_proj(self.kv_norm(t_f)).chunk(2, dim=-1)
        k = self.k_norm((k + self.slot_pos(s_pe)).view(N, M, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(N, M, self.n_heads, self.d_head).transpose(1, 2)

        rel = qc[:, :, None, :] - sc_f[:, None, :, :]
        dist = rel.square().sum(-1, keepdim=True)
        rel_b = self.rel_bias(torch.cat([rel, dist], dim=-1)).permute(0, 3, 1, 2)

        attn = (torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + rel_b).softmax(dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(N, S, self.d_dec)
        y = y + self.ffn(self.ffn_norm(y))

        cur = self.head_cur(y).view(*lead, S, self.k_out)
        dt = self.head_dt(y).view(*lead, S, self.k_out)
        nxt = self.head_next(y).view(*lead, S, self.k_out)
        if hw is not None and query_coords is None:
            cur = cur.view(*lead, hw[0], hw[1], self.k_out)
            dt = dt.view(*lead, hw[0], hw[1], self.k_out)
            nxt = nxt.view(*lead, hw[0], hw[1], self.k_out)
        return cur, dt, nxt


def _pool_grid(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    lead = x.shape[:-3]
    H, W, K = x.shape[-3:]
    y = F.adaptive_avg_pool2d(x.reshape(-1, H, W, K).permute(0, 3, 1, 2), hw)
    return y.permute(0, 2, 3, 1).reshape(*lead, hw[0], hw[1], K)


def spatial_loss(
    tokenizer: SpatialTokenizer,
    decoder: SpatialPatchDecoder,
    x: torch.Tensor,
    first: torch.Tensor | None = None,
    lit: torch.Tensor | None = None,
    mask_ratio: float = 0.25,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure-nats, scale-invariant self-supervised spatial preservation objective (zero telemetry, H1/H6)."""
    assert x.ndim == 5 and x.shape[1] >= 2, "x must have shape [B, T>=2, H, W, K]"
    B, T, H, W, K = x.shape
    S, M = H * W, tokenizer.num_slots
    t_all = decode_tok(x)
    cur_t = t_all[:, :-1]
    prev_t = F.pad(t_all[:, :-2], (0, 0, 0, 0, 0, 0, 1, 0)) if T > 2 else cur_t
    dt_cur = cur_t - prev_t
    dt_next = t_all[:, 1:] - cur_t
    first_cur = first[:, :-1].to(device=x.device, dtype=torch.bool) if first is not None else torch.zeros(B, T - 1, device=x.device, dtype=torch.bool)
    first_nxt = first[:, 1:].to(device=x.device, dtype=torch.bool) if first is not None else torch.zeros(B, T - 1, device=x.device, dtype=torch.bool)
    if T == 2:
        first_cur = torch.ones_like(first_cur)
    else:
        first_cur = first_cur.clone()
        first_cur[:, 0] = True
    dt_cur = dt_cur * (~first_cur)[..., None, None, None]

    valid = torch.ones(B, T - 1, device=x.device, dtype=torch.bool)
    if lit is not None:
        valid = valid & lit[:, :-1].to(device=x.device, dtype=torch.bool)
    valid_dt = valid & ~first_cur
    valid_nxt = valid & ~first_nxt & (lit[:, 1:].to(device=x.device, dtype=torch.bool) if lit is not None else True)

    N = B * (T - 1)
    n_mask = int(round(S * mask_ratio))
    if 0 < n_mask < S:
        scores = torch.rand(N, S, device=x.device, generator=gen)
        patch_mask = scores.argsort(dim=-1) < n_mask
    else:
        patch_mask = None

    out = tokenizer(cur_t, prev=prev_t, first=first_cur, patch_mask=patch_mask)
    pred_cur, pred_dt, pred_nxt = decoder(out.tokens, out.coords, hw=(H, W))
    s_cur, s_dt, s_nxt = decoder.decode_summary(out.summary)

    def _gauss_nats(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not mask.any():
            return pred.sum() * 0.0
        p = pred.float()[mask]
        y = tgt.float()[mask]
        var = y.var().clamp(min=1e-4)
        return 0.5 * (p - y).square().mean() / var

    l_cur = _gauss_nats(pred_cur, cur_t, valid)
    l_dt = _gauss_nats(pred_dt, dt_cur, valid_dt)
    l_nxt = _gauss_nats(pred_nxt, dt_next, valid_nxt)

    sg = decoder.summary_grid
    l_scur = _gauss_nats(s_cur, _pool_grid(cur_t, sg), valid)
    l_sdt = _gauss_nats(s_dt, _pool_grid(dt_cur, sg), valid_dt)
    l_snxt = _gauss_nats(s_nxt, _pool_grid(dt_next, sg), valid_nxt)

    with torch.autocast(x.device.type, enabled=False):
        v_flat = valid.reshape(N)
        if v_flat.any():
            p_att = out.attn.float().reshape(N, M, S)[v_flat]
            bar_p = p_att.mean(dim=1)
            h_bar = -(bar_p * bar_p.clamp(min=1e-8).log()).sum(-1).mean()
            h_slot = -(p_att * p_att.clamp(min=1e-8).log()).sum(-1).mean()
            mi = (h_bar - h_slot).clamp(min=0.0)
            s_vis = max(2, S - n_mask)
            l_spec = ((math.log(M) - mi) / max(math.log(M), 1e-6)).clamp(min=0.0)
            l_cov = ((math.log(s_vis) - h_bar) / max(math.log(s_vis), 1e-6)).clamp(min=0.0)
            l_compact = out.spread.float().reshape(N, M, 2)[v_flat].square().mean()

            tok_v = out.tokens.float().reshape(N, M, tokenizer.d_tok)[v_flat]
            sum_v = out.summary.float().reshape(N, tokenizer.d_out)[v_flat]
            l_iso_tok = iso_nats(tok_v.reshape(-1, tokenizer.d_tok))
            l_iso_sum = iso_nats(sum_v)
            # Within-frame slot diversity (decorrelate distinct slots so they don't repeat one global vector)
            tn = F.normalize(tok_v, dim=-1)
            sim = torch.bmm(tn, tn.transpose(1, 2))
            off_m = ~torch.eye(M, device=x.device, dtype=torch.bool).unsqueeze(0)
            l_slot_div = sim.masked_select(off_m).square().mean()
        else:
            z0 = l_cur * 0.0
            mi = l_spec = l_cov = l_compact = l_iso_tok = l_iso_sum = l_slot_div = z0

    loss = (
        l_cur + l_dt + l_nxt
        + 1.0 * (l_scur + l_sdt + l_snxt)
        + 0.10 * (l_spec + l_cov)
        + 0.25 * l_compact
        + 0.20 * l_slot_div
        + 0.08 * l_iso_tok
        + 0.03 * l_iso_sum
    )

    with torch.no_grad():
        st = {
            "loss": float(loss),
            "l_cur": float(l_cur),
            "l_dt": float(l_dt),
            "l_nxt": float(l_nxt),
            "l_scur": float(l_scur),
            "l_sdt": float(l_sdt),
            "l_spec": float(l_spec),
            "l_cov": float(l_cov),
            "l_compact": float(l_compact),
            "l_slot_div": float(l_slot_div),
            "l_iso_tok": float(l_iso_tok),
            "l_iso_sum": float(l_iso_sum),
            "slot_mi_frac": float(mi / max(math.log(M), 1e-6)),
        }
    return loss, st
