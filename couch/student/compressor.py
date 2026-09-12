import math

import torch
import torch.nn.functional as F_
from torch import nn


def attn(q, k, v, heads, mask=None):
    B, Nq, d = q.shape
    q, k, v = (x.view(B, x.shape[1], heads, -1).transpose(1, 2) for x in (q, k, v))
    if mask is not None:
        mask = mask[:, None, None, :]
    return F_.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, Nq, d)


class CrossAttn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.nq, self.nkv = nn.RMSNorm(d), nn.RMSNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, x, ctx, mask=None):
        k, v = self.kv(self.nkv(ctx)).chunk(2, -1)
        return x + self.o(attn(self.q(self.nq(x)), k, v, self.heads, mask))


class SwiGLU(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n, self.w12, self.w3 = nn.RMSNorm(d), nn.Linear(d, 6 * d), nn.Linear(3 * d, d)
        nn.init.zeros_(self.w3.weight)
        nn.init.zeros_(self.w3.bias)

    def forward(self, x):
        a, b = self.w12(self.n(x)).chunk(2, -1)
        return x + self.w3(F_.silu(a) * b)


class Compressor(nn.Module):
    def __init__(self, P, R, C, d=512, n_q=16, blocks=2, heads=8, S_hud=8, S_tgt=6):
        super().__init__()
        assert P == R * C
        self.d = d
        self.patch, self.cls, self.hud, self.tgt = (
            nn.Linear(128, d),
            nn.Linear(192, d),
            nn.Linear(128, d),
            nn.Linear(136, d),
        )
        self.row, self.col = nn.Parameter(torch.randn(R, d) * 0.02), nn.Parameter(torch.randn(C, d) * 0.02)
        self.typ, self.elem, self.slot = nn.Embedding(4, d), nn.Embedding(S_hud, d), nn.Embedding(S_tgt, d)
        self.queries = nn.Parameter(torch.randn(n_q, d) * 0.02)
        self.blocks = nn.ModuleList(
            [nn.ModuleList([CrossAttn(d, heads), CrossAttn(d, heads), SwiGLU(d)]) for _ in range(blocks)]
        )
        self.pool_n, self.pool_q = nn.RMSNorm(d), nn.Parameter(torch.randn(d) * 0.02)
        self.out = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.RMSNorm(2 * d))
        self.register_buffer(
            "tgt_type", torch.tensor([2] * (S_tgt // 2) + [3] * (S_tgt - S_tgt // 2)), persistent=False
        )

    def forward(self, F, c, hud_feat, hud_mask, tgt_feat, tfeats, tgt_mask):
        w = self.patch.weight
        F, c, hud_feat, tgt_feat, tfeats = (x.to(w.dtype) for x in (F, c, hud_feat, tgt_feat, tfeats))
        B = F.shape[0]
        pos = (self.row[:, None] + self.col[None]).view(-1, self.d)
        tp = self.patch(F) + pos
        tc = self.cls(c)[:, None] + self.typ.weight[0]
        th = self.hud(hud_feat) + self.typ.weight[1] + self.elem.weight
        tt = self.tgt(torch.cat([tgt_feat, tfeats], -1)) + self.typ(self.tgt_type) + self.slot.weight
        tokens = torch.cat([tp, tc, th, tt], 1)
        ones = torch.ones(B, tp.shape[1] + 1, dtype=torch.bool, device=F.device)
        mask = torch.cat([ones, hud_mask.bool(), tgt_mask.bool()], 1)
        Q = self.queries.expand(B, -1, -1)
        for ca, sa, ff in self.blocks:
            Q = ca(Q, tokens, mask)
            Q = ff(sa(Q, Q))
        wts = F_.softmax(self.pool_n(Q) @ self.pool_q / math.sqrt(self.d), 1)
        return Q, self.out((wts[..., None] * Q).sum(1))
