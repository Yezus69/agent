import math

import torch
import torch.nn.functional as F_
from torch import nn

from couch.student.blocks import Block, CrossAttn, RMSNorm, cast, rms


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
        self.blocks = nn.ModuleList([nn.ModuleList([CrossAttn(d, heads), Block(d, heads)]) for _ in range(blocks)])
        self.pool_n, self.pool_q = RMSNorm(d), nn.Parameter(torch.randn(d) * 0.02)
        self.out = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), RMSNorm(2 * d))
        self.register_buffer(
            "tgt_type", torch.tensor([2] * (S_tgt // 2) + [3] * (S_tgt - S_tgt // 2)), persistent=False
        )

    def forward(self, F, c, hud_feat, hud_mask, tgt_feat, tfeats, tgt_mask):
        F, c, hud_feat, tgt_feat, tfeats = cast(self.patch.weight, F, c, hud_feat, tgt_feat, tfeats)
        B = F.shape[0]
        tp = self.patch(F)
        dt = tp.dtype
        pos = (self.row[:, None] + self.col[None]).view(-1, self.d).to(dt)
        typ, elem, slot = (e.weight.to(dt) for e in (self.typ, self.elem, self.slot))
        tc = self.cls(c)[:, None] + typ[0]
        th = self.hud(hud_feat) + typ[1] + elem
        tt = self.tgt(torch.cat([tgt_feat, tfeats], -1)) + typ[self.tgt_type] + slot
        tokens = rms(torch.cat([tp + pos, tc, th, tt], 1), (self.d,))
        ones = torch.ones(B, tp.shape[1] + 1, dtype=torch.bool, device=F.device)
        mask = torch.cat([ones, hud_mask.bool(), tgt_mask.bool()], 1)
        Q = self.queries.expand(B, -1, -1).to(dt)
        for ca, blk in self.blocks:
            Q = blk(ca(Q, tokens, mask, normed=True))
        wts = F_.softmax(self.pool_n(Q) @ self.pool_q / math.sqrt(self.d), 1)
        return self.out((wts[..., None] * Q).sum(1))
