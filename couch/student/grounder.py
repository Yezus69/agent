import torch
from torch import nn

from couch.student.planner import Attn, SwiGLU


class CrossBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.nq, self.nk, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn, self.mlp = Attn(d, heads), SwiGLU(d)

    def forward(self, q, keys):
        q = q + self.attn(self.nq(q), self.nk(keys))
        return q + self.mlp(self.n2(q))


class Grounder(nn.Module):
    def __init__(self, P, R, C, d=256, blocks=2, heads=8):
        super().__init__()
        self.key = nn.Linear(128, d)
        self.row = nn.Parameter(torch.randn(R, 1, d) * 0.02)
        self.col = nn.Parameter(torch.randn(1, C, d) * 0.02)
        self.query = nn.Linear(256 + 8, d)
        self.blocks = nn.ModuleList(CrossBlock(d, heads) for _ in range(blocks))
        self.vis = nn.Linear(d, 1)

    def forward(self, F, e_g, type_onehot):
        keys = self.key(F) + (self.row + self.col).flatten(0, 1)
        q = self.query(torch.cat([e_g, type_onehot], -1))[:, None]
        for blk in self.blocks:
            q = blk(q, keys)
        q = q[:, 0]
        return (keys * q[:, None]).sum(-1), self.vis(q).squeeze(-1)
