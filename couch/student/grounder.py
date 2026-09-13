import torch
from torch import nn

from couch.student.blocks import CrossAttn, SwiGLU, cast, rms


class Grounder(nn.Module):
    def __init__(self, P, R, C, d=256, blocks=2, heads=8):
        super().__init__()
        self.key = nn.Linear(128, d)
        self.row = nn.Parameter(torch.randn(R, 1, d) * 0.02)
        self.col = nn.Parameter(torch.randn(1, C, d) * 0.02)
        self.query = nn.Linear(256 + 8, d)
        self.blocks = nn.ModuleList(
            nn.ModuleList([CrossAttn(d, heads, bias=False), SwiGLU(d, bias=False)]) for _ in range(blocks)
        )
        self.vis = nn.Linear(d, 1)

    def forward(self, F, e_g, type_onehot):
        keys = self.key(*cast(self.key.weight, F))
        keys = keys + (self.row + self.col).flatten(0, 1).to(keys.dtype)
        nk = rms(keys, keys.shape[-1:])
        q = self.query(torch.cat([e_g, type_onehot], -1))[:, None]
        for ca, ff in self.blocks:
            q = ff(ca(q, nk, normed=True))
        q = q[:, 0]
        return (keys * q[:, None]).sum(-1), self.vis(q).squeeze(-1)
