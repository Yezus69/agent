import torch
from torch import nn

from couch.student.blocks import Block, ckpt


def attn_bias(adj, nmask, heads, biased_heads):
    B, K, _ = adj.shape
    bias = torch.zeros(B, heads, K + 3, K + 3, device=adj.device)
    bias[:, :, :, 3:] = torch.where(nmask.bool()[:, None, None, :], 0.0, -1e4)
    bias[:, :biased_heads, 3:, 3:] += torch.where(adj.bool()[:, None], 0.0, -1e4)
    return bias


class Planner(nn.Module):
    def __init__(self, d=512, layers=2, heads=8, biased_heads=4):
        super().__init__()
        self.heads, self.biased_heads = heads, biased_heads
        self.u = nn.Linear(5632, d)
        self.desc = nn.Linear(256, d)
        self.text = nn.Linear(256, d)
        self.node = nn.Linear(262, d)
        self.temb = nn.Parameter(torch.randn(4, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads, bias=False) for _ in range(layers))
        self.next = nn.Linear(d, 1)
        self.dist = nn.Linear(d, 1)

    def forward(self, node_desc, node_feats, adj, nmask, desc_cur, desc_goal, gctx_sg, goal_is_place, u_sg, n_loop):
        n_goal = torch.where(goal_is_place[:, None], self.desc(desc_goal), self.text(gctx_sg))
        specials = torch.stack([self.u(u_sg), self.desc(desc_cur), n_goal], 1)
        nodes = self.node(torch.cat([node_desc, node_feats], -1))
        temb = self.temb.to(nodes.dtype)
        x0 = torch.cat([specials + temb[:3], nodes + temb[3]], 1)
        bias = attn_bias(adj, nmask, self.heads, self.biased_heads)
        x = torch.zeros_like(x0)
        for _ in range(n_loop):
            x = x + x0
            for blk in self.blocks:
                x = ckpt(blk, x, bias)
        p = x[:, 0]
        next_logits = self.next(x[:, 3:]).squeeze(-1).masked_fill(~nmask.bool(), float("-inf"))
        return p, next_logits, self.dist(p).squeeze(-1)
