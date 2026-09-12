import torch
import torch.nn.functional as F_
from torch import nn


class Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o.weight)

    def forward(self, x, kv, bias=None):
        B, N, d = x.shape
        H = self.heads
        q = self.q(x).view(B, N, H, d // H).transpose(1, 2)
        k, v = self.kv(kv).view(B, kv.shape[1], 2, H, d // H).permute(2, 0, 3, 1, 4)
        y = F_.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.o(y.transpose(1, 2).reshape(B, N, d))


class SwiGLU(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, 6 * d, bias=False)
        self.o = nn.Linear(3 * d, d, bias=False)
        nn.init.zeros_(self.o.weight)

    def forward(self, x):
        a, b = self.w(x).chunk(2, -1)
        return self.o(F_.silu(a) * b)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn, self.mlp = Attn(d, heads), SwiGLU(d)

    def forward(self, x, bias):
        h = self.n1(x)
        x = x + self.attn(h, h, bias)
        return x + self.mlp(self.n2(x))


def attn_bias(adj, nmask, heads, biased_heads):
    B, K, _ = adj.shape
    bias = torch.zeros(B, heads, K + 3, K + 3, device=adj.device)
    bias[:, :, :, 3:] = torch.where(nmask.bool()[:, None, None, :], 0.0, -1e4)
    bias[:, :biased_heads, 3:, 3:] += torch.where(adj.bool()[:, None], 0.0, -1e4)
    return bias


class Planner(nn.Module):
    def __init__(self, d=512, layers=2, heads=8, K=32, biased_heads=4):
        super().__init__()
        self.heads, self.biased_heads = heads, biased_heads
        self.u = nn.Linear(5632, d)
        self.desc = nn.Linear(256, d)
        self.text = nn.Linear(256, d)
        self.node = nn.Linear(262, d)
        self.temb = nn.Parameter(torch.randn(4, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.next = nn.Linear(d, 1)
        self.dist = nn.Linear(d, 1)

    def forward(self, node_desc, node_feats, adj, nmask, desc_cur, desc_goal, gctx_sg, goal_is_place, u_sg, n_loop):
        n_goal = torch.where(goal_is_place[:, None], self.desc(desc_goal), self.text(gctx_sg))
        specials = torch.stack([self.u(u_sg), self.desc(desc_cur), n_goal], 1) + self.temb[:3]
        nodes = self.node(torch.cat([node_desc, node_feats], -1)) + self.temb[3]
        x0 = torch.cat([specials, nodes], 1)
        bias = attn_bias(adj, nmask, self.heads, self.biased_heads).to(x0.dtype)
        x = torch.zeros_like(x0)
        for _ in range(n_loop):
            x = x + x0
            for blk in self.blocks:
                x = blk(x, bias)
        p = x[:, 0]
        next_logits = self.next(x[:, 3:]).squeeze(-1).masked_fill(~nmask.bool(), float("-inf"))
        return p, next_logits, self.dist(p).squeeze(-1)
