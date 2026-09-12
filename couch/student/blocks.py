import torch.nn.functional as F_
from torch import nn


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return F_.rms_norm(x.float(), self.normalized_shape, self.weight.float(), self.eps).to(x.dtype)


def attn(q, k, v, heads, mask=None):
    B, N, d = q.shape
    q, k, v = (x.view(B, -1, heads, d // heads).transpose(1, 2) for x in (q, k, v))
    if mask is not None:
        mask = mask[:, None, None, :] if mask.dim() == 2 else mask.to(q.dtype)
    return F_.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, N, d)


def zero(lin):
    for p in lin.parameters():
        nn.init.zeros_(p)
    return lin


def qkvo(d, bias):
    return nn.Linear(d, d, bias=bias), nn.Linear(d, 2 * d, bias=bias), zero(nn.Linear(d, d, bias=bias))


class CrossAttn(nn.Module):
    def __init__(self, d, heads, bias=True):
        super().__init__()
        self.heads = heads
        self.nq, self.nkv = RMSNorm(d), RMSNorm(d)
        self.q, self.kv, self.o = qkvo(d, bias)

    def forward(self, x, ctx, mask=None):
        k, v = self.kv(self.nkv(ctx)).chunk(2, -1)
        return x + self.o(attn(self.q(self.nq(x)), k, v, self.heads, mask))


class SwiGLU(nn.Module):
    def __init__(self, d, bias=True):
        super().__init__()
        self.n, self.w12, self.w3 = RMSNorm(d), nn.Linear(d, 6 * d, bias=bias), zero(nn.Linear(3 * d, d, bias=bias))

    def forward(self, x):
        a, b = self.w12(self.n(x)).chunk(2, -1)
        return x + self.w3(F_.silu(a) * b)


class Block(nn.Module):
    def __init__(self, d, heads, bias=True):
        super().__init__()
        self.heads = heads
        self.n = RMSNorm(d)
        self.q, self.kv, self.o = qkvo(d, bias)
        self.mlp = SwiGLU(d, bias)

    def forward(self, x, mask=None):
        h = self.n(x)
        k, v = self.kv(h).chunk(2, -1)
        return self.mlp(x + self.o(attn(self.q(h), k, v, self.heads, mask)))
