import math

import torch
import torch.nn.functional as F_
from torch import nn

from couch.student.blocks import CrossAttn
from couch.student.rssm import subfactors


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def bin_centers(bins=255, lo=-20.0, hi=20.0, device=None):
    return torch.linspace(lo, hi, bins, device=device)


def twohot(x, bins=255, lo=-20.0, hi=20.0):
    y = symlog(x).clamp(lo, hi)
    pos = (y - lo) / (hi - lo) * (bins - 1)
    k = pos.floor().long().clamp(0, bins - 2)
    w = (pos - k.float()).unsqueeze(-1)
    out = torch.zeros(*x.shape, bins, device=x.device, dtype=torch.float32)
    out.scatter_(-1, k.unsqueeze(-1), 1 - w)
    out.scatter_add_(-1, (k + 1).unsqueeze(-1), w)
    return out


def twohot_decode(logits, lo=-20.0, hi=20.0):
    p = F_.softmax(logits.float(), -1)
    return symexp((p * bin_centers(logits.shape[-1], lo, hi, logits.device)).sum(-1))


def twohot_ce(logits, target, lo=-20.0, hi=20.0):
    return -(twohot(target, logits.shape[-1], lo, hi) * F_.log_softmax(logits.float(), -1)).sum(-1)


def trunk(d_in, width=1024, depth=2):
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(d_in, width), nn.SiLU(), nn.RMSNorm(width)]
        d_in = width
    return nn.Sequential(*layers)


def head(d_in, hidden, d_out, std=None):
    out = nn.Linear(hidden or d_in, d_out)
    if std is not None:
        nn.init.normal_(out.weight, std=std)
        nn.init.zeros_(out.bias)
    return nn.Sequential(*trunk(d_in, hidden, 1), out) if hidden else out


def AuxTrunk(d_in=5120, width=1024):
    return trunk(d_in, width)


def TwoHotHead(d_in, hidden=1024, bins=255):
    return head(d_in, hidden, bins, 0.01)


def Bern(d_in, hidden=0):
    return head(d_in, hidden, 1)


def Critic(d_in=6432, width=1024, depth=2, bins=255):
    return nn.Sequential(*trunk(d_in, width, depth), head(width, 0, bins, 0.01))


def HUDHead(d_in=128, hidden=256, out=256):
    return head(d_in, hidden, out, 0.01)


class Decoder(nn.Module):
    def __init__(self, P, R, C, d=512, n_tok=16, blocks=2, heads=8, d_in=1024, d_f=128, d_c=192):
        super().__init__()
        assert P == R * C
        self.d = d
        self.tok = nn.Linear(d_in, n_tok * d)
        self.row, self.col = nn.Parameter(torch.randn(R, d) * 0.02), nn.Parameter(torch.randn(C, d) * 0.02)
        self.blocks = nn.ModuleList([CrossAttn(d, heads) for _ in range(blocks)])
        self.out_f, self.out_c = nn.Linear(d, d_f), nn.Linear(d_in, d_c)

    def forward(self, A):
        tok = self.tok(A).view(A.shape[0], -1, self.d)
        Q = (self.row[:, None] + self.col[None]).view(1, -1, self.d).expand(A.shape[0], -1, -1).to(tok.dtype)
        for blk in self.blocks:
            Q = blk(Q, tok)
        return self.out_f(Q), self.out_c(A)


class Loc(nn.Module):
    def __init__(self, d_in=1024, d_out=256):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, A):
        return F_.normalize(self.lin(A), dim=-1)


class IDM(nn.Module):
    def __init__(self, factors, rows, cols, hidden=1024):
        super().__init__()
        self.sizes = subfactors(factors)
        self.rows, self.cols = rows, cols
        self.net = head(2304, hidden, sum(self.sizes))

    def forward(self, f0, f1):
        delta = (f1.float() - f0.float()).detach()
        grid = delta.reshape(-1, self.rows, self.cols, 128).permute(0, 3, 1, 2)
        grid = F_.adaptive_avg_pool2d(grid, (4, 4)).permute(0, 2, 3, 1).reshape(*delta.shape[:-2], 2048)
        x = torch.cat([f0.detach().float().mean(-2), delta.mean(-2), grid], -1)
        return list(self.net(x.to(self.net[0].weight.dtype)).split(self.sizes, -1))


class ActorHead(nn.Module):
    def __init__(self, factors, d_in=6432, width=1024, depth=2, button_bias=(0, -3, -3), stick_center_bias=2.0):
        super().__init__()
        self.sizes = subfactors(factors)
        self.trunk, self.out = trunk(d_in, width, depth), nn.Linear(width, sum(self.sizes))
        bias = []
        for _, kind, n in factors:
            if kind == "grid":
                b = torch.zeros(n)
                b[n // 2] = stick_center_bias
                bias.append(b)
            else:
                bias += [torch.tensor(button_bias, dtype=torch.float32)] * n
        with torch.no_grad():
            nn.init.normal_(self.out.weight, std=0.01)
            self.out.bias.copy_(torch.cat(bias))

    def forward(self, x):
        return list(self.out(self.trunk(x)).split(self.sizes, -1))


class LedgerTokens(nn.Module):
    def __init__(self, d_in=520, d=256):
        super().__init__()
        self.proj, self.n, self.q = nn.Linear(d_in, d), nn.RMSNorm(d), nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, x, mask):
        t, m = self.proj(x.to(self.proj.weight.dtype)), mask.bool()
        s = (self.n(t) @ self.q / math.sqrt(t.shape[-1])).masked_fill(~m, -1e4)
        w = F_.softmax(s, 1) * m.any(1, keepdim=True)
        return (w[..., None] * t).sum(1)


class MgrHeads(nn.Module):
    def __init__(self, d_hz=5120, d=512, d_x=1296, hidden=1024):
        super().__init__()
        self.a_h = nn.Sequential(nn.Linear(d_hz, d), nn.SiLU(), nn.RMSNorm(d))
        self.q1, self.q2, self.succ = TwoHotHead(d_x, hidden), TwoHotHead(d_x, hidden), nn.Linear(d_x, 7)

    def forward(self, hz_sg, desc_node, lt, ledger_flags, gctx_cand):
        x = torch.cat([self.a_h(hz_sg), desc_node, lt, ledger_flags], -1)
        x = torch.cat([x[:, None].expand(-1, gctx_cand.shape[1], -1), gctx_cand], -1)
        s = self.succ(x)
        return self.q1(x), self.q2(x), s[..., :6], s[..., 6]


class SemHeads(nn.Module):
    def __init__(self, d_a=1024, d_e=256, d_lt=256, d_flags=16, hidden=384, hidden_c=256):
        super().__init__()
        self.tnode = head(d_e + d_a + d_lt, hidden, d_e)
        self.intent = head(d_a + d_lt + d_flags, hidden, d_e)
        self.contract = head(d_e + d_a + d_lt, hidden_c, 24)

    def intent_next(self, a_sg, lt_sg, ledger_flags):
        return F_.normalize(self.intent(torch.cat([a_sg, lt_sg, ledger_flags], -1)), dim=-1)

    def forward(self, e_g, a_sg, lt_sg, e_g_in):
        tn = F_.normalize(self.tnode(torch.cat([e_g, a_sg, lt_sg], -1)), dim=-1)
        c = self.contract(torch.cat([e_g_in, a_sg, lt_sg], -1))
        return tn, c[..., :8], c[..., 8:14], c[..., 14:23], c[..., 23]
