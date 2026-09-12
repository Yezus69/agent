import torch
import torch.nn.functional as F_
from torch import nn

from couch.student.blocks import RMSNorm

SUB = {"grid": lambda n: [n], "tap_hold": lambda n: [3] * n, "tri": lambda n: [3] * n}


def subfactors(factors):
    return [s for _, kind, n in factors for s in SUB[kind](n)]


def probs(logits, unimix):
    return F_.softmax(logits.float(), -1) * (1 - unimix) + unimix / logits.shape[-1]


def mlp(d_in, hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), RMSNorm(hidden), nn.Linear(hidden, d_out))


class RSSM(nn.Module):
    def __init__(self, factors, d_h=3072, groups=64, classes=32, unimix=0.01, emb=32, a_dim=128, e_pool=1024):
        super().__init__()
        self.sizes = subfactors(factors)
        self.G, self.K, self.unimix = groups, classes, unimix
        self.register_buffer("offsets", torch.tensor([0] + self.sizes[:-1]).cumsum(0), persistent=False)
        self.emb = nn.Embedding(sum(self.sizes), emb)
        self.a_proj = nn.Linear(len(self.sizes) * emb, a_dim)
        self.post = mlp(d_h + e_pool, 1024, groups * classes)
        self.prior_ = mlp(d_h, 1024, groups * classes)
        self.gru_in = nn.Linear(groups * classes + a_dim, d_h)
        self.gru_norm = RMSNorm(d_h)
        self.w_ih, self.w_hh = nn.Linear(d_h, 3 * d_h, bias=False), nn.Linear(d_h, 3 * d_h, bias=False)
        self.g_i, self.g_h = nn.Parameter(torch.ones(3, d_h)), nn.Parameter(torch.ones(3, d_h))
        self.b = nn.Parameter(torch.zeros(3, d_h))
        with torch.no_grad():
            for w in (self.w_ih.weight, self.w_hh.weight):
                for blk in w.view(3, d_h, d_h):
                    nn.init.orthogonal_(blk)

    def posterior(self, h, E_pool):
        w = self.post[0].weight
        return self.post(torch.cat([h.to(w.dtype), E_pool.to(w.dtype)], -1)).view(-1, self.G, self.K)

    def prior(self, h):
        return self.prior_(h.to(self.prior_[0].weight.dtype)).view(-1, self.G, self.K)

    def sample(self, logits, generator=None):
        p = probs(logits, self.unimix)
        u = torch.rand(p.shape, generator=generator, device=p.device).clamp_min(1e-20)
        onehot = F_.one_hot((p.log() - (-u.log()).log()).argmax(-1), self.K).to(p.dtype)
        return (onehot + (p - p.detach())).flatten(1)

    def action_emb(self, a):
        return self.a_proj(self.emb(a + self.offsets).flatten(1))

    def gru(self, h, z, a_emb):
        w = self.w_ih.weight
        B, D = h.shape
        x = self.gru_norm(self.gru_in(torch.cat([z.to(w.dtype), a_emb.to(w.dtype)], -1)))
        gi = F_.layer_norm(self.w_ih(x).float().view(B, 3, D), (D,)) * self.g_i + self.b
        gh = F_.layer_norm(self.w_hh(h.to(w.dtype)).float().view(B, 3, D), (D,)) * self.g_h
        r = torch.sigmoid(gi[:, 0] + gh[:, 0])
        u = torch.sigmoid(gi[:, 1] + gh[:, 1])
        n = torch.tanh(gi[:, 2] + r * gh[:, 2])
        h = h.float()
        return u * h + (1 - u) * n

    def scan(self, h0, E_pool, a):
        hs, zs, qs, ps, h = [], [], [], [], h0
        for t in range(E_pool.shape[1]):
            q, p = self.posterior(h, E_pool[:, t]), self.prior(h)
            z = self.sample(q)
            hs.append(h)
            zs.append(z)
            qs.append(q)
            ps.append(p)
            h = self.gru(h, z, self.action_emb(a[:, t]))
        return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(qs, 1), torch.stack(ps, 1), h

    def imagine(self, h, a):
        z = self.sample(self.prior(h))
        return self.gru(h, z, self.action_emb(a)), z
