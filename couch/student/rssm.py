import torch
import torch.nn.functional as F_
from torch import nn

from couch.student.blocks import RMSNorm

SUB = {"grid": lambda n: [n], "tap_hold": lambda n: [3] * n, "tri": lambda n: [3] * n}


def subfactors(factors):
    return [s for _, kind, n in factors for s in SUB[kind](n)]


def neutral(factors):
    return [n // 2 if kind == "grid" else 0 for _, kind, n in factors for _ in SUB[kind](n)]


def probs(logits, unimix):
    return F_.softmax(logits.float(), -1) * (1 - unimix) + unimix / logits.shape[-1]


def mlp(d_in, hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), RMSNorm(hidden), nn.Linear(hidden, d_out))


def linear(x, w, b):
    if not x.is_cuda:
        return F_.linear(x, w, None if b is None else b.to(x.dtype))
    if b is None:
        return torch.mm(x, w.t(), out_dtype=torch.float32)
    return torch.addmm(b, x, w.t(), out_dtype=torch.float32)


class Deferred(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, badd, slot):
        w, b, xs, _, copy = ctx.slot = slot
        ctx.badd = badd is not None
        return linear(xs.copy_(x) if copy else xs, w, badd if ctx.badd else b)

    @staticmethod
    def backward(ctx, dy):
        w, _, _, dys, _ = ctx.slot
        return dys.copy_(dy) @ w, dy if ctx.badd else None, None


class Flush(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h0, bufs, *params):
        ctx.bufs = bufs
        return h0.clone()

    @staticmethod
    def backward(ctx, dh):
        out = [dh, None]
        for xs, dys, bias in ctx.bufs:
            X, dY = xs.flatten(0, 1), dys.flatten(0, 1)
            out.append(dY.t().float() @ X.float() if not X.is_cuda else torch.mm(dY.t(), X, out_dtype=torch.float32))
            if bias:
                out.append(dY.sum(0, dtype=torch.float32))
        return tuple(out)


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

    def lins(self):
        return self.post[0], self.post[3], self.prior_[0], self.prior_[3], self.gru_in, self.w_ih, self.w_hh

    def plain(self):
        def cat2(m):
            return lambda x, y, t: m(torch.cat([x, y], -1).to(m.weight.dtype))

        def one(m):
            return lambda x, t: m(x.to(m.weight.dtype))

        post0, post3, prior0, prior3, gru_in, w_ih, w_hh = self.lins()
        return [cat2(post0), one(post3), one(prior0), one(prior3), cat2(gru_in), one(w_ih), one(w_hh)]

    def posterior(self, h, E_pool, lin=None, t=0):
        lin = lin or self.plain()
        return lin[1](self.post[2](F_.silu(lin[0](h, E_pool, t))), t).view(-1, self.G, self.K)

    def prior(self, h, lin=None, t=0):
        lin = lin or self.plain()
        return lin[3](self.prior_[2](F_.silu(lin[2](h, t))), t).view(-1, self.G, self.K)

    def sample(self, logits, generator=None):
        p = probs(logits, self.unimix)
        e = torch.empty_like(p).exponential_(generator=generator)
        onehot = torch.zeros_like(p).scatter_(-1, (p / e).argmax(-1, keepdim=True), 1.0)
        return (onehot + (p - p.detach())).flatten(1)

    def action_emb(self, a):
        return self.a_proj(self.emb(a + self.offsets).flatten(-2))

    def gru(self, h, z, a_emb, lin=None, t=0):
        lin = lin or self.plain()
        B, D = h.shape
        x = self.gru_norm(lin[4](z, a_emb, t))
        gi = torch.addcmul(self.b, F_.layer_norm(lin[5](x, t).float().view(B, 3, D), (D,)), self.g_i)
        gh = F_.layer_norm(lin[6](h, t).float().view(B, 3, D), (D,)) * self.g_h
        r, u = torch.sigmoid(gi[:, :2] + gh[:, :2]).unbind(1)
        n = torch.tanh(torch.addcmul(gi[:, 2], r, gh[:, 2]))
        return torch.lerp(n, h.float(), u)

    def scan(self, h0, E_pool, a):
        B, T = a.shape[:2]
        D, Z, dev = h0.shape[1], self.G * self.K, h0.device.type
        dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else self.w_ih.weight.dtype
        with torch.autocast(dev, enabled=False):
            post0, post3, prior0, prior3, gru_in, w_ih, w_hh = self.lins()
            ws = [post0.weight[:, :D], post3.weight, prior0.weight, prior3.weight, gru_in.weight[:, :Z]]
            ws += [w_ih.weight, w_hh.weight]
            bs = [None, post3.bias, prior0.bias, prior3.bias, None, None, None]
            w16 = [w.detach().to(dt) for w in ws]
            ae = self.action_emb(a)
            Es = (F_.linear(E_pool.to(dt), post0.weight[:, D:].to(dt)) + post0.bias).unbind(1)
            As = (F_.linear(ae.to(dt), gru_in.weight[:, Z:].to(dt)) + gru_in.bias).unbind(1)
            grad = torch.is_grad_enabled()

            def buf(d):
                return torch.empty(T if grad else 1, B, d, dtype=dt, device=h0.device)

            hbuf = buf(D)
            xs = [hbuf, buf(post3.in_features), hbuf, buf(prior3.in_features), buf(Z), buf(D), hbuf]
            copy = [True, True, False, True, True, True, False]
            if grad:
                dys = [torch.zeros(T, B, w.shape[0], dtype=dt, device=h0.device) for w in ws]
                params = [p for w, b in zip(ws, bs, strict=True) for p in (w, b) if p is not None]
                h0 = Flush.apply(h0, list(zip(xs, dys, [b is not None for b in bs], strict=True)), *params)

                def apply(i, x, t, badd=None):
                    return Deferred.apply(x, badd, (w16[i], bs[i], xs[i][t], dys[i][t], copy[i]))
            else:

                def apply(i, x, t, badd=None):
                    return linear(xs[i][0].copy_(x) if copy[i] else xs[i][0], w16[i], bs[i] if badd is None else badd)

            lin = [lambda x, t, i=i: apply(i, x, t) for i in range(7)]
            lin[0] = lambda h, E, t: apply(0, h, t, Es[t])
            lin[4] = lambda z, a_emb, t: apply(4, z, t, As[t])
            hs, zs, qs, ps, h = [], [], [], [], h0
            for t in range(T):
                q, p = self.posterior(h, E_pool[:, t], lin, t), self.prior(h, lin, t)
                z = self.sample(q)
                hs.append(h)
                zs.append(z)
                qs.append(q)
                ps.append(p)
                h = self.gru(h, z, ae[:, t], lin, t)
            return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(qs, 1), torch.stack(ps, 1), h

    def imagine(self, h, z, a):
        h = self.gru(h, z, self.action_emb(a))
        return h, self.sample(self.prior(h))
