import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.one import GRID, K, NA, STICK, tok

NSC = 6
SIZES = {"XS": dict(e=64, deter=64, hid=64, cnn=(16, 16, 16)), "S": dict(e=768, deter=1024, hid=512, cnn=(192, 256, 384)), "M": dict(e=1024, deter=2048, hid=768, cnn=(256, 384, 512)), "L": dict(e=1536, deter=4096, hid=1024, cnn=(384, 512, 768))}


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def mlp(i, h, n=2):
    L = []
    for k in range(n):
        L += [nn.Linear(i if k == 0 else h, h, bias=False), nn.RMSNorm(h), nn.SiLU()]
    return nn.Sequential(*L)


class TwoHot(nn.Module):
    def __init__(self, d, n=255):
        super().__init__()
        self.out = nn.Linear(d, n)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("bins", symexp(torch.linspace(-20.0, 20.0, n)))

    def forward(self, x):
        return self.out(x).float()

    def mean(self, logits):
        p, m = logits.softmax(-1), (len(self.bins) - 1) // 2
        return ((p[..., m + 1:] - p[..., :m].flip(-1)) * self.bins[m + 1:]).sum(-1)

    def loss(self, logits, y):
        y = y.float().clamp(self.bins[0], self.bins[-1])
        hi = torch.searchsorted(self.bins, y.contiguous(), right=True).clamp(1, len(self.bins) - 1)
        lo = hi - 1
        w = (y - self.bins[lo]) / (self.bins[hi] - self.bins[lo])
        lp = logits.log_softmax(-1)
        return -((1.0 - w) * lp.gather(-1, lo[..., None]).squeeze(-1) + w * lp.gather(-1, hi[..., None]).squeeze(-1))


class Enc(nn.Module):
    def __init__(self, e, cnn):
        super().__init__()
        a, b, c = cnn
        self.c = nn.Sequential(nn.Conv2d(K, a, 3, 2, 1), nn.GroupNorm(1, a), nn.SiLU(), nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(1, b), nn.SiLU(), nn.Conv2d(b, c, 3, 1, 1), nn.GroupNorm(1, c), nn.SiLU())
        self.s = nn.Linear(NSC, 64)
        self.o = nn.Sequential(nn.Linear(c * 20 + 64, e, bias=False), nn.RMSNorm(e), nn.SiLU())

    def forward(self, x, sc):
        f = self.c(tok(x).permute(0, 3, 1, 2)).flatten(1)
        return self.o(torch.cat([f, F.silu(self.s(sc.float()))], -1))


class Dec(nn.Module):
    def __init__(self, f, cnn):
        super().__init__()
        a, b, c = cnn
        self.w = c
        self.i = nn.Sequential(nn.Linear(f, c * 20, bias=False), nn.RMSNorm(c * 20), nn.SiLU())
        self.c = nn.Sequential(nn.ConvTranspose2d(c, b, 4, 2, 1), nn.GroupNorm(1, b), nn.SiLU(), nn.ConvTranspose2d(b, a, 4, 2, 1), nn.GroupNorm(1, a), nn.SiLU(), nn.Conv2d(a, K, 3, 1, 1))
        self.s = nn.Linear(f, NSC)

    def forward(self, feat):
        y = self.c(self.i(feat).view(-1, self.w, 4, 5))[:, :, :GRID[0], :GRID[1]]
        return y.permute(0, 2, 3, 1).float(), self.s(feat).float()


class Ens(nn.Module):
    def __init__(self, i, o, k=8, hid=512):
        super().__init__()
        self.w1, self.b1 = nn.Parameter(torch.randn(k, i, hid) / math.sqrt(i)), nn.Parameter(torch.zeros(k, 1, hid))
        self.w2, self.b2 = nn.Parameter(torch.randn(k, hid, hid) / math.sqrt(hid)), nn.Parameter(torch.zeros(k, 1, hid))
        self.w3, self.b3 = nn.Parameter(torch.randn(k, hid, o) / math.sqrt(hid)), nn.Parameter(torch.zeros(k, 1, o))

    def forward(self, x):
        y = F.silu(torch.einsum("ni,kih->knh", x, self.w1) + self.b1)
        y = F.silu(torch.einsum("knh,khj->knj", y, self.w2) + self.b2)
        return torch.einsum("knh,kho->kno", y, self.w3) + self.b3


class Actor(nn.Module):
    def __init__(self, f, hid):
        super().__init__()
        self.m, self.o = mlp(f, hid, 3), nn.Linear(hid, NA)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def probs(self, feat):
        lg = self.o(self.m(feat)).float()
        return 0.99 * lg[..., :STICK].softmax(-1) + 0.01 / STICK, 0.99 * torch.sigmoid(lg[..., STICK:]) + 0.005

    def logp(self, feat, a):
        ps, pb = self.probs(feat)
        b = a[..., STICK:]
        return (a[..., :STICK] * ps.log()).sum(-1) + (b * pb.log() + (1.0 - b) * (1.0 - pb).log()).sum(-1)

    def entropy(self, feat):
        ps, pb = self.probs(feat)
        return -(ps * ps.log()).sum(-1) - (pb * pb.log() + (1.0 - pb) * (1.0 - pb).log()).sum(-1)

    def sample(self, feat, gen=None):
        ps, pb = self.probs(feat)
        s = torch.multinomial(ps.flatten(0, -2), 1, generator=gen).view(ps.shape[:-1])
        return torch.cat([F.one_hot(s, STICK).float(), (torch.rand(pb.shape, device=pb.device, generator=gen) < pb).float()], -1)


class Critic(nn.Module):
    def __init__(self, f, hid):
        super().__init__()
        self.m = mlp(f, hid, 3)
        self.head = TwoHot(hid)
        self.register_buffer("lo", torch.zeros(()))
        self.register_buffer("hi", torch.zeros(()))

    def forward(self, feat):
        return self.head(self.m(feat))

    def value(self, feat):
        return self.head.mean(self(feat))

    def scale(self, ret, decay=0.99):
        lo, hi = torch.quantile(ret.detach().float().flatten(), torch.tensor([0.05, 0.95], device=ret.device))
        self.lo.lerp_(lo, 1.0 - decay)
        self.hi.lerp_(hi, 1.0 - decay)
        return (self.hi - self.lo).clamp(min=1.0)


def lam_returns(r, c, v, lam=0.95):
    out, R = [], v[-1]
    for i in reversed(range(len(r))):
        R = r[i] + c[i] * ((1.0 - lam) * v[i + 1] + lam * R)
        out.append(R)
    return torch.stack(out[::-1])


class World(nn.Module):
    def __init__(self, size="M", stoch=32, classes=32, ens=8):
        super().__init__()
        cfg = SIZES[size]
        self.size, self.deter, self.stoch, self.classes = size, cfg["deter"], stoch, classes
        z, hid, e = stoch * classes, cfg["hid"], cfg["e"]
        self.f = self.deter + z
        self.enc, self.dec = Enc(e, cfg["cnn"]), Dec(self.f, cfg["cnn"])
        self.inp = mlp(z + NA, hid, 1)
        self.gru, self.gn = nn.Linear(hid + self.deter, 3 * self.deter, bias=False), nn.RMSNorm(3 * self.deter)
        self.prior = nn.Sequential(mlp(self.deter, hid, 1), nn.Linear(hid, z))
        self.post = nn.Sequential(mlp(self.deter + e, hid, 1), nn.Linear(hid, z))
        self.rew_m, self.rew = mlp(self.f, hid, 2), TwoHot(hid)
        self.cont = nn.Sequential(mlp(self.f, hid, 2), nn.Linear(hid, 1))
        self.ens = Ens(self.f + NA, e, ens)
        self.actor = Actor(self.f, hid)
        self.v_ext, self.v_int = Critic(self.f, hid), Critic(self.f, hid)
        self.slow_ext, self.slow_int = copy.deepcopy(self.v_ext), copy.deepcopy(self.v_int)
        for p in list(self.slow_ext.parameters()) + list(self.slow_int.parameters()):
            p.requires_grad_(False)
        self.register_buffer("int_sd", torch.ones(()))

    def groups(self):
        model = [self.enc, self.dec, self.inp, self.gru, self.gn, self.prior, self.post, self.rew_m, self.rew, self.cont, self.ens]
        return {"model": [p for m in model for p in m.parameters()], "actor": list(self.actor.parameters()), "critic": list(self.v_ext.parameters()) + list(self.v_int.parameters())}

    def initial(self, n, dev):
        return torch.zeros(n, self.deter, device=dev), torch.zeros(n, self.stoch * self.classes, device=dev)

    def cell(self, h, z, a):
        x = self.inp(torch.cat([z, a], -1))
        r, c, u = self.gn(self.gru(torch.cat([x, h], -1))).chunk(3, -1)
        c = torch.tanh(torch.sigmoid(r) * c)
        u = torch.sigmoid(u - 1.0)
        return u * c + (1.0 - u) * h

    def dist(self, net, x):
        return 0.99 * net(x).float().view(*x.shape[:-1], self.stoch, self.classes).softmax(-1) + 0.01 / self.classes

    def draw(self, p, gen=None):
        i = torch.multinomial(p.flatten(0, -2), 1, generator=gen).view(p.shape[:-1])
        return (F.one_hot(i, self.classes).float() + p - p.detach()).flatten(-2)

    def step(self, h, z, a, first, embed=None, seen=None, gen=None):
        keep = (~first).float()[:, None]
        h = self.cell(h * keep, z * keep, a * keep)
        pri = self.dist(self.prior, h)
        if embed is None:
            return h, self.draw(pri, gen), pri, None
        pos = self.dist(self.post, torch.cat([h, embed], -1))
        z = self.draw(pos, gen)
        if seen is not None:
            z = torch.where(seen[:, None], z, self.draw(pri, gen))
        return h, z, pri, pos

    def observe(self, tok_, sc, prev, first, seen, state=None):
        B, T = first.shape
        e = self.enc(tok_.flatten(0, 1), sc.flatten(0, 1)).view(B, T, -1)
        h, z = self.initial(B, first.device) if state is None else state
        H, Z, PRI, POS = [], [], [], []
        for t in range(T):
            h, z, pri, pos = self.step(h, z, prev[:, t], first[:, t], e[:, t], seen[:, t])
            H.append(h), Z.append(z), PRI.append(pri), POS.append(pos)
        return torch.stack(H, 1), torch.stack(Z, 1), torch.stack(PRI, 1), torch.stack(POS, 1), e

    def model_loss(self, b, free=1.0):
        h, z, pri, pos, e = self.observe(b["tok"], b["sc"], b["prev"], b["first"], b["seen"])
        feat = torch.cat([h, z], -1)
        seen = b["seen"].float()
        n = seen.sum().clamp(min=1.0)
        yt, ys = self.dec(feat.flatten(0, 1))
        rec = ((yt - tok(b["tok"]).flatten(0, 1)) ** 2).sum((1, 2, 3)).view_as(seen)
        rsc = ((ys - b["sc"].flatten(0, 1).float()) ** 2).sum(-1).view_as(seen) * 100.0
        kl = lambda p, q: (p * (p.log() - q.log())).sum((-1, -2))
        dyn, rep = kl(pos.detach(), pri).clamp(min=free), kl(pos, pri.detach()).clamp(min=free)
        rew = self.rew.loss(self.rew(self.rew_m(feat)), b["reward"])
        cont = F.binary_cross_entropy_with_logits(self.cont(feat).float().squeeze(-1), b["cont"].float(), reduction="none")
        x = torch.cat([feat[:, :-1], b["prev"][:, 1:]], -1).detach().flatten(0, 1)
        ok = (b["seen"][:, 1:] & ~b["first"][:, 1:]).float().flatten()
        ens = (((self.ens(x) - e[:, 1:].detach().flatten(0, 1)) ** 2).mean(-1) * ok).sum(-1) / ok.sum().clamp(min=1.0)
        loss = ((rec + rsc + dyn + 0.1 * rep) * seen).sum() / n + rew.mean() + cont.mean() + ens.sum()
        out = {"rec": float((rec * seen).sum() / n), "sc": float((rsc * seen).sum() / n), "dyn": float((dyn * seen).sum() / n), "rep": float((rep * seen).sum() / n), "rew": float(rew.mean()), "cont": float(cont.mean()), "ens": float(ens.mean()),
               "post_ent": float((-(pos * pos.log()).sum(-1).mean(-1) * seen).sum() / n), "prior_ent": float(-(pri * pri.log()).sum(-1).mean())}
        return loss, feat, out

    def bonus(self, feat, a):
        x = torch.cat([feat, a], -1)
        return self.ens(x.flatten(0, -2)).float().var(0).mean(-1).view(x.shape[:-1])

    def imagine(self, feat0, horizon, gen=None):
        h, z = feat0[:, :self.deter], feat0[:, self.deter:]
        no = torch.zeros(len(h), dtype=torch.bool, device=h.device)
        F_, A = [feat0], []
        for _ in range(horizon):
            a = self.actor.sample(F_[-1].detach(), gen)
            h, z, _, _ = self.step(h, z, a, no, gen=gen)
            F_.append(torch.cat([h, z], -1))
            A.append(a)
        return torch.stack(F_), torch.stack(A)

    def behaviour_loss(self, feat0, cont0, horizon=15, gamma=0.997, lam=0.95, ent=3e-4, w_int=0.3, gen=None):
        with torch.no_grad():
            F_, A = self.imagine(feat0, horizon, gen)
            r_ext = self.rew.mean(self.rew(self.rew_m(F_[1:])))
            raw = self.bonus(F_[:-1], A)
            self.int_sd.copy_(raw.std().clamp(min=1e-8)) if float(self.int_sd) == 1.0 else self.int_sd.lerp_(raw.std().clamp(min=1e-8), 0.01)
            r_int = raw / self.int_sd
            c = gamma * torch.sigmoid(self.cont(F_[1:]).float().squeeze(-1))
            w = torch.cat([cont0[None].float(), c[:-1]]).cumprod(0)
            adv, tgt = 0.0, {}
            for name, r, crit, k in (("ext", r_ext, self.v_ext, 1.0), ("int", r_int, self.v_int, w_int)):
                v = crit.value(F_)
                R = lam_returns(r, c if name == "ext" else torch.full_like(c, gamma), v, lam)
                adv = adv + k * (R - v[:-1]) / crit.scale(R)
                tgt[name] = R
        x = F_[:-1]
        la = -(w * (adv * self.actor.logp(x, A) + ent * self.actor.entropy(x))).mean()
        lc, out = 0.0, {}
        for name, crit, slow in (("ext", self.v_ext, self.slow_ext), ("int", self.v_int, self.slow_int)):
            lg = crit(x)
            with torch.no_grad():
                reg = slow(x).softmax(-1)
            lc = lc + (w * (crit.head.loss(lg, tgt[name]) - (reg * lg.log_softmax(-1)).sum(-1))).mean()
            out |= {f"ret_{name}": float(tgt[name].mean()), f"scale_{name}": float((crit.hi - crit.lo).clamp(min=1.0)), f"v_{name}": float(crit.head.mean(lg).mean())}
        out |= {"actor_ent": float(self.actor.entropy(x).mean()), "bonus": float(raw.mean()), "bonus_sd": float(self.int_sd), "r_ext": float(r_ext.mean()), "adv_abs": float(adv.abs().mean())}
        return la, lc, out

    @torch.no_grad()
    def slow_update(self, rate=0.02):
        for crit, slow in ((self.v_ext, self.slow_ext), (self.v_int, self.slow_int)):
            for p, q in zip(crit.parameters(), slow.parameters()):
                q.lerp_(p, rate)

    @torch.no_grad()
    def act(self, tok_, sc, prev, first, state, gen=None):
        h, z = state
        h, z, _, _ = self.step(h, z, prev, first, self.enc(tok_, sc), gen=gen)
        return self.actor.sample(torch.cat([h, z], -1), gen), (h, z)
