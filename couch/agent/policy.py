import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.wm import TICK, padvec

H = 600
COUNTERS = ("coins", "stars", "lives", "health")
PRIOR = torch.cat([torch.full((25,), 1 / 25), torch.tensor([0.12, 0.04, 0.06, 0.005, 0.005, 0.005, 0.005, 0.0])])


def start_pad(factors):
    return [factors[0] // 2] + [0] * (len(factors) - 1)


def grow(new, old):
    out = {}
    for k, v in old.items():
        w = new[k]
        if w.shape != v.shape:
            w = torch.zeros_like(w)
            w[tuple(slice(0, s) for s in v.shape)] = v
            v = w
        out[k] = v
    return out


def counters(values):
    v = torch.as_tensor(values, dtype=torch.float32)
    return torch.cat([torch.log1p(v.clamp(min=0)) / 5, (v >= 0).float()], -1)


def hfeat(left):
    x = left.float().clamp(0, H)
    return torch.stack([x / H, torch.log1p(x) / math.log1p(H), (x > 0).float()], -1)


class Pad:
    def __init__(self, logits=None, probs=None):
        if probs is None:
            probs = torch.cat([logits[..., :25].float().softmax(-1), torch.sigmoid(logits[..., 25:].float())], -1)
        self.probs = probs.float()

    @classmethod
    def from_probs(cls, probs):
        return cls(probs=probs)

    def sample(self, gen=None):
        ps, pb = self.probs[..., :25], self.probs[..., 25:]
        s = torch.multinomial(ps.reshape(-1, 25), 1, generator=gen).view(ps.shape[:-1])
        b = torch.rand(pb.shape, device=pb.device, generator=gen) < pb
        return torch.cat([s[..., None], b.long()], -1)

    def log_prob(self, pad):
        ps, pb = self.probs[..., :25], self.probs[..., 25:].clamp(1e-6, 1 - 1e-6)
        b = pad[..., 1:].float()
        return ps.gather(-1, pad[..., :1].long()).squeeze(-1).clamp_min(1e-9).log() + (b * pb.log() + (1 - b) * (1 - pb).log()).sum(-1)

    def entropy(self):
        ps, pb = self.probs[..., :25].clamp_min(1e-9), self.probs[..., 25:].clamp(1e-6, 1 - 1e-6)
        return -(ps * ps.log()).sum(-1) - (pb * pb.log() + (1 - pb) * (1 - pb).log()).sum(-1)

    def mode(self):
        return torch.cat([self.probs[..., :25].argmax(-1, keepdim=True), (self.probs[..., 25:] > 0.5).long()], -1)


def explore(d, mask, prior=PRIOR):
    if not mask.any():
        return d
    p = torch.where(mask[:, None], prior.to(d.probs.device), d.probs)
    return Pad.from_probs(p)


class Policy(nn.Module):
    def __init__(self, d=256, block=1, width=512, goal=None):
        super().__init__()
        goal = d if goal is None else goal
        self.cfg, self.k = {"d": d, "block": block, "width": width, "goal": goal}, block
        self.net = nn.Sequential(nn.Linear(d + goal + 3, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, block * TICK))

    def forward(self, z, goal, left):
        return self.net(torch.cat([z.float(), goal.float(), hfeat(left)], -1)).unflatten(-1, (self.k, TICK))

    def loss(self, lg, plan):
        lg = lg.float()
        return F.cross_entropy(lg[..., :25].flatten(0, -2), plan[..., 0].flatten().long()) + F.binary_cross_entropy_with_logits(lg[..., 25:], plan[..., 1:].float())


@torch.no_grad()
def cem(model, z, a, goal, K, k, S=300, E=30, iters=10, gen=None, prior=PRIOR, mix=0.5, space=None, chunk=False, lo=2, hi=25, roll=None, trace=None, reach=False, harm=None, info=None, objective=None):
    N, dev, T = len(z), z.device, K * k
    kv = model.prefix(z[:, :-1], a[:, :z.shape[1] - 1]) if z.shape[1] > 1 and roll is None else None
    ps = prior[:25].to(dev).expand(N, T, 25).clone()
    pb = prior[25:].to(dev).expand(N, T, 8).clone()
    best, bc = None, torch.full((N,), float("inf"), device=dev)
    ar = torch.arange(N, device=dev)[:, None]
    for _ in range(iters):
        st = torch.multinomial(ps.reshape(-1, 25), S, replacement=True, generator=gen).view(N, T, S).transpose(1, 2)
        if chunk:
            d = torch.exp(math.log(lo) + torch.rand(N, S, T, device=dev, generator=gen) * math.log(hi / lo)).round().long()
            ends = d.cumsum(-1)
            first = torch.zeros(N, S, T + hi + 1, dtype=torch.bool, device=dev).scatter_(2, ends.clamp(max=T + hi), True)[..., :T]
            first[..., 0] = True
            t = torch.arange(T, device=dev).expand(N, S, T)
            st = st.gather(2, torch.where(first, t, 0).cummax(2).values)
        bt = (torch.rand(N, S, T, 8, device=dev, generator=gen) < pb[:, None]).long()
        cand = torch.cat([st[..., None], bt], -1)
        zs = roll(padvec(cand)) if roll is not None else model.imagine(z, a, padvec(cand).reshape(N, S, K, k * TICK), kv)
        zl = (zs if roll is not None or reach else zs[:, :, -1]).float()
        cost = ((zl if space is None else space(zl)) - goal[:, None, None].float() if reach else (zl if space is None else space(zl)) - goal[:, None].float()).pow(2).sum(-1)
        cost = cost.amin(-1) if reach else cost
        if objective is not None:
            score, parts = objective(zs.float(), cost)
            cost = parts[..., 0] - score
            j = cost.argmin(1)
            pb_ = parts[torch.arange(N, device=dev), j]
            info["parts"] = pb_ if "parts" not in info else torch.where((cost[torch.arange(N, device=dev), j] < bc)[:, None], pb_, info["parts"])
            info["spread"] = cost.amax(1) - cost.amin(1)
        if harm is not None:
            hz = harm(zs.float())
            lo_, hi_ = cost.amin(1, keepdim=True), cost.amax(1, keepdim=True)
            cost = (cost - lo_) / (hi_ - lo_).clamp_min(1e-6) + hz
            if info is not None:
                info["harm"] = hz
        if trace is not None:
            trace.append(cost)
        v, i = cost.topk(E, largest=False)
        el = cand[ar, i]
        better = v[:, 0] < bc
        best = el[:, 0] if best is None else torch.where(better[:, None, None], el[:, 0], best)
        bc = torch.minimum(bc, v[:, 0])
        ps = (1 - mix) * ps + mix * F.one_hot(el[..., 0], 25).float().mean(1)
        pb = (1 - mix) * pb + mix * el[..., 1:].float().mean(1)
    return best, torch.cat([ps[:, 0], pb[:, 0]], -1), bc
