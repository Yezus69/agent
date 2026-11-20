import torch
from torch import nn
from torch.nn import functional as F

from couch.agent.revision import relative_position


class Affordance(nn.Module):
    def __init__(self, d):
        super().__init__()
        from couch.agent.one import GRID
        rng = torch.Generator().manual_seed(913648)
        self.register_buffer("projection", torch.randn(d, 8, generator=rng) / d ** .5)
        self.register_buffer("size", torch.tensor(GRID[::-1], dtype=torch.float32))
        self.register_buffer("min_step", torch.tensor(0.))
        for name, width in (("base", 35), ("context", 8), ("patch", 13)):
            self.register_buffer(name + "_mean", torch.zeros(width))
            self.register_buffer(name + "_scale", torch.ones(width))
        self.weight = nn.Parameter(torch.zeros(153))

    def forward(self, h, pair):
        with torch.autocast(h.device.type, enabled=False):
            ctx = F.layer_norm(h.detach().float(), (h.shape[-1],)) @ self.projection
            rel = pair[..., 8:10].float()
            pix = rel * self.size
            radius = pix.norm(dim=-1, keepdim=True)
            patch = torch.cat((pix / radius.clamp_min(1e-6), rel, radius.log1p(), pair[..., :8].float()), -1)
            gap = (pix[..., 0, :] - pix[..., 1, :]).norm(dim=-1, keepdim=True)
            base = torch.cat((ctx, patch.mean(-2), (patch[..., 0, :] - patch[..., 1, :]).abs(), gap.log1p()), -1)
            base = ((base - self.base_mean) / self.base_scale).clamp(-4, 4)
            ctx = .25 * ((ctx - self.context_mean) / self.context_scale).clamp(-4, 4)
            patch = ((patch - self.patch_mean) / self.patch_scale).clamp(-4, 4)
            interactions = (patch - patch.mean(-2, keepdim=True))[..., None] * F.pad(ctx, (1, 0), value=1.)[..., None, None, :]
            return self.weight[0] + (base @ self.weight[1:36])[..., None] + interactions.flatten(-2) @ self.weight[36:]

    def experience(self, bt, P, q, shuffle=False):
        tr = bt.get("goal_trace")
        zero = bt["h"].new_zeros(())
        if tr is None or tr.shape[1] <= P + 6:
            return zero, {}
        with torch.no_grad():
            source = tr[:, P:-6]
            choice = source[..., 27]
            drew = (source[..., 26] == 1) & (source[..., 54] == 1) & (source[..., 55] == 1) & ((choice == 0) | (choice == 1))
            drew &= source[..., 56].isfinite() & (source[..., 56] < 0) & (bt["age"][:, P:-6] == 0)
            b, s = drew.nonzero(as_tuple=True)
            if not len(b):
                return zero, {}
            s = s + P
            offset = torch.arange(7, device=s.device)
            t, j = s[:, None] + offset, b[:, None]
            v = tr[j, t].float()
            goal, other, avatar = v[..., 48:54].split(2, -1)
            w, known = relative_position(goal, other, avatar)
            continuous = (bt["lid"][j, t] == bt["lid"][b, s, None]) & (bt["intent"][j, t] == bt["intent"][b, s, None]) & (bt["age"][j, t].long() == offset)
            visible = known & (v[..., 16] > .5) & (v[..., 25] > .5) & (v[..., 55] == 1)
            observed = (visible & continuous & bt["lit"][j, t] & ~bt["cut"][j, t] & ~bt["first"][j, t]).all(1) & q["physical"][j, t[:, :-1] - P].all(1)
            span = ((goal[:, 0] - other[:, 0]) * self.size).norm(dim=-1)
            success = observed & ((w[:, -1] - w[:, 0]) * span > self.min_step)
            if shuffle:
                gen = shuffle if isinstance(shuffle, torch.Generator) else None
                success = success[torch.randperm(len(b), device=b.device, generator=gen)]
            weight = .5 / v[:, 0, 56].exp().clamp_min(.005)
        logits = self(q["h"][b, s], v[:, 0, 28:48].unflatten(-1, (2, 10)))
        selected = logits.gather(1, v[:, :1, 27].long()).squeeze(-1)
        loss = (weight * F.binary_cross_entropy_with_logits(selected, success.float(), reduction="none")).sum() / weight.sum()
        return loss, {"affordance_attempts": len(b), "affordance_observed": int(observed.sum()), "affordance_successes": int(success.sum()), "affordance_loss": float(loss.detach())}
