import torch
from torch import nn
from torch.nn import functional as F


def relative_position(goal, other, avatar):
    from couch.agent.one import GRID
    size = goal.new_tensor(GRID[::-1])
    axis = (goal - other) * size
    scale = axis.square().sum(-1)
    position = ((avatar - other) * size * axis).sum(-1) / scale.clamp_min(1e-8)
    return position, (scale >= 1) & position.isfinite()


def contrast(pair, index):
    return (pair[..., 0, :] - pair[..., 1, :]) * (1 - 2 * index.long())[..., None]


class Revision(nn.Module):
    contrast = staticmethod(contrast)

    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d + 5, 1)
        self.detour_score = None
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    @property
    def version(self):
        return 2 if self.detour_score is not None else 1

    def enable_detour(self):
        if self.detour_score is None:
            self.detour_score = nn.Linear(self.score.in_features + 10, 1).to(self.score.weight)
            nn.init.zeros_(self.detour_score.weight)
            nn.init.zeros_(self.detour_score.bias)

    def prob(self, h, evidence, version=None, contrast=None):
        state = F.layer_norm(h.detach().float(), (h.shape[-1],))
        version = self.version if version is None else version
        if version not in (1, 2) or (version == 2 and self.detour_score is None):
            raise ValueError('unknown or unavailable revision protocol')
        inputs = torch.cat((state, evidence.float()), -1)
        if version == 2:
            if contrast is None:
                raise ValueError("detour choice requires the original target pair")
            inputs = torch.cat((inputs, contrast.detach().float()), -1)
        score = self.detour_score if version == 2 else self.score
        return .1 + .8 * score(inputs).float().squeeze(-1).sigmoid()

    def experience(self, bt, P, q, shuffle=False):
        tr = bt.get("goal_trace")
        zero = bt["h"].new_zeros(())
        if tr is None or tr.shape[-1] < 65:
            return zero, {}
        with torch.no_grad():
            detour = self.version == 2
            spans = (12, 17) if detour else (3, 6)
            age = bt["age"][:, P:-spans[0]]
            boundary = age == 6 if detour else (age > 0) & (age < 24) & (age.remainder(6) == 0)
            b, s = ((tr[:, P:-spans[0], 57] == self.version) & boundary).nonzero(as_tuple=True)
            if not len(b):
                return zero, {"revision_observed": 0}
            s = s + P
            step = torch.arange(spans[-1] + 1, device=b.device)
            rows = s[:, None] + step
            inside = rows < tr.shape[1]
            t = rows.clamp_max(tr.shape[1] - 1)
            j = b[:, None]
            values = tr[j, t].float()
            w, known = relative_position(*values[..., 48:54].split(2, dim=-1))
            measured = known & (values[..., 16] > .5) & (values[..., 55] == 1) & (values[..., 25] > .5)
            ok = inside & bt["lit"][j, t] & ~bt["first"][j, t] & ~bt["cut"][j, t]
            ok &= (bt["lid"][j, t] == bt["lid"][b, s, None]) & (bt["intent"][j, t] == bt["intent"][b, s, None])
            ok &= bt["age"][j, t].long() == bt["age"][b, s, None].long() + step
            applied = q["physical"][j, (t[:, :-1] - P).clamp_max(q["physical"].shape[1] - 1)]
            arm, logged = values[:, 0, 58], values[:, 0, 59]
            expected = arm[:, None] * (step[:-1] < 6) if detour else arm[:, None]
            applied &= values[:, :-1, 58] == expected
            if detour:
                ok[:, 1:] &= values[:, 1:, 57] == 0
            evidence = values[:, 0, 60:65]
            reward = torch.zeros_like(logged)
            observed = torch.zeros_like(logged)
            for span in spans:
                good = ok[:, :span + 1].all(1) & applied[:, :span].all(1)
                good &= (measured[:, 0] & measured[:, span]) if detour else measured[:, :span + 1].all(1)
                delta = (w[:, span] - w[:, 0]).clamp(-1, 1)
                reward += torch.where(good, delta if detour else delta - (span / 6) * evidence[:, 0], 0.)
                observed += good
            keep = (observed > 0) & logged.isfinite() & (logged < 0) & evidence.isfinite().all(-1)
            keep &= (arm == 0) | (arm == self.version)
            direction = None
            if detour:
                index = values[:, 0, 27]
                direction = contrast(values[:, 0, 28:48].unflatten(-1, (2, 10)), index)
                keep &= direction.isfinite().all(-1) & ((index == 0) | (index == 1))
            if not keep.any():
                return zero, {"revision_observed": 0}
            credit = (reward[keep] / observed[keep]).clamp(-1, 1)
            if shuffle:
                gen = shuffle if isinstance(shuffle, torch.Generator) else None
                credit = credit[torch.randperm(len(credit), device=b.device, generator=gen)]
        p = self.prob(bt["h"][b[keep], s[keep]], evidence[keep], contrast=None if direction is None else direction[keep])
        changed = arm[keep] == self.version
        lp = torch.where(changed, p.log(), torch.log1p(-p))
        ratio = (lp.detach() - logged[keep]).clamp(max=0).exp()
        loss = -(ratio * credit * lp).mean()
        kind = "revision_detours" if detour else "revision_native"
        return loss, {"revision_observed": len(p), kind: int(changed.sum()), "revision_loss": float(loss.detach())}


class RevisionState:
    def __init__(self, n, device):
        self.w = torch.zeros(n, 7, device=device)
        self.seen = torch.zeros(n, 7, dtype=torch.bool, device=device)
        self.changed = torch.zeros(n, dtype=torch.bool, device=device)
        self.protocol = None

    @torch.no_grad()
    def tick(self, gate, h, age, long, reset, valid, target, avatar, presence, generator, explore):
        age = torch.as_tensor(age, device=h.device)
        long, reset, valid = [torch.as_tensor(x, device=h.device, dtype=torch.bool) for x in (long, reset, valid)]
        if self.protocol != gate.version:
            self.seen.zero_()
            self.changed.zero_()
            self.protocol = gate.version
        w, visible = relative_position(target["goal"], target["other"], avatar)
        visible &= target["active"] & target["other_valid"] & long & valid
        self.seen &= ~(reset | ~long | (age == 0))[:, None]
        self.w = torch.cat((self.w[:, 1:], w.nan_to_num()[:, None]), 1)
        self.seen = torch.cat((self.seen[:, 1:], visible[:, None]), 1)
        boundary = age.remainder(6) == 0
        decided = self.seen.all(1) & ~reset & boundary & (age > 0)
        if gate.version == 2:
            decided &= age == 6
        evidence = torch.stack(((self.w[:, -1] - self.w[:, 0]).clamp(-1, 1), self.w.diff().abs().sum(1).clamp(max=1),
                                (w - .5).clamp(-1, 1), presence.float(), self.changed.float()), -1)
        evidence = torch.where(decided[:, None], evidence, 0.)
        self.changed = self.changed & ~boundary & long & ~reset
        lp = torch.zeros_like(w)
        b = decided.nonzero().flatten()
        if len(b):
            direction = contrast(target["pair"][b], target["index"][b]) if gate.version == 2 else None
            p = gate.prob(h[b], evidence[b], contrast=direction)
            changed = torch.bernoulli(p, generator=generator).bool() if explore else p > .5
            self.changed[b] = changed
            if explore:
                lp[b] = torch.where(changed, p.log(), torch.log1p(-p))
        mode = self.changed.long() * gate.version
        return {"native": mode == 1, "detour": mode == 2, "mode": mode, "marker": decided.long() * gate.version,
                "decided": decided, "logp": lp, "evidence": evidence}
