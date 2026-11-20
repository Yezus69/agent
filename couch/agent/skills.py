import torch
import torch.nn as nn
import torch.nn.functional as F


class Skills(nn.Module):
    def __init__(self, d, actions, choices=8):
        super().__init__()
        self.choices = choices
        self.state = nn.Linear(d, 64)
        self.phase = nn.Linear(2, 64, bias=False)
        self.codes = nn.Parameter(torch.randn(choices, 64) * 0.25)
        self.motor = nn.Linear(64, actions, bias=False)
        self.pick = nn.Linear(d, choices)
        nn.init.zeros_(self.pick.weight)
        nn.init.zeros_(self.pick.bias)

    def choose(self, h):
        return .99 * self.pick(h.float()).float().softmax(-1) + .01 / self.choices

    def offsets(self, h, age, base):
        from couch.agent.one import STICK
        age = torch.as_tensor(age, device=h.device).float()
        phase = torch.stack((torch.log1p(age), 1 / (1 + age)), -1)
        gate = F.silu(self.state(h.float()) + self.phase(phase))
        raw = self.motor((1 + gate[..., None, :]) * self.codes)
        proposed = base[..., None, :].float() + 3 * torch.tanh(raw.float() / 3)
        weights = self.choose(h).detach()[..., None]
        native = base[..., None, :].float()

        def binary(logits, old, w):
            p, q = old.sigmoid().clamp(1e-7, 1 - 1e-7), logits.sigmoid()
            d = q - (w * q).sum(-2, keepdim=True)
            risk = torch.maximum(-d / p, d / (1 - p)).amax(-2, keepdim=True)
            return (p + d / (1.01 * risk).clamp_min(1)).clamp(1e-7, 1 - 1e-7)

        switch = binary(proposed[..., -1:], native[..., -1:], weights)
        drawn = weights * (.98 * switch + .01)
        drawn = drawn / drawn.sum(-2, keepdim=True)
        buttons = binary(proposed[..., STICK:-1], native[..., STICK:-1], drawn)
        p, q = native[..., :STICK].softmax(-1), proposed[..., :STICK].softmax(-1)
        d = q - (drawn * q).sum(-2, keepdim=True)
        risk = (-d / p.clamp_min(1e-20)).amax((-2, -1), keepdim=True)
        stick = p + d / (1.01 * risk).clamp_min(1)
        return torch.cat(((stick.clamp_min(1e-20) / p.clamp_min(1e-20)).log(), buttons.logit() - native[..., STICK:-1], switch.logit() - native[..., -1:]), -1)

    def effect(self, h, choice, age, base):
        offsets = self.offsets(h, age, base)
        return offsets.gather(-2, choice[..., None, None].expand(*choice.shape, 1, offsets.shape[-1])).squeeze(-2)

    def component_logp(self, h, base, pad, fresh, repeat, steer=None):
        from couch.agent.one import logp
        age = torch.arange(h.shape[1], device=h.device)
        logits = base[..., None, :] + self.offsets(h, age, base)
        if steer is not None:
            logits = steer(logits)
        applied = pad[..., None, :].expand(*logits.shape[:-1], pad.shape[-1])
        return logp(logits, applied, fresh[..., None], None if repeat is None else repeat[..., None])

    def loss(self, h, base, pad, fresh, repeat, steer=None):
        joint = self.component_logp(h, base, pad, fresh, repeat, steer).sum(1) + self.choose(h[:, 0]).log()
        assignment = joint.detach() / h.shape[1] ** 0.5
        for _ in range(4):
            assignment = (assignment - assignment.logsumexp(0, keepdim=True)).log_softmax(-1)
        posterior = assignment.exp()
        return -(posterior * joint).sum(-1).mean() / h.shape[1], posterior

    def rehearse(self, h, q, durations, shuffle=False):
        losses = []
        valid = q.get("physical", q["valid"]) & q["f"]
        for length in durations:
            if valid.shape[1] < length:
                continue
            rows = valid.unfold(1, length, 1).all(-1).nonzero()
            if not rows.numel():
                continue
            idx = torch.randperm(len(rows), device=h.device)[:64]
            body, start = rows[idx].T
            t = start[:, None] + torch.arange(length, device=h.device)
            b = body[:, None].expand_as(t)
            if shuffle:
                gen = shuffle if isinstance(shuffle, torch.Generator) else None
                order = torch.rand(t.shape, generator=gen, device=h.device).argsort(0)
                b, t = b.gather(0, order), t.gather(0, order)
            repeat = None if q["repeat"] is None else q["repeat"][b, t]
            steer = None
            if q.get("aim") is not None or q.get("cue") is not None:
                def steer(logits):
                    if q.get("aim") is not None:
                        goals, trace = q["aim"]
                        inputs = trace[b, t]
                        logits = goals.aimed(logits, inputs[..., None, :9], inputs[..., 9:10])
                    if q.get("cue") is not None:
                        cue, previous, status, view = q["cue"]
                        logits = cue.tilt(logits, previous[b, t].unsqueeze(-2), status[b, t].unsqueeze(-2), view[b, t].unsqueeze(-2))
                    return logits
            loss, _ = self.loss(h[b, t].detach(), q["base_lg"][b, t].detach(), q["a"][b, t], q["sw"][b, t], repeat, steer)
            losses.append(loss)
        return torch.stack(losses).mean() if losses else h.new_zeros(())
