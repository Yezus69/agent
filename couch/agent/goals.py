import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Goals(nn.Module):
    span, choices, width = 6, 8, 64

    def __init__(self, d, actions):
        super().__init__()
        self.key = nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, self.width))
        self.state = nn.Linear(d, self.width)
        self.pad = nn.Linear(self.width, actions, bias=False)
        self.plan = nn.Sequential(nn.Linear(d + self.width, 128), nn.GELU(), nn.Linear(128, self.choices * self.width))
        self.pick = nn.Linear(d, self.choices)
        self.value = nn.Linear(self.width, d, bias=False)
        nn.init.zeros_(self.pad.weight)
        nn.init.zeros_(self.value.weight)

    def goal(self, e):
        return self.key(F.layer_norm(e.float(), (e.shape[-1],)))

    def effect(self, h, current, desired):
        return self.pad(F.gelu(self.state(h.float())) * (desired - current))

    def candidates(self, h, current):
        return current[..., None, :] + self.plan(torch.cat((h.float(), current), -1)).unflatten(-1, (self.choices, self.width))

    def choose(self, h):
        return .99 * self.pick(h.float()).softmax(-1) + .01 / self.choices

    def target(self, h, current, choice):
        possible = self.candidates(h, current)
        return possible.gather(-2, choice[..., None, None].expand(*choice.shape, 1, self.width)).squeeze(-2)

    def practice(self, h, e, future, logits, score_pad, valid):
        current, reached = self.goal(e), self.goal(future)
        imitation = -score_pad(logits.detach() + self.effect(h.detach(), current, reached))
        candidates = self.candidates(h.detach(), current.detach())
        err = (candidates - reached.detach().unsqueeze(-2)).square().mean(-1)
        best, which = err.min(-1)
        likelihood = self.choose(h.detach()).gather(-1, which[..., None]).squeeze(-1).log()
        denom = valid.sum().clamp_min(1)
        return ((imitation + best - .1 * likelihood) * valid).sum() / denom


class GoalState:
    def __init__(self, goals, n, device):
        self.net = goals
        self.age = np.full(n, goals.span - 1, np.uint8)
        self.intent = torch.zeros(n, dtype=torch.long, device=device)
        self.desired = torch.zeros(n, goals.width, device=device)
        self.logp = torch.zeros(n, device=device)

    @torch.no_grad()
    def tick(self, h, e, reset, generator, record=False):
        self.age = np.where(reset, 0, (self.age + 1) % self.net.span).astype(np.uint8)
        current = self.net.goal(e)
        if record:
            end_distance = (self.desired - current).norm(dim=-1).masked_fill(torch.as_tensor(reset, device=e.device), torch.nan)
        self.logp.zero_()
        idx = np.flatnonzero(self.age == 0)
        if len(idx):
            p = self.net.choose(h[idx])
            k = torch.multinomial(p, 1, generator=generator)
            self.intent[idx] = k[:, 0] + 1
            self.logp[idx] = p.gather(1, k)[:, 0].float().log()
            self.desired[idx] = self.net.target(h[idx], current[idx], k[:, 0]).float()
        if record:
            self.trace = torch.cat((self.desired - current, end_distance[:, None]), -1).half()
        return self.net.effect(h, current, self.desired)
