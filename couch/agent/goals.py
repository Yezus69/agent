import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Goals(nn.Module):
    span, choices, width = 6, 8, 64
    far_span = 24

    def __init__(self, d, actions):
        super().__init__()
        self.key = nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, self.width))
        self.state = nn.Linear(d, self.width)
        self.pad = nn.Linear(self.width, actions, bias=False)
        self.plan = nn.Sequential(nn.Linear(d + self.width, 128), nn.GELU(), nn.Linear(128, self.choices * self.width))
        self.pick = nn.Linear(d, self.choices)
        self.value = nn.Linear(self.width, d, bias=False)
        self.far = self.far_pick = None
        nn.init.zeros_(self.pad.weight)
        nn.init.zeros_(self.value.weight)
        self.act = nn.Sequential(nn.Linear(3 * self.width, 256), nn.GELU(), nn.Linear(256, actions))
        nn.init.zeros_(self.act[-1].weight)
        nn.init.zeros_(self.act[-1].bias)

    def extend(self):
        if self.far is not None:
            return
        self.far, self.far_pick = copy.deepcopy(self.plan[-1]), copy.deepcopy(self.pick)
        with torch.no_grad():
            self.far_pick.bias.sub_(math.log(self.far_span / self.span))
        self.choices = 2 * self.pick.out_features

    def goal(self, e):
        return self.key(F.layer_norm(e.float(), (e.shape[-1],)))

    def effect(self, h, current, desired):
        s, current, delta = torch.broadcast_tensors(F.gelu(self.state(h.float())), current, desired - current)
        return self.pad(s * delta) + self.act(torch.cat((s, current, delta), -1))

    def candidates(self, h, current):
        x = self.plan[1](self.plan[0](torch.cat((h.float(), current), -1)))
        delta = self.plan[2](x)
        if self.far is not None:
            delta = torch.cat((delta, self.far(x)), -1)
        return current[..., None, :] + delta.unflatten(-1, (self.choices, self.width))

    def choose(self, h):
        logits = self.pick(h.float())
        if self.far is not None:
            logits = torch.cat((logits, self.far_pick(h.float())), -1)
        return .99 * logits.float().softmax(-1) + .01 / self.choices

    def target(self, h, current, choice):
        possible = self.candidates(h, current)
        return possible.gather(-2, choice[..., None, None].expand(*choice.shape, 1, self.width)).squeeze(-2)

    def practice(self, h, e, future, logits, score_pad, valid, far=None):
        current, reached = self.goal(e), self.goal(future)
        imitation = -score_pad(logits.detach() + self.effect(h.detach(), current, reached))
        candidates = self.candidates(h.detach(), current.detach())
        err = (candidates - reached.detach().unsqueeze(-2)).square().mean(-1)
        local = valid
        if far is None:
            p = self.choose(h.detach())
        else:
            offset = far.long().unsqueeze(-1) * self.pick.out_features
            idx = offset + torch.arange(self.pick.out_features, device=h.device)
            err = err.gather(-1, idx)
            state = h.detach().float()
            logits = torch.where(far[..., None], self.far_pick(state), self.pick(state))
            p = .99 * logits.softmax(-1) + .01 / self.pick.out_features
            local = valid & ~far
        best, which = err.min(-1)
        likelihood = p.gather(-1, which[..., None]).squeeze(-1).log()
        denom = valid.sum().clamp_min(1)
        return (imitation * local).sum() / local.sum().clamp_min(1) + ((best - .1 * likelihood) * valid).sum() / denom


class GoalState:
    def __init__(self, goals, n, device):
        self.net = goals
        self.age = np.full(n, goals.span - 1, np.uint8)
        self.hold = np.full(n, goals.span, np.uint8)
        self.intent = torch.zeros(n, dtype=torch.long, device=device)
        self.desired = torch.zeros(n, goals.width, device=device)
        self.logp = torch.zeros(n, device=device)

    @torch.no_grad()
    def tick(self, h, e, reset, generator, record=False):
        self.age = np.where(reset | (self.age + 1 >= self.hold), 0, self.age + 1).astype(np.uint8)
        current = self.net.goal(e)
        if record:
            end_distance = (self.desired - current).norm(dim=-1).masked_fill(torch.as_tensor(reset, device=e.device), torch.nan)
        self.logp.zero_()
        idx = np.flatnonzero(self.age == 0)
        if len(idx):
            p = self.net.choose(h[idx])
            k = torch.multinomial(p, 1, generator=generator)
            self.intent[idx] = k[:, 0] + 1
            if self.net.far is not None:
                self.hold[idx] = np.where(k[:, 0].cpu().numpy() >= self.net.pick.out_features, self.net.far_span, self.net.span)
            self.logp[idx] = p.gather(1, k)[:, 0].float().log()
            self.desired[idx] = self.net.target(h[idx], current[idx], k[:, 0]).float()
        if record:
            self.trace = torch.cat((self.desired - current, end_distance[:, None]), -1).half()
        return self.net.effect(h, current, self.desired)
