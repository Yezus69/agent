from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


LAGS = (1, 5, 10, 20, 30)


class Continuation(NamedTuple):
    body: int
    tick: int
    tokens: torch.Tensor
    view: torch.Tensor
    later_views: torch.Tensor
    later_new: torch.Tensor

    @classmethod
    def from_ring(cls, now, body, tick, tokens, views, lives, new):
        cap = len(lives)
        if not 0 < now - tick < cap:
            raise ValueError("donor tick outside stored history")
        goal = tick % cap
        life = lives[goal, body]
        if life < 0:
            raise ValueError("goal has no stored lit life")
        rows = np.arange(tick+1, min(now, tick+LAGS[-1]+1)) % cap
        gaps = np.flatnonzero(lives[rows, body] != life)
        if len(gaps):
            rows = rows[:gaps[0]]
        idx = torch.as_tensor(rows, device=views.device)
        return cls(body, tick, tokens[goal,body], views[goal,body], views[idx,body],
                   torch.as_tensor(new[rows,body], device=views.device))


def features(here, goal, pooled, later, new, mask):
    here, goal, later = here.float(), goal.float(), later.float()
    den = mask.sum(-1).clamp(min=1)
    similarity = (here * goal).sum(-1)
    travel = (1 - (later * goal[:, None]).sum(-1)).clamp(min=0)
    back = (later * here[:, None]).sum(-1)
    frontier = (new * mask).sum(-1) / den
    relation = torch.stack((similarity, mask.float().mean(-1), (travel * mask).sum(-1) / den,
                            (back * mask).sum(-1) / den, frontier, similarity * frontier), -1)
    return torch.cat((relation, F.normalize(pooled.half().float(), dim=-1)), -1)


class Proposer(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.register_buffer("center", torch.zeros(6 + channels))
        self.register_buffer("scale", torch.ones(6 + channels))
        self.heads = nn.Linear(6 + channels, 3)
        nn.init.zeros_(self.heads.weight)
        nn.init.zeros_(self.heads.bias)

    def forward(self, rows):
        hit, after, log_seconds = self.heads(((rows - self.center) / self.scale).clamp(-6, 6)).unbind(-1)
        return hit.sigmoid() * after.sigmoid() * (-log_seconds.clamp(-4, 10)).exp()

    @torch.no_grad()
    def choose(self, now, here, candidates):
        if not candidates:
            return None
        if any(c.tick >= now or len(c.later_views) != len(c.later_new) for c in candidates):
            raise ValueError("expected recorded goal and consecutive donor views with matching novelty flags")
        goals = torch.stack([c.view for c in candidates])
        pooled = torch.stack([c.tokens for c in candidates]).float().mean((1, 2))
        lags = torch.tensor(LAGS, device=goals.device)
        n = [min(len(c.later_views), now - c.tick - 1, LAGS[-1]) for c in candidates]
        lengths = torch.tensor(n, device=goals.device)
        mask = lags[None] <= lengths[:, None]
        tail = torch.stack([torch.cat((c.view[None], c.later_views[:k]))[lags.clamp(max=k)] for c,k in zip(candidates,n)])
        flags = torch.stack([F.pad(c.later_new[:k].bool(), (1, 0))[lags.clamp(max=k)] for c,k in zip(candidates,n)])
        rows = features(here[None], goals, pooled, tail, flags, mask)
        return candidates[int(self(rows).argmax())]

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=True)
        model = cls(len(state["center"]) - 6).to(device)
        model.load_state_dict(state)
        return model.eval()
