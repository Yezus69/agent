import torch
from torch import nn
from torch.nn import functional as F


class PatchQuery(nn.Module):
    def __init__(self, d, cue_width=16):
        super().__init__()
        from couch.agent.one import K
        self.cue_width = cue_width
        self.query = nn.Linear(d + cue_width, K)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)

    @staticmethod
    def keys(tokens):
        return F.normalize(tokens.flatten(-3, -2).float(), dim=-1)

    def forward(self, h, task_key, features):
        with torch.autocast(h.device.type, enabled=False):
            state = F.layer_norm(h.float(), (h.shape[-1],))
            if task_key is None:
                task_key = state.new_zeros((*state.shape[:-1], self.cue_width))
            query = self.query(torch.cat((state, task_key.float()), -1))
            return (features.float() * query.unsqueeze(-2)).sum(-1)

    def pair_logits(self, h, task_key, delta):
        margin = .5 * self(h, task_key, delta.unsqueeze(-2)).squeeze(-1)
        return torch.stack((margin, -margin), -1)
