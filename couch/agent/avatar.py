import torch
from torch import nn
from torch.nn import functional as F


class Avatar(nn.Module):
    def __init__(self):
        super().__init__()
        from couch.agent.one import GRID, K
        rows, cols = GRID
        y, x = torch.meshgrid((torch.arange(rows) + .5) / rows, (torch.arange(cols) + .5) / cols, indexing="ij")
        self.register_buffer("xy", torch.stack((x, y), -1).reshape(-1, 2))
        self.context = nn.Conv2d(K, 48, 3, padding=1)
        self.point = nn.Conv2d(48, 1, 1)
        self.none = nn.Linear(96, 1)

    def forward(self, tokens):
        shape = tokens.shape[:-3]
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            x = tokens.reshape(-1, *tokens.shape[-3:]).permute(0, 3, 1, 2).float() / 32.
            h = F.gelu(self.context(x))
            logits = self.point(h).flatten(1)
            absent = self.none(torch.cat((h.mean((2, 3)), h.amax((2, 3))), 1)).squeeze(-1)
            posterior = logits.softmax(-1)
            presence = (logits.logsumexp(-1) - absent).sigmoid()
            return (posterior @ self.xy).reshape(*shape, 2), presence.reshape(shape), posterior.reshape(*shape, self.xy.shape[0])
