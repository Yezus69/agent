"""Predict a visual baseline and the effects of interventions relative to their assignment law."""

import torch
import torch.nn.functional as F
from torch import nn

from couch.adapter.base import CELLS, stick_dir


def center(raw, mu):
    """Remove the conditional mean, not the mean across a minibatch or a uniform bank."""
    return raw - (raw * mu[..., None]).sum(1, keepdim=True)


def outcomes(patches, global_view):
    """A spatial and whole-image prediction target in frozen visual coordinates."""
    tiled = F.adaptive_avg_pool2d(patches[:, -22:].float(), (3, 4)).flatten(1)
    return torch.cat((global_view.float(), tiled), dim=-1)


def displacement(before, after):
    delta = after - before
    return delta * torch.rsqrt(1 + delta.square().mean(-1, keepdim=True))


class ActionEffects(nn.Module):
    def __init__(self, channels, global_dim, pad_size, output_dim, history=4, width=192):
        super().__init__()
        self.history = history
        self.dim = width
        directions = []
        for k in range(CELLS):
            x, y, r = stick_dir(k)
            directions.append([x*r/2, y*r/2, r/2, x*y, x*x-y*y])
        self.register_buffer("sticks", torch.tensor(directions, dtype=torch.float32))
        controls = pad_size - 1 + self.sticks.shape[1]
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, 32, 1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten(), nn.Linear(48*4*5, 128), nn.LayerNorm(128),
        )
        self.recurrent = nn.GRU(128 + global_dim + controls, width, batch_first=True)
        self.intent = nn.Sequential(nn.Linear(controls + 1, 64), nn.SiLU(), nn.Linear(64, width))
        self.context = nn.Sequential(nn.Linear(width*2, width), nn.LayerNorm(width), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(2*controls + 1, width), nn.LayerNorm(width), nn.SiLU())
        self.interact = nn.Sequential(nn.Linear(2*width, width), nn.LayerNorm(width), nn.SiLU())
        self.base = nn.Linear(width, output_dim)
        self.effect = nn.Linear(width, output_dim, bias=False)
        self.blind = nn.Sequential(nn.Linear(width*2, width), nn.LayerNorm(width), nn.SiLU(),
                                   nn.Linear(width, output_dim, bias=False))

    def pad(self, commands):
        return torch.cat((self.sticks[commands[..., 0].long()], commands[..., 1:].float()), -1)

    def state(self, patches, global_view, past):
        """The last observed frame precedes the decision. The pad in that slot is still unknown."""
        b, h = patches.shape[:2]
        if h != self.history or past.shape[1] != h-1:
            raise ValueError("each history needs one more frame than executed commands")
        visual = self.spatial(patches.flatten(0, 1)).reshape(b, h, -1)
        prev = F.pad(self.pad(past), (0, 0, 1, 0))
        seq = torch.cat((visual, global_view, prev), -1)
        return self.recurrent(seq.float())[0][:, -1]

    def situation(self, state, original, hold):
        intent = self.intent(torch.cat((self.pad(original), hold[:, None].float().log()), -1))
        return self.context(torch.cat((state, intent), -1)), intent

    def actions(self, candidates):
        codes = self.pad(candidates)
        delegate = torch.zeros_like(codes[..., :1])
        delegate[:, 0] = 1
        return self.action(torch.cat((codes, codes - codes[:, :1], delegate), -1))

    def design(self, state, candidates, hold):
        z, intent = self.situation(state, candidates[:, 0], hold)
        a = self.actions(candidates)
        interaction = self.interact(torch.cat((a, a * z[:, None]), -1))
        return z, interaction, torch.cat((a, a * intent[:, None]), -1)

    def forecast(self, state, candidates, hold, mu, chosen):
        z, interaction, blind = self.design(state, candidates, hold)
        chosen = chosen.long()
        rows = torch.arange(len(state), device=state.device)
        delta = center(interaction.float(), mu)[rows, chosen]
        # The control sees the pad choices, duration and nominal offer only.
        blind = center(self.blind(blind.detach()).float(), mu)[rows, chosen]
        return self.base(z).float(), self.effect(delta).float(), blind

    def immediate(self, state, executed):
        return self.base(self.situation(state, executed, executed.new_ones(len(state)))[0]).float()
