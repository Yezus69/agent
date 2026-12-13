"""Low-rank conditional treatment effects for previously discovered visual outcomes."""

import torch
import torch.nn.functional as F

from couch.brain.action_effects import center, outcomes


def normalized(block):
    return F.normalize(block.flatten(1).float(), dim=1)


def observation_features(net, frames, cls, past):
    """Every input is available before assignment. No timing or prior outcome index."""
    with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
        state = net.state(frames, cls, past)
    now = outcomes(frames[:, -1], cls[:, -1])
    old = outcomes(frames[:, 0], cls[:, 0])
    return torch.cat([normalized(state), normalized(now), normalized(now - old)], 1)


def control_features(net, past, candidates, hold):
    pads = net.pad(candidates)
    current = pads[:, 0]
    context = torch.cat([torch.ones_like(current[:, :1]), normalized(current), normalized(net.pad(past)),
                         hold[:, None].float().log()], 1)
    change = pads - current[:, None]
    forced = torch.ones_like(change[..., :1])
    forced[:, 0] = 0
    # Shared stick direction, strength, button changes, and size of deviation.
    edits = torch.cat([forced, change, change.abs()], dim=-1)
    return context, edits


def estimate(vision, controls, edits, mu, model):
    """Output [batch, alternatives, goals] estimates and the corresponding blind effects."""
    u = torch.cat([controls, vision], 1)
    v = u @ model["base"]
    arms = center(edits, mu)
    blind = torch.einsum("bi,ijg->bjg", controls, model["blind"])
    interaction = torch.einsum("bi,ijg->bjg", vision, model["interaction"])
    return v, arms @ blind, arms @ interaction


def relative_effect(vision, controls, edits, model):
    """Contrast with continuing, including uncertainty from deleting independent launches."""
    u = torch.cat([controls, vision], 1)
    theta = model["draws"]
    coefficients = torch.einsum("bi,mijg->bjgm", u, theta)
    return torch.einsum("baj,bjgm->bagm", edits - edits[:, :1], coefficients)
