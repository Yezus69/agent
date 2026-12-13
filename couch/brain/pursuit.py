"""Recognize a change of objective and transfer visual approach to the new object."""

import torch
from torch.nn import functional as F

from couch.adapter.base import STICK
from couch.brain.control import Locator, patches
from couch.brain.relative import InteractionArm
from couch.brain.terrain import classify


def color_code(rgb):
    r, g, b = (rgb.long() // 16).unbind(-1)
    return 256*r + 16*g + b


def coordinates(rgb):
    h, w = rgb.shape[1:3]
    y = (torch.arange(h, device=rgb.device) + .5) / h
    x = (torch.arange(w, device=rgb.device) + .5) / w
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)


def locate(codes, xy, box, model, patch):
    """Refine a coarse visual token using evidence at the original pixel resolution."""
    center = (box[:, :2] + box[:, 2:4]) * .5
    size = (box[:, 2:4] - box[:, :2]).abs()
    sigma = (size.square() + patch**2).sqrt()
    error = (xy - center[:, None, None]) / sigma[:, None, None]
    score = model["code"][codes] * torch.exp(-.5 * error.square().sum(-1))
    weight = score / score.sum((1, 2)).clamp_min(1e-12)[:, None, None]
    mean = (weight[..., None]*xy).sum((1, 2))
    variance = (weight[..., None]*(xy - mean[:, None, None]).square()).sum((1, 2))
    return mean + model["offset"] * (variance + 1/(12*xy.shape[0]**2)).sqrt()


def detectors(skill, device):
    sensors = []
    for name in ("self", "item"):
        model = Locator()
        model.load_state_dict(skill["references"][name]["net"])
        sensors.append(model.to(device).eval())
    return sensors


def track(grid, rgb, skill, sensors, axes, available):
    (body, vis), (item, score) = (net.locate(grid) for net in sensors)
    refs = skill["references"]
    visible = available & (vis >= refs["self"]["threshold"]) & (score >= refs["item"]["threshold"])
    xy, codes = coordinates(rgb), color_code(rgb)
    a, b = (locate(codes, xy, box, model, 1/grid.shape[2])
            for box, model in zip((body, item), skill["colors"], strict=True))
    scale = (body[:, 2:4] - body[:, :2]).norm(dim=-1, keepdim=True).clamp_min(1/max(grid.shape[1:3]))
    return (b-a) * axes / scale, visible


def steer(displacement, recent, directions, reflect=False):
    speed = displacement.norm(dim=1, keepdim=True).clamp_max(1)
    aim = F.normalize(displacement, dim=1) * speed * recent.amax(1, keepdim=True)
    if reflect:
        aim[:, 0] *= -1
    return (aim[:, None] - directions[None, :, :2]).square().sum(-1).argmin(1)


class PursuitArm(InteractionArm):
    recurrent = InteractionArm.recurrent + (
        "coupling", "tried", "opportunity", "pursuing", "displacement", "recent", "pressed",
    )

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        self.transfer = self.nav["pursue"]
        self.references = detectors(self.transfer, device)
        self.contact = buttons.index(self.transfer["response"]) + 1
        if not allowed[self.contact-1]:
            raise ValueError("unavailable response")

    def reset(self, n):
        super().reset(n)
        self.coupling = self.blocked.clone()
        self.recent = self.blocked.clone()
        self.tried = self.seen_message.clone()
        self.opportunity = self.seen_message.clone()
        self.pursuing = self.seen_message.clone()
        self.pressed = self.seen_message.clone()
        self.displacement = self.memory.new_zeros(n, 2)

    def engage(self, pad, grid, z, first, reached):
        out = super().engage(pad, grid, z, first, reached)
        visible, present = (net.locate(grid)[1] for net in self.parts)
        talking = classify(z, self.nav["notice"]) >= self.task["text"]
        held = self.memory[:, -1, self.inputs.index(self.button)].bool()
        self.tried = (self.tried | held) & self.seen_message & ~self.back & ~talking & ~first
        evidence = classify(z, self.task["carrying"]) * (-visible).sigmoid() * present.sigmoid()
        self.coupling.masked_fill_(first[:, None], 0)
        self.coupling = torch.roll(self.coupling, -1, 1)
        self.coupling[:, -1] = evidence
        cut = self.transfer["carry"]
        release = self.tried & (evidence > cut[1]) & (self.coupling.mean(1) > cut[2])
        out.masked_fill_(release[:, None], 0)
        out[:, 0] = torch.where(release, STICK["center"], out[:, 0])
        out[:, self.button] |= (release & ~held).byte()
        return out

    def decode(self, view, first):
        pad = super().decode(view, first)
        transfer = self.transfer
        notify = transfer["notice"]
        arrived = classify(self.last_view, notify) >= notify["threshold"]
        self.opportunity = (self.opportunity & ~first) | (self.seen_message & arrived)
        rgb = ((view["x_norm"] * self.vision.std + self.vision.mean)*255).round().clamp(0, 255).permute(0, 2, 3, 1)
        delta, observed = track(patches(view), rgb, transfer, self.references, self.task["axes"], self.opportunity)
        self.displacement = torch.where(observed[:, None], delta, self.displacement)
        self.recent.masked_fill_(first[:, None], 0)
        self.recent = torch.roll(self.recent, -1, 1)
        self.recent[:, -1] = observed.float()
        self.pursuing = (self.pursuing & ~first) | observed
        active = self.pursuing & (classify(self.last_view, self.nav["notice"]) < self.task["text"])
        move = steer(self.displacement, self.recent, self.motion.direction)
        pad.masked_fill_(active[:, None], 0)
        pad[:, 0] = torch.where(active, move.byte(), pad[:, 0])
        close = active & observed & (delta.norm(dim=-1) <= transfer["radius"])
        self.pressed = close if transfer["hold"] else close & ~self.pressed
        pad[:, self.contact] |= self.pressed.byte()
        return pad
