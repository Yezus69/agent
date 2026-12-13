"""Control a physical interaction relative to a moving object."""
import torch
from torch.nn import functional as F
from couch.adapter.base import STICK
from couch.brain.control import Locator, sample
from couch.brain.terrain import TerrainArm, classify


def center(box):
    return torch.stack(((box[:, 0]+box[:, 2])*.5, box[:, 3]), 1)


def relative(body, target, axes):
    return (center(target)-center(body))*axes/(target[:, 2:4]-target[:, :2]).abs().clamp_min(1/240)


def heading(grid, box, locations, state):
    xy = torch.lerp(box[:, None, :2], box[:, None, 2:4], locations)
    points = sample(grid.permute(0, 3, 1, 2), xy).transpose(1, 2)
    code = F.normalize((points - state["mu"]).flatten(1), dim=1)
    return code @ state["w"] + state["base"]


def approach(g, facing, side, strategy, start):
    sign, distance, reach, accept, curve, settle, wait, power = strategy.unbind(1)
    gap = g.norm(dim=-1)
    ray = F.normalize(g, dim=-1)
    tangent = torch.stack((-ray[:, 1], ray[:, 0]), 1)
    alignment = F.cosine_similarity(g, facing, dim=1)
    if side == "front":
        alignment = -alignment
    elif side == "side":
        alignment = 1-2*alignment.abs()
    elif side == "either":
        alignment = torch.ones_like(alignment)
    aligned = alignment >= accept
    tilt = torch.where(aligned, 0., torch.atan2(curve, gap-distance)*sign)
    direction = tilt.cos()[:, None]*ray + tilt.sin()[:, None]*tangent
    operate = aligned & (gap <= reach)
    stationary = (gap > start) & wait.bool()
    speed = torch.where(stationary, 0., torch.where((gap <= distance) | operate, .5, power))
    return direction*speed[:, None], operate, operate & (settle > .5)


class InteractionArm(TerrainArm):
    recurrent = TerrainArm.recurrent + ("seen_message", "previous_use", "line", "material_history", "was_back", "back")

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        self.task = self.nav["interaction"]
        self.parts = []
        for k in ("player", "target"):
            detector = Locator()
            detector.load_state_dict(self.task[k])
            self.parts.append(detector.to(device).eval())
        self.button = buttons.index(self.task["button"])+1
        if not allowed[self.button-1] or self.task['side'] not in ('front', 'back', 'side', 'either'):
            raise ValueError('incompatible relative action')
        self.samples = self.response.new_tensor([[.25,.25],[.75,.25],[.25,.75],[.75,.75],[.5,.5]]).to(device)

    def reset(self, n):
        super().reset(n)
        self.seen_message = self.phase[:, 0].clone()
        self.previous_use = self.seen_message.clone()
        self.line = self.memory.new_zeros(n, 2)
        self.material_history = self.blocked.clone()
        self.was_back = self.seen_message.clone()
        self.back = self.seen_message.clone()

    def engage(self, pad, grid, z, first, reached):
        target = super().engage(pad.clone(), grid, z, first, reached)
        task = self.task
        text = self.phase[:, 3] & (classify(z, self.nav["notice"]) >= task['text'])
        body, item = (net.locate(grid)[0] for net in self.parts)
        face = heading(grid, item, self.samples, task["orientation"])
        self.seen_message &= ~first
        self.line.masked_fill_(first[:, None], 0)
        self.line = torch.where((self.was_back & self.seen_message)[:, None], face, self.line)
        self.line = F.normalize(self.line + face, dim=1)
        self.seen_message |= text
        self.material_history.masked_fill_(first[:, None], 0)
        self.material_history = torch.roll(self.material_history, -1, 1)
        self.material_history[:, -1] = self.material
        self.was_back = self.back
        self.back = self.seen_message & ~text & (self.material_history.mean(1) >= task['motion'])
        g = relative(body, item, task['axes'])
        cmd, use, settle = approach(g, self.line, task['side'], task['strategy'].expand(len(g), -1), task['start'])
        move = (cmd[:, None]-self.motion.direction[None, :, :2]).square().sum(-1).argmin(1)
        grip = torch.zeros_like(pad)
        grip[:, 0] = torch.where(settle, STICK["center"], move).byte()
        held = self.memory[:, -1, self.inputs.index(self.button)].bool()
        grip[:, self.button] = use & ~held & (~settle | self.previous_use)
        self.previous_use = self.seen_message & ~text & use
        grip = torch.where(self.back[:, None], pad, grip)
        pickup = classify(z, task['carrying']) >= task['carrying']['threshold']
        release = torch.zeros_like(pad)
        release[:, 0] = STICK['center']
        release[:, self.button] = ~held
        grip = torch.where(pickup[:, None], release, grip)
        speak = torch.zeros_like(pad)
        speak[:, 0] = STICK["center"]
        ack = self.actions['ack']
        speak[:, ack] = ~self.memory[:, -1, self.inputs.index(ack)].bool()
        result = torch.where(text[:, None], speak, grip)
        return torch.where(self.seen_message[:, None], result, target)
