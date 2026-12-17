import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from couch.adapter.base import CELLS, STICK
from couch.brain.agency import ResponseArm
from couch.brain.landmark import LandmarkArm, decode


class Motor(nn.Module):
    def __init__(self, goals, ticks, buttons, width=128):
        super().__init__()
        self.goal = nn.Embedding(goals, width)
        self.phase = nn.Embedding(ticks, width)
        self.pad = nn.Linear(width, CELLS + buttons)

    def forward(self, goal, phase):
        return self.pad(self.goal(goal) * self.phase(phase))


class Onset(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(16 * 16, 1)

    def forward(self, previous, current):
        diff = (current.float() - previous.float()).abs().mean(3, keepdim=True)
        x = F.adaptive_avg_pool2d(diff.permute(0, 3, 1, 2), 16)
        return self.readout(torch.log1p(x.flatten(1))).squeeze(1)


class RepertoireArm(ResponseArm):
    feedback = True

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        pack = torch.load(ckpt, weights_only=True, map_location="cpu")["repertoire"]
        self.starts = pack["starts"]
        self.goals = pack["goals"]
        self.motor = Motor(len(self.goals), pack["ticks"], len(buttons))
        self.motor.load_state_dict(pack["motor"])
        self.motor.to(device).eval()
        self.onset = Onset()
        self.onset.load_state_dict(pack["onset"])
        self.onset.to(device).eval()
        if list(buttons) != pack["buttons"]:
            raise ValueError("different controller layout")

    def set_task(self, goal):
        if not hasattr(self, "starts"):
            return super().set_task(goal)
        context, key = goal.split(" | ", 1)
        prefix, self.release = self.starts[context]
        self.use_prefix = prefix is not None
        if self.use_prefix:
            super().set_task(prefix)
        self.goal_id = self.goals.index(key)
        self.goal_text = goal

    def reset(self, n):
        super().reset(n)
        self.pressed = np.zeros(n, bool)
        self.phase = np.full(n, -1)
        self.prior_rgb = None
        self.start_tick = np.full(n, -1)
        self.tick = 0

    @torch.inference_mode()
    def act(self, frames, first):
        if self.release:
            pads = super().act(frames, first)
            self.pressed[first] = False
            self.pressed |= self.action > 0
            ready = self.pressed & (self.action == 0)
        else:
            pads = LandmarkArm.act(self, frames, first)
            ready = self.age > self.span + len(self.head["blind"]) if self.use_prefix else self.motion_ready
        self.phase[first] = -1
        self.start_tick[first] = -1
        begin = (self.phase < 0) & ready
        self.start_tick[begin] = self.tick
        self.tick += 1
        active = (self.phase >= 0) | begin
        if not active.any():
            return pads
        advance = self.phase >= 0
        if self.feedback:
            rgb = torch.as_tensor(np.ascontiguousarray(frames[:, ::2, ::2]), device=self.device)
            waiting = np.flatnonzero(self.phase == 0)
            if len(waiting):
                logits = self.onset(self.prior_rgb[waiting], rgb[waiting])
                advance[waiting] = logits.cpu().numpy() > 0
            self.prior_rgb = rgb
        self.phase[advance] += 1
        self.phase[begin] = 0
        pads[active] = 0
        pads[active, 0] = STICK["center"]
        moving = active & (self.phase < self.motor.phase.num_embeddings)
        if moving.any():
            t = torch.as_tensor(self.phase[moving], device=self.device)
            command = self.motor(torch.full_like(t, self.goal_id), t)
            pads[moving] = decode(command).cpu().numpy()
        return pads


class TimedArm(RepertoireArm):
    feedback = False
