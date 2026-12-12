"""Learn an interrupt and a return cue from recurrent transitions in own play."""

import numpy as np
import torch

from couch.brain.options import Motor, OptionArm
from couch.brain.rehearsal import decode


class ReentryArm(OptionArm):
    confirmed = True

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)["reentry"]
        self.keys = state["keys"].to(device)
        self.cut = state["cut"].to(device)
        self.stride = state["stride"]
        self.duration = state["duration"]
        self.resume_motor = Motor(len(self.cols), 1)
        self.resume_motor.load_state_dict(state["motor"])
        self.resume_motor.to(device).eval()

    def reset(self, n):
        super().reset(n)
        self.anchor = torch.full_like(self.clock, -1)
        self.age = torch.full_like(self.clock, -1)
        self.window = torch.zeros((n, *self.keys.shape[1:]), device=self.device)
        self.previous = torch.zeros((n, 2), dtype=torch.bool, device=self.device)

    def warm(self, frames):
        super().warm(frames)
        self.resume_motor(self.clock, self.goal.expand(len(frames), -1))

    @torch.inference_mode()
    def act(self, frames, first):
        n = len(frames)
        reset = torch.as_tensor(first, device=self.device, dtype=torch.bool)
        self.anchor.masked_fill_(reset, -1)
        self.age.masked_fill_(reset, -1)
        self.previous[reset] = False
        self.window[reset] = 0
        self.window = self.window.roll(-1, dims=1)
        sy, sx = self.stride
        self.window[:, -1] = torch.as_tensor(frames[:, ::sy, ::sx], device=self.device).flatten(1)
        x = (self.window - self.window.mean(1, keepdim=True)).flatten(1)
        score = x @ self.keys.flatten(1).T
        fired = score > x.norm(dim=1, keepdim=True) * self.cut
        interrupt, arrival = (fired & ~self.previous).unbind(1)
        self.previous = fired
        remembered = self.anchor >= 0
        if not self.confirmed:
            arrival = (arrival & ~remembered) | (self.age == self.duration)
        self.age.masked_fill_(interrupt & remembered, 0)
        self.anchor = torch.where(arrival & ~remembered, self.clock, self.anchor)
        resume = arrival & remembered
        self.clock = torch.where(resume, self.anchor, self.clock)
        if self.repair:
            self.corrected.masked_fill_(resume, -1)
        self.age.masked_fill_(resume, -1)
        out = super().act(frames, first)
        self.age.masked_fill_(self.age >= self.duration, -1)
        active = self.age >= 0
        if active.any():
            logits = self.resume_motor(self.age, self.goal.expand(n, -1))[:, 0]
            mask = active.cpu().numpy()
            out[mask] = 0
            out[np.ix_(mask, [0, *self.cols])] = decode(logits[active]).cpu().numpy()
            self.age.add_(active.long())
        return out


class TimedArrivalArm(ReentryArm):
    confirmed = False
