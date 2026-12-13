"""Learn when to keep moving, settle and operate an actuator while approaching a visual goal."""

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import STICK
from couch.brain.control import ControlArm


def features(motion, goal, evidence, visibility, prior, button, confidence):
    speed = motion[:, :, 0].norm(dim=2).mean(1)
    distance = goal.norm(dim=1)
    return torch.stack((torch.ones_like(distance), distance, evidence, visibility.tanh(), speed,
                        prior.norm(dim=1) - distance, F.cosine_similarity(goal, prior, dim=1),
                        button, confidence), 1)


class ContactArm(ControlArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        self.seed = seed
        self.gestures = {}
        for goal, entry in torch.load(ckpt, map_location="cpu", weights_only=True)["gestures"].items():
            col = buttons.index(entry["button"])
            if not allowed[col] or goal not in self.entities:
                raise ValueError("incompatible interaction")
            self.gestures[goal] = (col + 1, *(entry[k].to(device) for k in ("center", "scale", "weight")))

    def reset(self, n):
        super().reset(n)
        self.prior = self.params.new_zeros(n, 3)
        self.last = self.params.new_zeros(n, self.controls)
        self.rng = np.random.default_rng([self.seed, 663710])

    def observe(self, pads):
        super().observe(pads)
        self.last.copy_(torch.as_tensor(pads, device=self.device))

    def propose(self, frames):
        move, goal, sign, value, visibility = super().propose(frames)
        if self.request in self.gestures:
            col, center, scale, weight = self.gestures[self.request]
            x = features(move, goal, value, visibility, self.prior, self.last[:, col], self.confidence)
            self.x = (x - center) / scale
            self.prob = torch.softmax(self.x @ weight, 1)
            self.prior = torch.where(torch.as_tensor(self.arrived, device=goal.device)[:, None], goal, 0.)
        return move, goal, sign, value, visibility

    @torch.inference_mode()
    def act(self, frames, first):
        if first.any():
            self.prior[first] = 0
            self.last[first] = 0
        pads = super().act(frames, first)
        if self.request not in self.gestures:
            return pads
        # One independent draw per row, including rows where a different skill is active.
        draw = self.rng.random((len(frames), 1))
        self.mode = np.full(len(frames), -1, np.int8)
        if self.arrived.any():
            active = self.arrived & (self.confidence >= 0).cpu().numpy()
            choices = (draw > self.prob.cpu().numpy().cumsum(1)).sum(1).clip(0, 3)
            self.mode[active] = choices[active]
            pads[active & (choices % 2 != 0), 0] = STICK["center"]
            pads[active & (choices >= 2), self.gestures[self.request][0]] = 1
        return pads
