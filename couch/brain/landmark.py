"""Control by matching current visual transitions to successful own movements."""

import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.pulses import PulseArm
from couch.brain.rehearsal import decode


def features(rgb, stride):
    return torch.as_tensor(rgb[:, ::stride, ::stride].copy()).flatten(1).float()/255


class LandmarkArm(PulseArm):
    timed = False

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        ck = torch.load(ckpt, weights_only=True, map_location="cpu")
        self.heads = {name: {k: v.to(device) for k, v in head.items()} for name, head in ck["goals"].items()}
        self.stride = ck["stride"]
        self.set_task(next(iter(self.heads)))

    def set_task(self, goal):
        self.head = self.heads[goal]

    @property
    def motion_ready(self):
        return self.age > self.span

    def reset(self, n):
        super().reset(n)
        self.seen = np.zeros((n, self.policy.recognize.out_features), bool)
        self.age = np.full(n, -1)
        self.previous = None
        self.index = np.full(n, -1)

    @torch.inference_mode()
    def act(self, frames, first):
        self.seen[first] = False
        self.age[first] = -1
        out = super().act(frames, first)
        firing = (self.left == self.span).cpu().numpy()
        if firing.any():
            sy, sx = (n//m for n, m in zip(frames.shape[1:3], self.size, strict=True))
            obs = torch.as_tensor(frames[firing, ::sy, ::sx], device=self.device)
            classes = self.policy(obs)[0].argmax(1).cpu().numpy()
            self.seen[np.flatnonzero(firing), classes] = True
        enter = (self.age < 0) & self.seen.all(1) & (self.left.cpu().numpy() == 0)
        self.age[enter] = 0
        ready = self.age >= 0
        out[ready] = 0
        out[ready, 0] = STICK["center"]
        active = self.age >= self.span
        if ready.any():
            if self.timed:
                self.index = (self.age-self.span).clip(0, len(self.head["blind"])-1)
                output = self.head["blind"][self.index]
            else:
                current = features(frames, self.stride).to(self.device)
                previous = self.previous if self.previous is not None else current
                state = torch.cat((current, previous), dim=1)
                scores = state @ self.head["projection"] + self.head["bias"]
                index = scores.argmax(1)
                self.index = index.cpu().numpy()
                output = self.head["readout"][index]
                self.previous = current
            out[np.ix_(active, self.cols)] = decode(output)[active].cpu().numpy()
            self.age[ready] += 1
        return out


class TimedLandmarkArm(LandmarkArm):
    timed = True
