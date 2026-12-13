"""Adapt a visual policy to the observed response to its own movements."""
import numpy as np
import torch
from torch.nn import functional as F

from couch.adapter.base import STICK, stick_dir
from couch.brain.transfer import TransferArm


def response_features(change, cells):
    x, y = np.array([stick_dir(int(i))[:2] for i in cells]).T
    relative = change / change.sum(1, keepdims=True).clip(min=1e-6)
    return np.c_[x, y, x*y, x*x-y*y, relative, change.mean(1)]


class ResponseArm(TransferArm):
    def __init__(self, ckpt, *args, **kwargs):
        super().__init__(ckpt, *args, **kwargs)
        self.readout = torch.load(ckpt, map_location=self.device, weights_only=True)["sensorimotor"]
        observer = self.readout["observer"]
        self.coeff = observer["weight"].cpu().numpy()
        self.bias = observer["bias"]
        self.window = observer["span"]
        self.guide.net.cmd_out.register_forward_hook(self.choose)

    def choose(self, layer, args, logits):
        adjusted = F.linear(args[0], self.readout["weight"], self.readout["bias"])
        return torch.where(self.delayed[:, None], adjusted, logits)

    def reset(self, n):
        super().reset(n)
        self.delayed = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.changes = np.zeros((n, self.window))
        self.response_count = np.zeros(n, int)
        self.ready = np.zeros(n, bool)
        self.measuring = self.ready.copy()
        self.pending = self.ready.copy()
        self.control = np.full(n, STICK["center"])
        self.sensed = None

    @torch.inference_mode()
    def act(self, frames, first):
        if first.any():
            self.response_count[first] = 0
            self.ready[first] = self.pending[first] = False
            self.delayed[first] = False
        active = self.pending
        if active.any():
            diff = np.abs(frames[active].astype("f") - self.sensed[active])
            self.changes[active, self.response_count[active]] = diff.mean((1, 2, 3))
            self.response_count[active] += 1
            done = active & (self.response_count == self.window)
            if done.any():
                features = response_features(self.changes[done], self.control[done])
                scores = features @ self.coeff + self.bias
                self.delayed[done] = torch.as_tensor(scores > 0, device=self.device)
                self.ready[done] = True
        pad = super().act(frames, first)
        self.measuring = self.alternate & self.guide.motion_ready & ~self.ready
        if self.measuring.any():
            self.sensed = frames.copy()
        return pad

    def observe(self, pads):
        super().observe(pads)
        current = pads[:, 0]
        self.pending = self.measuring & (current != STICK["center"])
        self.response_count[current != self.control] = 0
        self.control = current.copy()
