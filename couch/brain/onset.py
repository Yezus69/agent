"""Learn to recognize the onset of a sustained control from recent visual change."""

import numpy as np
import torch
from torch import nn

from couch.adapter.base import STICK
from couch.brain.reentry import ReentryArm


def change(previous, current):
    delta = (current.float() - previous.float()).abs().mean(-1).flatten(-2)
    levels = (0, *(1 << i for i in range(8)))
    return torch.stack([(delta > v).sum(-1) for v in levels], -1).float().log1p()


class Onset(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Linear((width + 1) * 9, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1),
        )

    def forward(self, history):
        windows = history.unfold(1, self.width + 1, 1).transpose(-1, -2)
        return self.net(windows.flatten(2)).squeeze(-1)


class Feedback:
    def __init__(self, state, device):
        self.model = Onset(state["width"])
        self.model.load_state_dict(state["weights"])
        self.model.to(device).eval()
        self.cut = state["cut"]
        self.stride = state["stride"]
        self.device = device

    def reset(self, n, controls):
        w = self.model.width
        self.pads = np.zeros((n, 3*w, controls), dtype=np.uint8)
        self.previous = None
        self.history = torch.zeros(n, 2*w, 9, device=self.device)

    def record(self, requests):
        self.pads = np.roll(self.pads, -1, axis=1)
        self.pads[:, -1] = requests

    @torch.inference_mode()
    def estimate(self, frames, first):
        w = self.model.width
        self.pads[first] = 0
        current = torch.as_tensor(frames[:, ::self.stride, ::self.stride], device=self.device)
        if self.previous is not None:
            self.history = self.history.roll(-1, 1)
            self.history[:, -1] = change(self.previous, current)
        self.previous = current.clone()
        rest, move = self.pads[:, :-w], self.pads[:, -w:]
        ready = (rest[:, :, 0] == STICK["center"]).all(1) & ~rest[:, :, 1:].any((1, 2))
        ready &= (move[:, 0, 0] != STICK["center"]) & (move == move[:, :1]).all((1, 2))
        lag = torch.zeros(len(frames), dtype=torch.long, device=self.device)
        if ready.any():
            indices = torch.as_tensor(np.flatnonzero(ready), device=self.device)
            prob = self.model(self.history[indices]).softmax(-1)
            confidence, delay = prob.max(1)
            lag[indices] = torch.where(confidence >= self.cut, delay, 0)
        return lag


class OnsetArm(ReentryArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.feedback = Feedback(state["onset"], self.device)

    def reset(self, n):
        super().reset(n)
        self.feedback.reset(n, self.n_buttons + 1)

    @torch.inference_mode()
    def act(self, frames, first):
        lag = self.feedback.estimate(frames, np.asarray(first, dtype=bool))
        self.extension = lag.masked_fill(self.age >= 0, 0)
        self.clock.sub_(self.extension)
        output = super().act(frames, first)
        self.feedback.record(output)
        return output
