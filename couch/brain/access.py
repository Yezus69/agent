"""Visual pulse selection and visual handoff to an existing controller."""

import numpy as np
import torch
from torch import nn

from couch.adapter.base import CELLS, STICK
from couch.brain.reentry import ReentryArm
from couch.brain.rehearsal import decode


class Access(nn.Module):
    def __init__(self, pixels, classes, controls):
        super().__init__()
        self.recognize = nn.Linear(pixels, classes)
        self.readout = nn.Linear(classes, CELLS + controls, bias=False)

    def forward(self, frames):
        x = frames.flatten(1).float()/255
        scores = self.recognize(x) - x.square().sum(1, keepdim=True)
        classes = nn.functional.one_hot(scores.argmax(1), scores.size(1)).float()
        return scores, self.readout(classes)


class AccessArm(ReentryArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)["access"]
        self.access_stride = state["stride"]
        self.span = state["span"]
        self.access = Access(*state["shape"])
        self.access.load_state_dict(state["weights"])
        self.access.to(device).eval()
        self.join = state["join"].to(device)
        self.radius = state["radius"]
        self.phase = state["phase"]
        frame = int(np.prod(self.shape[1:]))
        steps, self.columns = self.value["index"] // frame, self.value["index"] % frame
        self.group = nn.functional.one_hot(steps.unique(return_inverse=True)[1]).float()
        self.centers = (self.value["mean"][:, None] - self.value["proj"]/2).T
        fitted = torch.cdist(self.centers, self.centers) @ self.value["readout"] + self.value["intercept"]
        self.options = fitted.argmax(1)

    def select(self, decide, scores):
        # The new prefix can expose the old decision cues at different speeds.
        # Match each prototype in order, allowing skipped and repeated frames.
        frames = self.history[decide].roll(-self.cursor, dims=1).flatten(2)
        x = frames[:, :, self.columns].float()/255
        cost = (x[:, None] - self.centers[None, :, None]).square() @ self.group
        path = cost[..., 0]
        for local in cost[..., 1:].unbind(-1):
            path = path.cummin(2).values + local
        self.choice[decide] = self.options[path.amin(2).argmin(1)]

    def reset(self, n):
        super().reset(n)
        self.linked = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.left = torch.zeros_like(self.clock)
        self.burst = torch.zeros(n, 1+len(self.cols), dtype=torch.uint8, device=self.device)
        self.observations = torch.zeros(n, *self.join.shape, device=self.device)

    @torch.inference_mode()
    def act(self, frames, first):
        reset = torch.as_tensor(first, dtype=torch.bool, device=self.device)
        self.linked[reset] = False
        self.left[reset] = 0
        if self.linked.all():
            return super().act(frames, first)
        self.observations[reset] = 0
        obs = torch.as_tensor(frames[:, ::self.access_stride, ::self.access_stride], device=self.device)
        self.observations = self.observations.roll(-1, 1)
        self.observations[:, -1] = obs.flatten(1)
        arrived = (self.observations-self.join).square().mean((1, 2)) <= self.radius
        self.clock[~self.linked] = 0
        self.clock[arrived & ~self.linked] = self.phase
        self.linked |= arrived
        out = super().act(frames, first)
        scores, logits = self.access(obs)
        issue = (self.left == 0) & (scores.amax(1) > 0)
        self.burst[issue] = decode(logits[issue])
        self.left[issue] = self.span+1
        pending = ~self.linked
        out[pending.cpu().numpy()] = 0
        out[pending.cpu().numpy(), 0] = STICK["center"]
        active = pending & (self.left > 1)
        out[np.ix_(active.cpu().numpy(), [0, *self.cols])] = self.burst[active].cpu().numpy()
        self.left.sub_(1).clamp_min_(0)
        return out
