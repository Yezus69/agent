"""A shared goal-conditioned visual policy for returning to learned outcomes."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from couch.adapter.base import STICK
from couch.brain.pulses import PulseArm


def observe(frames, stride):
    samples = frames[:, ::stride, ::stride].copy()
    return torch.from_numpy(samples).flatten(1).float() / 127.5 - 1


class SkillNet(nn.Module):
    def __init__(self, pixels, commands, width=192):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(pixels, width), nn.LayerNorm(width), nn.SiLU())
        self.change = nn.Sequential(nn.Linear(pixels, width//2, bias=False), nn.LayerNorm(width//2), nn.SiLU())
        self.read = nn.Sequential(
            nn.Linear(width*3 + width//2, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, commands+1),
        )

    def forward(self, current, previous, goal, task=None):
        visual = self.view(current)
        if task is not None:
            # Dense selection avoids repeated-index gradient accumulation across CPU workers.
            goal = F.one_hot(task, num_classes=len(goal)).to(current.dtype) @ self.view(goal)
        motion = self.change(current - previous)
        joint = torch.cat((visual, motion, goal, visual * goal), 1)
        scores = self.read(joint)
        return scores[:, :-1], scores[:, -1]


class SkillArm(PulseArm):
    """Use the learned opening, then predict a joint pad and an arrival signal from pixels."""

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, map_location="cpu", weights_only=True)["skills"]
        self.net = SkillNet(*data["shape"])
        self.net.load_state_dict(data["weights"])
        self.net.to(device).eval()
        self.stride = data["stride"]
        self.commands = data["commands"].numpy()
        self.goals = data["goals"]
        self.embeddings = data["embeddings"].to(device)
        self.set_task(self.goals[-1])

    def set_task(self, goal):
        self.target = self.embeddings[self.goals.index(goal)]
        self.goal_text = goal

    def reset(self, n):
        super().reset(n)
        self.seen = np.zeros((n, self.policy.recognize.out_features), bool)
        self.settle = np.full(n, -1)
        self.motion_ready = np.zeros(n, bool)
        self.arrival = np.zeros(n, np.float32)
        self.previous = None

    @torch.inference_mode()
    def act(self, frames, first):
        self.seen[first] = False
        self.settle[first] = -1
        self.arrival[first] = 0
        out = super().act(frames, first)
        firing = (self.left == self.span).cpu().numpy()
        if firing.any():
            sy, sx = (max(1, n//m) for n, m in zip(frames.shape[1:3], self.size, strict=True))
            obs = torch.as_tensor(frames[firing, ::sy, ::sx], device=self.device)
            label = self.policy(obs)[0].argmax(1).cpu().numpy()
            self.seen[np.flatnonzero(firing), label] = True
        entered = (self.settle < 0) & self.seen.all(1) & (self.left.cpu().numpy() == 0)
        self.settle[entered] = self.span
        self.motion_ready = self.settle == 0
        waiting = self.settle > 0
        out[waiting] = 0
        out[waiting, 0] = STICK["center"]
        self.settle[waiting] -= 1
        if waiting.any() or self.motion_ready.any():
            x = observe(frames, self.stride).to(self.device)
            goal = self.target.expand(len(frames), -1)
            logits, done = self.net(x, self.previous if self.previous is not None else x, goal)
            active = self.motion_ready
            self.arrival[active] = done.sigmoid().cpu().numpy()[active]
            out[np.ix_(active, self.cols)] = self.commands[logits.argmax(1).cpu().numpy()[active]]
            self.previous = x
        return out
