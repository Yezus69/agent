"""A shared motor policy with visual choice at the first disagreement between its heads."""

import math

import numpy as np
import torch
from torch import nn

from couch.adapter.base import CELLS
from couch.brain.rehearsal import decode, goal_code


class Motor(nn.Module):
    def __init__(self, buttons, options):
        super().__init__()
        self.register_buffer("omega", math.pi * torch.rand(128).square())
        self.net = nn.Sequential(
            nn.Linear(256 + 128, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, options * (CELLS + buttons)), nn.Unflatten(1, (options, CELLS + buttons)),
        )

    def forward(self, clock, goal):
        phase = clock.float()[:, None] * self.omega
        return self.net(torch.cat((phase.cos(), phase.sin(), goal), dim=1))


def fit_value(clips, outcomes, index=None):
    """Interpolate measured returns with a radial basis network and a constant bias."""
    x = torch.as_tensor(clips).flatten(1)
    if index is None:
        index = torch.where((x != x[0]).any(0))[0]
    else:
        index = torch.as_tensor(index, dtype=torch.long)
    if not len(index):
        raise ValueError("identical observations cannot identify a choice")
    x = x[:, index].double() / 255
    mean = x.mean(0)
    x -= mean
    n = len(x)
    design = torch.ones(n + 1, n + 1, dtype=torch.double)
    design[:n, :n] = torch.cdist(x, x)
    design[n, n] = 0
    targets = torch.zeros(n + 1, outcomes.shape[1], dtype=torch.double)
    targets[:n] = torch.as_tensor(outcomes)
    coef = torch.linalg.pinv(design, hermitian=True) @ targets
    return dict(index=index, mean=mean.float(), proj=(-2*x.T).float(), bias=x.square().sum(1).float(),
                readout=coef[:-1].float(), intercept=coef[-1].float(), fixed=targets[:-1].mean(0).float())


def values(net, inputs):
    x = inputs.flatten(1)[:, net["index"]].float() / 255 - net["mean"]
    dist2 = x.square().sum(1, keepdim=True) + x @ net["proj"] + net["bias"]
    return dist2.clamp_min(0).sqrt() @ net["readout"] + net["intercept"]


class OptionArm:
    fixed = False
    fixed_repair = False

    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.value = {k: v.to(device) for k, v in ck["value"].items()}
        self.repair = {k: v.to(device) for k, v in ck.get("repair", {}).items()}
        self.motor = Motor(len(ck["buttons"]), len(self.value["fixed"]) * (2 if self.repair else 1))
        self.motor.load_state_dict(ck["motor"])
        self.motor.to(device).eval()
        self.shape = ck["clip_shape"]
        self.n_buttons = len(buttons)
        self.cols = [1 + buttons.index(k) for k in ck["buttons"]]
        if not all(allowed[i-1] for i in self.cols):
            raise ValueError("a trained button is disabled")
        self.set_task(ck["goal"])

    def set_task(self, goal):
        self.goal_text = goal
        self.goal = goal_code(goal, self.device)

    def reset(self, n):
        self.clock = torch.zeros(n, dtype=torch.long, device=self.device)
        self.choice = torch.full_like(self.clock, -1)
        if self.repair:
            self.corrected = torch.full_like(self.clock, -1)
        self.history = torch.zeros((n, *self.shape), dtype=torch.uint8, device=self.device)
        self.cursor = 0

    def warm(self, frames):
        self.act(frames, np.ones(len(frames), bool))
        if len(self.value["fixed"]) > 1:
            values(self.value, self.history)
        if self.repair:
            self.repair_scores(self.history)

    def repair_scores(self, clips):
        w = self.repair["weight"]
        return clips[:, -len(w):].flatten(1).float() @ w.flatten() + self.repair["bias"]

    def select(self, decide, scores):
        self.choice[decide] = scores.argmax(-1)

    @torch.inference_mode()
    def act(self, frames, first):
        n = len(frames)
        reset = torch.as_tensor(first, device=self.device, dtype=torch.bool)
        self.clock.masked_fill_(reset, 0)
        self.choice.masked_fill_(reset, -1)
        self.history[reset] = 0
        length, h, w, _ = self.shape
        sy, sx = frames.shape[1] // h, frames.shape[2] // w
        obs = frames[:, ::sy, ::sx]
        self.history[:, self.cursor] = torch.as_tensor(obs, device=self.device)
        self.cursor = (self.cursor + 1) % length
        logits = self.motor(self.clock, self.goal.expand(n, -1))
        actions = decode(logits.flatten(0, 1)).reshape(n, logits.size(1), -1)
        if self.repair:
            actions, proposed = actions.chunk(2, dim=1)
        decide = (self.choice < 0) & (actions != actions[:, :1]).flatten(1).any(1)
        if decide.any():
            clips = self.history[decide].roll(-self.cursor, dims=1)
            score = self.value["fixed"] if self.fixed else values(self.value, clips)
            self.select(decide, score)
        self.clock.add_(1)
        rows = torch.arange(n, device=self.device), self.choice.clamp_min(0)
        chosen = actions[rows]
        if self.repair:
            self.corrected.masked_fill_(reset, -1)
            alternate = proposed[rows]
            branch = (self.corrected < 0) & (alternate != chosen).any(1)
            if branch.any():
                if self.fixed_repair:
                    score = self.repair["fixed"]
                else:
                    score = self.repair_scores(self.history[branch].roll(-self.cursor, dims=1))
                self.corrected[branch] = (score > 0).long()
            chosen = torch.where((self.corrected == 1)[:, None], alternate, chosen)
        output = np.zeros((n, 1 + self.n_buttons), np.uint8)
        output[:, [0, *self.cols]] = chosen.cpu().numpy()
        return output


class FixedArm(OptionArm):
    fixed = True


class FixedRepairArm(OptionArm):
    fixed_repair = True
