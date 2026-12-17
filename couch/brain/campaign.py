"""Inference for the S7 ReentryArm from 097dd7be."""

import hashlib

import numpy as np
import torch
from torch import nn

from couch.adapter.base import CELLS
from couch.brain.landmark import decode


class Motor(nn.Module):
    def __init__(self, weights, buttons):
        super().__init__()
        self.register_buffer("omega", torch.empty_like(weights["omega"]))
        width = weights["net.4.bias"].numel()
        self.net = nn.Sequential(
            nn.Linear(384, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, width), nn.Unflatten(1, (-1, CELLS + buttons)),
        )
        self.load_state_dict(weights)

    def forward(self, clock, goal):
        phase = clock.float()[:, None] * self.omega
        return self.net(torch.cat((phase.cos(), phase.sin(), goal.expand(len(clock), -1)), dim=1))


class CampaignArm:
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.device = torch.device(device)
        self.n_buttons = len(buttons)
        self.cols = [1 + buttons.index(k) for k in ck["buttons"]]
        if not all(allowed[i-1] for i in self.cols):
            raise ValueError("a trained button is disabled")
        self.shape = ck["clip_shape"]
        self.value = {k: v.to(device) for k, v in ck["value"].items()}
        self.repair = {k: v.to(device) for k, v in ck["repair"].items()}
        state = ck["reentry"]
        self.keys = state["keys"].to(device)
        self.cut = state["cut"].to(device)
        self.stride = state["stride"]
        self.duration = state["duration"]
        self.motor = Motor(ck["motor"], len(self.cols)).to(device).eval()
        self.resume_motor = Motor(state["motor"], len(self.cols)).to(device).eval()
        self.set_task(ck["goal"])

    def set_task(self, goal):
        self.goal_text = goal
        digest = hashlib.sha256(goal.strip().encode()).digest()
        bits = np.unpackbits(np.frombuffer(digest, np.uint8))[:128]
        self.goal = torch.tensor(bits, device=self.device, dtype=torch.float32) * 2 - 1

    def reset(self, n):
        self.clock = torch.zeros(n, dtype=torch.long, device=self.device)
        self.choice = torch.full_like(self.clock, -1)
        self.corrected = torch.full_like(self.clock, -1)
        self.anchor = torch.full_like(self.clock, -1)
        self.age = torch.full_like(self.clock, -1)
        self.history = torch.zeros((n, *self.shape), dtype=torch.uint8, device=self.device)
        self.cursor = 0
        self.window = torch.zeros((n, *self.keys.shape[1:]), device=self.device)
        self.previous = torch.zeros((n, 2), dtype=torch.bool, device=self.device)

    @torch.inference_mode()
    def warm(self, frames):
        self.act(frames, np.ones(len(frames), bool))
        self.values(self.history)
        self.repair_scores(self.history)
        self.resume_motor(self.clock, self.goal)

    def values(self, clips):
        net = self.value
        x = clips.flatten(1)[:, net["index"]].float() / 255 - net["mean"]
        dist2 = x.square().sum(1, keepdim=True) + x @ net["proj"] + net["bias"]
        return dist2.clamp_min(0).sqrt() @ net["readout"] + net["intercept"]

    def repair_scores(self, clips):
        w = self.repair["weight"]
        return clips[:, -len(w):].flatten(1).float() @ w.flatten() + self.repair["bias"]

    def _reentry(self, frames, reset):
        self.anchor.masked_fill_(reset, -1)
        self.age.masked_fill_(reset, -1)
        self.previous[reset] = False
        self.window[reset] = 0
        self.window = self.window.roll(-1, dims=1)
        sy, sx = self.stride
        self.window[:, -1] = torch.as_tensor(frames[:, ::sy, ::sx], device=self.device).flatten(1)
        x = (self.window - self.window.mean(1, keepdim=True)).flatten(1)
        fired = x @ self.keys.flatten(1).T > x.norm(dim=1, keepdim=True) * self.cut
        interrupt, arrival = (fired & ~self.previous).unbind(1)
        self.previous = fired
        remembered = self.anchor >= 0
        self.age.masked_fill_(interrupt & remembered, 0)
        self.anchor = torch.where(arrival & ~remembered, self.clock, self.anchor)
        resume = arrival & remembered
        self.clock = torch.where(resume, self.anchor, self.clock)
        self.corrected.masked_fill_(resume, -1)
        self.age.masked_fill_(resume, -1)

    @torch.inference_mode()
    def act(self, frames, first):
        n = len(frames)
        reset = torch.as_tensor(first, device=self.device, dtype=torch.bool)
        self._reentry(frames, reset)
        self.clock.masked_fill_(reset, 0)
        self.choice.masked_fill_(reset, -1)
        self.corrected.masked_fill_(reset, -1)
        self.history[reset] = 0
        length, h, w, _ = self.shape
        sy, sx = frames.shape[1] // h, frames.shape[2] // w
        self.history[:, self.cursor] = torch.as_tensor(frames[:, ::sy, ::sx], device=self.device)
        self.cursor = (self.cursor + 1) % length
        logits = self.motor(self.clock, self.goal)
        self.clock.add_(1)
        actions, proposed = decode(logits.flatten(0, 1)).reshape(n, logits.size(1), -1).chunk(2, dim=1)
        decide = (self.choice < 0) & (actions != actions[:, :1]).flatten(1).any(1)
        if decide.any():
            clips = self.history[decide].roll(-self.cursor, dims=1)
            self.choice[decide] = self.values(clips).argmax(-1)
        rows = torch.arange(n, device=self.device), self.choice.clamp_min(0)
        chosen, alternate = actions[rows], proposed[rows]
        branch = (self.corrected < 0) & (alternate != chosen).any(1)
        if branch.any():
            score = self.repair_scores(self.history[branch].roll(-self.cursor, dims=1))
            self.corrected[branch] = (score > 0).long()
        chosen = torch.where((self.corrected == 1)[:, None], alternate, chosen)
        self.age.masked_fill_(self.age >= self.duration, -1)
        active = self.age >= 0
        if active.any():
            logits = self.resume_motor(self.age, self.goal)[:, 0]
            chosen[active] = decode(logits[active])
            self.age.add_(active.long())
        out = np.zeros((n, 1 + self.n_buttons), np.uint8)
        out[:, [0, *self.cols]] = chosen.cpu().numpy()
        return out
