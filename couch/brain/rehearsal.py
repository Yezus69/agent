import hashlib
import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from couch.adapter.base import CELLS

SIZE = (24, 32)


def goal_code(text, device):
    digest = hashlib.sha256(text.strip().encode()).digest()
    bits = np.unpackbits(np.frombuffer(digest, np.uint8))[:128]
    return torch.tensor(bits, device=device, dtype=torch.float32) * 2 - 1


def vision(frames, device):
    rgb = torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float()
    return F.adaptive_avg_pool2d(rgb, SIZE) / 127.5 - 1


class RehearsalNet(nn.Module):
    def __init__(self, n_buttons):
        super().__init__()
        self.register_buffer("omega", math.pi * torch.rand(128).square())
        self.eye = nn.Sequential(
            nn.Conv2d(6, 16, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 4, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(24 * 6 * 8, 256), nn.LayerNorm(256),
        )
        self.policy = nn.Sequential(
            nn.Linear(256 + 256 + 128, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, CELLS + n_buttons),
        )

    def forward(self, frame, previous, tick, goal):
        visual = self.eye(torch.cat((frame, frame - previous), dim=1))
        phase = tick.float()[:, None] * self.omega
        features = F.dropout(visual, training=self.training)
        return self.policy(torch.cat((features, phase.cos(), phase.sin(), goal), dim=1))


def decode(logits):
    stick = logits[:, :CELLS].argmax(dim=1, keepdim=True)
    return torch.cat((stick, logits[:, CELLS:] > 0), dim=1).byte()


class RehearsalArm:
    def __init__(self, ckpt, buttons=None, allowed=None, device=None, seed=0, goal=None, offset=None):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        names = ck["buttons"]
        self.buttons = tuple(names if buttons is None else buttons)
        self.net = RehearsalNet(len(names))
        self.net.load_state_dict(ck["model"])
        self.net.to(self.device).eval()
        self.set_task(goal if goal is not None else os.getenv("REHEARSAL_GOAL", ck["goal"]))
        self.offset = int(os.getenv("REHEARSAL_OFFSET", ck["offset"]) if offset is None else offset)
        mask = np.ones(len(self.buttons), bool) if allowed is None else np.asarray(allowed)
        if mask.dtype != bool:
            mask = np.isin(np.arange(len(self.buttons)), mask)
        self.pairs = [(1 + i, 1 + names.index(b)) for i, b in enumerate(self.buttons) if mask[i] and b in names]

    def set_task(self, goal):
        self.goal_text = goal
        self.goal = goal_code(goal, self.device)

    def reset(self, n):
        self.clock = torch.full((n,), self.offset, dtype=torch.long, device=self.device)
        self.prev = None

    @torch.inference_mode()
    def warm(self, frames):
        self.act(frames, np.ones(len(frames), bool))
        self.reset(len(frames))

    @torch.inference_mode()
    def act(self, frames, first):
        n = len(frames)
        now = vision(frames, self.device)
        reset = torch.as_tensor(first, device=self.device, dtype=torch.bool)
        self.clock.masked_fill_(reset, self.offset)
        previous = now if self.prev is None else torch.where(reset[:, None, None, None], now, self.prev)
        prediction = decode(self.net(now, previous, self.clock, self.goal.expand(n, -1))).cpu().numpy()
        self.prev = now
        self.clock.add_(1)
        pad = np.zeros((n, 1 + len(self.buttons)), np.uint8)
        pad[:, 0] = prediction[:, 0]
        for dst, src in self.pairs:
            pad[:, dst] = prediction[:, src]
        return pad
