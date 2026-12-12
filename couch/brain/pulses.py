"""Run a learned initiation policy without a reference clip or a downstream task."""

import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.access import Access
from couch.brain.rehearsal import decode


class PulseArm:
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = data["access"]
        self.device = device
        self.size = data["size"]
        self.span = state["span"]
        self.controls = len(buttons)+1
        self.cols = [0, *(1+buttons.index(k) for k in data["buttons"])]
        if any(not allowed[i-1] for i in self.cols[1:]):
            raise ValueError("a learned control is disabled")
        self.policy = Access(*state["shape"])
        self.policy.load_state_dict(state["weights"])
        self.policy.to(device).eval()

    def reset(self, n):
        self.left = torch.zeros(n, dtype=torch.long, device=self.device)
        self.pad = torch.zeros(n, len(self.cols), dtype=torch.uint8, device=self.device)

    @torch.inference_mode()
    def act(self, frames, first):
        self.left[torch.as_tensor(first, dtype=torch.bool, device=self.device)] = 0
        sy, sx = (max(1, n//m) for n, m in zip(frames.shape[1:3], self.size, strict=True))
        obs = torch.as_tensor(frames[:, ::sy, ::sx], device=self.device)
        scores, logits = self.policy(obs)
        issue = (self.left == 0) & (scores.amax(1) > 0)
        self.pad[issue] = decode(logits[issue])
        self.left[issue] = self.span+1
        active = self.left > 1
        out = np.zeros((len(frames), self.controls), dtype=np.uint8)
        out[:, 0] = STICK["center"]
        out[np.ix_(active.cpu().numpy(), self.cols)] = self.pad[active].cpu().numpy()
        self.left.sub_(1).clamp_min_(0)
        return out
