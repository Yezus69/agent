import numpy as np
import torch
from torch import nn

from couch.adapter.base import CELLS, STICK
from couch.brain.landmark import LandmarkArm


class Revision(nn.Module):
    def __init__(self, pixels, width=128):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(2 * pixels, width), nn.LayerNorm(width), nn.GELU())
        self.intent = nn.Embedding(CELLS, width)
        self.choice = nn.Linear(width, CELLS + 1)

    def forward(self, previous, current, intent):
        x = torch.cat((current, current - previous), dim=-1)
        return self.choice(self.visual(x) * self.intent(intent))


class RevisionArm(LandmarkArm):
    def __init__(self, ckpt, buttons, allowed, device, seed=0):
        super().__init__(ckpt, buttons, allowed, device, seed)
        data = torch.load(ckpt, weights_only=True, map_location="cpu")
        self.revision = Revision(next(iter(self.heads.values()))["projection"].size(0) // 2)
        self.revision.load_state_dict(data["revision"])
        self.supported = data["supported"].numpy()
        self.revision.to(device).eval()

    def reset(self, n):
        super().reset(n)
        self.intent = np.full(n, STICK["center"])

    @torch.inference_mode()
    def act(self, frames, first):
        self.intent[first] = STICK["center"]
        previous = self.previous
        pads = super().act(frames, first)
        active = self.motion_ready
        if not active.any():
            return pads
        begin = active & (self.intent == STICK["center"])
        self.intent[begin] = pads[begin, 0]
        logits = self.revision(previous, self.previous, torch.as_tensor(self.intent, device=self.device))
        decision = logits.argmax(1).cpu().numpy()
        change = active & self.supported[self.intent] & (decision != CELLS)
        pads[change, 0] = decision[change]
        return pads
