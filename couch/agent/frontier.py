import numpy as np
import torch
from torch import nn


class Frontier(nn.Module):
    def __init__(self, center, whiten, radius):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("whiten", whiten)
        self.register_buffer("radius", radius)

    @classmethod
    def load(cls, path, device="cpu"):
        with np.load(path) as f:
            return cls(*(torch.as_tensor(f[k], dtype=torch.float32, device=device)
                         for k in ("center", "whiten", "radius"))).eval()

    @torch.no_grad()
    def project(self, pooled):
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            return (pooled.half().float() - self.center) @ self.whiten

    @torch.no_grad()
    def encode(self, tokens):
        return self.project(tokens.float().mean((-3, -2)))

    @staticmethod
    def ring_eligible(ticks, bodies, stored_ticks, stored_bodies, stored):
        stored = torch.as_tensor(stored, dtype=torch.bool)
        ticks, bodies, stored_ticks, stored_bodies = (torch.as_tensor(x, device=stored.device)
                                                      for x in (ticks, bodies, stored_ticks, stored_bodies))
        age = ticks.reshape(-1, 1) - stored_ticks
        return stored & (age > 0) & (age < 3000) & ((bodies.reshape(-1, 1) != stored_bodies) | (age >= 10))

    @torch.no_grad()
    def forward(self, current, memory, eligible, visible):
        visible = torch.as_tensor(visible, dtype=torch.bool, device=current.device)
        if not len(memory):
            return current.new_full((len(current),), float("inf")), visible.clone()
        with torch.autocast(device_type=current.device.type, enabled=False):
            distance = torch.cdist(current.float(), memory.float(), compute_mode="donot_use_mm_for_euclid_dist")
        nearest = distance.masked_fill(~torch.as_tensor(eligible, device=current.device, dtype=torch.bool), float("inf")).amin(-1)
        return nearest, visible & (nearest > self.radius)
