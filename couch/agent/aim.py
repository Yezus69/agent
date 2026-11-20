import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Aim(nn.Module):
    width = 9

    def __init__(self, sticks=25):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(self.width, 2))
        self.register_buffer("actions", torch.zeros(sticks, 2))
        self.register_buffer("variance", torch.ones(()))

    @torch.no_grad()
    def load_prior(self, path):
        with np.load(path, allow_pickle=False) as prior:
            values = {key: torch.as_tensor(prior[key], dtype=torch.float32) for key in ("weight", "actions", "variance")}
        for key, value in values.items():
            if value.shape != getattr(self, key).shape or not value.isfinite().all():
                raise ValueError(f"invalid aiming prior {key}")
        if values["variance"] <= 0 or len(values["actions"].unique(dim=0)) != len(self.actions):
            raise ValueError("invalid aiming prior spread or physical stick vocabulary")
        for key, value in values.items():
            getattr(self, key).copy_(value)
        return self

    def features(self, goal_xy, avatar_xy, motion_xy=None, frame_hw=None, valid=None):
        avatar = torch.as_tensor(avatar_xy, device=self.weight.device, dtype=torch.float32)
        if goal_xy is None:
            return avatar.new_zeros((*avatar.shape[:-1], self.width))
        if frame_hw is None:
            raise ValueError("aiming from pixels requires the native frame dimensions")
        size = torch.as_tensor(frame_hw, device=avatar.device, dtype=avatar.dtype).flip(-1)
        goal = torch.as_tensor(goal_xy, device=avatar.device, dtype=avatar.dtype)
        motion = torch.zeros_like(avatar) if motion_xy is None else torch.as_tensor(motion_xy, device=avatar.device, dtype=avatar.dtype)
        goal, avatar, motion, size = torch.broadcast_tensors(goal, avatar, motion, size)
        seen = (size.isfinite() & (goal >= 0) & (avatar >= 0) & (goal < size) & (avatar < size)).all(-1)
        if valid is not None:
            seen = seen & torch.as_tensor(valid, device=avatar.device, dtype=torch.bool)
        goal = torch.where(seen[..., None], goal, 0.)
        avatar = torch.where(seen[..., None], avatar, 0.)
        motion = torch.where(motion.isfinite(), motion, 0.)
        size = size.clamp_min(1)
        delta = goal - avatar
        features = torch.cat((torch.ones_like(delta[..., :1]), avatar / size - .5, (motion / size).clamp(-1, 1),
                              F.normalize(delta, dim=-1, eps=1e-8), delta / size), -1)
        return torch.where(seen[..., None], features, 0.)

    def from_features(self, phi):
        with torch.autocast(self.weight.device.type, enabled=False):
            active = (phi[..., :1] != 0) & phi.isfinite().all(-1, keepdim=True)
            phi = torch.where(active, phi.float(), 0.)
            pred = phi @ self.weight.float()
            scores = (pred @ self.actions.float().T - .5 * self.actions.float().square().sum(-1)) / self.variance
            mass = .99 * scores.softmax(-1) + .01 / len(self.actions)
            logp = mass.log()
            return torch.where(active, logp - logp.mean(-1, keepdim=True), 0.)

    def stick_logits(self, goal_xy, avatar_xy, motion_xy=None, frame_hw=None, valid=None):
        return self.from_features(self.features(goal_xy, avatar_xy, motion_xy, frame_hw, valid))
