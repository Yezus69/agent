"""Estimate how an issued action changes access to a visible object, using the player's own trials."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def view_rays(rows, cols, *, device=None):
    # Relative pinhole rays. Focal length is one half-width, no game calibration.
    y, x = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
    return torch.stack(((2 * x + 1 - cols) / cols, (rows - 2 * y - 1) / cols, torch.ones_like(x)), -1).reshape(-1, 3)


def object_query(patches, points):
    """Distill positive visual observations. Images and annotation locations are not retained."""
    valid = torch.isfinite(points).all(-1)
    if not valid.any() or (points[valid].abs() > 1).any():
        raise ValueError("missing or invalid object evidence")
    keys = F.grid_sample(patches[valid].permute(0, 3, 1, 2), points[valid, None, None], align_corners=False)
    return F.normalize(keys.flatten(1).mean(0), dim=0)


class Approach(nn.Module):
    def __init__(self, query, action_vectors):
        super().__init__()
        self.register_buffer("query", query)
        self.register_buffer("actions", action_vectors)
        self.value = nn.Linear(5 + action_vectors.shape[1] - 2, 1)

    def locate(self, patches, disparity):
        """Soft object position in the current camera frame, in units of median visible depth."""
        n, h, w, d = patches.shape
        rays = view_rays(h, w, device=patches.device)
        affinity = patches.reshape(n, h * w, d) @ self.query
        distribution = (affinity * math.sqrt(d)).softmax(-1)
        # Pool inverse depth before inversion. A sky patch must not pull the object out to infinity.
        disparity = disparity.reshape(n, h * w)
        valid = torch.isfinite(disparity) & (disparity > 0)
        visible = distribution * valid
        scale = torch.nanmedian(disparity.masked_fill(~valid, torch.nan), dim=1, keepdim=True).values
        inverse = (visible * disparity.masked_fill(~valid, 0)).sum(1, keepdim=True)
        depth = torch.where(inverse > 0, scale / inverse, 0.0)
        xyz = (visible @ rays) * depth
        support = (visible * affinity).sum(-1).relu()
        return xyz, support

    def effects(self, xyz):
        # Only relative orientation is observable. Reflected scenes share the same effect model.
        horizontal = xyz[:, [0, 2]]
        heading = F.normalize(horizontal, dim=-1)
        axial = heading @ self.actions[:, :2].T
        transverse = (heading[:, [1, 0]] * heading.new_tensor([1.0, -1.0])) @ self.actions[:, :2].T
        distance = horizontal.norm(dim=-1, keepdim=True)
        effort = self.actions[:, :2].norm(dim=-1).expand_as(axial)
        terms = torch.stack(
            (axial, transverse.abs(), effort, axial / (1 + distance), transverse.square() / (1 + distance)), -1
        )
        return torch.cat((terms, self.actions[None, :, 2:].expand(len(xyz), -1, -1)), dim=-1)

    def forward(self, patches, disparity):
        xyz, support = self.locate(patches, disparity)
        score = self.value(self.effects(xyz)).squeeze(-1)
        return score, xyz, support

    def adjust(self, scores, patches, disparity, active):
        """Apply before sampling so the policy, memory and executed intervention always agree."""
        value, xyz, support = self(patches, disparity)
        if scores.shape != value.shape or active.shape != support.shape:
            raise ValueError("missing policy scores or activity state")
        weight = support.square() * active
        advantage = value - value.mean(-1, keepdim=True)
        return scores + weight[:, None] * advantage, xyz, weight

    @torch.no_grad()
    def learn(self, patches, disparity, actions, outcomes):
        xyz, support = self.locate(patches, disparity)
        used = torch.isfinite(outcomes)
        if not used.any() or outcomes[used].unique().numel() < 2:
            raise ValueError("insufficient outcome variation")
        x = self.effects(xyz)[torch.arange(len(actions)), actions][used]
        y = outcomes[used]
        mass = support[used].square()
        if not mass.sum() > 0:
            raise ValueError("object unobserved")
        xbar = (mass @ x) / mass.sum()
        ybar = (mass @ y) / mass.sum()
        centered = x - xbar
        gram = centered.T @ (centered * mass[:, None])
        target = centered.T @ (mass * (y - ybar))
        # Unit normal prior in the same units as the teacher's signed effect estimates.
        w = torch.linalg.solve(gram + torch.eye(len(target), device=x.device), target)
        self.value.weight.copy_(w[None])
        self.value.bias.copy_(ybar - xbar @ w)
