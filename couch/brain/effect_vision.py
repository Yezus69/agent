"""Static visual features shared by training and acting. No labels or temporal lookahead."""

import torch
import torch.nn.functional as F

from couch.brain.tri_eye import GRID_H, GRID_W, TriEye


def basis(samples, size):
    z = samples.flatten(0, -2).float()
    mean = z.mean(0)
    x = z - mean
    cov = x.T @ x / len(x)
    variance, vectors = torch.linalg.eigh(cov.cpu())
    if size < 1 or size > len(variance) or variance[-size] <= 0:
        raise ValueError("insufficient visual rank for requested projection")
    matrix = vectors[:, -size:] / variance[-size:].sqrt()
    return mean.cpu(), matrix


class ObservationEncoder:
    def __init__(self, device, batch_size, projection=None):
        self.device = torch.device(device)
        self.eye = TriEye(self.device, batch_size=batch_size, use_vjepa=False)
        if projection is not None:
            self.set_basis(projection)

    def set_basis(self, projection):
        self.projection = {k: v.to(self.device) for k, v in projection.items()}

    @torch.no_grad()
    def fit(self, batches, width):
        spatial, global_view = [], []
        for batch in batches:
            features = self.eye.encode_static(batch)
            spatial.append(features["p"].clone())
            global_view.append(features["cls"].clone())
        mean, weight = basis(torch.cat(spatial), width)
        center, axes = basis(torch.cat(global_view), width)
        values = dict(mean=mean, weight=weight, center=center, axes=axes)
        self.set_basis(values)
        return values

    @torch.no_grad()
    def encode(self, frames):
        features = self.eye.encode_static(frames)
        q = self.projection
        local = (features["p"].float() - q["mean"]) @ q["weight"]
        global_view = (features["cls"].float() - q["center"]) @ q["axes"]
        local = local.transpose(1, 2).reshape(len(frames), -1, GRID_H, GRID_W)
        depth = features["depth_n"]
        x = F.pad(depth[:, :, 1:] - depth[:, :, :-1], (0, 1))
        y = F.pad(depth[:, 1:] - depth[:, :-1], (0, 0, 0, 1))
        colors = F.adaptive_avg_pool2d(features["x_norm"], (GRID_H, GRID_W))
        inputs = torch.cat((local, torch.stack((depth, x, y), 1), colors), 1)
        return inputs.half(), global_view.half()
