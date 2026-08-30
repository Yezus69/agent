"""Prediction heads attached to the RSSM latent."""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def symlog(value: Tensor) -> Tensor:
    """DreamerV3's signed logarithm, stable at zero."""

    return torch.sign(value) * torch.log1p(torch.abs(value))


def symexp(value: Tensor) -> Tensor:
    """Inverse of :func:`symlog`."""

    return torch.sign(value) * torch.expm1(torch.abs(value))


class MLPHead(nn.Module):
    """Layer-normalized SiLU head used for semantic and scalar predictions."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int,
        layers: int,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        current = input_dim
        for _ in range(layers):
            modules.extend(
                (
                    nn.Linear(current, hidden_dim, bias=False),
                    nn.LayerNorm(hidden_dim, eps=1e-3),
                    nn.SiLU(),
                )
            )
            current = hidden_dim
        modules.append(nn.Linear(current, output_dim))
        self.network = nn.Sequential(*modules)
        self.apply(_initialize)

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features)


class ChannelHeadSet(nn.Module):
    """One scalar symlog head for every immutable registered channel name.

    ``nn.ModuleDict`` forbids dots and permits names that collide with module
    methods. Registry channel identifiers intentionally have no such
    restriction, so parameters are stored under a SHA-256-derived internal key
    and mapped back to the exact registry identifier at the API boundary.
    """

    def __init__(
        self,
        channel_names: tuple[str, ...],
        *,
        input_dim: int,
        hidden_dim: int,
        layers: int,
    ) -> None:
        super().__init__()
        if len(channel_names) != len(set(channel_names)):
            raise ValueError("channel names must be unique")
        self.channel_names = tuple(channel_names)
        self._keys = {
            name: "channel_" + hashlib.sha256(name.encode("utf-8")).hexdigest()
            for name in self.channel_names
        }
        if len(set(self._keys.values())) != len(self._keys):
            raise RuntimeError("channel parameter-key collision")
        self.heads = nn.ModuleDict(
            {
                self._keys[name]: MLPHead(
                    input_dim,
                    1,
                    hidden_dim=hidden_dim,
                    layers=layers,
                )
                for name in self.channel_names
            }
        )

    def transformed(self, features: Tensor) -> dict[str, Tensor]:
        """Return scalar predictions in symlog space."""

        return {
            name: self.heads[self._keys[name]](features).squeeze(-1)
            for name in self.channel_names
        }

    def values(self, features: Tensor) -> dict[str, Tensor]:
        """Return scalar predictions in the channels' original scale."""

        return {name: symexp(value) for name, value in self.transformed(features).items()}


class AuditPixelDecoder(nn.Module):
    """Small 160x90 RGB decoder isolated from every credit-producing head."""

    height = 90
    width = 160
    channels = 3

    def __init__(self, feature_dim: int, seed_channels: int) -> None:
        super().__init__()
        if seed_channels < 16:
            raise ValueError("seed_channels must be at least 16")
        self.seed_channels = seed_channels
        self.seed_height = 6
        self.seed_width = 10
        self.project = nn.Linear(
            feature_dim,
            seed_channels * self.seed_height * self.seed_width,
        )
        widths = (
            seed_channels,
            max(8, seed_channels // 2),
            max(8, seed_channels // 4),
            max(8, seed_channels // 8),
            max(8, seed_channels // 16),
        )
        blocks: list[nn.Module] = []
        for source, destination in zip(widths, widths[1:]):
            blocks.extend(
                (
                    nn.ConvTranspose2d(
                        source,
                        destination,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(_groups(destination), destination),
                    nn.SiLU(),
                )
            )
        self.upsample = nn.Sequential(*blocks)
        self.output = nn.Conv2d(widths[-1], self.channels, kernel_size=3, padding=1)
        self.apply(_initialize)

    def forward(self, features: Tensor) -> Tensor:
        """Decode pixels for diagnostics; output is never a model credit input."""

        leading = features.shape[:-1]
        flattened = features.reshape(-1, features.shape[-1])
        seed = self.project(flattened).reshape(
            -1, self.seed_channels, self.seed_height, self.seed_width
        )
        decoded = self.output(self.upsample(seed))
        if decoded.shape[-2:] != (self.height, self.width):
            decoded = F.interpolate(
                decoded,
                size=(self.height, self.width),
                mode="bilinear",
                align_corners=False,
            )
        decoded = torch.sigmoid(decoded).permute(0, 2, 3, 1)
        return decoded.reshape(*leading, self.height, self.width, self.channels)


def _groups(channels: int) -> int:
    for groups in range(min(16, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _initialize(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


__all__ = [
    "AuditPixelDecoder",
    "ChannelHeadSet",
    "MLPHead",
    "symexp",
    "symlog",
]
