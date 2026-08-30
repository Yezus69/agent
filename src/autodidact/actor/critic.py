"""Two-hot value critic and temporal-return utilities for imagination."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .policy import GOAL_TOKEN_DIM

DEFAULT_VALUE_BINS = 255
DEFAULT_VALUE_LOW = -20.0
DEFAULT_VALUE_HIGH = 20.0


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def symlog(value: Tensor) -> Tensor:
    """Dreamer-style signed logarithm."""

    if not isinstance(value, Tensor) or not torch.is_floating_point(value):
        raise TypeError("value must be a floating-point torch.Tensor")
    return torch.sign(value) * torch.log1p(torch.abs(value))


def symexp(value: Tensor) -> Tensor:
    """Inverse of :func:`symlog`."""

    if not isinstance(value, Tensor) or not torch.is_floating_point(value):
        raise TypeError("value must be a floating-point torch.Tensor")
    return torch.sign(value) * torch.expm1(torch.abs(value))


def twohot_encode(target: Tensor, bins: Tensor) -> Tensor:
    """Linearly interpolate symlog targets onto adjacent support bins."""

    if not isinstance(target, Tensor) or not torch.is_floating_point(target):
        raise TypeError("target must be a floating-point torch.Tensor")
    if (
        not isinstance(bins, Tensor)
        or not torch.is_floating_point(bins)
        or bins.ndim != 1
        or bins.numel() < 2
    ):
        raise ValueError("bins must be a one-dimensional floating tensor")
    if not bool(torch.isfinite(target).all().item()):
        raise ValueError("target must contain only finite values")
    if not bool(torch.isfinite(bins).all().item()):
        raise ValueError("bins must contain only finite values")
    if not bool(torch.all(bins[1:] > bins[:-1]).item()):
        raise ValueError("bins must be strictly increasing")

    support = bins.to(device=target.device, dtype=target.dtype)
    transformed = symlog(target).clamp(support[0], support[-1])
    upper = torch.searchsorted(support, transformed.contiguous(), right=False)
    upper = upper.clamp(1, support.numel() - 1)
    lower = upper - 1
    lower_bin = support[lower]
    upper_bin = support[upper]
    upper_weight = (transformed - lower_bin) / (upper_bin - lower_bin)
    lower_weight = 1.0 - upper_weight
    encoded = torch.zeros(
        (*target.shape, support.numel()),
        device=target.device,
        dtype=target.dtype,
    )
    encoded.scatter_add_(-1, lower.unsqueeze(-1), lower_weight.unsqueeze(-1))
    encoded.scatter_add_(-1, upper.unsqueeze(-1), upper_weight.unsqueeze(-1))
    return encoded


def twohot_decode(logits: Tensor, bins: Tensor) -> Tensor:
    """Decode categorical logits to the expectation in ordinary value space."""

    if not isinstance(logits, Tensor) or not torch.is_floating_point(logits):
        raise TypeError("logits must be a floating-point torch.Tensor")
    if bins.ndim != 1 or logits.shape[-1] != bins.numel():
        raise ValueError("the logits final dimension must match the bin count")
    support = bins.to(device=logits.device, dtype=logits.dtype)
    transformed = (torch.softmax(logits, dim=-1) * support).sum(dim=-1)
    return symexp(transformed)


def lambda_returns(
    credit_values: Tensor,
    state_values: Tensor,
    discounts: Tensor,
    *,
    lambda_: float = 0.95,
) -> Tensor:
    """Compute backwards λ-returns over a finite imagined horizon.

    ``credit_values`` and ``discounts`` are ``[..., H]``. ``state_values`` is
    ``[..., H+1]`` and supplies both each one-step bootstrap and the terminal
    bootstrap.  The output has shape ``[..., H]``.
    """

    if not all(
        isinstance(item, Tensor) for item in (credit_values, state_values, discounts)
    ):
        raise TypeError("all lambda-return inputs must be torch.Tensor values")
    if credit_values.ndim < 1 or credit_values.shape[-1] <= 0:
        raise ValueError("credit_values must have a non-empty horizon")
    if discounts.shape != credit_values.shape:
        raise ValueError("discounts must match credit_values")
    if state_values.shape != (*credit_values.shape[:-1], credit_values.shape[-1] + 1):
        raise ValueError("state_values must have one more horizon element")
    if not all(
        torch.is_floating_point(item)
        for item in (credit_values, state_values, discounts)
    ):
        raise TypeError("lambda-return inputs must be floating point")
    mixing = float(lambda_)
    if not math.isfinite(mixing) or not 0.0 <= mixing <= 1.0:
        raise ValueError("lambda_ must be finite and in [0, 1]")

    next_return = state_values[..., -1]
    backwards: list[Tensor] = []
    for index in range(credit_values.shape[-1] - 1, -1, -1):
        one_step = state_values[..., index + 1]
        next_return = credit_values[..., index] + discounts[..., index] * (
            (1.0 - mixing) * one_step + mixing * next_return
        )
        backwards.append(next_return)
    return torch.stack(tuple(reversed(backwards)), dim=-1)


class TwoHotCritic(nn.Module):
    """Goal-conditioned distributional value model in symlog space."""

    def __init__(
        self,
        latent_dim: int,
        *,
        goal_dim: int = GOAL_TOKEN_DIM,
        hidden_dim: int = 1_024,
        hidden_layers: int = 3,
        bins: int = DEFAULT_VALUE_BINS,
        value_low: float = DEFAULT_VALUE_LOW,
        value_high: float = DEFAULT_VALUE_HIGH,
    ) -> None:
        super().__init__()
        self.latent_dim = _positive_int(latent_dim, "latent_dim")
        self.goal_dim = _positive_int(goal_dim, "goal_dim")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.hidden_layers = _positive_int(hidden_layers, "hidden_layers")
        self.bin_count = _positive_int(bins, "bins")
        if self.bin_count < 2:
            raise ValueError("bins must be at least two")
        low = float(value_low)
        high = float(value_high)
        if not math.isfinite(low) or not math.isfinite(high) or not low < high:
            raise ValueError("value support must be finite and increasing")
        self.value_low = low
        self.value_high = high
        self.register_buffer(
            "value_bins",
            torch.linspace(low, high, self.bin_count, dtype=torch.float32),
        )

        input_dim = self.latent_dim + self.goal_dim
        self.input_norm = nn.LayerNorm(input_dim)
        layers: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(self.hidden_layers):
            layers.extend(
                (
                    nn.Linear(current_dim, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.SiLU(),
                )
            )
            current_dim = self.hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.logits_head = nn.Linear(self.hidden_dim, self.bin_count)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.logits_head.weight, gain=0.1)

    @property
    def parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def forward(self, latent: Tensor, goal: Tensor) -> Tensor:
        if not isinstance(latent, Tensor) or not isinstance(goal, Tensor):
            raise TypeError("latent and goal must be torch.Tensor values")
        if latent.ndim < 1 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"latent must end in dimension {self.latent_dim}")
        if goal.ndim < 1 or goal.shape[-1] != self.goal_dim:
            raise ValueError(f"goal must end in dimension {self.goal_dim}")
        if latent.shape[:-1] != goal.shape[:-1]:
            raise ValueError("latent and goal leading shapes must match")
        hidden = self.trunk(self.input_norm(torch.cat((latent, goal), dim=-1)))
        return self.logits_head(hidden)

    def value(self, latent: Tensor, goal: Tensor) -> Tensor:
        return twohot_decode(self(latent, goal), self.value_bins)

    def distribution_loss(
        self,
        latent: Tensor,
        goal: Tensor,
        target: Tensor,
        *,
        reduction: str = "mean",
    ) -> Tensor:
        logits = self(latent, goal)
        if target.shape != logits.shape[:-1]:
            raise ValueError("target shape must match critic leading dimensions")
        encoded = twohot_encode(target, self.value_bins)
        losses = -(encoded * F.log_softmax(logits, dim=-1)).sum(dim=-1)
        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        if reduction == "mean":
            return losses.mean()
        raise ValueError("reduction must be 'none', 'sum', or 'mean'")


__all__ = [
    "DEFAULT_VALUE_BINS",
    "DEFAULT_VALUE_HIGH",
    "DEFAULT_VALUE_LOW",
    "TwoHotCritic",
    "lambda_returns",
    "symexp",
    "symlog",
    "twohot_decode",
    "twohot_encode",
]
