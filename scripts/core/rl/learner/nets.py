"""DreamerV3 building blocks: symlog, two-hot, CNN codec, RSSM, heads.

Follows Hafner et al., "Mastering Diverse Domains through World Models"
(DreamerV3): symlog transforms, two-hot discrete regression for reward
and value, categorical latents with unimix, free-bits KL with separate
dynamics and representation scales, and zero-initialised output layers.

Nothing in this file knows about any game, any telemetry, or any
environment. It is pure torch.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


def two_hot(x: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Distribute a scalar over the two nearest bins (DreamerV3 §3)."""

    x = x.clamp(float(bins[0]), float(bins[-1]))
    index = torch.bucketize(x.contiguous(), bins)
    above = index.clamp(0, len(bins) - 1)
    below = (index - 1).clamp(0, len(bins) - 1)
    equal = below == above
    distance_below = torch.where(equal, torch.ones_like(x),
                                 (x - bins[below]).abs())
    distance_above = torch.where(equal, torch.ones_like(x),
                                 (bins[above] - x).abs())
    total = distance_below + distance_above
    weight_below = distance_above / total
    weight_above = distance_below / total
    target = torch.zeros(*x.shape, len(bins), device=x.device, dtype=x.dtype)
    target.scatter_add_(-1, below.unsqueeze(-1), weight_below.unsqueeze(-1))
    target.scatter_add_(-1, above.unsqueeze(-1), weight_above.unsqueeze(-1))
    return target


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels of an NCHW tensor (DreamerV3's conv norm)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


def zero_init(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def mlp(in_dim: int, units: int, layers: int) -> nn.Sequential:
    blocks: list[nn.Module] = []
    dim = in_dim
    for _ in range(layers):
        blocks.append(nn.Linear(dim, units, bias=False))
        blocks.append(nn.LayerNorm(units, eps=1e-3))
        blocks.append(nn.SiLU())
        dim = units
    return nn.Sequential(*blocks)


class ConvEncoder(nn.Module):
    """uint8-normalised images -> a flat embedding."""

    def __init__(self, size: int, depth: int = 32, min_resolution: int = 6):
        super().__init__()
        stages = 0
        resolution = size
        while resolution > min_resolution and resolution % 2 == 0:
            resolution //= 2
            stages += 1
        if stages < 3:
            raise ValueError(
                f"observation size {size} cannot be halved to <= "
                f"{min_resolution}; choose a size like 64 or 96")
        self.stages = stages
        self.out_resolution = resolution
        channels = 3
        blocks: list[nn.Module] = []
        for stage in range(stages):
            out_channels = depth * (2 ** stage)
            blocks.append(nn.Conv2d(channels, out_channels, 4, stride=2,
                                    padding=1, bias=False))
            blocks.append(ChannelLayerNorm(out_channels))
            blocks.append(nn.SiLU())
            channels = out_channels
        self.net = nn.Sequential(*blocks)
        self.out_channels = channels
        self.out_dim = channels * resolution * resolution

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: [B, 3, H, W] already scaled to [-0.5, 0.5]."""

        return self.net(images).flatten(1)


class ConvDecoder(nn.Module):
    """Latent features -> image mean (unit-variance Gaussian, i.e. MSE)."""

    def __init__(self, feature_dim: int, size: int, depth: int = 32,
                 stages: int = 4, out_resolution: int = 6):
        super().__init__()
        self.stages = stages
        self.out_resolution = out_resolution
        self.in_channels = depth * (2 ** (stages - 1))
        self.linear = nn.Linear(
            feature_dim, self.in_channels * out_resolution * out_resolution)
        blocks: list[nn.Module] = []
        channels = self.in_channels
        for stage in reversed(range(stages)):
            last = stage == 0
            out_channels = 3 if last else depth * (2 ** (stage - 1))
            blocks.append(nn.ConvTranspose2d(channels, out_channels, 4,
                                             stride=2, padding=1,
                                             bias=last))
            if not last:
                blocks.append(ChannelLayerNorm(out_channels))
                blocks.append(nn.SiLU())
            channels = out_channels
        self.net = nn.Sequential(*blocks)
        self.size = size

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.linear(features)
        x = x.reshape(-1, self.in_channels, self.out_resolution,
                      self.out_resolution)
        return self.net(x)


class GoalContext(nn.Module):
    """A goal image -> a fixed-width context vector for the goal-dependent heads.

    THE WORLD MODEL STAYS GOAL-AGNOSTIC ON PURPOSE. The environment's
    dynamics do not change because the agent wants something, so the RSSM
    and the image decoder never see a goal, and ONE world model serves
    every goal there will ever be -- which is the whole sample-efficiency
    argument for conditioning at all. What the goal conditions is exactly
    what depends on it: the reward head, the continue head, the critic
    and the actor.

    The goal is embedded by the SAME convolutional encoder as the
    observation (a goal image is a frame from the same camera), and the
    result is projected to a small vector that is held CONSTANT through
    an imagination rollout -- an imagined trajectory is a trajectory
    toward one goal.

    `absent` is the learned "no goal" token, so an unconditioned episode
    is a legal input rather than a special case in the caller.
    """

    def __init__(self, embed_dim: int, units: int, dim: int = 128,
                 layers: int = 1):
        super().__init__()
        self.dim = int(dim)
        self.body = mlp(embed_dim, units, layers)
        self.project = nn.Linear(units, self.dim)
        self.absent = nn.Parameter(torch.zeros(self.dim))

    def forward(self, embed: torch.Tensor,
                has_goal: torch.Tensor) -> torch.Tensor:
        context = self.project(self.body(embed))
        absent = self.absent.to(context.dtype).expand_as(context)
        return torch.where(has_goal.unsqueeze(-1), context, absent)


class TwoHotHead(nn.Module):
    """Discrete regression over symlog-transformed scalars."""

    def __init__(self, in_dim: int, units: int, layers: int = 2,
                 bins: int = 255, low: float = -20.0, high: float = 20.0):
        super().__init__()
        self.body = mlp(in_dim, units, layers)
        self.head = zero_init(nn.Linear(units, bins))
        self.register_buffer("bins", torch.linspace(low, high, bins))

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(features))

    def mean(self, features: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.logits(features).float(), dim=-1)
        return symexp((probs * self.bins).sum(-1))

    def loss(self, features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = self.logits(features).float()
        encoded = two_hot(symlog(target.float()), self.bins)
        log_probs = torch.log_softmax(logits, dim=-1)
        return -(encoded.detach() * log_probs).sum(-1)

    def loss_against(self, features: torch.Tensor,
                     other_logits: torch.Tensor) -> torch.Tensor:
        """Cross-entropy toward another head's distribution (slow critic)."""

        log_probs = torch.log_softmax(self.logits(features).float(), dim=-1)
        target = torch.softmax(other_logits.float(), dim=-1).detach()
        return -(target * log_probs).sum(-1)


class BinaryHead(nn.Module):
    def __init__(self, in_dim: int, units: int, layers: int = 2):
        super().__init__()
        self.body = mlp(in_dim, units, layers)
        self.head = zero_init(nn.Linear(units, 1))

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(features)).squeeze(-1)

    def probs(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(features).float())

    def loss(self, features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            self.logits(features).float(), target.float(), reduction="none")


def unimix(logits: torch.Tensor, classes: int, mix: float = 0.01) \
        -> torch.Tensor:
    """1% uniform mixture, DreamerV3's fix for degenerate categoricals."""

    if mix <= 0.0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    probs = (1.0 - mix) * probs + mix / classes
    return torch.log(probs + 1e-8)


def straight_through_sample(logits: torch.Tensor) -> torch.Tensor:
    """One-hot sample with a straight-through gradient to the probs."""

    probs = torch.softmax(logits, dim=-1)
    index = torch.distributions.Categorical(logits=logits).sample()
    sample = F.one_hot(index, logits.shape[-1]).to(probs.dtype)
    return sample + probs - probs.detach()


def categorical_kl(logits_q: torch.Tensor, logits_p: torch.Tensor) \
        -> torch.Tensor:
    """KL(q || p) for independent categorical groups, summed over groups."""

    log_q = torch.log_softmax(logits_q.float(), dim=-1)
    log_p = torch.log_softmax(logits_p.float(), dim=-1)
    q = log_q.exp()
    return (q * (log_q - log_p)).sum(-1).sum(-1)


class RSSM(nn.Module):
    """Recurrent state-space model with categorical latents."""

    def __init__(self, embed_dim: int, action_dim: int, deter: int = 512,
                 stoch: int = 32, classes: int = 32, units: int = 512,
                 unimix_ratio: float = 0.01):
        super().__init__()
        self.deter = deter
        self.stoch = stoch
        self.classes = classes
        self.unimix_ratio = unimix_ratio
        self.stoch_dim = stoch * classes
        self.feature_dim = deter + self.stoch_dim

        self.input_layer = nn.Sequential(
            nn.Linear(self.stoch_dim + action_dim, units, bias=False),
            nn.LayerNorm(units, eps=1e-3), nn.SiLU())
        self.cell = nn.GRUCell(units, deter)
        self.prior_net = nn.Sequential(
            nn.Linear(deter, units, bias=False),
            nn.LayerNorm(units, eps=1e-3), nn.SiLU(),
            nn.Linear(units, self.stoch_dim))
        self.posterior_net = nn.Sequential(
            nn.Linear(deter + embed_dim, units, bias=False),
            nn.LayerNorm(units, eps=1e-3), nn.SiLU(),
            nn.Linear(units, self.stoch_dim))

    def initial(self, batch: int, device) -> dict:
        return {
            "deter": torch.zeros(batch, self.deter, device=device),
            "stoch": torch.zeros(batch, self.stoch_dim, device=device),
            "logits": torch.zeros(batch, self.stoch, self.classes,
                                  device=device),
        }

    def _stoch_from_logits(self, flat_logits: torch.Tensor) -> tuple:
        logits = flat_logits.reshape(-1, self.stoch, self.classes)
        logits = unimix(logits, self.classes, self.unimix_ratio)
        sample = straight_through_sample(logits)
        return sample.reshape(-1, self.stoch_dim), logits

    def img_step(self, state: dict, action: torch.Tensor) -> dict:
        x = self.input_layer(torch.cat([state["stoch"], action], dim=-1))
        deter = self.cell(x, state["deter"])
        stoch, logits = self._stoch_from_logits(self.prior_net(deter))
        return {"deter": deter, "stoch": stoch, "logits": logits}

    def obs_step(self, state: dict, action: torch.Tensor,
                 embed: torch.Tensor, is_first: torch.Tensor) -> tuple:
        mask = (1.0 - is_first.float()).unsqueeze(-1)
        state = {
            "deter": state["deter"] * mask,
            "stoch": state["stoch"] * mask,
            "logits": state["logits"],
        }
        action = action * mask
        prior = self.img_step(state, action)
        stoch, logits = self._stoch_from_logits(
            self.posterior_net(torch.cat([prior["deter"], embed], dim=-1)))
        post = {"deter": prior["deter"], "stoch": stoch, "logits": logits}
        return post, prior

    @staticmethod
    def features(state: dict) -> torch.Tensor:
        return torch.cat([state["deter"], state["stoch"]], dim=-1)


class Actor(nn.Module):
    """Independent categorical heads over the latent features."""

    def __init__(self, feature_dim: int, cardinalities: tuple[int, ...],
                 units: int = 512, layers: int = 2,
                 unimix_ratio: float = 0.01):
        super().__init__()
        self.cardinalities = tuple(int(c) for c in cardinalities)
        self.offsets: list[int] = []
        offset = 0
        for cardinality in self.cardinalities:
            self.offsets.append(offset)
            offset += cardinality
        self.total = offset
        self.unimix_ratio = unimix_ratio
        self.body = mlp(feature_dim, units, layers)
        self.head = zero_init(nn.Linear(units, self.total))

    def head_logits(self, features: torch.Tensor) -> list[torch.Tensor]:
        flat = self.head(self.body(features)).float()
        out = []
        for offset, cardinality in zip(self.offsets, self.cardinalities):
            logits = flat[..., offset:offset + cardinality]
            probs = torch.softmax(logits, dim=-1)
            probs = (1.0 - self.unimix_ratio) * probs \
                + self.unimix_ratio / cardinality
            out.append(torch.log(probs + 1e-8))
        return out

    def sample(self, features: torch.Tensor, greedy: bool = False) -> tuple:
        """-> (onehot [B, total], indices [B, n_heads], logprob, entropy)."""

        logits = self.head_logits(features)
        indices, onehots, logprobs, entropies = [], [], [], []
        for head_logits in logits:
            distribution = torch.distributions.Categorical(logits=head_logits)
            index = (head_logits.argmax(-1) if greedy
                     else distribution.sample())
            indices.append(index)
            onehots.append(F.one_hot(index, head_logits.shape[-1]).float())
            logprobs.append(distribution.log_prob(index))
            entropies.append(distribution.entropy())
        return (torch.cat(onehots, dim=-1),
                torch.stack(indices, dim=-1),
                torch.stack(logprobs, dim=-1).sum(-1),
                torch.stack(entropies, dim=-1).sum(-1))

    def evaluate(self, features: torch.Tensor, indices: torch.Tensor) -> tuple:
        """-> (logprob, entropy) of given per-head indices."""

        logits = self.head_logits(features)
        logprobs, entropies = [], []
        for head, head_logits in enumerate(logits):
            distribution = torch.distributions.Categorical(logits=head_logits)
            logprobs.append(distribution.log_prob(indices[..., head]))
            entropies.append(distribution.entropy())
        return (torch.stack(logprobs, dim=-1).sum(-1),
                torch.stack(entropies, dim=-1).sum(-1))


class ReturnNormalizer(nn.Module):
    """EMA of the 5th/95th return percentiles (DreamerV3 return scaling)."""

    def __init__(self, low: float = 5.0, high: float = 95.0,
                 decay: float = 0.99, limit: float = 1.0):
        super().__init__()
        self.low = low
        self.high = high
        self.decay = decay
        self.limit = limit
        self.register_buffer("ema_low", torch.zeros(()))
        self.register_buffer("ema_high", torch.zeros(()))
        self.register_buffer("started", torch.zeros(()))

    @torch.no_grad()
    def update(self, returns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = returns.detach().float().flatten()
        low = torch.quantile(flat, self.low / 100.0)
        high = torch.quantile(flat, self.high / 100.0)
        if float(self.started) == 0.0:
            self.ema_low.copy_(low)
            self.ema_high.copy_(high)
            self.started.fill_(1.0)
        else:
            self.ema_low.mul_(self.decay).add_((1 - self.decay) * low)
            self.ema_high.mul_(self.decay).add_((1 - self.decay) * high)
        scale = torch.clamp(self.ema_high - self.ema_low, min=self.limit)
        return self.ema_low.clone(), scale


def preprocess_images(images: torch.Tensor) -> torch.Tensor:
    """uint8 [..., H, W, 3] -> float [..., 3, H, W] in [-0.5, 0.5]."""

    x = images.float() / 255.0 - 0.5
    return x.permute(*range(x.ndim - 3), x.ndim - 1, x.ndim - 3, x.ndim - 2)


__all__ = [
    "Actor",
    "BinaryHead",
    "ChannelLayerNorm",
    "ConvDecoder",
    "ConvEncoder",
    "GoalContext",
    "RSSM",
    "ReturnNormalizer",
    "TwoHotHead",
    "categorical_kl",
    "math",
    "mlp",
    "preprocess_images",
    "straight_through_sample",
    "symexp",
    "symlog",
    "two_hot",
    "unimix",
    "zero_init",
]
