"""Goal-conditioned policy and the generic neural gamepad action ABI.

The policy deliberately knows nothing about a particular game or emulator.  Its
18-dimensional action vector is the differentiable counterpart of the public
``Action`` contract: two bounded stick axes followed by sixteen independent
button bits.  Runtime conversion always emits four-frame chunks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from autodidact.contracts import Action

SKILL_EMBEDDING_DIM: Final = 64
EGOCENTRIC_PARAMS_DIM: Final = 16
STYLE_DIM: Final = 8
TEXT_EMBEDDING_DIM: Final = 256
GOAL_TOKEN_DIM: Final = (
    SKILL_EMBEDDING_DIM + EGOCENTRIC_PARAMS_DIM + STYLE_DIM + TEXT_EMBEDDING_DIM
)

STICK_DIM: Final = 2
BUTTON_BITS: Final = 16
PAD_ACTION_DIM: Final = STICK_DIM + BUTTON_BITS
ACTION_CHUNK_LEN: Final = 4

_LOG_TWO_PI = math.log(2.0 * math.pi)
_TANH_EPSILON = 1e-6


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _floating_tensor(value: object, name: str, final_dim: int) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not torch.is_floating_point(value) or value.is_complex():
        raise TypeError(f"{name} must have a real floating-point dtype")
    if value.ndim < 1 or value.shape[-1] != final_dim:
        raise ValueError(f"{name} must end in dimension {final_dim}")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    return value


@dataclass(frozen=True, slots=True)
class GoalToken:
    """The four explicit goal fields described by architecture section 4.5."""

    skill_embedding: Tensor
    egocentric_params: Tensor
    style: Tensor
    text_embedding: Tensor

    def __post_init__(self) -> None:
        parts = (
            _floating_tensor(
                self.skill_embedding, "skill_embedding", SKILL_EMBEDDING_DIM
            ),
            _floating_tensor(
                self.egocentric_params,
                "egocentric_params",
                EGOCENTRIC_PARAMS_DIM,
            ),
            _floating_tensor(self.style, "style", STYLE_DIM),
            _floating_tensor(self.text_embedding, "text_embedding", TEXT_EMBEDDING_DIM),
        )
        leading_shape = parts[0].shape[:-1]
        if any(part.shape[:-1] != leading_shape for part in parts[1:]):
            raise ValueError("all goal-token parts must have identical leading shapes")
        reference = parts[0]
        if any(part.device != reference.device for part in parts[1:]):
            raise ValueError("all goal-token parts must be on the same device")
        if any(part.dtype != reference.dtype for part in parts[1:]):
            raise ValueError("all goal-token parts must have the same dtype")

    def tensor(self) -> Tensor:
        """Concatenate fields in the stable goal-token wire order."""

        return torch.cat(
            (
                self.skill_embedding,
                self.egocentric_params,
                self.style,
                self.text_embedding,
            ),
            dim=-1,
        )

    @classmethod
    def split(cls, token: Tensor) -> "GoalToken":
        """Validate and split a packed ``[..., 344]`` token without copying."""

        packed = _floating_tensor(token, "token", GOAL_TOKEN_DIM)
        skill_end = SKILL_EMBEDDING_DIM
        ego_end = skill_end + EGOCENTRIC_PARAMS_DIM
        style_end = ego_end + STYLE_DIM
        return cls(
            skill_embedding=packed[..., :skill_end],
            egocentric_params=packed[..., skill_end:ego_end],
            style=packed[..., ego_end:style_end],
            text_embedding=packed[..., style_end:],
        )


@dataclass(frozen=True, slots=True)
class PolicySample:
    """One differentiable sample and its policy statistics."""

    action: Tensor
    log_probability: Tensor
    entropy: Tensor


@dataclass(frozen=True, slots=True)
class PadActionDistribution:
    """Tanh-normal stick with independent Bernoulli controller buttons."""

    stick_mean: Tensor
    stick_log_std: Tensor
    button_logits: Tensor

    def __post_init__(self) -> None:
        if self.stick_mean.shape != self.stick_log_std.shape:
            raise ValueError("stick mean and log standard deviation shapes must match")
        if self.stick_mean.shape[-1:] != (STICK_DIM,):
            raise ValueError("stick parameters must end in dimension two")
        if self.button_logits.shape[:-1] != self.stick_mean.shape[:-1]:
            raise ValueError("stick and button parameters need equal leading shapes")
        if self.button_logits.shape[-1:] != (BUTTON_BITS,):
            raise ValueError("button logits must end in dimension sixteen")

    @property
    def mean_action(self) -> Tensor:
        """Continuous policy mean, useful for smooth supervised regression."""

        return torch.cat(
            (torch.tanh(self.stick_mean), torch.sigmoid(self.button_logits)),
            dim=-1,
        )

    @property
    def mode(self) -> Tensor:
        """Deterministic legal pad vector used by evaluation and P-ACT."""

        buttons = (self.button_logits >= 0.0).to(dtype=self.stick_mean.dtype)
        return torch.cat((torch.tanh(self.stick_mean), buttons), dim=-1)

    def entropy_value(self) -> Tensor:
        """Per-item base entropy (a stable regularizer for the tanh policy)."""

        normal = (self.stick_log_std + 0.5 * (1.0 + _LOG_TWO_PI)).sum(dim=-1)
        probabilities = torch.sigmoid(self.button_logits)
        bernoulli = -(
            probabilities * F.logsigmoid(self.button_logits)
            + (1.0 - probabilities) * F.logsigmoid(-self.button_logits)
        ).sum(dim=-1)
        return normal + bernoulli

    def log_prob(self, action: Tensor) -> Tensor:
        """Log density/mass of a legal ``[..., 18]`` action vector."""

        if not isinstance(action, Tensor) or action.shape != self.mean_action.shape:
            raise ValueError(f"action must have shape {tuple(self.mean_action.shape)}")
        stick = action[..., :STICK_DIM].clamp(-1.0 + _TANH_EPSILON, 1.0 - _TANH_EPSILON)
        pre_tanh = torch.atanh(stick)
        inverse_std = torch.exp(-self.stick_log_std)
        normal_log_probability = (
            -0.5 * ((pre_tanh - self.stick_mean) * inverse_std).square()
            - self.stick_log_std
            - 0.5 * _LOG_TWO_PI
            - torch.log(1.0 - stick.square() + _TANH_EPSILON)
        ).sum(dim=-1)
        buttons = action[..., STICK_DIM:].clamp(0.0, 1.0)
        button_log_probability = -F.binary_cross_entropy_with_logits(
            self.button_logits,
            buttons,
            reduction="none",
        ).sum(dim=-1)
        return normal_log_probability + button_log_probability

    def sample(
        self,
        *,
        deterministic: bool = False,
        straight_through: bool = True,
        generator: torch.Generator | None = None,
    ) -> PolicySample:
        """Draw one pad vector; discrete bits optionally use ST gradients."""

        if deterministic:
            action = self.mode
        else:
            noise = torch.randn(
                self.stick_mean.shape,
                dtype=self.stick_mean.dtype,
                device=self.stick_mean.device,
                generator=generator,
            )
            stick = torch.tanh(self.stick_mean + torch.exp(self.stick_log_std) * noise)
            probabilities = torch.sigmoid(self.button_logits)
            hard_buttons = torch.bernoulli(probabilities, generator=generator)
            buttons = (
                probabilities + (hard_buttons - probabilities).detach()
                if straight_through
                else hard_buttons
            )
            action = torch.cat((stick, buttons), dim=-1)
        return PolicySample(
            action=action,
            log_probability=self.log_prob(action),
            entropy=self.entropy_value(),
        )


class GoalConditionedActor(nn.Module):
    """Approximately ten-million-parameter generic pad policy.

    With the production 5,120-dimensional RSSM feature, the default five-layer
    1,024-wide actor has 9.83M trainable parameters.  Tiny widths remain
    configurable so mathematical and service tests stay cheap on CPU.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        goal_dim: int = GOAL_TOKEN_DIM,
        hidden_dim: int = 1_024,
        hidden_layers: int = 5,
        minimum_std: float = 0.1,
        maximum_std: float = 1.0,
        chunk_len: int = ACTION_CHUNK_LEN,
    ) -> None:
        super().__init__()
        self.latent_dim = _positive_int(latent_dim, "latent_dim")
        self.goal_dim = _positive_int(goal_dim, "goal_dim")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.hidden_layers = _positive_int(hidden_layers, "hidden_layers")
        self.chunk_len = _positive_int(chunk_len, "chunk_len")
        if self.chunk_len != ACTION_CHUNK_LEN:
            raise ValueError("the actor contract requires action chunks of four")
        self.minimum_std = _finite_float(minimum_std, "minimum_std")
        self.maximum_std = _finite_float(maximum_std, "maximum_std")
        if self.minimum_std <= 0.0 or self.maximum_std < self.minimum_std:
            raise ValueError("standard-deviation bounds are invalid")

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
        self.stick_mean_head = nn.Linear(self.hidden_dim, STICK_DIM)
        self.stick_std_head = nn.Linear(self.hidden_dim, STICK_DIM)
        self.button_head = nn.Linear(self.hidden_dim, BUTTON_BITS)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for head in (self.stick_mean_head, self.stick_std_head, self.button_head):
            nn.init.xavier_uniform_(head.weight, gain=0.1)

    @property
    def parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def forward(self, latent: Tensor, goal: Tensor) -> PadActionDistribution:
        if not isinstance(latent, Tensor) or not isinstance(goal, Tensor):
            raise TypeError("latent and goal must be torch.Tensor values")
        if latent.ndim < 1 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"latent must end in dimension {self.latent_dim}")
        if goal.ndim < 1 or goal.shape[-1] != self.goal_dim:
            raise ValueError(f"goal must end in dimension {self.goal_dim}")
        if latent.shape[:-1] != goal.shape[:-1]:
            raise ValueError("latent and goal must have identical leading shapes")
        if not torch.is_floating_point(latent) or not torch.is_floating_point(goal):
            raise TypeError("latent and goal must have floating-point dtypes")

        hidden = self.trunk(self.input_norm(torch.cat((latent, goal), dim=-1)))
        raw_std = torch.sigmoid(self.stick_std_head(hidden))
        standard_deviation = (
            self.minimum_std + (self.maximum_std - self.minimum_std) * raw_std
        )
        return PadActionDistribution(
            stick_mean=self.stick_mean_head(hidden),
            stick_log_std=torch.log(standard_deviation),
            button_logits=self.button_head(hidden),
        )


def action_vectors_to_contracts(
    vectors: Tensor,
    *,
    chunk_len: int = ACTION_CHUNK_LEN,
) -> tuple[Action, ...]:
    """Convert a batch of neural pad vectors to strict public contracts."""

    if not isinstance(vectors, Tensor):
        raise TypeError("vectors must be a torch.Tensor")
    if vectors.ndim != 2 or vectors.shape[1] != PAD_ACTION_DIM:
        raise ValueError(f"vectors must have shape [B, {PAD_ACTION_DIM}]")
    if vectors.shape[0] <= 0:
        raise ValueError("vectors must contain at least one action")
    if not torch.is_floating_point(vectors) or vectors.is_complex():
        raise TypeError("vectors must have a real floating-point dtype")
    if not bool(torch.isfinite(vectors).all().item()):
        raise ValueError("vectors must contain only finite values")
    chunk = _positive_int(chunk_len, "chunk_len")
    if chunk != ACTION_CHUNK_LEN:
        raise ValueError("the actor contract requires action chunks of four")

    rows = vectors.detach().to(device="cpu", dtype=torch.float32).tolist()
    actions: list[Action] = []
    for row in rows:
        stick_x = max(-1.0, min(1.0, float(row[0])))
        stick_y = max(-1.0, min(1.0, float(row[1])))
        mask = 0
        for bit, selected in enumerate(row[STICK_DIM:]):
            if selected >= 0.5:
                mask |= 1 << bit
        actions.append(Action(stick=(stick_x, stick_y), buttons=mask, chunk_len=chunk))
    return tuple(actions)


def contracts_to_action_vectors(
    actions: tuple[Action, ...] | list[Action],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Encode strict pad contracts for replay and RSSM inputs."""

    if not actions or not all(type(item) is Action for item in actions):
        raise ValueError("actions must be a non-empty sequence of Action contracts")
    if any(item.chunk_len != ACTION_CHUNK_LEN for item in actions):
        raise ValueError("every actor action must have chunk_len=4")
    rows: list[list[float]] = []
    for item in actions:
        row = [float(item.stick[0]), float(item.stick[1])]
        row.extend(float(bool(item.buttons & (1 << bit))) for bit in range(BUTTON_BITS))
        rows.append(row)
    return torch.tensor(rows, device=device, dtype=dtype)


__all__ = [
    "ACTION_CHUNK_LEN",
    "BUTTON_BITS",
    "EGOCENTRIC_PARAMS_DIM",
    "GOAL_TOKEN_DIM",
    "GoalConditionedActor",
    "GoalToken",
    "PAD_ACTION_DIM",
    "PadActionDistribution",
    "PolicySample",
    "SKILL_EMBEDDING_DIM",
    "STICK_DIM",
    "STYLE_DIM",
    "TEXT_EMBEDDING_DIM",
    "action_vectors_to_contracts",
    "contracts_to_action_vectors",
]
