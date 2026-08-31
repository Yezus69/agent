"""Registered, learnable ensemble-disagreement intrinsic credit.

This module owns the issuing capability.  Learner services receive only the
canonical :class:`RegisteredReward` values returned here, preserving the G4
boundary while still optimizing the neural prediction ensemble in P-LEARN.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from threading import RLock
from types import MappingProxyType

import torch
from torch import Tensor, nn

from .reward_registry import (
    IntrinsicSource,
    RegisteredReward,
    RewardIssuer,
    RewardRegistry,
)


DEFAULT_INTRINSIC_CHANNEL = "intrinsic.world_model_disagreement"


def _positive_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return value


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    selected = float(value)
    if not math.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return selected


def _explicit_device(value: torch.device | str) -> torch.device:
    selected = torch.device(value)
    if selected.type == "cuda" and selected.index is None:
        raise ValueError("intrinsic CUDA device must include an explicit index")
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("intrinsic device must be CPU or indexed CUDA")
    return selected


@dataclass(frozen=True, slots=True)
class NoveltyBudgetScope:
    """Episode identity plus an optional Director/place-graph node."""

    episode_id: str
    place_node: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.episode_id, str)
            or not self.episode_id
            or self.episode_id.strip() != self.episode_id
        ):
            raise ValueError("episode_id must be a non-empty trimmed string")
        if self.place_node is not None and (
            not isinstance(self.place_node, str)
            or not self.place_node
            or self.place_node.strip() != self.place_node
        ):
            raise ValueError("place_node must be None or a non-empty trimmed string")


@dataclass(frozen=True, slots=True)
class NoveltyBudgetSnapshot:
    episode_spent: Mapping[str, float]
    place_spent: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class IntrinsicTrainingResult:
    registered: RegisteredReward | None
    ensemble_loss: float
    raw_disagreement_mean: float
    issued_mean: float
    gradient_norm: float


class _PredictionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, target_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, target_dim),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, value: Tensor) -> Tensor:
        return self.network(value)


class IntrinsicPredictionBinder:
    """Bind one imagined channel prediction through its original issuer."""

    def __init__(
        self,
        issuer: RewardIssuer,
        *,
        registry: "RewardRegistry",
        channel: str,
        step: int,
        salience: Tensor,
    ) -> None:
        if not isinstance(issuer, RewardIssuer):
            raise TypeError("issuer must be a RewardIssuer")
        if not isinstance(registry, RewardRegistry):
            raise TypeError("registry must be RewardRegistry")
        self._registry = registry
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if (
            not isinstance(salience, Tensor)
            or salience.ndim != 1
            or not torch.is_floating_point(salience)
        ):
            raise ValueError("salience must have shape [B] and be floating point")
        if not bool(torch.isfinite(salience).all().item()) or not bool(
            ((salience >= 0.0) & (salience <= 1.0)).all().item()
        ):
            raise ValueError("salience must be finite and in [0, 1]")
        self._issuer = issuer
        self._channel = channel
        self._step = step
        self._salience = salience.detach()

    def bind(self, channel_values: Mapping[str, Tensor]) -> RegisteredReward:
        if not isinstance(channel_values, Mapping):
            raise ValueError("imagined credit must be a channel mapping")
        if self._registry.is_suspended(self._channel):
            # A suspended channel's head is excluded from imagined channel
            # values; imagination continues on explicit zero credit.
            if not set(channel_values) <= {self._channel}:
                raise ValueError(
                    "imagined credit may only carry the registered intrinsic channel"
                )
            return self._issuer.issue(
                torch.zeros_like(self._salience),
                step=self._step,
            )
        if set(channel_values) != {self._channel}:
            raise ValueError(
                "imagined credit must contain exactly the registered intrinsic channel"
            )
        values = channel_values[self._channel]
        if not isinstance(values, Tensor) or values.shape != self._salience.shape:
            raise ValueError("imagined intrinsic prediction must have shape [B]")
        gate = self._salience.to(device=values.device, dtype=values.dtype)
        # Intrinsic disagreement is nonnegative by definition.  A young world
        # model head may temporarily predict below zero, which carries no
        # exploratory credit rather than becoming a penalty.
        bounded_input = values.clamp_min(0.0) * gate
        return self._issuer.issue(bounded_input, step=self._step)


class LearnableDisagreementIntrinsic(nn.Module):
    """Neural semantic-prediction ensemble with bounded novelty accounting."""

    def __init__(
        self,
        registry: RewardRegistry,
        *,
        device: torch.device | str,
        act_embedding_dim: int,
        semantic_target_dim: int,
        channel: str = DEFAULT_INTRINSIC_CHANNEL,
        signal: str = "semantic_prediction_ensemble_disagreement",
        cap: float = 1.0,
        decay: float = 0.99999,
        head_count: int = 5,
        hidden_dim: int = 512,
        learning_rate: float = 1e-4,
        gradient_clip_norm: float = 100.0,
        episode_budget: float = 64.0,
        place_budget: float = 256.0,
    ) -> None:
        super().__init__()
        if not isinstance(registry, RewardRegistry):
            raise TypeError("registry must be RewardRegistry")
        selected_device = _explicit_device(device)
        self.act_embedding_dim = _positive_int(
            act_embedding_dim,
            "act_embedding_dim",
        )
        self.semantic_target_dim = _positive_int(
            semantic_target_dim,
            "semantic_target_dim",
        )
        selected_heads = _positive_int(head_count, "head_count", minimum=2)
        selected_hidden = _positive_int(hidden_dim, "hidden_dim")
        self.gradient_clip_norm = _positive_float(
            gradient_clip_norm,
            "gradient_clip_norm",
        )
        self.episode_budget = _positive_float(episode_budget, "episode_budget")
        self.place_budget = _positive_float(place_budget, "place_budget")
        selected_rate = _positive_float(learning_rate, "learning_rate")
        if not isinstance(decay, (int, float)) or isinstance(decay, bool):
            raise TypeError("decay must be a real number")
        selected_decay = float(decay)
        if not math.isfinite(selected_decay) or not 0.0 < selected_decay < 1.0:
            raise ValueError("intrinsic decay must be finite and strictly in (0, 1)")

        registration = registry.register(
            channel,
            IntrinsicSource(signal=signal),
            cap=cap,
            decay=selected_decay,
        )
        self.channel = registration.channel
        self.cap = registration.cap
        self.decay = registration.decay
        self.device = selected_device
        self._issuer = registry.issuer(registration)
        self._registry = registry
        self.heads = nn.ModuleList(
            _PredictionHead(
                self.act_embedding_dim,
                selected_hidden,
                self.semantic_target_dim,
            )
            for _ in range(selected_heads)
        )
        self.to(selected_device)
        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=selected_rate,
            eps=1e-8,
        )
        self._budget_lock = RLock()
        self._episode_spent: dict[str, float] = {}
        self._place_spent: dict[str, float] = {}

    def train_and_issue(
        self,
        act_embeddings: Tensor,
        semantic_targets: Tensor,
        *,
        step: int,
        salience: Tensor,
        scopes: tuple[NoveltyBudgetScope, ...],
        valid_mask: Tensor | None = None,
    ) -> IntrinsicTrainingResult:
        """Optimize every head, then issue pre-update disagreement credit."""

        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if not isinstance(act_embeddings, Tensor) or act_embeddings.ndim != 3:
            raise ValueError("act_embeddings must have shape [B, T, D]")
        batch_size, length, width = act_embeddings.shape
        if width != self.act_embedding_dim:
            raise ValueError(
                f"act_embeddings must end in {self.act_embedding_dim} values"
            )
        wanted_targets = (batch_size, length, self.semantic_target_dim)
        if (
            not isinstance(semantic_targets, Tensor)
            or tuple(semantic_targets.shape) != wanted_targets
        ):
            raise ValueError(f"semantic_targets must have shape {wanted_targets}")
        if not isinstance(salience, Tensor) or tuple(salience.shape) != (
            batch_size,
            length,
        ):
            raise ValueError(f"salience must have shape {(batch_size, length)}")
        if len(scopes) != batch_size or not all(
            isinstance(scope, NoveltyBudgetScope) for scope in scopes
        ):
            raise ValueError("scopes must contain one NoveltyBudgetScope per row")
        tensors = (act_embeddings, semantic_targets, salience)
        if not all(torch.is_floating_point(value) for value in tensors):
            raise TypeError("intrinsic inputs must be floating point")
        if not all(bool(torch.isfinite(value).all().item()) for value in tensors):
            raise ValueError("intrinsic inputs must be finite")
        if not bool(((salience >= 0.0) & (salience <= 1.0)).all().item()):
            raise ValueError("salience must be in [0, 1]")
        if valid_mask is None:
            mask = torch.ones(
                (batch_size, length),
                dtype=torch.bool,
                device=self.device,
            )
        else:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (
                batch_size,
                length,
            ):
                raise ValueError(f"valid_mask must have shape {(batch_size, length)}")
            if valid_mask.dtype != torch.bool:
                raise TypeError("valid_mask must have dtype torch.bool")
            mask = valid_mask.to(device=self.device)
        if not bool(mask.any().item()):
            raise ValueError("valid_mask must select at least one step")

        inputs = act_embeddings.to(device=self.device, dtype=torch.float32)
        targets = semantic_targets.to(device=self.device, dtype=torch.float32)
        selected_salience = salience.to(device=self.device, dtype=torch.float32)
        self.train()
        predictions = torch.stack(
            tuple(head(inputs) for head in self.heads),
            dim=0,
        )
        if not bool(torch.isfinite(predictions).all().item()):
            raise FloatingPointError(
                "intrinsic ensemble produced nonfinite predictions"
            )
        with torch.no_grad():
            disagreement = (
                predictions.detach()
                .var(
                    dim=0,
                    unbiased=False,
                )
                .mean(dim=-1)
            )
            candidate = disagreement.clamp(min=0.0, max=self.cap)
            candidate = candidate * selected_salience * mask.to(torch.float32)
            budgeted = self._apply_budgets(candidate, scopes)

        per_head_step = (predictions - targets.unsqueeze(0)).square().mean(dim=-1)
        selected_mask = mask.to(dtype=per_head_step.dtype).unsqueeze(0)
        loss = (per_head_step * selected_mask).sum() / (
            selected_mask.sum().clamp_min(1.0) * len(self.heads)
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.parameters(), self.gradient_clip_norm)
        if not bool(torch.isfinite(torch.as_tensor(norm)).item()):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("intrinsic ensemble produced nonfinite gradients")
        self.optimizer.step()
        # A tripwire-suspended channel pays nothing but the epistemic ensemble
        # keeps learning; the world model excludes the suspended head, so no
        # credit is expected and none may be issued (issuing would fail closed).
        suspended = self._registry.is_suspended(self.channel)
        registered = (
            None if suspended else self._issuer.issue(budgeted.detach(), step=step)
        )
        valid_values = mask.to(dtype=budgeted.dtype)
        denominator = valid_values.sum().clamp_min(1.0)
        return IntrinsicTrainingResult(
            registered=registered,
            ensemble_loss=float(loss.detach().item()),
            raw_disagreement_mean=float(
                (disagreement * valid_values).sum().div(denominator).item()
            ),
            issued_mean=(
                0.0
                if suspended
                else float(
                    (budgeted * valid_values).sum().div(denominator).item()
                )
            ),
            gradient_norm=float(torch.as_tensor(norm).detach().item()),
        )

    def _apply_budgets(
        self,
        candidate: Tensor,
        scopes: tuple[NoveltyBudgetScope, ...],
    ) -> Tensor:
        rows = candidate.detach().to(device="cpu", dtype=torch.float64).tolist()
        admitted: list[list[float]] = []
        with self._budget_lock:
            for row, scope in zip(rows, scopes):
                episode_remaining = max(
                    0.0,
                    self.episode_budget
                    - self._episode_spent.get(scope.episode_id, 0.0),
                )
                place_remaining = (
                    float("inf")
                    if scope.place_node is None
                    else max(
                        0.0,
                        self.place_budget
                        - self._place_spent.get(scope.place_node, 0.0),
                    )
                )
                selected_row: list[float] = []
                for raw in row:
                    selected = min(
                        max(0.0, float(raw)), episode_remaining, place_remaining
                    )
                    selected_row.append(selected)
                    episode_remaining -= selected
                    place_remaining -= selected
                spent = math.fsum(selected_row)
                self._episode_spent[scope.episode_id] = (
                    self._episode_spent.get(scope.episode_id, 0.0) + spent
                )
                if scope.place_node is not None:
                    self._place_spent[scope.place_node] = (
                        self._place_spent.get(scope.place_node, 0.0) + spent
                    )
                admitted.append(selected_row)
        return torch.tensor(
            admitted,
            device=candidate.device,
            dtype=candidate.dtype,
        )

    def binder(self, *, step: int, salience: Tensor) -> IntrinsicPredictionBinder:
        return IntrinsicPredictionBinder(
            self._issuer,
            registry=self._registry,
            channel=self.channel,
            step=step,
            salience=salience,
        )

    def budget_snapshot(self) -> NoveltyBudgetSnapshot:
        with self._budget_lock:
            return NoveltyBudgetSnapshot(
                episode_spent=MappingProxyType(dict(self._episode_spent)),
                place_spent=MappingProxyType(dict(self._place_spent)),
            )


__all__ = [
    "DEFAULT_INTRINSIC_CHANNEL",
    "IntrinsicPredictionBinder",
    "IntrinsicTrainingResult",
    "LearnableDisagreementIntrinsic",
    "NoveltyBudgetScope",
    "NoveltyBudgetSnapshot",
]
