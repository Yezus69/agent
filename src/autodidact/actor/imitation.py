"""Self-imitation from the system's own verified successful episodes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from autodidact.contracts import EpisodeMeta, Verdict

from .policy import GOAL_TOKEN_DIM, PAD_ACTION_DIM, STICK_DIM, GoalConditionedActor


def self_imitation_weight(
    initial_weight: float,
    rl_return: float | Tensor,
    si_return: float | Tensor,
) -> Tensor:
    """Implement ``w0 * clip(1 - RL_return / SI_return, 0, 1)`` exactly."""

    if isinstance(initial_weight, bool) or not isinstance(initial_weight, (int, float)):
        raise TypeError("initial_weight must be a finite nonnegative number")
    scale = float(initial_weight)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("initial_weight must be a finite nonnegative number")
    if isinstance(rl_return, Tensor):
        reference = rl_return
    elif isinstance(si_return, Tensor):
        reference = si_return
    else:
        reference = torch.tensor(float(rl_return), dtype=torch.float32)
    current = torch.as_tensor(rl_return, device=reference.device, dtype=reference.dtype)
    target = torch.as_tensor(si_return, device=reference.device, dtype=reference.dtype)
    if not torch.is_floating_point(current) or not torch.is_floating_point(target):
        raise TypeError("return values must be floating point")
    if not bool(torch.isfinite(current).all().item()) or not bool(
        torch.isfinite(target).all().item()
    ):
        raise ValueError("return values must be finite")
    if bool(torch.any(target <= 0.0).item()):
        raise ValueError("si_return must be strictly positive")
    return scale * torch.clamp(1.0 - current / target, min=0.0, max=1.0)


@dataclass(frozen=True, slots=True)
class VerifiedSelfImitationBatch:
    """Transitions admitted only with an achieved, episode-matched verdict."""

    latents: Tensor
    goals: Tensor
    actions: Tensor
    episode_meta: EpisodeMeta
    verdict: Verdict
    si_return: float

    def __post_init__(self) -> None:
        if type(self.episode_meta) is not EpisodeMeta:
            raise TypeError("episode_meta must be the canonical EpisodeMeta")
        if type(self.verdict) is not Verdict:
            raise TypeError("verdict must be the canonical Verdict")
        if self.verdict.episode_id != self.episode_meta.episode_id:
            raise ValueError("verdict and replay provenance must name one episode")
        if self.verdict.result != "achieved":
            raise ValueError("self-imitation admits verdict=achieved episodes only")
        if self.episode_meta.source not in {
            "actor",
            "director_seed",
            "hint_biased",
            "eval",
        }:
            raise ValueError("self-imitation provenance must be system-internal")
        if not isinstance(self.latents, Tensor) or self.latents.ndim != 2:
            raise ValueError("latents must have shape [N, latent_dim]")
        if (
            not isinstance(self.goals, Tensor)
            or self.goals.ndim != 2
            or self.goals.shape[-1] != GOAL_TOKEN_DIM
        ):
            raise ValueError(f"goals must have shape [N, {GOAL_TOKEN_DIM}]")
        if (
            not isinstance(self.actions, Tensor)
            or self.actions.ndim != 2
            or self.actions.shape[-1] != PAD_ACTION_DIM
        ):
            raise ValueError(f"actions must have shape [N, {PAD_ACTION_DIM}]")
        if not (
            self.latents.shape[0] == self.goals.shape[0] == self.actions.shape[0] > 0
        ):
            raise ValueError("self-imitation tensors need one equal, non-empty batch")
        if not all(
            torch.is_floating_point(item)
            for item in (self.latents, self.goals, self.actions)
        ):
            raise TypeError("self-imitation tensors must be floating point")
        if not all(
            bool(torch.isfinite(item).all().item())
            for item in (self.latents, self.goals, self.actions)
        ):
            raise ValueError("self-imitation tensors must contain only finite values")
        if bool(torch.any(self.actions[..., :STICK_DIM].abs() > 1.0).item()):
            raise ValueError("self-imitation stick targets must be in [-1, 1]")
        buttons = self.actions[..., STICK_DIM:]
        if not bool(((buttons == 0.0) | (buttons == 1.0)).all().item()):
            raise ValueError("self-imitation button targets must be binary")
        target = float(self.si_return)
        if not math.isfinite(target) or target <= 0.0:
            raise ValueError("si_return must be finite and strictly positive")
        object.__setattr__(self, "si_return", target)


def self_imitation_loss(
    actor: GoalConditionedActor,
    batch: VerifiedSelfImitationBatch,
    *,
    rl_return: float | Tensor,
    initial_weight: float,
) -> tuple[Tensor, Tensor]:
    """Regress the pad policy toward a verified internal success."""

    if not isinstance(actor, GoalConditionedActor):
        raise TypeError("actor must be a GoalConditionedActor")
    if not isinstance(batch, VerifiedSelfImitationBatch):
        raise TypeError("batch must be a VerifiedSelfImitationBatch")
    if batch.latents.shape[-1] != actor.latent_dim:
        raise ValueError("self-imitation latent width does not match the actor")
    if batch.goals.shape[-1] != actor.goal_dim:
        raise ValueError("self-imitation goal width does not match the actor")

    distribution = actor(batch.latents, batch.goals)
    stick_target = batch.actions[..., :STICK_DIM].clamp(-1.0, 1.0)
    button_target = batch.actions[..., STICK_DIM:]
    if not bool(((button_target == 0.0) | (button_target == 1.0)).all().item()):
        raise ValueError("self-imitation button targets must be binary")
    regression = F.mse_loss(
        torch.tanh(distribution.stick_mean),
        stick_target,
    ) + F.binary_cross_entropy_with_logits(
        distribution.button_logits,
        button_target,
    )
    weight = self_imitation_weight(
        initial_weight,
        rl_return,
        batch.si_return,
    ).mean()
    return weight * regression, weight


__all__ = [
    "VerifiedSelfImitationBatch",
    "self_imitation_loss",
    "self_imitation_weight",
]
