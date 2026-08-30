"""Goal-conditioned actor-critic learning on closed-loop latent rollouts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from autodidact.culture.reward_registry import RegisteredReward, RewardRegistry
from autodidact.worldmodel.model import WorldModel
from autodidact.worldmodel.rssm import RSSMState

from .critic import TwoHotCritic, lambda_returns
from .imitation import (
    VerifiedSelfImitationBatch,
    self_imitation_loss,
)
from .policy import PAD_ACTION_DIM, GoalConditionedActor

DEFAULT_IMAGINATION_HORIZON = 15


def _finite_range(
    value: object,
    name: str,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    too_low = result < minimum if minimum_inclusive else result <= minimum
    if too_low or result > maximum:
        left = "[" if minimum_inclusive else "("
        raise ValueError(f"{name} must be in {left}{minimum}, {maximum}]")
    return result


@dataclass(frozen=True, slots=True)
class ImaginedStep:
    """One dynamics step carrying registry-issued learning credit."""

    state: object
    latent: Tensor
    credit: RegisteredReward
    continue_probability: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.latent, Tensor) or self.latent.ndim != 2:
            raise ValueError("latent must have shape [B, latent_dim]")
        if type(self.credit) is not RegisteredReward:
            raise TypeError("credit must be a canonical RegisteredReward")
        if (
            not isinstance(self.continue_probability, Tensor)
            or self.continue_probability.ndim != 1
            or self.continue_probability.shape[0] != self.latent.shape[0]
        ):
            raise ValueError("continue_probability must have shape [B]")
        if not torch.is_floating_point(self.continue_probability):
            raise TypeError("continue_probability must be floating point")


@runtime_checkable
class ImaginationDynamics(Protocol):
    """Small injectable boundary around a world-model one-step prior."""

    def feature(self, state: object) -> Tensor:
        """Return the actor-visible ``[B, latent_dim]`` feature for ``state``."""

    def step(self, state: object, action: Tensor) -> ImaginedStep:
        """Advance one differentiable imagined step using a neural pad vector."""


@runtime_checkable
class ImaginedCreditBinder(Protocol):
    """External capability that binds predicted registered channels to credit.

    This interface is intentionally implemented outside learner code.  The actor
    never asks a registry for an issuer and never sees unregistered scalar
    credit; it receives only the resulting opaque canonical capability.
    """

    def bind(self, channel_values: Mapping[str, Tensor]) -> RegisteredReward:
        """Bind one world's active registered channel predictions."""


class WorldModelImaginationDynamics:
    """Closed-loop adapter over WP-08's public one-step prior and heads."""

    def __init__(self, world_model: WorldModel, binder: ImaginedCreditBinder) -> None:
        if not isinstance(world_model, WorldModel):
            raise TypeError("world_model must be a WorldModel")
        if not isinstance(binder, ImaginedCreditBinder):
            raise TypeError("binder must implement ImaginedCreditBinder")
        self.world_model = world_model
        self.binder = binder

    def feature(self, state: object) -> Tensor:
        if not isinstance(state, RSSMState):
            raise TypeError("world-model imagination state must be RSSMState")
        return state.feature

    def step(self, state: object, action: Tensor) -> ImaginedStep:
        if not isinstance(state, RSSMState):
            raise TypeError("world-model imagination state must be RSSMState")
        prediction = self.world_model.imagine_step(state, action, sample=True)
        credit = self.binder.bind(prediction.channel_values)
        if type(credit) is not RegisteredReward:
            raise TypeError("credit binder must return canonical RegisteredReward")
        return ImaginedStep(
            state=prediction.state,
            latent=prediction.feature,
            credit=credit,
            continue_probability=prediction.continue_probability,
        )


@dataclass(frozen=True, slots=True)
class ImaginedRollout:
    """Closed-loop horizon produced by actor and dynamics together."""

    latents: Tensor
    actions: Tensor
    credits: tuple[RegisteredReward, ...]
    continue_probability: Tensor

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[1])


@dataclass(frozen=True, slots=True)
class ImaginationLosses:
    total: Tensor
    actor: Tensor
    critic: Tensor
    imitation: Tensor
    imitation_weight: Tensor
    entropy: Tensor
    mean_return: Tensor


@dataclass(frozen=True, slots=True)
class ImaginationTrainMetrics:
    total: float
    actor: float
    critic: float
    imitation: float
    imitation_weight: float
    entropy: float
    mean_return: float
    gradient_norm: float


class ImaginationTrainer:
    """Horizon-15 λ-return actor-critic trainer.

    Learning credit can enter through only two public paths: a rollout whose
    individual steps carry ``RegisteredReward`` capabilities, or an explicitly
    annotated ``RegisteredReward`` tensor for an already-imagined fixed batch.
    No raw tensor credit ingress exists.
    """

    def __init__(
        self,
        actor: GoalConditionedActor,
        critic: TwoHotCritic,
        *,
        horizon: int = DEFAULT_IMAGINATION_HORIZON,
        discount: float = 0.997,
        lambda_: float = 0.95,
        entropy_scale: float = 3e-4,
        entropy_floor: float = 3.0,
        entropy_floor_scale: float = 1e-3,
        critic_scale: float = 1.0,
        self_imitation_initial_weight: float = 1.0,
        learning_rate: float = 1e-4,
        gradient_clip_norm: float = 100.0,
        target_tau: float = 0.01,
    ) -> None:
        super().__init__()
        if not isinstance(actor, GoalConditionedActor):
            raise TypeError("actor must be a GoalConditionedActor")
        if not isinstance(critic, TwoHotCritic):
            raise TypeError("critic must be a TwoHotCritic")
        if actor.latent_dim != critic.latent_dim or actor.goal_dim != critic.goal_dim:
            raise ValueError("actor and critic dimensions must match")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        self.actor = actor
        self.critic = critic
        self.horizon = horizon
        self.discount = _finite_range(discount, "discount", minimum=0.0, maximum=1.0)
        self.lambda_ = _finite_range(lambda_, "lambda_", minimum=0.0, maximum=1.0)
        self.entropy_scale = _finite_range(
            entropy_scale,
            "entropy_scale",
            minimum=0.0,
            maximum=float("inf"),
        )
        self.entropy_floor = _finite_range(
            entropy_floor,
            "entropy_floor",
            minimum=0.0,
            maximum=float("inf"),
        )
        self.entropy_floor_scale = _finite_range(
            entropy_floor_scale,
            "entropy_floor_scale",
            minimum=0.0,
            maximum=float("inf"),
        )
        self.critic_scale = _finite_range(
            critic_scale,
            "critic_scale",
            minimum=0.0,
            maximum=float("inf"),
            minimum_inclusive=False,
        )
        self.self_imitation_initial_weight = _finite_range(
            self_imitation_initial_weight,
            "self_imitation_initial_weight",
            minimum=0.0,
            maximum=float("inf"),
        )
        self.gradient_clip_norm = _finite_range(
            gradient_clip_norm,
            "gradient_clip_norm",
            minimum=0.0,
            maximum=float("inf"),
            minimum_inclusive=False,
        )
        self.target_tau = _finite_range(
            target_tau,
            "target_tau",
            minimum=0.0,
            maximum=1.0,
            minimum_inclusive=False,
        )
        rate = _finite_range(
            learning_rate,
            "learning_rate",
            minimum=0.0,
            maximum=float("inf"),
            minimum_inclusive=False,
        )
        self.target_critic = deepcopy(critic).eval()
        self.target_critic.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            tuple(actor.parameters()) + tuple(critic.parameters()),
            lr=rate,
            eps=1e-8,
        )

    def collect(
        self,
        start_state: object,
        goals: Tensor,
        dynamics: ImaginationDynamics,
        *,
        generator: torch.Generator | None = None,
    ) -> ImaginedRollout:
        """Roll actor and dynamics in closed loop for the configured horizon."""

        if not isinstance(dynamics, ImaginationDynamics):
            raise TypeError("dynamics must implement ImaginationDynamics")
        state = start_state
        latent = dynamics.feature(state)
        self._validate_initial(latent, goals)
        latents = [latent]
        actions: list[Tensor] = []
        credits: list[RegisteredReward] = []
        continuation: list[Tensor] = []
        for _ in range(self.horizon):
            sample = self.actor(latent, goals).sample(
                straight_through=True,
                generator=generator,
            )
            transition = dynamics.step(state, sample.action)
            if not isinstance(transition, ImaginedStep):
                raise TypeError("dynamics.step must return ImaginedStep")
            if transition.latent.shape != latent.shape:
                raise ValueError("dynamics changed latent batch or width")
            actions.append(sample.action.detach())
            credits.append(transition.credit)
            continuation.append(transition.continue_probability)
            state = transition.state
            latent = transition.latent
            latents.append(latent)
        return ImaginedRollout(
            latents=torch.stack(latents, dim=1).detach(),
            actions=torch.stack(actions, dim=1),
            credits=tuple(credits),
            continue_probability=torch.stack(continuation, dim=1),
        )

    def _validate_initial(self, latent: Tensor, goals: Tensor) -> None:
        if (
            not isinstance(latent, Tensor)
            or latent.ndim != 2
            or latent.shape[-1] != self.actor.latent_dim
        ):
            raise ValueError(
                f"initial feature must have shape [B, {self.actor.latent_dim}]"
            )
        if (
            not isinstance(goals, Tensor)
            or goals.ndim != 2
            or goals.shape != (latent.shape[0], self.actor.goal_dim)
        ):
            raise ValueError(f"goals must have shape [B, {self.actor.goal_dim}]")
        if not torch.is_floating_point(latent) or not torch.is_floating_point(goals):
            raise TypeError("initial feature and goals must be floating point")
        if not bool(
            torch.stack((torch.isfinite(latent).all(), torch.isfinite(goals).all()))
            .all()
            .item()
        ):
            raise ValueError("initial feature and goals must be finite")

    def _validate_batch(
        self,
        latents: Tensor,
        goals: Tensor,
        actions: Tensor,
        credit_values: Tensor,
        continue_probability: Tensor,
    ) -> None:
        if not isinstance(latents, Tensor) or latents.ndim != 3:
            raise ValueError("latents must have shape [B, H+1, latent_dim]")
        batch_size, states, latent_dim = latents.shape
        horizon = states - 1
        if (
            batch_size <= 0
            or horizon != self.horizon
            or latent_dim != self.actor.latent_dim
        ):
            raise ValueError(
                f"latents must have shape [B, {self.horizon + 1}, "
                f"{self.actor.latent_dim}]"
            )
        if goals.shape != (batch_size, self.actor.goal_dim):
            raise ValueError(f"goals must have shape [B, {self.actor.goal_dim}]")
        if actions.shape != (batch_size, horizon, PAD_ACTION_DIM):
            raise ValueError(
                f"actions must have shape [B, {self.horizon}, {PAD_ACTION_DIM}]"
            )
        expected = (batch_size, horizon)
        if credit_values.shape != expected:
            raise ValueError(f"registered credit must have shape {expected}")
        if continue_probability.shape != expected:
            raise ValueError(f"continue_probability must have shape {expected}")
        tensors = (latents, goals, actions, credit_values, continue_probability)
        if not all(torch.is_floating_point(item) for item in tensors):
            raise TypeError("imagination batch tensors must be floating point")
        if any(item.device != latents.device for item in tensors[1:]):
            raise ValueError("imagination batch tensors must share one device")
        finite = torch.stack(tuple(torch.isfinite(item).all() for item in tensors))
        if not bool(finite.all().item()):
            raise ValueError("imagination batch tensors must be finite")
        if not bool(
            (
                (continue_probability >= 0.0)
                & (continue_probability <= 1.0)
            )
            .all()
            .item()
        ):
            raise ValueError("continue_probability must be in [0, 1]")

    def losses(
        self,
        rollout: ImaginedRollout,
        goals: Tensor,
        registry: RewardRegistry,
        *,
        imitation: VerifiedSelfImitationBatch | None = None,
    ) -> ImaginationLosses:
        """Materialize every imagined step through its canonical registry."""

        if not isinstance(rollout, ImaginedRollout):
            raise TypeError("rollout must be an ImaginedRollout")
        if len(rollout.credits) != self.horizon:
            raise ValueError("rollout credit count must equal the imagination horizon")
        values: list[Tensor] = []
        for credit in rollout.credits:
            value = registry.tensor(credit)
            if value.ndim != 1:
                raise ValueError("each imagined step credit must have shape [B]")
            values.append(value)
        credit_values = torch.stack(values, dim=1)
        return self._losses_from_values(
            rollout.latents,
            goals,
            rollout.actions,
            credit_values,
            rollout.continue_probability,
            imitation=imitation,
        )

    def losses_from_registered(
        self,
        latents: Tensor,
        goals: Tensor,
        actions: Tensor,
        registered_reward: RegisteredReward,
        continue_probability: Tensor,
        registry: RewardRegistry,
        *,
        imitation: VerifiedSelfImitationBatch | None = None,
    ) -> ImaginationLosses:
        """Train against a fixed imagined batch with registry-bound credit."""

        credit_values = registry.tensor(registered_reward)
        return self._losses_from_values(
            latents,
            goals,
            actions,
            credit_values,
            continue_probability,
            imitation=imitation,
        )

    def _losses_from_values(
        self,
        latents: Tensor,
        goals: Tensor,
        actions: Tensor,
        credit_values: Tensor,
        continue_probability: Tensor,
        *,
        imitation: VerifiedSelfImitationBatch | None,
    ) -> ImaginationLosses:
        self._validate_batch(
            latents,
            goals,
            actions,
            credit_values,
            continue_probability,
        )
        batch_size = latents.shape[0]
        expanded_goals = goals[:, None, :].expand(
            batch_size, self.horizon + 1, self.actor.goal_dim
        )
        target_values = self.target_critic.value(latents, expanded_goals)
        discounts = continue_probability.clamp(0.0, 1.0) * self.discount
        returns = lambda_returns(
            credit_values,
            target_values,
            discounts,
            lambda_=self.lambda_,
        )

        current_latents = latents[:, :-1]
        current_goals = expanded_goals[:, :-1]
        critic_loss = self.critic.distribution_loss(
            current_latents,
            current_goals,
            returns.detach(),
        )
        distribution = self.actor(current_latents, current_goals)
        log_probability = distribution.log_prob(actions.detach())
        entropy = distribution.entropy_value().mean()
        advantage = (returns - target_values[:, :-1]).detach()
        advantage_scale = advantage.std(unbiased=False).clamp_min(1.0)
        actor_loss = -(log_probability * (advantage / advantage_scale)).mean()
        actor_loss = actor_loss - self.entropy_scale * entropy
        actor_loss = (
            actor_loss
            + self.entropy_floor_scale
            * torch.relu(self.entropy_floor - entropy).square()
        )

        mean_return = returns.mean()
        zero = actor_loss.new_zeros(())
        imitation_term = zero
        imitation_weight = zero
        if imitation is not None:
            imitation_term, imitation_weight = self_imitation_loss(
                self.actor,
                imitation,
                rl_return=mean_return.detach(),
                initial_weight=self.self_imitation_initial_weight,
            )
        total = actor_loss + self.critic_scale * critic_loss + imitation_term
        return ImaginationLosses(
            total=total,
            actor=actor_loss,
            critic=critic_loss,
            imitation=imitation_term,
            imitation_weight=imitation_weight,
            entropy=entropy,
            mean_return=mean_return,
        )

    def train_losses(self, losses: ImaginationLosses) -> ImaginationTrainMetrics:
        """Apply one optimizer step and softly update the target critic."""

        if not isinstance(losses, ImaginationLosses):
            raise TypeError("losses must be ImaginationLosses")
        self.optimizer.zero_grad(set_to_none=True)
        losses.total.backward()
        parameters = tuple(self.actor.parameters()) + tuple(self.critic.parameters())
        norm = nn.utils.clip_grad_norm_(parameters, self.gradient_clip_norm)
        self.optimizer.step()
        self._update_target()
        return ImaginationTrainMetrics(
            total=float(losses.total.detach().item()),
            actor=float(losses.actor.detach().item()),
            critic=float(losses.critic.detach().item()),
            imitation=float(losses.imitation.detach().item()),
            imitation_weight=float(losses.imitation_weight.detach().item()),
            entropy=float(losses.entropy.detach().item()),
            mean_return=float(losses.mean_return.detach().item()),
            gradient_norm=float(torch.as_tensor(norm).detach().item()),
        )

    def train_from_registered(
        self,
        latents: Tensor,
        goals: Tensor,
        actions: Tensor,
        registered_reward: RegisteredReward,
        continue_probability: Tensor,
        registry: RewardRegistry,
        *,
        imitation: VerifiedSelfImitationBatch | None = None,
    ) -> ImaginationTrainMetrics:
        losses = self.losses_from_registered(
            latents,
            goals,
            actions,
            registered_reward,
            continue_probability,
            registry,
            imitation=imitation,
        )
        return self.train_losses(losses)

    @torch.no_grad()
    def _update_target(self) -> None:
        for target, online in zip(
            self.target_critic.parameters(), self.critic.parameters()
        ):
            target.lerp_(online, self.target_tau)


__all__ = [
    "DEFAULT_IMAGINATION_HORIZON",
    "ImaginedRollout",
    "ImaginedCreditBinder",
    "ImaginedStep",
    "ImaginationDynamics",
    "ImaginationLosses",
    "ImaginationTrainMetrics",
    "ImaginationTrainer",
    "WorldModelImaginationDynamics",
]
