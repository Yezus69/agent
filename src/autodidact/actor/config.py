"""Strict configuration and factories for the actor-critic model seat."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
import os
from pathlib import Path

import torch
import yaml

from .critic import TwoHotCritic
from .imagination import ImaginationTrainer
from .policy import (
    ACTION_CHUNK_LEN,
    BUTTON_BITS,
    EGOCENTRIC_PARAMS_DIM,
    GOAL_TOKEN_DIM,
    PAD_ACTION_DIM,
    SKILL_EMBEDDING_DIM,
    STYLE_DIM,
    TEXT_EMBEDDING_DIM,
    GoalConditionedActor,
)

ACTOR_ARCHITECTURE = "goal_conditioned_pad_actor_v1"
MODEL_CONFIG_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class ActorConfig:
    """Complete production actor, critic, learner, and P-ACT seat."""

    architecture: str = ACTOR_ARCHITECTURE
    latent_dim: int = 5_120
    goal_dim: int = GOAL_TOKEN_DIM
    skill_embedding_dim: int = SKILL_EMBEDDING_DIM
    egocentric_params_dim: int = EGOCENTRIC_PARAMS_DIM
    style_dim: int = STYLE_DIM
    text_embedding_dim: int = TEXT_EMBEDDING_DIM
    action_dim: int = PAD_ACTION_DIM
    button_bits: int = BUTTON_BITS
    chunk_len: int = ACTION_CHUNK_LEN
    hidden_dim: int = 1_024
    hidden_layers: int = 5
    minimum_std: float = 0.1
    maximum_std: float = 1.0
    critic_hidden_dim: int = 1_024
    critic_hidden_layers: int = 3
    critic_bins: int = 255
    critic_value_low: float = -20.0
    critic_value_high: float = 20.0
    imagination_horizon: int = 15
    discount: float = 0.997
    lambda_return: float = 0.95
    entropy_scale: float = 0.0003
    entropy_floor: float = 3.0
    self_imitation_initial_weight: float = 1.0
    learning_rate: float = 0.0001
    gradient_clip_norm: float = 100.0
    target_tau: float = 0.01
    pact_batch_window_ms: float = 12.0
    pact_max_batch_size: int = 12
    precision: str = "bfloat16"

    def __post_init__(self) -> None:
        integer_fields = (
            "latent_dim",
            "goal_dim",
            "skill_embedding_dim",
            "egocentric_params_dim",
            "style_dim",
            "text_embedding_dim",
            "action_dim",
            "button_bits",
            "chunk_len",
            "hidden_dim",
            "hidden_layers",
            "critic_hidden_dim",
            "critic_hidden_layers",
            "critic_bins",
            "imagination_horizon",
            "pact_max_batch_size",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.architecture != ACTOR_ARCHITECTURE:
            raise ValueError(f"unsupported actor architecture {self.architecture!r}")
        if self.precision not in {"bfloat16", "float16", "float32"}:
            raise ValueError("precision must be bfloat16, float16, or float32")
        if self.goal_dim != (
            self.skill_embedding_dim
            + self.egocentric_params_dim
            + self.style_dim
            + self.text_embedding_dim
        ):
            raise ValueError("goal_dim must equal the four goal-token partitions")
        if (
            self.goal_dim != GOAL_TOKEN_DIM
            or self.skill_embedding_dim != SKILL_EMBEDDING_DIM
            or self.egocentric_params_dim != EGOCENTRIC_PARAMS_DIM
            or self.style_dim != STYLE_DIM
            or self.text_embedding_dim != TEXT_EMBEDDING_DIM
        ):
            raise ValueError(
                "goal-token dimensions are fixed by architecture section 4.5"
            )
        if self.action_dim != PAD_ACTION_DIM or self.button_bits != BUTTON_BITS:
            raise ValueError("the neural pad ABI is fixed at stick[2] + button[16]")
        if self.chunk_len != ACTION_CHUNK_LEN:
            raise ValueError("chunk_len is fixed at four")
        if self.imagination_horizon != 15:
            raise ValueError("production imagination_horizon is fixed at fifteen")

        positive = (
            "minimum_std",
            "maximum_std",
            "learning_rate",
            "gradient_clip_norm",
            "pact_batch_window_ms",
        )
        nonnegative = (
            "entropy_scale",
            "entropy_floor",
            "self_imitation_initial_weight",
        )
        for name in positive:
            if _finite_number(getattr(self, name), name) <= 0.0:
                raise ValueError(f"{name} must be greater than zero")
        for name in nonnegative:
            if _finite_number(getattr(self, name), name) < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        if self.maximum_std < self.minimum_std:
            raise ValueError("maximum_std must be at least minimum_std")
        critic_low = _finite_number(self.critic_value_low, "critic_value_low")
        critic_high = _finite_number(self.critic_value_high, "critic_value_high")
        if not critic_low < critic_high:
            raise ValueError("critic value support must be increasing")
        if self.critic_bins < 2:
            raise ValueError("critic_bins must be at least two")
        for name in ("discount", "lambda_return", "target_tau"):
            value = _finite_number(getattr(self, name), name)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 12.0 <= self.pact_batch_window_ms <= 25.0:
            raise ValueError("pact_batch_window_ms must be in [12, 25]")

    @property
    def torch_dtype(self) -> torch.dtype:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.precision]


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _default_config_path() -> Path:
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        candidate = parent / "configs" / "models.yaml"
        if candidate.is_file():
            return candidate
    return module_path.parents[3] / "configs" / "models.yaml"


def load_actor_config(
    config_path: str | os.PathLike[str] | None = None,
) -> ActorConfig:
    """Load the exact ``actor`` seat from ``configs/models.yaml``."""

    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else _default_config_path()
    )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read actor config {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("model config must contain a mapping")
    if payload.get("schema_version") != MODEL_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            f"model config schema_version must be {MODEL_CONFIG_SCHEMA_VERSION}"
        )
    raw = payload.get("actor")
    if not isinstance(raw, Mapping):
        raise ValueError("model config is missing the actor seat")
    allowed = {item.name for item in fields(ActorConfig)}
    unknown = set(raw) - allowed
    missing = allowed - set(raw)
    if unknown:
        rendered = ", ".join(sorted(repr(item) for item in unknown))
        raise ValueError(f"actor has unknown key(s): {rendered}")
    if missing:
        rendered = ", ".join(sorted(repr(item) for item in missing))
        raise ValueError(f"actor is missing key(s): {rendered}")
    return ActorConfig(**dict(raw))


def build_actor(config: ActorConfig | None = None) -> GoalConditionedActor:
    selected = ActorConfig() if config is None else config
    if not isinstance(selected, ActorConfig):
        raise TypeError("config must be ActorConfig")
    return GoalConditionedActor(
        selected.latent_dim,
        goal_dim=selected.goal_dim,
        hidden_dim=selected.hidden_dim,
        hidden_layers=selected.hidden_layers,
        minimum_std=selected.minimum_std,
        maximum_std=selected.maximum_std,
        chunk_len=selected.chunk_len,
    )


def build_critic(config: ActorConfig | None = None) -> TwoHotCritic:
    selected = ActorConfig() if config is None else config
    if not isinstance(selected, ActorConfig):
        raise TypeError("config must be ActorConfig")
    return TwoHotCritic(
        selected.latent_dim,
        goal_dim=selected.goal_dim,
        hidden_dim=selected.critic_hidden_dim,
        hidden_layers=selected.critic_hidden_layers,
        bins=selected.critic_bins,
        value_low=selected.critic_value_low,
        value_high=selected.critic_value_high,
    )


def build_imagination_trainer(
    config: ActorConfig,
    actor: GoalConditionedActor,
    critic: TwoHotCritic,
) -> ImaginationTrainer:
    if not isinstance(config, ActorConfig):
        raise TypeError("config must be ActorConfig")
    return ImaginationTrainer(
        actor,
        critic,
        horizon=config.imagination_horizon,
        discount=config.discount,
        lambda_=config.lambda_return,
        entropy_scale=config.entropy_scale,
        entropy_floor=config.entropy_floor,
        self_imitation_initial_weight=config.self_imitation_initial_weight,
        learning_rate=config.learning_rate,
        gradient_clip_norm=config.gradient_clip_norm,
        target_tau=config.target_tau,
    )


__all__ = [
    "ACTOR_ARCHITECTURE",
    "ActorConfig",
    "MODEL_CONFIG_SCHEMA_VERSION",
    "build_actor",
    "build_critic",
    "build_imagination_trainer",
    "load_actor_config",
]
