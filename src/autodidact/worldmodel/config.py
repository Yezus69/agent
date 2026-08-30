"""Validated configuration for the Dreamer-style world-model seat."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
import os
from pathlib import Path

import yaml

WORLD_MODEL_ARCHITECTURE = "rssm_dreamerv3_dino_v1"
MODEL_CONFIG_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class WorldModelConfig:
    """Complete, serializable configuration for one world-model occupant.

    The defaults are the production seat from ``configs/models.yaml``. Tests
    may construct deliberately smaller occupants without changing the public
    latent or training contracts.
    """

    architecture: str = WORLD_MODEL_ARCHITECTURE
    act_embedding_dim: int = 512
    audio_embedding_dim: int = 64
    action_dim: int = 18
    dino_target_dim: int = 768
    deter_dim: int = 4096
    stoch_groups: int = 32
    stoch_classes: int = 32
    hidden_dim: int = 1536
    head_hidden_dim: int = 1024
    head_layers: int = 2
    decoder_seed_channels: int = 144
    batch_size: int = 16
    sequence_length: int = 64
    precision: str = "bfloat16"
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    adam_epsilon: float = 1e-8
    gradient_clip_norm: float = 100.0
    unimix_ratio: float = 0.01
    kl_free_nats: float = 1.0
    kl_dynamic_scale: float = 0.5
    kl_representation_scale: float = 0.1
    dino_cosine_scale: float = 1.0
    dino_mse_scale: float = 1.0
    channel_scale: float = 1.0
    continue_scale: float = 1.0
    audit_decoder_scale: float = 0.1

    def __post_init__(self) -> None:
        integer_fields = (
            "act_embedding_dim",
            "audio_embedding_dim",
            "action_dim",
            "dino_target_dim",
            "deter_dim",
            "stoch_groups",
            "stoch_classes",
            "hidden_dim",
            "head_hidden_dim",
            "head_layers",
            "decoder_seed_channels",
            "batch_size",
            "sequence_length",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if self.architecture != WORLD_MODEL_ARCHITECTURE:
            raise ValueError(
                f"unsupported world-model architecture {self.architecture!r}"
            )
        if self.precision not in {"bfloat16", "float16", "float32"}:
            raise ValueError("precision must be bfloat16, float16, or float32")

        positive_fields = (
            "learning_rate",
            "adam_epsilon",
            "gradient_clip_norm",
            "kl_free_nats",
            "kl_dynamic_scale",
            "kl_representation_scale",
            "dino_cosine_scale",
            "dino_mse_scale",
            "channel_scale",
            "continue_scale",
        )
        nonnegative_fields = ("weight_decay", "audit_decoder_scale")
        for name in positive_fields:
            value = _finite_number(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name} must be greater than zero")
        for name in nonnegative_fields:
            value = _finite_number(getattr(self, name), name)
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative")

        ratio = _finite_number(self.unimix_ratio, "unimix_ratio")
        if not 0.0 <= ratio < 1.0:
            raise ValueError("unimix_ratio must be in [0, 1)")

    @property
    def embedding_dim(self) -> int:
        return self.act_embedding_dim + self.audio_embedding_dim

    @property
    def stochastic_dim(self) -> int:
        return self.stoch_groups * self.stoch_classes

    @property
    def latent_dim(self) -> int:
        return self.deter_dim + self.stochastic_dim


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


def load_world_model_config(
    config_path: str | os.PathLike[str] | None = None,
) -> WorldModelConfig:
    """Load the strict ``worldmodel`` seat from ``configs/models.yaml``."""

    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else _default_config_path()
    )
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read world-model config {path}: {error}") from error
    if not isinstance(payload, Mapping):
        raise ValueError("model config must contain a mapping")
    if payload.get("schema_version") != MODEL_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            "model config schema_version must be "
            f"{MODEL_CONFIG_SCHEMA_VERSION}"
        )
    raw = payload.get("worldmodel")
    if not isinstance(raw, Mapping):
        raise ValueError("model config is missing the worldmodel seat")

    allowed = {item.name for item in fields(WorldModelConfig)}
    unknown = set(raw) - allowed
    missing = allowed - set(raw)
    if unknown:
        rendered = ", ".join(sorted(repr(item) for item in unknown))
        raise ValueError(f"worldmodel has unknown key(s): {rendered}")
    if missing:
        rendered = ", ".join(sorted(repr(item) for item in missing))
        raise ValueError(f"worldmodel is missing key(s): {rendered}")
    return WorldModelConfig(**dict(raw))


__all__ = [
    "MODEL_CONFIG_SCHEMA_VERSION",
    "WORLD_MODEL_ARCHITECTURE",
    "WorldModelConfig",
    "load_world_model_config",
]
