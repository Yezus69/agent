"""Mixed-precision AdamW training and the canonical throughput probe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import time

import torch

from autodidact.culture.reward_registry import RegisteredReward, RewardRegistry

from .config import WorldModelConfig
from .device import require_indexed_cuda_device, select_cuda_device_by_name
from .model import WorldModel, WorldModelBatch


@dataclass(frozen=True, slots=True)
class TrainingStep:
    metrics: Mapping[str, float]
    gradient_norm: float


class WorldModelTrainer:
    """Own a world model, AdamW optimizer, and explicit indexed device."""

    def __init__(
        self,
        model: WorldModel,
        registry: RewardRegistry,
        *,
        device: torch.device | str,
    ) -> None:
        if not isinstance(model, WorldModel):
            raise TypeError("model must be WorldModel")
        if not isinstance(registry, RewardRegistry):
            raise TypeError("registry must be RewardRegistry")
        selected = torch.device(device)
        if selected.type == "cuda":
            selected = require_indexed_cuda_device(selected)
        elif selected.type != "cpu":
            raise ValueError("trainer device must be CPU or indexed CUDA")
        self.model = model.to(selected)
        self._registry = registry
        self.device = selected
        self.config = model.config
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            eps=self.config.adam_epsilon,
        )
        self._autocast_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.config.precision]
        self._use_autocast = (
            selected.type == "cuda" and self._autocast_dtype != torch.float32
        )
        self._scaler = torch.amp.GradScaler(
            "cuda",
            enabled=selected.type == "cuda" and self._autocast_dtype == torch.float16,
        )

    @classmethod
    def on_named_gpu(
        cls,
        config: WorldModelConfig,
        registry: RewardRegistry,
        *,
        name_fragment: str = "RTX 4090",
        occurrence: int = 0,
    ) -> "WorldModelTrainer":
        """Construct on a GPU selected only after querying every device name."""

        device = select_cuda_device_by_name(
            name_fragment, occurrence=occurrence
        )
        return cls(WorldModel(config, registry), registry, device=device)

    def step(
        self,
        batch: WorldModelBatch,
        registered: Mapping[str, RegisteredReward],
    ) -> TrainingStep:
        moved = batch.to(
            self.device,
            non_blocking=self.device.type == "cuda",
        )
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=self._autocast_dtype,
            enabled=self._use_autocast,
        ):
            objective = self.model.loss(moved, self._registry, registered)
        self._scaler.scale(objective.total).backward()
        self._scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.gradient_clip_norm
        )
        self._scaler.step(self.optimizer)
        self._scaler.update()
        return TrainingStep(
            metrics=objective.detached_metrics(),
            gradient_norm=float(norm.detach().float().item()),
        )


def benchmark_gradient_steps_per_second(
    trainer: WorldModelTrainer,
    batch: WorldModelBatch,
    registered: Mapping[str, RegisteredReward],
    *,
    warmup_steps: int = 2,
    measured_steps: int = 5,
) -> float:
    """Measure synchronized end-to-end optimizer steps on the selected GPU."""

    for name, value in (
        ("warmup_steps", warmup_steps),
        ("measured_steps", measured_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if measured_steps <= 0:
        raise ValueError("measured_steps must be positive")
    if trainer.device.type != "cuda":
        raise ValueError("throughput benchmark requires an indexed CUDA device")
    device_name = torch.cuda.get_device_name(trainer.device.index)
    if "RTX 4090" not in device_name:
        raise ValueError(
            "throughput benchmark requires a name-selected RTX 4090, got "
            f"{device_name!r}"
        )

    for _ in range(warmup_steps):
        trainer.step(batch, registered)
    torch.cuda.synchronize(trainer.device)
    started = time.perf_counter()
    for _ in range(measured_steps):
        trainer.step(batch, registered)
    torch.cuda.synchronize(trainer.device)
    elapsed = time.perf_counter() - started
    return measured_steps / elapsed


__all__ = [
    "TrainingStep",
    "WorldModelTrainer",
    "benchmark_gradient_steps_per_second",
]
