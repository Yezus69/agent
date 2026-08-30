"""Dreamer-style world model with registry-bound outcome heads."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from autodidact.culture.reward_registry import RegisteredReward, RewardRegistry

from .config import WorldModelConfig
from .heads import AuditPixelDecoder, ChannelHeadSet, MLPHead, symlog
from .rssm import RSSM, RSSMSequence, RSSMState


@dataclass(frozen=True, slots=True)
class WorldModelBatch:
    """One batch-major, step-aligned replay sequence.

    ``previous_actions[:, t]`` is the action that led to observation ``t``.
    Rows marked by ``is_first`` reset recurrent state and ignore that action.
    The DINO target and continuation label describe observation ``t``. Pixel
    frames are optional and feed only the diagnostic decoder.
    """

    act_embeddings: Tensor
    audio_embeddings: Tensor
    previous_actions: Tensor
    dino_targets: Tensor
    continue_targets: Tensor
    is_first: Tensor
    loss_mask: Tensor | None = None
    audit_frames: Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.act_embeddings.shape[0]), int(self.act_embeddings.shape[1])

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> "WorldModelBatch":
        selected = torch.device(device)

        def move(value: Tensor | None) -> Tensor | None:
            return (
                None
                if value is None
                else value.to(device=selected, non_blocking=non_blocking)
            )

        return WorldModelBatch(
            act_embeddings=self.act_embeddings.to(
                device=selected, non_blocking=non_blocking
            ),
            audio_embeddings=self.audio_embeddings.to(
                device=selected, non_blocking=non_blocking
            ),
            previous_actions=self.previous_actions.to(
                device=selected, non_blocking=non_blocking
            ),
            dino_targets=self.dino_targets.to(
                device=selected, non_blocking=non_blocking
            ),
            continue_targets=self.continue_targets.to(
                device=selected, non_blocking=non_blocking
            ),
            is_first=self.is_first.to(device=selected, non_blocking=non_blocking),
            loss_mask=move(self.loss_mask),
            audit_frames=move(self.audit_frames),
        )


@dataclass(frozen=True, slots=True)
class WorldModelLoss:
    total: Tensor
    dino_cosine: Tensor
    dino_mse: Tensor
    channels: Mapping[str, Tensor]
    continuation: Tensor
    kl: Tensor
    kl_raw: Tensor
    kl_dynamic: Tensor
    kl_representation: Tensor
    pixel_audit: Tensor

    def detached_metrics(self) -> dict[str, float]:
        metrics = {
            "loss/total": float(self.total.detach().float().item()),
            "loss/dino_cosine": float(self.dino_cosine.detach().float().item()),
            "loss/dino_mse": float(self.dino_mse.detach().float().item()),
            "loss/continue": float(self.continuation.detach().float().item()),
            "loss/kl": float(self.kl.detach().float().item()),
            "loss/kl_raw": float(self.kl_raw.detach().float().item()),
            "loss/pixel_audit": float(self.pixel_audit.detach().float().item()),
        }
        metrics.update(
            {
                f"loss/channel/{name}": float(value.detach().float().item())
                for name, value in self.channels.items()
            }
        )
        return metrics


@dataclass(frozen=True, slots=True)
class ObservedSequence:
    states: RSSMSequence
    features: Tensor


@dataclass(frozen=True, slots=True)
class StepPrediction:
    state: RSSMState
    feature: Tensor
    channel_values: Mapping[str, Tensor]
    continue_probability: Tensor
    dino_features: Tensor


@dataclass(frozen=True, slots=True)
class ImaginedTrajectory:
    states: RSSMState
    features: Tensor
    channel_values: Mapping[str, Tensor]
    continue_probability: Tensor
    dino_features: Tensor


class WorldModel(nn.Module):
    """RSSM plus semantic, registered-channel, continue, and audit heads."""

    def __init__(
        self,
        config: WorldModelConfig,
        registry: RewardRegistry,
    ) -> None:
        super().__init__()
        if not isinstance(config, WorldModelConfig):
            raise TypeError("config must be WorldModelConfig")
        if not isinstance(registry, RewardRegistry):
            raise TypeError("registry must be RewardRegistry")
        self.config = config
        self._registry = registry
        registrations = registry.registrations()
        self._registered_names = tuple(item.channel for item in registrations)

        self.input_projection = nn.Sequential(
            nn.LayerNorm(config.embedding_dim, eps=1e-3),
            nn.Linear(config.embedding_dim, config.hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.embedding_dim, bias=False),
            nn.LayerNorm(config.embedding_dim, eps=1e-3),
        )
        self.rssm = RSSM(
            embedding_dim=config.embedding_dim,
            action_dim=config.action_dim,
            deter_dim=config.deter_dim,
            stoch_groups=config.stoch_groups,
            stoch_classes=config.stoch_classes,
            hidden_dim=config.hidden_dim,
            unimix_ratio=config.unimix_ratio,
        )
        self.dino_head = MLPHead(
            config.latent_dim,
            config.dino_target_dim,
            hidden_dim=config.head_hidden_dim,
            layers=config.head_layers,
        )
        self.channel_heads = ChannelHeadSet(
            self._registered_names,
            input_dim=config.latent_dim,
            hidden_dim=config.head_hidden_dim,
            layers=config.head_layers,
        )
        self.continue_head = MLPHead(
            config.latent_dim,
            1,
            hidden_dim=config.head_hidden_dim,
            layers=config.head_layers,
        )
        self.audit_decoder = AuditPixelDecoder(
            config.latent_dim, config.decoder_seed_channels
        )
        self.input_projection.apply(_initialize)

    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim

    @property
    def action_dim(self) -> int:
        return self.config.action_dim

    @property
    def channel_names(self) -> tuple[str, ...]:
        return self._registered_names

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def encode_inputs(
        self, act_embeddings: Tensor, audio_embeddings: Tensor
    ) -> Tensor:
        if act_embeddings.shape[:-1] != audio_embeddings.shape[:-1]:
            raise ValueError("act and audio embeddings must share leading dimensions")
        if act_embeddings.shape[-1] != self.config.act_embedding_dim:
            raise ValueError(
                "act embeddings must end in "
                f"{self.config.act_embedding_dim} values"
            )
        if audio_embeddings.shape[-1] != self.config.audio_embedding_dim:
            raise ValueError(
                "audio embeddings must end in "
                f"{self.config.audio_embedding_dim} values"
            )
        if act_embeddings.dtype != audio_embeddings.dtype:
            raise TypeError("act and audio embeddings must have one dtype")
        return self.input_projection(
            torch.cat((act_embeddings, audio_embeddings), dim=-1)
        )

    def observe(
        self,
        batch: WorldModelBatch,
        *,
        sample: bool = True,
    ) -> ObservedSequence:
        self._validate_batch(batch)
        embeddings = self.encode_inputs(
            batch.act_embeddings, batch.audio_embeddings
        )
        states = self.rssm.observe(
            embeddings,
            batch.previous_actions.to(dtype=embeddings.dtype),
            batch.is_first,
            sample=sample,
        )
        return ObservedSequence(states=states, features=states.posterior.feature)

    def observe_step(
        self,
        embedding: Tensor,
        previous_action: Tensor,
        previous_state: RSSMState | None,
        is_first: Tensor,
        *,
        sample: bool = False,
    ) -> RSSMState:
        """Public one-step filter used by the batched acting service.

        ``embedding`` is the concatenated 512-d act-path and 64-d audio input;
        absent audio is represented by exact zeros in its final 64 slots.
        """

        if embedding.ndim != 2 or embedding.shape[-1] != self.config.embedding_dim:
            raise ValueError(
                f"embedding must have shape [B, {self.config.embedding_dim}]"
            )
        projected = self.input_projection(embedding)
        posterior, _prior = self.rssm.observe_step(
            projected,
            previous_action.to(device=projected.device, dtype=projected.dtype),
            previous_state,
            is_first,
            sample=sample,
        )
        return posterior

    def evaluate_state(self, state: RSSMState) -> StepPrediction:
        """Evaluate learning heads without invoking the audit pixel decoder."""

        feature = state.feature
        active = self._active_names()
        all_values = self.channel_heads.values(feature)
        return StepPrediction(
            state=state,
            feature=feature,
            channel_values={name: all_values[name] for name in active},
            continue_probability=torch.sigmoid(
                self.continue_head(feature).squeeze(-1)
            ),
            dino_features=self.dino_head(feature),
        )

    def imagine_step(
        self,
        state: RSSMState,
        action: Tensor,
        *,
        sample: bool = True,
    ) -> StepPrediction:
        """Differentiable closed-loop prior step for actor imagination."""

        next_state = self.rssm.imagine_step(
            state,
            action.to(device=state.deter.device, dtype=state.deter.dtype),
            sample=sample,
        )
        return self.evaluate_state(next_state)

    def imagine(
        self,
        start: RSSMState,
        actions: Tensor,
        *,
        sample: bool = True,
    ) -> ImaginedTrajectory:
        """Roll a precomputed batch-major action sequence through the prior."""

        states = self.rssm.imagine(
            actions.to(device=start.deter.device, dtype=start.deter.dtype),
            start,
            sample=sample,
        )
        features = states.feature
        active = self._active_names()
        all_values = self.channel_heads.values(features)
        return ImaginedTrajectory(
            states=states,
            features=features,
            channel_values={name: all_values[name] for name in active},
            continue_probability=torch.sigmoid(
                self.continue_head(features).squeeze(-1)
            ),
            dino_features=self.dino_head(features),
        )

    def decode_pixels_for_audit(self, state: RSSMState | Tensor) -> Tensor:
        """Explicit diagnostics-only pixel path; no credit head calls this method."""

        features = state.feature if isinstance(state, RSSMState) else state
        return self.audit_decoder(features)

    def loss(
        self,
        batch: WorldModelBatch,
        registry: RewardRegistry,
        registered: Mapping[str, RegisteredReward],
    ) -> WorldModelLoss:
        """Compute the complete model objective from canonical issued targets."""

        if registry is not self._registry:
            raise ValueError("registry must be the instance used to build the model")
        self._validate_batch(batch)
        active = self._active_names()
        if set(registered) != set(active):
            raise ValueError(
                "registered target channels must exactly match active model channels"
            )

        channel_targets: dict[str, Tensor] = {}
        for name in active:
            issued = registered[name]
            if not isinstance(issued, RegisteredReward):
                raise TypeError(
                    "model channel targets must be canonical RegisteredReward values"
                )
            if issued.channels != (name,):
                raise ValueError(
                    "each model head requires one single-channel RegisteredReward"
                )
            tensor = registry.tensor(issued)
            if tuple(tensor.shape) != batch.shape:
                raise ValueError(
                    f"registered channel {name!r} must have shape {batch.shape}, "
                    f"got {tuple(tensor.shape)}"
                )
            if tensor.device.type not in {"cpu", batch.act_embeddings.device.type}:
                raise ValueError(
                    f"registered channel {name!r} is on an incompatible device"
                )
            if (
                tensor.device.type == "cuda"
                and tensor.device != batch.act_embeddings.device
            ):
                raise ValueError(
                    f"registered channel {name!r} must use the learner CUDA device"
                )
            channel_targets[name] = tensor.to(
                device=batch.act_embeddings.device, dtype=torch.float32
            )

        observed = self.observe(batch, sample=True)
        features = observed.features
        mask = (
            torch.ones(batch.shape, device=features.device, dtype=torch.float32)
            if batch.loss_mask is None
            else batch.loss_mask.to(device=features.device, dtype=torch.float32)
        )

        predicted_dino = self.dino_head(features).float()
        target_dino = symlog(batch.dino_targets.float())
        per_step_mse = (predicted_dino - target_dino).square().mean(dim=-1)
        per_step_cosine = 1.0 - F.cosine_similarity(
            predicted_dino, target_dino, dim=-1, eps=1e-6
        )
        dino_mse = _masked_mean(per_step_mse, mask)
        dino_cosine = _masked_mean(per_step_cosine, mask)

        transformed = self.channel_heads.transformed(features)
        channel_losses = {
            name: _masked_mean(
                (transformed[name].float() - symlog(channel_targets[name])).square(),
                mask,
            )
            for name in active
        }

        continue_logits = self.continue_head(features).squeeze(-1).float()
        continuation = _masked_mean(
            F.binary_cross_entropy_with_logits(
                continue_logits,
                batch.continue_targets.float(),
                reduction="none",
            ),
            mask,
        )

        combined_kl, raw_kl, dynamic_kl, representation_kl = self.rssm.kl_terms(
            observed.states.posterior,
            observed.states.prior,
            free_nats=self.config.kl_free_nats,
            dynamic_scale=self.config.kl_dynamic_scale,
            representation_scale=self.config.kl_representation_scale,
        )
        kl = _masked_mean(combined_kl, mask)
        kl_raw = _masked_mean(raw_kl, mask)
        kl_dynamic = _masked_mean(dynamic_kl, mask)
        kl_representation = _masked_mean(representation_kl, mask)

        pixel_audit = features.new_zeros((), dtype=torch.float32)
        if batch.audit_frames is not None and self.config.audit_decoder_scale > 0.0:
            decoded = self.decode_pixels_for_audit(features).float()
            target_pixels = batch.audit_frames.float().mul(1.0 / 255.0)
            per_step_pixels = (decoded - target_pixels).square().mean(dim=(-3, -2, -1))
            pixel_audit = _masked_mean(per_step_pixels, mask)

        channel_total = (
            torch.stack(tuple(channel_losses.values())).sum()
            if channel_losses
            else features.new_zeros((), dtype=torch.float32)
        )
        total = (
            self.config.dino_cosine_scale * dino_cosine
            + self.config.dino_mse_scale * dino_mse
            + self.config.channel_scale * channel_total
            + self.config.continue_scale * continuation
            + kl
            + self.config.audit_decoder_scale * pixel_audit
        )
        return WorldModelLoss(
            total=total,
            dino_cosine=dino_cosine,
            dino_mse=dino_mse,
            channels=channel_losses,
            continuation=continuation,
            kl=kl,
            kl_raw=kl_raw,
            kl_dynamic=kl_dynamic,
            kl_representation=kl_representation,
            pixel_audit=pixel_audit,
        )

    def _active_names(self) -> tuple[str, ...]:
        current = tuple(item.channel for item in self._registry.registrations())
        if current != self._registered_names:
            raise RuntimeError(
                "registry registrations changed after construction; rebuild the model"
            )
        return tuple(
            name
            for name in self._registered_names
            if not self._registry.is_suspended(name)
        )

    def _validate_batch(self, batch: WorldModelBatch) -> None:
        if not isinstance(batch, WorldModelBatch):
            raise TypeError("batch must be WorldModelBatch")
        if batch.act_embeddings.ndim != 3:
            raise ValueError("act_embeddings must have shape [B, T, D]")
        batch_size, length = batch.act_embeddings.shape[:2]
        if batch_size <= 0 or length <= 0:
            raise ValueError("batch and sequence dimensions must be non-empty")
        expected = {
            "act_embeddings": (
                batch_size,
                length,
                self.config.act_embedding_dim,
            ),
            "audio_embeddings": (
                batch_size,
                length,
                self.config.audio_embedding_dim,
            ),
            "previous_actions": (batch_size, length, self.config.action_dim),
            "dino_targets": (
                batch_size,
                length,
                self.config.dino_target_dim,
            ),
            "continue_targets": (batch_size, length),
            "is_first": (batch_size, length),
        }
        for name, shape in expected.items():
            actual = getattr(batch, name)
            if tuple(actual.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(actual.shape)}")
        floating = (
            batch.act_embeddings,
            batch.audio_embeddings,
            batch.previous_actions,
            batch.dino_targets,
            batch.continue_targets,
        )
        if not all(torch.is_floating_point(value) for value in floating):
            raise TypeError("model inputs and numeric targets must be floating point")
        devices = {value.device for value in floating}
        devices.add(batch.is_first.device)
        if batch.loss_mask is not None:
            devices.add(batch.loss_mask.device)
        if batch.audit_frames is not None:
            devices.add(batch.audit_frames.device)
        if len(devices) != 1:
            raise ValueError("every model batch tensor must share one device")
        finite = torch.stack(tuple(torch.isfinite(value).all() for value in floating))
        if not bool(finite.all().item()):
            raise ValueError("model inputs and numeric targets must be finite")
        if not bool(
            (
                (batch.continue_targets >= 0.0)
                & (batch.continue_targets <= 1.0)
            )
            .all()
            .item()
        ):
            raise ValueError("continue_targets must be probabilities in [0, 1]")
        if batch.is_first.dtype != torch.bool:
            raise TypeError("is_first must have dtype torch.bool")
        if batch.loss_mask is not None:
            if tuple(batch.loss_mask.shape) != (batch_size, length):
                raise ValueError("loss_mask must have shape [B, T]")
            if batch.loss_mask.dtype != torch.bool:
                raise TypeError("loss_mask must have dtype torch.bool")
            if not bool(batch.loss_mask.any().item()):
                raise ValueError("loss_mask must select at least one step")
        if batch.audit_frames is not None:
            wanted = (batch_size, length, 90, 160, 3)
            if tuple(batch.audit_frames.shape) != wanted:
                raise ValueError(
                    f"audit_frames must have shape {wanted}, "
                    f"got {tuple(batch.audit_frames.shape)}"
                )
            if batch.audit_frames.dtype != torch.uint8:
                raise TypeError("audit_frames must have dtype torch.uint8")


def _masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    numerator = (value.float() * mask).sum()
    return numerator / mask.sum().clamp_min(1.0)


def _initialize(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


__all__ = [
    "ImaginedTrajectory",
    "ObservedSequence",
    "StepPrediction",
    "WorldModel",
    "WorldModelBatch",
    "WorldModelLoss",
]
