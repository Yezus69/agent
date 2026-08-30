"""Explicit step-aligned replay sequence loading for world-model training.

This module intentionally loads observation, action, semantic, continuation,
and optional audit-pixel arrays only. Persisted channel-labelled scalar arrays
remain outside the learner boundary: a trusted fixture/collector service must
turn them into canonical ``RegisteredReward`` capabilities before calling the
model. An opaque registry capability cannot be reconstructed from disk.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import WorldModelConfig
from .model import WorldModelBatch
from .replay import (
    ReplayStore,
    SamplingWeights,
    ShardInfo,
    make_training_distribution,
)

ACT_EMBEDDING_ARRAY = "act_embedding"
AUDIO_EMBEDDING_ARRAY = "audio_embedding"
PREVIOUS_ACTION_ARRAY = "previous_action"
DINO_TARGET_ARRAY = "dino_features"
CONTINUE_ARRAY = "continue"
IS_FIRST_ARRAY = "is_first"
AUDIT_FRAME_ARRAY = "frame_u8"
GAME_TIME_MS_ARRAY = "t_game_ms"
_MATERIALIZED_SEQUENCE_ARRAYS = frozenset(
    {
        ACT_EMBEDDING_ARRAY,
        PREVIOUS_ACTION_ARRAY,
        DINO_TARGET_ARRAY,
        CONTINUE_ARRAY,
        IS_FIRST_ARRAY,
    }
)


class StampedReplayUnavailableError(ValueError):
    """No replay shard has every array required by the learner."""


@dataclass(frozen=True, slots=True)
class ReplayWindow:
    shard: ShardInfo
    start: int
    stop: int
    valid_steps: int


@dataclass(frozen=True, slots=True)
class LoadedReplayBatch:
    batch: WorldModelBatch
    windows: tuple[ReplayWindow, ...]
    _retention_pin: ExitStack | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    _closed: bool = field(default=False, init=False, repr=False, compare=False)

    def __enter__(self) -> "LoadedReplayBatch":
        if self._closed:
            raise RuntimeError("loaded replay batch is already closed")
        return self

    def close(self) -> None:
        """Release any ephemeral generation pins owned by this batch."""

        if self._closed:
            return
        pin = self._retention_pin
        if pin is not None:
            pin.close()
        object.__setattr__(self, "_retention_pin", None)
        object.__setattr__(self, "_closed", True)

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        # Explicit context ownership is required on the learner path.  This is
        # only a defensive fallback for interactive/read-only callers.
        try:
            self.close()
        except BaseException:
            pass


class ReplaySequenceLoader:
    """Copy randomized fixed-length windows from generation-validated mmaps.

    Every sampled window is an independent truncated-BPTT sequence. Its first
    row is marked ``is_first`` and its previous action is zeroed even when the
    underlying episode continues from an earlier shard row. True episode reset
    flags inside the window are preserved. Thus recurrent state never leaks
    across independently sampled windows and the action at every reset is
    unambiguously ignored.
    """

    def __init__(
        self,
        store: ReplayStore,
        config: WorldModelConfig,
        *,
        sampling_weights: SamplingWeights | None = None,
        include_audit_frames: bool = False,
    ) -> None:
        if not isinstance(store, ReplayStore):
            raise TypeError("store must be ReplayStore")
        if not isinstance(config, WorldModelConfig):
            raise TypeError("config must be WorldModelConfig")
        self.store = store
        self.config = config
        self.sampling_weights = sampling_weights or SamplingWeights()
        self.include_audit_frames = bool(include_audit_frames)

    def sample(
        self,
        *,
        batch_size: int | None = None,
        sequence_length: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> LoadedReplayBatch:
        size = self.config.batch_size if batch_size is None else batch_size
        length = (
            self.config.sequence_length if sequence_length is None else sequence_length
        )
        for name, value in (("batch_size", size), ("sequence_length", length)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        generator = rng if rng is not None else np.random.default_rng()

        distribution = self.store.training_distribution(self.sampling_weights)
        return self._sample_distribution(
            distribution.shards,
            distribution.probabilities,
            size=size,
            length=length,
            generator=generator,
            pin_generations=False,
        )

    def sample_stamped(
        self,
        *,
        batch_size: int | None = None,
        sequence_length: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> LoadedReplayBatch:
        """Sample only shards whose asynchronous semantic stamp is visible.

        Ingest and feature stamping are intentionally concurrent.  Filtering
        here prevents a newly committed, not-yet-stamped shard from making an
        otherwise ready learner fail or stall probabilistically.
        """

        size = self.config.batch_size if batch_size is None else batch_size
        length = (
            self.config.sequence_length if sequence_length is None else sequence_length
        )
        for name, value in (("batch_size", size), ("sequence_length", length)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        eligible = tuple(
            shard
            for shard in self.store.list_shards()
            if _MATERIALIZED_SEQUENCE_ARRAYS <= set(shard.array_names)
        )
        if not eligible:
            raise StampedReplayUnavailableError(
                "no replay shard has a completed semantic feature stamp"
            )
        distribution = make_training_distribution(
            eligible,
            self.sampling_weights,
        )
        generator = rng if rng is not None else np.random.default_rng()
        return self._sample_distribution(
            distribution.shards,
            distribution.probabilities,
            size=size,
            length=length,
            generator=generator,
            pin_generations=True,
        )

    def _sample_distribution(
        self,
        shards: tuple[ShardInfo, ...],
        masses: tuple[float, ...],
        *,
        size: int,
        length: int,
        generator: np.random.Generator,
        pin_generations: bool,
    ) -> LoadedReplayBatch:
        if not shards:
            raise ValueError("cannot sample an empty replay")
        probabilities = np.asarray(masses, dtype=np.float64)
        probabilities /= probabilities.sum()
        selected = generator.choice(
            len(shards), size=size, replace=True, p=probabilities
        )
        selected_shards = tuple(
            shards[int(index)] for index in np.atleast_1d(selected)
        )
        retention_pin: ExitStack | None = None
        if pin_generations:
            retention_pin = ExitStack()
            try:
                selected_shards = retention_pin.enter_context(
                    self.store.pin_samples(selected_shards)
                )
            except BaseException:
                retention_pin.close()
                raise

        rows: dict[str, list[np.ndarray]] = {
            ACT_EMBEDDING_ARRAY: [],
            AUDIO_EMBEDDING_ARRAY: [],
            PREVIOUS_ACTION_ARRAY: [],
            DINO_TARGET_ARRAY: [],
            CONTINUE_ARRAY: [],
            IS_FIRST_ARRAY: [],
        }
        audit_rows: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        windows: list[ReplayWindow] = []
        try:
            for shard in selected_shards:
                if shard.step_count >= length:
                    start = int(generator.integers(0, shard.step_count - length + 1))
                    valid_steps = length
                else:
                    start = 0
                    valid_steps = shard.step_count
                stop = start + valid_steps
                with self.store.open_sample(shard) as opened:
                    arrays = opened.arrays
                    self._validate_arrays(arrays, shard)
                    rows[ACT_EMBEDDING_ARRAY].append(
                        _padded(
                            arrays[ACT_EMBEDDING_ARRAY][start:stop], length, fill=0
                        )
                    )
                    if AUDIO_EMBEDDING_ARRAY in arrays:
                        audio = _padded(
                            arrays[AUDIO_EMBEDDING_ARRAY][start:stop], length, fill=0
                        )
                    else:
                        audio = np.zeros(
                            (length, self.config.audio_embedding_dim), dtype=np.float32
                        )
                    rows[AUDIO_EMBEDDING_ARRAY].append(audio)
                    actions = _padded(
                        arrays[PREVIOUS_ACTION_ARRAY][start:stop], length, fill=0
                    )
                    actions[0] = 0.0
                    rows[PREVIOUS_ACTION_ARRAY].append(actions)
                    rows[DINO_TARGET_ARRAY].append(
                        _padded(
                            arrays[DINO_TARGET_ARRAY][start:stop], length, fill=0
                        )
                    )
                    rows[CONTINUE_ARRAY].append(
                        _padded(arrays[CONTINUE_ARRAY][start:stop], length, fill=0)
                    )
                    reset = _padded(
                        arrays[IS_FIRST_ARRAY][start:stop],
                        length,
                        fill=True,
                        dtype=np.dtype(np.bool_),
                    )
                    reset[0] = True
                    rows[IS_FIRST_ARRAY].append(reset)
                    if self.include_audit_frames:
                        audit_rows.append(
                            _padded(
                                arrays[AUDIT_FRAME_ARRAY][start:stop], length, fill=0
                            )
                        )
                valid_mask = np.zeros(length, dtype=np.bool_)
                valid_mask[:valid_steps] = True
                masks.append(valid_mask)
                windows.append(
                    ReplayWindow(
                        shard=shard,
                        start=start,
                        stop=stop,
                        valid_steps=valid_steps,
                    )
                )

            stacked = {name: np.stack(items, axis=0) for name, items in rows.items()}
            batch = WorldModelBatch(
                act_embeddings=torch.from_numpy(
                    stacked[ACT_EMBEDDING_ARRAY].astype(np.float32, copy=False)
                ),
                audio_embeddings=torch.from_numpy(
                    stacked[AUDIO_EMBEDDING_ARRAY].astype(np.float32, copy=False)
                ),
                previous_actions=torch.from_numpy(
                    stacked[PREVIOUS_ACTION_ARRAY].astype(np.float32, copy=False)
                ),
                dino_targets=torch.from_numpy(
                    stacked[DINO_TARGET_ARRAY].astype(np.float32, copy=False)
                ),
                continue_targets=torch.from_numpy(
                    stacked[CONTINUE_ARRAY].astype(np.float32, copy=False)
                ),
                is_first=torch.from_numpy(stacked[IS_FIRST_ARRAY]),
                loss_mask=torch.from_numpy(np.stack(masks, axis=0)),
                audit_frames=(
                    torch.from_numpy(np.stack(audit_rows, axis=0))
                    if self.include_audit_frames
                    else None
                ),
            )
            return LoadedReplayBatch(
                batch=batch,
                windows=tuple(windows),
                _retention_pin=retention_pin,
            )
        except BaseException:
            if retention_pin is not None:
                retention_pin.close()
            raise

    def _validate_arrays(
        self,
        arrays: object,
        shard: ShardInfo,
    ) -> None:
        required_shapes = {
            ACT_EMBEDDING_ARRAY: (shard.step_count, self.config.act_embedding_dim),
            PREVIOUS_ACTION_ARRAY: (shard.step_count, self.config.action_dim),
            DINO_TARGET_ARRAY: (shard.step_count, self.config.dino_target_dim),
            CONTINUE_ARRAY: (shard.step_count,),
            IS_FIRST_ARRAY: (shard.step_count,),
        }
        if not hasattr(arrays, "keys"):
            raise TypeError("replay arrays must be a mapping")
        for name, shape in required_shapes.items():
            if name not in arrays:  # type: ignore[operator]
                raise ValueError(f"shard {shard.shard_id!r} is missing {name!r}")
            value = arrays[name]  # type: ignore[index]
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"shard {shard.shard_id!r} array {name!r} must have "
                    f"shape {shape}, got {tuple(value.shape)}"
                )
            if name not in {CONTINUE_ARRAY, IS_FIRST_ARRAY} and value.dtype.kind != "f":
                raise TypeError(f"shard array {name!r} must be floating point")
        if AUDIO_EMBEDDING_ARRAY in arrays:  # type: ignore[operator]
            audio = arrays[AUDIO_EMBEDDING_ARRAY]  # type: ignore[index]
            wanted = (shard.step_count, self.config.audio_embedding_dim)
            if tuple(audio.shape) != wanted or audio.dtype.kind != "f":
                raise ValueError(
                    f"shard audio_embedding must be floating point with shape {wanted}"
                )
        continuation = arrays[CONTINUE_ARRAY]  # type: ignore[index]
        if not np.isin(continuation, (0, 1)).all():
            raise ValueError("continue values must be exactly zero or one")
        reset = arrays[IS_FIRST_ARRAY]  # type: ignore[index]
        if not np.isin(reset, (0, 1, False, True)).all():
            raise ValueError("is_first values must be boolean-like")
        if self.include_audit_frames:
            if AUDIT_FRAME_ARRAY not in arrays:  # type: ignore[operator]
                raise ValueError(
                    "audit frame decoding requested but frame_u8 is absent"
                )
            frames = arrays[AUDIT_FRAME_ARRAY]  # type: ignore[index]
            wanted = (shard.step_count, 90, 160, 3)
            if tuple(frames.shape) != wanted or frames.dtype != np.dtype(np.uint8):
                raise ValueError(f"frame_u8 must be uint8 with shape {wanted}")


def _padded(
    value: np.ndarray,
    length: int,
    *,
    fill: int | bool,
    dtype: np.dtype[object] | None = None,
) -> np.ndarray:
    selected_dtype = value.dtype if dtype is None else dtype
    result = np.full((length, *value.shape[1:]), fill, dtype=selected_dtype)
    result[: value.shape[0]] = value
    return result


__all__ = [
    "ACT_EMBEDDING_ARRAY",
    "AUDIO_EMBEDDING_ARRAY",
    "AUDIT_FRAME_ARRAY",
    "CONTINUE_ARRAY",
    "DINO_TARGET_ARRAY",
    "GAME_TIME_MS_ARRAY",
    "IS_FIRST_ARRAY",
    "LoadedReplayBatch",
    "PREVIOUS_ACTION_ARRAY",
    "ReplaySequenceLoader",
    "ReplayWindow",
    "StampedReplayUnavailableError",
]
