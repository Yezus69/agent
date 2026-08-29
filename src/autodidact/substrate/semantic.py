"""Frozen, offline semantic encoders and bounded asynchronous inference.

The semantic models are replay targets, not act-path inputs.  Their occupants
are selected by ``configs/models.yaml`` and are resolved directly from an
already-populated Hugging Face cache at an immutable revision.  No method in
this module owns or mutates replay storage.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
from queue import Full
import re
from threading import Condition, RLock, Thread, current_thread
import time
from typing import Any, Final
from weakref import ReferenceType, ref

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

REPLAY_HEIGHT: Final = 90
REPLAY_WIDTH: Final = 160
PLACE_HEIGHT: Final = 360
PLACE_WIDTH: Final = 640
RGB_CHANNELS: Final = 3
REPLAY_FEATURE_DIM: Final = 768
PLACE_FEATURE_DIM: Final = 384
DEFAULT_ASYNC_REQUEST_FRAMES: Final = 1_024

_DINO_RESIZE_SHORTEST: Final = 256
_DINO_CROP_SIZE: Final = 224
_DINO_PATCH_SIZE: Final = 14
_IMAGENET_MEAN: Final = (0.485, 0.456, 0.406)
_IMAGENET_STD: Final = (0.229, 0.224, 0.225)
_PINNED_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_MODEL_CONFIG_SCHEMA_VERSION: Final = 1
_SEMANTIC_SEATS: Final = frozenset({"replay", "place"})
_SEMANTIC_MODEL_KEYS: Final = frozenset(
    {
        "model_id",
        "revision",
        "dimension",
        "batch_size",
        "precision",
        "local_files_only",
    }
)
FrameBatch = np.ndarray | Tensor


class SemanticError(RuntimeError):
    """Base class for semantic-model failures."""


class SemanticConfigurationError(SemanticError):
    """A semantic model seat is absent or violates its contract."""


class LocalModelUnavailableError(SemanticError):
    """A pinned model snapshot is not available on local storage."""


class SemanticDependencyError(SemanticError):
    """An optional dependency required to load a configured model is absent."""


class SemanticOutputError(SemanticError):
    """A configured model returned an invalid embedding."""


class FrameValidationError(ValueError):
    """Raw frames do not match the NumPy/Torch pixel boundary."""


class StamperClosedError(SemanticError):
    """Work was submitted after the asynchronous stamper was closed."""


class StampQueueFullError(Full):
    """The bounded semantic queue could not accept more work."""


@dataclass(frozen=True, slots=True)
class SemanticModelSpec:
    """One config-bound frozen model occupant."""

    model_id: str
    revision: str
    dimension: int
    batch_size: int
    precision: str
    local_files_only: bool


def _default_config_path() -> Path:
    """Find the repository config without depending on the process cwd."""

    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        candidate = parent / "configs" / "models.yaml"
        if candidate.is_file():
            return candidate
    # Preserve a useful deterministic error path for installed/minimal trees.
    return module_path.parents[3] / "configs" / "models.yaml"


def _mapping(value: object, location: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SemanticConfigurationError(f"{location} must be a mapping")
    return value


def _reject_unknown_keys(
    value: Mapping[str, object],
    *,
    allowed: frozenset[str],
    location: str,
) -> None:
    unknown = [key for key in value if key not in allowed]
    if not unknown:
        return
    label = "key" if len(unknown) == 1 else "keys"
    rendered = ", ".join(sorted(repr(key) for key in unknown))
    raise SemanticConfigurationError(f"{location} has unknown {label}: {rendered}")


def _nonblank_string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise SemanticConfigurationError(
            f"{location} must be a non-blank, trimmed string"
        )
    return value


def _positive_integer(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SemanticConfigurationError(f"{location} must be a positive integer")
    return value


def _canonical_precision(value: object, location: str) -> str:
    precision = _nonblank_string(value, location).lower()
    aliases = {
        "float16": "float16",
        "fp16": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
        "float32": "float32",
        "fp32": "float32",
    }
    try:
        return aliases[precision]
    except KeyError as error:
        raise SemanticConfigurationError(
            f"{location} must be float16, bfloat16, or float32"
        ) from error


def _parse_model_spec(
    value: object,
    *,
    location: str,
    expected_dimension: int,
) -> SemanticModelSpec:
    raw = _mapping(value, location)
    _reject_unknown_keys(
        raw,
        allowed=_SEMANTIC_MODEL_KEYS,
        location=location,
    )
    try:
        model_id = _nonblank_string(raw["model_id"], f"{location}.model_id")
        revision = _nonblank_string(raw["revision"], f"{location}.revision")
        dimension = _positive_integer(raw["dimension"], f"{location}.dimension")
        batch_size = _positive_integer(raw["batch_size"], f"{location}.batch_size")
        precision = _canonical_precision(raw["precision"], f"{location}.precision")
        local_files_only = raw["local_files_only"]
    except KeyError as error:
        raise SemanticConfigurationError(
            f"{location} is missing required key {error.args[0]!r}"
        ) from error

    if _PINNED_REVISION.fullmatch(revision) is None:
        raise SemanticConfigurationError(
            f"{location}.revision must be a pinned 40-character lowercase commit"
        )
    if dimension != expected_dimension:
        raise SemanticConfigurationError(
            f"{location}.dimension must be {expected_dimension}, got {dimension}"
        )
    if local_files_only is not True:
        raise SemanticConfigurationError(
            f"{location}.local_files_only must be true; network loading is forbidden"
        )
    return SemanticModelSpec(
        model_id=model_id,
        revision=revision,
        dimension=dimension,
        batch_size=batch_size,
        precision=precision,
        local_files_only=True,
    )


def load_semantic_model_specs(
    config_path: str | os.PathLike[str] | None = None,
) -> tuple[SemanticModelSpec, SemanticModelSpec]:
    """Load replay/place model seats from ``configs/models.yaml``.

    Only immutable commit revisions with ``local_files_only: true`` are
    accepted.  The returned order is ``(replay, place)``.
    """

    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else _default_config_path()
    )
    if not path.is_file():
        raise SemanticConfigurationError(
            f"semantic model config does not exist: {path}"
        )
    try:
        import yaml
    except ImportError as error:
        raise SemanticDependencyError(
            "loading semantic model seats requires PyYAML; install the project "
            "runtime dependencies"
        ) from error
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise SemanticConfigurationError(
            f"cannot read semantic model config {path}: {error}"
        ) from error

    root = _mapping(payload, str(path))
    schema_version = root.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != _MODEL_CONFIG_SCHEMA_VERSION
    ):
        raise SemanticConfigurationError(
            "schema_version must be integer "
            f"{_MODEL_CONFIG_SCHEMA_VERSION}, got {schema_version!r}"
        )
    try:
        substrate = _mapping(root["substrate"], "substrate")
        semantic = _mapping(substrate["semantic"], "substrate.semantic")
        _reject_unknown_keys(
            semantic,
            allowed=_SEMANTIC_SEATS,
            location="substrate.semantic",
        )
        replay_value = semantic["replay"]
        place_value = semantic["place"]
    except KeyError as error:
        raise SemanticConfigurationError(
            "models config must define substrate.semantic.replay and "
            f"substrate.semantic.place (missing {error.args[0]!r})"
        ) from error

    replay = _parse_model_spec(
        replay_value,
        location="substrate.semantic.replay",
        expected_dimension=REPLAY_FEATURE_DIM,
    )
    place = _parse_model_spec(
        place_value,
        location="substrate.semantic.place",
        expected_dimension=PLACE_FEATURE_DIM,
    )
    return replay, place


def _huggingface_cache_root(
    cache_dir: str | os.PathLike[str] | None,
) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    configured_hub = os.environ.get("HF_HUB_CACHE")
    if configured_hub:
        return Path(configured_hub).expanduser().resolve()
    configured_home = os.environ.get("HF_HOME")
    if configured_home:
        return (Path(configured_home).expanduser() / "hub").resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return (Path(xdg_cache).expanduser() / "huggingface" / "hub").resolve()
    return (Path.home() / ".cache" / "huggingface" / "hub").resolve()


def _snapshot_path(
    spec: SemanticModelSpec,
    *,
    cache_dir: str | os.PathLike[str] | None,
    override: str | os.PathLike[str] | None,
) -> Path:
    if override is not None:
        snapshot = Path(override).expanduser().resolve()
    else:
        repo_directory = "models--" + "--".join(spec.model_id.split("/"))
        snapshot = (
            _huggingface_cache_root(cache_dir)
            / repo_directory
            / "snapshots"
            / spec.revision
        )
    if not snapshot.is_dir():
        raise LocalModelUnavailableError(
            "pinned local snapshot is unavailable for "
            f"{spec.model_id}@{spec.revision}: {snapshot}. "
            "Populate the cache out of band; runtime download is disabled."
        )
    return snapshot


def _validate_snapshot(snapshot: Path, spec: SemanticModelSpec) -> None:
    config_path = snapshot / "config.json"
    weights = (snapshot / "model.safetensors", snapshot / "pytorch_model.bin")
    if not config_path.is_file() or not any(path.is_file() for path in weights):
        raise LocalModelUnavailableError(
            f"local snapshot {snapshot} must contain config.json and model weights"
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise LocalModelUnavailableError(
            f"cannot read local model config {config_path}: {error}"
        ) from error
    if not isinstance(config, dict):
        raise LocalModelUnavailableError(f"model config {config_path} is not an object")
    expected = {
        "model_type": "dinov2_with_registers",
        "hidden_size": spec.dimension,
    }
    for key, wanted in expected.items():
        if config.get(key) != wanted:
            raise LocalModelUnavailableError(
                f"model config {config_path} has {key}={config.get(key)!r}; "
                f"expected {wanted!r}"
            )
    register_tokens = config.get("num_register_tokens")
    if (
        isinstance(register_tokens, bool)
        or not isinstance(register_tokens, int)
        or register_tokens <= 0
    ):
        raise LocalModelUnavailableError(
            f"model config {config_path} is not a DINOv2-with-registers encoder"
        )


def _load_local_model(snapshot: Path, spec: SemanticModelSpec) -> nn.Module:
    _validate_snapshot(snapshot, spec)
    try:
        from transformers import Dinov2WithRegistersModel
    except (ImportError, ModuleNotFoundError) as error:
        raise SemanticDependencyError(
            "loading DINOv2-with-registers requires compatible transformers "
            "and safetensors installations"
        ) from error
    try:
        return Dinov2WithRegistersModel.from_pretrained(
            str(snapshot),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=(snapshot / "model.safetensors").is_file(),
            attn_implementation="sdpa",
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise LocalModelUnavailableError(
            f"failed to load pinned local model {spec.model_id}@{spec.revision} "
            f"from {snapshot}: {error}"
        ) from error


def _explicit_device(value: str | torch.device) -> torch.device:
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid semantic device {value!r}") from error
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("semantic device must be explicit CPU or indexed CUDA")
    if device.type == "cuda":
        if device.index is None:
            raise ValueError("CUDA semantic device must include an index, e.g. cuda:1")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA semantic device requested but CUDA is unavailable")
        if not 0 <= device.index < torch.cuda.device_count():
            raise ValueError(
                f"CUDA device index {device.index} is unavailable; found "
                f"{torch.cuda.device_count()} devices"
            )
    return device


def _injected_batch_size(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _injected_precision(value: object, name: str) -> str:
    try:
        return _canonical_precision(value, name)
    except SemanticConfigurationError as error:
        raise ValueError(str(error)) from error


def _compute_dtype(device: torch.device, precision: str) -> torch.dtype:
    if device.type != "cuda" or precision == "float32":
        return torch.float32
    return torch.float16 if precision == "float16" else torch.bfloat16


def _freeze_on_device(
    model: nn.Module,
    device: torch.device,
    seat: str,
    precision: str,
) -> nn.Module:
    if not isinstance(model, nn.Module):
        raise TypeError(f"{seat}_model must be a torch.nn.Module")
    try:
        model.requires_grad_(False)
        model.eval()
        model.to(device=device, dtype=_compute_dtype(device, precision))
    except (RuntimeError, TypeError, ValueError) as error:
        raise SemanticError(
            f"cannot place frozen {seat} model on {device}: {error}"
        ) from error
    return model


def _validate_frames(
    frames: FrameBatch,
    *,
    height: int,
    width: int,
    seat: str,
) -> Tensor:
    """Return an owned NCHW batch while preserving uint8/float32 wire dtype."""

    if isinstance(frames, np.ndarray):
        if frames.dtype not in {np.dtype(np.uint8), np.dtype(np.float32)}:
            raise FrameValidationError(
                f"{seat} NumPy frames must be uint8 or float32, got {frames.dtype}"
            )
        if frames.ndim not in {3, 4} or frames.shape[-1] != RGB_CHANNELS:
            raise FrameValidationError(
                f"{seat} NumPy frames must be HWC or NHWC with three channels"
            )
        array = np.array(frames, order="C", copy=True)
        tensor = torch.from_numpy(array)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.permute(0, 3, 1, 2)
    elif isinstance(frames, Tensor):
        if frames.dtype not in {torch.uint8, torch.float32}:
            raise FrameValidationError(
                f"{seat} Torch frames must be uint8 or float32, got {frames.dtype}"
            )
        if frames.ndim not in {3, 4}:
            raise FrameValidationError(f"{seat} Torch frames must have rank 3 or 4")
        tensor = frames.detach()
        if tensor.ndim == 3:
            if tensor.shape[-1] == RGB_CHANNELS:
                tensor = tensor.permute(2, 0, 1)
            elif tensor.shape[0] != RGB_CHANNELS:
                raise FrameValidationError(
                    f"{seat} Torch frames must be HWC or CHW with three channels"
                )
            tensor = tensor.unsqueeze(0)
        elif tensor.shape[-1] == RGB_CHANNELS:
            tensor = tensor.permute(0, 3, 1, 2)
        elif tensor.shape[1] != RGB_CHANNELS:
            raise FrameValidationError(
                f"{seat} Torch frames must be NHWC or NCHW with three channels"
            )
        tensor = tensor.contiguous().clone()
    else:
        raise TypeError(f"{seat} frames must be a NumPy array or torch.Tensor")

    expected = (RGB_CHANNELS, height, width)
    if tuple(tensor.shape[1:]) != expected:
        raise FrameValidationError(
            f"{seat} frame shape must resolve to NCHW with CHW={expected}, "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] <= 0:
        raise FrameValidationError(f"{seat} frame batch cannot be empty")
    if tensor.dtype == torch.uint8:
        return tensor
    if not bool(torch.isfinite(tensor).all().item()):
        raise FrameValidationError(f"{seat} float32 frames must contain finite values")
    minimum = float(tensor.amin().item())
    maximum = float(tensor.amax().item())
    if minimum < 0.0 or maximum > 1.0:
        raise FrameValidationError(
            f"{seat} float32 frames must be scaled to [0, 1], got "
            f"range [{minimum}, {maximum}]"
        )
    return tensor


def validate_replay_frames(frames: FrameBatch) -> Tensor:
    """Validate replay pixels and return owned ``NCHW`` frames."""

    return _validate_frames(
        frames,
        height=REPLAY_HEIGHT,
        width=REPLAY_WIDTH,
        seat="replay",
    )


def validate_place_frames(frames: FrameBatch) -> Tensor:
    """Validate place keyframes and return owned ``NCHW`` frames."""

    return _validate_frames(
        frames,
        height=PLACE_HEIGHT,
        width=PLACE_WIDTH,
        seat="place",
    )


def _owned_replay_queue_frames(
    frames: FrameBatch,
    *,
    pinned: bool,
    max_frames: int,
) -> Tensor:
    """Validate and make exactly one owned, contiguous NHWC staging copy."""

    if isinstance(frames, np.ndarray):
        if frames.dtype not in {np.dtype(np.uint8), np.dtype(np.float32)}:
            raise FrameValidationError(
                f"replay NumPy frames must be uint8 or float32, got {frames.dtype}"
            )
        if frames.ndim not in {3, 4} or frames.shape[-1] != RGB_CHANNELS:
            raise FrameValidationError(
                "replay NumPy frames must be HWC or NHWC with three channels"
            )
        source = frames[None] if frames.ndim == 3 else frames
        expected_tail = (REPLAY_HEIGHT, REPLAY_WIDTH, RGB_CHANNELS)
        if tuple(source.shape[1:]) != expected_tail:
            raise FrameValidationError(
                f"replay frame shape must be NHWC with HWC={expected_tail}, "
                f"got {tuple(source.shape)}"
            )
        if source.shape[0] <= 0:
            raise FrameValidationError("replay frame batch cannot be empty")
        if source.shape[0] > max_frames:
            raise FrameValidationError(
                f"one submission may contain at most {max_frames} frames, "
                f"got {source.shape[0]}"
            )
        if source.dtype == np.dtype(np.float32):
            if not np.isfinite(source).all():
                raise FrameValidationError(
                    "replay float32 frames must contain finite values"
                )
            minimum = float(source.min())
            maximum = float(source.max())
            if minimum < 0.0 or maximum > 1.0:
                raise FrameValidationError(
                    "replay float32 frames must be scaled to [0, 1], got "
                    f"range [{minimum}, {maximum}]"
                )
        dtype = torch.uint8 if source.dtype == np.dtype(np.uint8) else torch.float32
        owned = torch.empty(
            source.shape,
            dtype=dtype,
            device="cpu",
            pin_memory=pinned,
        )
        np.copyto(owned.numpy(), source, casting="no")
        return owned

    if not isinstance(frames, Tensor):
        raise TypeError("replay frames must be a NumPy array or torch.Tensor")
    if frames.dtype not in {torch.uint8, torch.float32}:
        raise FrameValidationError(
            f"replay Torch frames must be uint8 or float32, got {frames.dtype}"
        )
    if frames.ndim not in {3, 4}:
        raise FrameValidationError("replay Torch frames must have rank 3 or 4")
    source_tensor = frames.detach()
    if source_tensor.ndim == 3:
        if source_tensor.shape[-1] == RGB_CHANNELS:
            source_tensor = source_tensor.unsqueeze(0)
        elif source_tensor.shape[0] == RGB_CHANNELS:
            source_tensor = source_tensor.permute(1, 2, 0).unsqueeze(0)
        else:
            raise FrameValidationError(
                "replay Torch frames must be HWC or CHW with three channels"
            )
    elif source_tensor.shape[-1] == RGB_CHANNELS:
        pass
    elif source_tensor.shape[1] == RGB_CHANNELS:
        source_tensor = source_tensor.permute(0, 2, 3, 1)
    else:
        raise FrameValidationError(
            "replay Torch frames must be NHWC or NCHW with three channels"
        )
    expected_tail = (REPLAY_HEIGHT, REPLAY_WIDTH, RGB_CHANNELS)
    if tuple(source_tensor.shape[1:]) != expected_tail:
        raise FrameValidationError(
            f"replay frame shape must be NHWC with HWC={expected_tail}, "
            f"got {tuple(source_tensor.shape)}"
        )
    if source_tensor.shape[0] <= 0:
        raise FrameValidationError("replay frame batch cannot be empty")
    if source_tensor.shape[0] > max_frames:
        raise FrameValidationError(
            f"one submission may contain at most {max_frames} frames, "
            f"got {source_tensor.shape[0]}"
        )
    if source_tensor.dtype == torch.float32:
        if not bool(torch.isfinite(source_tensor).all().item()):
            raise FrameValidationError(
                "replay float32 frames must contain finite values"
            )
        minimum = float(source_tensor.amin().item())
        maximum = float(source_tensor.amax().item())
        if minimum < 0.0 or maximum > 1.0:
            raise FrameValidationError(
                "replay float32 frames must be scaled to [0, 1], got "
                f"range [{minimum}, {maximum}]"
            )
    owned = torch.empty(
        source_tensor.shape,
        dtype=source_tensor.dtype,
        device="cpu",
        pin_memory=pinned,
    )
    owned.copy_(source_tensor, non_blocking=False)
    return owned


def _on_device(frames: Tensor, device: torch.device) -> Tensor:
    return frames.to(
        device=device,
        non_blocking=frames.device.type == "cpu" and frames.is_pinned(),
    )


def _normalize_pixels(pixels: Tensor) -> Tensor:
    mean = pixels.new_tensor(_IMAGENET_MEAN).view(1, RGB_CHANNELS, 1, 1)
    std = pixels.new_tensor(_IMAGENET_STD).view(1, RGB_CHANNELS, 1, 1)
    return pixels.sub(mean).div(std)


def _preprocess_replay(
    frames: Tensor,
    device: torch.device,
    precision: str,
) -> Tensor:
    """Keep native replay pixels and pad only to the DINO patch grid."""

    source = _on_device(frames, device)
    if source.shape[-1] == RGB_CHANNELS:
        # Async staging remains contiguous NHWC so one host ownership copy is
        # sufficient.  This metadata-only permutation on-device produces the
        # channels-last NCHW layout used by the patch projection.
        source = source.permute(0, 3, 1, 2)
    height, width = source.shape[-2:]
    padded_height = math.ceil(height / _DINO_PATCH_SIZE) * _DINO_PATCH_SIZE
    padded_width = math.ceil(width / _DINO_PATCH_SIZE) * _DINO_PATCH_SIZE
    vertical = padded_height - height
    horizontal = padded_width - width
    padded = F.pad(
        source,
        (
            horizontal // 2,
            horizontal - horizontal // 2,
            vertical // 2,
            vertical - vertical // 2,
        ),
        mode="replicate",
    )
    pixels = padded.to(dtype=_compute_dtype(device, precision))
    if padded.dtype == torch.uint8:
        pixels.div_(255.0)
    normalized = _normalize_pixels(pixels)
    return normalized.contiguous(memory_format=torch.channels_last)


def _preprocess_place(frames: Tensor, device: torch.device) -> Tensor:
    """Apply the pinned DINO keyframe resize and center crop."""

    source = _on_device(frames, device).to(dtype=torch.float32)
    if frames.dtype == torch.uint8:
        source.div_(255.0)
    height, width = source.shape[-2:]
    scale = _DINO_RESIZE_SHORTEST / min(height, width)
    resized_height = max(_DINO_CROP_SIZE, int(round(height * scale)))
    resized_width = max(_DINO_CROP_SIZE, int(round(width * scale)))
    resized = F.interpolate(
        source,
        size=(resized_height, resized_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    top = (resized_height - _DINO_CROP_SIZE) // 2
    left = (resized_width - _DINO_CROP_SIZE) // 2
    cropped = resized[
        :,
        :,
        top : top + _DINO_CROP_SIZE,
        left : left + _DINO_CROP_SIZE,
    ]
    return _normalize_pixels(cropped)


def _pooled_output(output: object, *, batch_size: int, dimension: int) -> Tensor:
    pooled = getattr(output, "pooler_output", None)
    if pooled is None and isinstance(output, Mapping):
        pooled = output.get("pooler_output")
    if pooled is None:
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None and isinstance(output, Mapping):
            hidden = output.get("last_hidden_state")
        if isinstance(hidden, Tensor) and hidden.ndim == 3:
            pooled = hidden[:, 0]
    if pooled is None and isinstance(output, (tuple, list)):
        candidates = [item for item in output if isinstance(item, Tensor)]
        exact = [
            item
            for item in candidates
            if item.ndim == 2 and tuple(item.shape) == (batch_size, dimension)
        ]
        if exact:
            pooled = exact[0]
        elif candidates and candidates[0].ndim == 3:
            pooled = candidates[0][:, 0]
    if isinstance(output, Tensor):
        pooled = output[:, 0] if output.ndim == 3 else output
    if not isinstance(pooled, Tensor):
        raise SemanticOutputError("DINO encoder did not return a pooled tensor")
    if tuple(pooled.shape) != (batch_size, dimension):
        raise SemanticOutputError(
            f"DINO pooled output must have shape {(batch_size, dimension)}, "
            f"got {tuple(pooled.shape)}"
        )
    return pooled.to(dtype=torch.float32)


def _autocast_context(device: torch.device, precision: str) -> Any:
    if device.type != "cuda" or precision == "float32":
        return nullcontext()
    dtype = torch.float16 if precision == "float16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


class SemanticEncoder:
    """Two separate frozen DINOv2-with-registers model seats.

    ``encode_replay`` consumes canonical 160x90 replay frames and returns
    float32 ``[N, 768]`` targets. ``encode_places`` consumes canonical 640x360
    keyframes and returns L2-normalized float32 ``[N, 384]`` embeddings.

    A device is mandatory; this class never selects a GPU.  Passing injected
    modules is intended for tests.  Production occupants and inference tuning
    are read from ``substrate.semantic`` in the models config.
    """

    def __init__(
        self,
        *,
        device: str | torch.device,
        config_path: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        replay_snapshot: str | os.PathLike[str] | None = None,
        place_snapshot: str | os.PathLike[str] | None = None,
        replay_model: nn.Module | None = None,
        base_model: nn.Module | None = None,
        place_model: nn.Module | None = None,
        replay_batch_size: int | None = None,
        place_batch_size: int | None = None,
        replay_precision: str | None = None,
        place_precision: str | None = None,
    ) -> None:
        self.device = _explicit_device(device)
        if replay_model is not None and base_model is not None:
            raise ValueError("pass only one of replay_model and base_model")
        configured_replay_model = (
            replay_model if replay_model is not None else base_model
        )
        if replay_snapshot is not None and configured_replay_model is not None:
            raise ValueError(
                "replay_snapshot cannot be combined with an injected model"
            )
        if place_snapshot is not None and place_model is not None:
            raise ValueError("place_snapshot cannot be combined with an injected model")
        if (
            configured_replay_model is not None
            and configured_replay_model is place_model
        ):
            raise ValueError(
                "replay and place encoders must be separate model instances"
            )

        effective_config = (
            Path(config_path).expanduser().resolve()
            if config_path is not None
            else _default_config_path()
        )
        specs: tuple[SemanticModelSpec, SemanticModelSpec] | None = None
        if effective_config.is_file() or config_path is not None:
            specs = load_semantic_model_specs(effective_config)
        elif configured_replay_model is None or place_model is None:
            raise SemanticConfigurationError(
                f"semantic model config does not exist: {effective_config}"
            )

        replay_spec = specs[0] if specs is not None else None
        place_spec = specs[1] if specs is not None else None
        self.replay_spec = replay_spec
        self.place_spec = place_spec
        self.replay_batch_size = _injected_batch_size(
            replay_batch_size
            if replay_batch_size is not None
            else (replay_spec.batch_size if replay_spec is not None else 128),
            "replay_batch_size",
        )
        self.place_batch_size = _injected_batch_size(
            place_batch_size
            if place_batch_size is not None
            else (place_spec.batch_size if place_spec is not None else 64),
            "place_batch_size",
        )
        self.replay_precision = _injected_precision(
            replay_precision
            if replay_precision is not None
            else (replay_spec.precision if replay_spec is not None else "float32"),
            "replay_precision",
        )
        self.place_precision = _injected_precision(
            place_precision
            if place_precision is not None
            else (place_spec.precision if place_spec is not None else "float32"),
            "place_precision",
        )

        if configured_replay_model is None:
            assert replay_spec is not None
            replay_path = _snapshot_path(
                replay_spec,
                cache_dir=cache_dir,
                override=replay_snapshot,
            )
            configured_replay_model = _load_local_model(replay_path, replay_spec)
        if place_model is None:
            assert place_spec is not None
            place_path = _snapshot_path(
                place_spec,
                cache_dir=cache_dir,
                override=place_snapshot,
            )
            place_model = _load_local_model(place_path, place_spec)

        self._replay_model = _freeze_on_device(
            configured_replay_model,
            self.device,
            "replay",
            self.replay_precision,
        )
        self._place_model = _freeze_on_device(
            place_model,
            self.device,
            "place",
            self.place_precision,
        )
        self._replay_lock = RLock()
        self._place_lock = RLock()

    def _encode(
        self,
        frames: Tensor,
        *,
        model: nn.Module,
        dimension: int,
        batch_size: int,
        precision: str,
        lock: RLock,
        normalize: bool,
        replay_pixels: bool,
    ) -> np.ndarray:
        results: list[Tensor] = []
        with lock, torch.inference_mode():
            model.eval()
            for start in range(0, frames.shape[0], batch_size):
                batch = frames[start : start + batch_size]
                pixels = (
                    _preprocess_replay(batch, self.device, precision)
                    if replay_pixels
                    else _preprocess_place(batch, self.device)
                )
                with _autocast_context(self.device, precision):
                    output = model(pixels)
                pooled = _pooled_output(
                    output,
                    batch_size=batch.shape[0],
                    dimension=dimension,
                )
                if normalize:
                    norms = torch.linalg.vector_norm(pooled, dim=1, keepdim=True)
                    if bool((norms <= torch.finfo(torch.float32).tiny).any().item()):
                        raise SemanticOutputError(
                            "place encoder returned a zero-length embedding"
                        )
                    pooled = pooled / norms
                results.append(pooled.detach())
        combined = results[0] if len(results) == 1 else torch.cat(results, dim=0)
        host = combined.to(device="cpu", dtype=torch.float32).contiguous()
        array = host.numpy()
        if not np.isfinite(array).all():
            raise SemanticOutputError("DINO pooled output contains non-finite values")
        return array

    def _encode_replay_validated(self, frames: Tensor) -> np.ndarray:
        return self._encode(
            frames,
            model=self._replay_model,
            dimension=REPLAY_FEATURE_DIM,
            batch_size=self.replay_batch_size,
            precision=self.replay_precision,
            lock=self._replay_lock,
            normalize=False,
            replay_pixels=True,
        )

    def encode_replay(self, frames: FrameBatch) -> np.ndarray:
        """Return frozen float32 ``[N, 768]`` replay prediction targets."""

        return self._encode_replay_validated(validate_replay_frames(frames))

    def encode_places(self, frames: FrameBatch) -> np.ndarray:
        """Return L2-normalized float32 ``[N, 384]`` place embeddings."""

        return self._encode(
            validate_place_frames(frames),
            model=self._place_model,
            dimension=PLACE_FEATURE_DIM,
            batch_size=self.place_batch_size,
            precision=self.place_precision,
            lock=self._place_lock,
            normalize=True,
            replay_pixels=False,
        )


@dataclass(slots=True)
class _StampRequest:
    frames: Tensor
    future: Future[np.ndarray]
    released: bool = False


def _discard_cancelled_stamp_request(
    stamper_ref: ReferenceType[AsyncSemanticStamper],
    future: Future[np.ndarray],
) -> None:
    """Discard queued pixels promptly without retaining the stamper in a Future."""

    if not future.cancelled():
        return
    stamper = stamper_ref()
    if stamper is not None:
        stamper._discard_cancelled(future)


class AsyncSemanticStamper:
    """Bounded asynchronous batching on a low-priority CUDA stream.

    The queue stores owned pixels only.  Completed futures contain semantic
    arrays; callers remain responsible for publishing those arrays to replay.
    ``submit(..., block=True)`` applies backpressure, while ``block=False``
    raises :class:`StampQueueFullError` when capacity is exhausted.
    """

    def __init__(
        self,
        encoder: SemanticEncoder,
        *,
        device: str | torch.device,
        max_batch_frames: int | None = None,
        queue_capacity: int = 8,
    ) -> None:
        if not isinstance(encoder, SemanticEncoder):
            raise TypeError("encoder must be a SemanticEncoder")
        self.device = _explicit_device(device)
        if self.device != encoder.device:
            raise ValueError(
                f"stamper device {self.device} must match encoder device {encoder.device}"
            )
        self.encoder = encoder
        self.max_batch_frames = _injected_batch_size(
            DEFAULT_ASYNC_REQUEST_FRAMES
            if max_batch_frames is None
            else max_batch_frames,
            "max_batch_frames",
        )
        self.queue_capacity = _injected_batch_size(queue_capacity, "queue_capacity")
        self._condition = Condition(RLock())
        self._requests: deque[_StampRequest] = deque()
        self._outstanding = 0
        self._closed = False
        self._terminal_error: BaseException | None = None
        self._worker_exited = False
        self._stream: torch.cuda.Stream | None = None
        self._stream_priority: int | None = None
        if self.device.type == "cuda":
            least_priority, _greatest_priority = torch.cuda.Stream.priority_range()
            with torch.cuda.device(self.device):
                self._stream = torch.cuda.Stream(
                    device=self.device,
                    priority=least_priority,
                )
            self._stream_priority = least_priority
        self._thread = Thread(
            target=self._worker,
            name="semantic-stamper",
            daemon=True,
        )
        self._thread.start()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def pending(self) -> int:
        """Return admitted work still staging, queued, or executing."""

        with self._condition:
            return self._outstanding

    @property
    def stream_priority(self) -> int | None:
        """Return the CUDA worker priority, or ``None`` for a CPU worker."""

        return self._stream_priority

    def __enter__(self) -> AsyncSemanticStamper:
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close(wait=True)

    def submit(
        self,
        frames: FrameBatch,
        *,
        block: bool = True,
        timeout: float | None = None,
    ) -> Future[np.ndarray]:
        """Queue one replay batch and return a standard concurrent Future."""

        if type(block) is not bool:
            raise TypeError("block must be a bool")
        if timeout is not None:
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(float(timeout))
                or float(timeout) < 0.0
            ):
                raise ValueError("timeout must be a finite non-negative number")
            if not block:
                raise ValueError("timeout cannot be used with block=False")
        self._reserve_admission(block=block, timeout=timeout)
        enqueued = False
        try:
            queued = _owned_replay_queue_frames(
                frames,
                pinned=self.device.type == "cuda",
                max_frames=self.max_batch_frames,
            )
            future: Future[np.ndarray] = Future()
            request = _StampRequest(frames=queued, future=future)
            future.add_done_callback(
                partial(_discard_cancelled_stamp_request, ref(self))
            )
            with self._condition:
                self._raise_if_closed_locked()
                self._requests.append(request)
                enqueued = True
                self._condition.notify()
            return future
        finally:
            if not enqueued:
                self._release_admission()

    def _raise_if_closed_locked(self) -> None:
        if not self._closed:
            return
        error = StamperClosedError("semantic stamper is closed")
        if self._terminal_error is None:
            raise error
        raise error from self._terminal_error

    def _reserve_admission(
        self,
        *,
        block: bool,
        timeout: float | None,
    ) -> None:
        if block and current_thread() is self._thread:
            raise RuntimeError(
                "blocking submit cannot be called from the semantic worker"
            )
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._condition:
            self._raise_if_closed_locked()
            while self._outstanding >= self.queue_capacity:
                if not block:
                    raise StampQueueFullError(
                        f"semantic queue is full (capacity={self.queue_capacity})"
                    )
                remaining = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                if remaining == 0.0:
                    raise StampQueueFullError(
                        f"semantic queue is full (capacity={self.queue_capacity})"
                    )
                self._condition.wait(timeout=remaining)
                self._raise_if_closed_locked()
            self._outstanding += 1

    def _release_admission(self) -> None:
        with self._condition:
            if self._outstanding <= 0:
                raise RuntimeError("semantic admission accounting underflow")
            self._outstanding -= 1
            self._condition.notify_all()

    def _release_request(self, request: _StampRequest) -> None:
        with self._condition:
            if request.released:
                return
            request.released = True
            if self._outstanding <= 0:
                raise RuntimeError("semantic admission accounting underflow")
            self._outstanding -= 1
            self._condition.notify_all()

    def _discard_cancelled(self, future: Future[np.ndarray]) -> None:
        removed: _StampRequest | None = None
        with self._condition:
            for index, request in enumerate(self._requests):
                if request.future is not future:
                    continue
                self._requests.rotate(-index)
                removed = self._requests.popleft()
                self._requests.rotate(index)
                break
        if removed is not None:
            self._release_request(removed)

    def close(self, *, wait: bool = True) -> None:
        """Stop accepting submissions and drain queued futures in FIFO order.

        From a worker-thread Future callback, ``wait=True`` initiates the drain
        but returns asynchronously because a thread cannot join itself.  A
        later call from another thread may wait for full completion.
        """

        if type(wait) is not bool:
            raise TypeError("wait must be a bool")
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if not wait or current_thread() is self._thread:
            return
        self._thread.join()
        with self._condition:
            self._condition.wait_for(lambda: self._outstanding == 0)

    @staticmethod
    def _merge_frames(requests: list[_StampRequest]) -> Tensor:
        if len(requests) == 1:
            return requests[0].frames
        first = requests[0].frames
        if not first.is_pinned():
            return torch.cat([request.frames for request in requests], dim=0)
        total_frames = sum(request.frames.shape[0] for request in requests)
        merged = torch.empty(
            (total_frames, *first.shape[1:]),
            dtype=first.dtype,
            device="cpu",
            pin_memory=True,
        )
        offset = 0
        for request in requests:
            stop = offset + request.frames.shape[0]
            merged[offset:stop].copy_(request.frames)
            offset = stop
        return merged

    def _complete_with_exception(
        self,
        requests: list[_StampRequest],
        error: BaseException,
    ) -> None:
        callback_error: BaseException | None = None
        for request in requests:
            self._release_request(request)
            if request.future.done():
                continue
            try:
                request.future.set_exception(error)
            except BaseException as completion_error:
                if callback_error is None:
                    callback_error = completion_error
        if callback_error is not None:
            raise callback_error

    def _run_batch(self, requests: list[_StampRequest]) -> None:
        active: list[_StampRequest] = []
        for request in requests:
            if request.future.set_running_or_notify_cancel():
                active.append(request)
            else:
                self._release_request(request)
        if not active:
            return
        try:
            frames = self._merge_frames(active)
            if self._stream is None:
                output = self.encoder._encode_replay_validated(frames)
            else:
                with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
                    output = self.encoder._encode_replay_validated(frames)
                self._stream.synchronize()
        except Exception as error:
            self._complete_with_exception(active, error)
            return

        offset = 0
        for request in active:
            stop = offset + request.frames.shape[0]
            result = np.array(
                output[offset:stop],
                dtype=np.float32,
                order="C",
                copy=True,
            )
            self._release_request(request)
            request.future.set_result(result)
            offset = stop

    def _take_batch(self) -> list[_StampRequest] | None:
        with self._condition:
            self._condition.wait_for(lambda: bool(self._requests) or self._closed)
            if not self._requests:
                return None
            first = self._requests.popleft()
            requests = [first]
            frame_count = first.frames.shape[0]
            dtype = first.frames.dtype
            while self._requests and frame_count < self.max_batch_frames:
                candidate = self._requests[0]
                candidate_count = candidate.frames.shape[0]
                if candidate.frames.dtype != dtype:
                    break
                if frame_count + candidate_count > self.max_batch_frames:
                    break
                requests.append(self._requests.popleft())
                frame_count += candidate_count
            return requests

    def _record_terminal_failure(
        self,
        error: BaseException,
        current: list[_StampRequest],
    ) -> None:
        with self._condition:
            if self._terminal_error is None:
                self._terminal_error = error
            self._closed = True
            queued = list(self._requests)
            self._requests.clear()
            self._condition.notify_all()
        for request in [*current, *queued]:
            self._release_request(request)
            if request.future.done():
                continue
            try:
                request.future.set_exception(error)
            except BaseException:
                # The Future is terminal before callbacks run. Callback
                # failures must not prevent the remaining queue from draining.
                pass

    def _worker(self) -> None:
        current: list[_StampRequest] = []
        try:
            while True:
                selected = self._take_batch()
                if selected is None:
                    return
                current = selected
                self._run_batch(current)
                current = []
        except BaseException as error:
            self._record_terminal_failure(error, current)
        finally:
            with self._condition:
                self._worker_exited = True
                self._condition.notify_all()


__all__ = [
    "PLACE_FEATURE_DIM",
    "PLACE_HEIGHT",
    "PLACE_WIDTH",
    "DEFAULT_ASYNC_REQUEST_FRAMES",
    "REPLAY_FEATURE_DIM",
    "REPLAY_HEIGHT",
    "REPLAY_WIDTH",
    "AsyncSemanticStamper",
    "FrameBatch",
    "FrameValidationError",
    "LocalModelUnavailableError",
    "SemanticConfigurationError",
    "SemanticDependencyError",
    "SemanticEncoder",
    "SemanticError",
    "SemanticModelSpec",
    "SemanticOutputError",
    "StampQueueFullError",
    "StamperClosedError",
    "load_semantic_model_specs",
    "validate_place_frames",
    "validate_replay_frames",
]
