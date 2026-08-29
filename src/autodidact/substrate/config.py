"""Config-bound construction for the online perception model seat."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path

import torch
import yaml

from .act import (
    ACT_EMBEDDING_DIM,
    ACT_HEIGHT,
    ACT_WIDTH,
    AUDIO_EMBEDDING_DIM,
    AUDIO_SAMPLE_RATE,
    DEFAULT_HOP_LENGTH,
    DEFAULT_MEL_BINS,
    DEFAULT_N_FFT,
    FRAME_STACK_SIZE,
    RGB_CHANNELS,
    ActPathEncoder,
    AudioEncoder,
)

ACT_ARCHITECTURE = "channels_last_cnn_v1"
AUDIO_ARCHITECTURE = "log_mel_cnn_v1"
MODEL_CONFIG_SCHEMA_VERSION = 1

_ACT_KEYS = frozenset(
    {
        "architecture",
        "frame_height",
        "frame_width",
        "frame_stack",
        "frame_channels",
        "output_dim",
        "base_channels",
        "precision",
    }
)
_AUDIO_KEYS = frozenset(
    {
        "architecture",
        "sample_rate",
        "n_fft",
        "hop_length",
        "mel_bins",
        "output_dim",
        "precision",
    }
)


@dataclass(frozen=True, slots=True)
class ActModelSpec:
    """Validated occupant configuration for the fixed act-path interface."""

    architecture: str
    frame_height: int
    frame_width: int
    frame_stack: int
    frame_channels: int
    output_dim: int
    base_channels: int
    precision: str


@dataclass(frozen=True, slots=True)
class AudioModelSpec:
    """Validated occupant configuration for optional game audio."""

    architecture: str
    sample_rate: int
    n_fft: int
    hop_length: int
    mel_bins: int
    output_dim: int
    precision: str


def _default_config_path() -> Path:
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        candidate = parent / "configs" / "models.yaml"
        if candidate.is_file():
            return candidate
    return module_path.parents[3] / "configs" / "models.yaml"


def _mapping(value: object, location: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be a mapping")
    return value


def _positive_integer(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{location} must be a positive integer")
    return value


def _load_model_config(path: Path, *, occupant: str) -> Mapping[str, object]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(
            f"cannot read {occupant} model config {path}: {error}"
        ) from error

    root = _mapping(payload, str(path))
    version = root.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("model config schema_version must be an integer")
    if version != MODEL_CONFIG_SCHEMA_VERSION:
        raise ValueError(
            "unsupported model config schema_version "
            f"{version}; expected {MODEL_CONFIG_SCHEMA_VERSION}"
        )
    return root


def _model_seat(
    root: Mapping[str, object],
    *,
    seat: str,
    allowed_keys: frozenset[str],
) -> Mapping[str, object]:
    try:
        substrate = _mapping(root["substrate"], "substrate")
        raw = _mapping(substrate[seat], f"substrate.{seat}")
    except KeyError as error:
        location = "model config" if error.args[0] == "substrate" else "substrate"
        raise ValueError(f"{location} is missing {error.args[0]!r}") from error

    unknown = set(raw) - allowed_keys
    if unknown:
        rendered = ", ".join(sorted(repr(key) for key in unknown))
        raise ValueError(f"substrate.{seat} has unknown key(s): {rendered}")
    return raw


def load_act_model_spec(
    config_path: str | os.PathLike[str] | None = None,
) -> ActModelSpec:
    """Load and validate ``substrate.act`` from the canonical model config."""

    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else _default_config_path()
    )
    root = _load_model_config(path, occupant="act")
    raw = _model_seat(root, seat="act", allowed_keys=_ACT_KEYS)
    try:
        architecture = raw["architecture"]
        precision = raw["precision"]
        spec = ActModelSpec(
            architecture=architecture if isinstance(architecture, str) else "",
            frame_height=_positive_integer(raw["frame_height"], "frame_height"),
            frame_width=_positive_integer(raw["frame_width"], "frame_width"),
            frame_stack=_positive_integer(raw["frame_stack"], "frame_stack"),
            frame_channels=_positive_integer(raw["frame_channels"], "frame_channels"),
            output_dim=_positive_integer(raw["output_dim"], "output_dim"),
            base_channels=_positive_integer(raw["base_channels"], "base_channels"),
            precision=precision if isinstance(precision, str) else "",
        )
    except KeyError as error:
        raise ValueError(f"substrate.act is missing {error.args[0]!r}") from error

    if spec.architecture != ACT_ARCHITECTURE:
        raise ValueError(f"unsupported act architecture {spec.architecture!r}")
    interface = (
        spec.frame_height,
        spec.frame_width,
        spec.frame_stack,
        spec.frame_channels,
        spec.output_dim,
    )
    required = (
        ACT_HEIGHT,
        ACT_WIDTH,
        FRAME_STACK_SIZE,
        RGB_CHANNELS,
        ACT_EMBEDDING_DIM,
    )
    if interface != required:
        raise ValueError(
            f"configured act interface {interface} does not match contract {required}"
        )
    if spec.precision not in {"float16", "bfloat16", "float32"}:
        raise ValueError(
            "substrate.act.precision must be float16, bfloat16, or float32"
        )
    return spec


def load_audio_model_spec(
    config_path: str | os.PathLike[str] | None = None,
) -> AudioModelSpec:
    """Load and validate ``substrate.audio`` from the model config."""

    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else _default_config_path()
    )
    root = _load_model_config(path, occupant="audio")
    raw = _model_seat(root, seat="audio", allowed_keys=_AUDIO_KEYS)
    try:
        architecture = raw["architecture"]
        precision = raw["precision"]
        spec = AudioModelSpec(
            architecture=architecture if isinstance(architecture, str) else "",
            sample_rate=_positive_integer(raw["sample_rate"], "sample_rate"),
            n_fft=_positive_integer(raw["n_fft"], "n_fft"),
            hop_length=_positive_integer(raw["hop_length"], "hop_length"),
            mel_bins=_positive_integer(raw["mel_bins"], "mel_bins"),
            output_dim=_positive_integer(raw["output_dim"], "output_dim"),
            precision=precision if isinstance(precision, str) else "",
        )
    except KeyError as error:
        raise ValueError(f"substrate.audio is missing {error.args[0]!r}") from error

    if spec.architecture != AUDIO_ARCHITECTURE:
        raise ValueError(f"unsupported audio architecture {spec.architecture!r}")
    interface = (
        spec.sample_rate,
        spec.n_fft,
        spec.hop_length,
        spec.mel_bins,
        spec.output_dim,
    )
    required = (
        AUDIO_SAMPLE_RATE,
        DEFAULT_N_FFT,
        DEFAULT_HOP_LENGTH,
        DEFAULT_MEL_BINS,
        AUDIO_EMBEDDING_DIM,
    )
    if interface != required:
        raise ValueError(
            f"configured audio interface {interface} does not match contract {required}"
        )
    if spec.precision != "float32":
        raise ValueError("substrate.audio.precision must be float32")
    return spec


def build_act_encoder(
    *,
    device: str | torch.device,
    config_path: str | os.PathLike[str] | None = None,
) -> ActPathEncoder:
    """Construct the configured trainable occupant on an explicit device."""

    selected_device = torch.device(device)
    if selected_device.type == "cuda" and selected_device.index is None:
        raise ValueError("CUDA act device must include an explicit index")
    if selected_device.type not in {"cpu", "cuda"}:
        raise ValueError("act device must be CPU or indexed CUDA")
    spec = load_act_model_spec(config_path)
    encoder = ActPathEncoder(
        frame_height=spec.frame_height,
        frame_width=spec.frame_width,
        frame_stack=spec.frame_stack,
        frame_channels=spec.frame_channels,
        output_dim=spec.output_dim,
        base_channels=spec.base_channels,
    )
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[spec.precision]
    return encoder.to(device=selected_device, dtype=dtype)


def build_audio_encoder(
    *,
    device: str | torch.device,
    config_path: str | os.PathLike[str] | None = None,
) -> AudioEncoder:
    """Construct the configured audio occupant on an explicit device."""

    selected_device = torch.device(device)
    if selected_device.type == "cuda" and selected_device.index is None:
        raise ValueError("CUDA audio device must include an explicit index")
    if selected_device.type not in {"cpu", "cuda"}:
        raise ValueError("audio device must be CPU or indexed CUDA")
    spec = load_audio_model_spec(config_path)
    encoder = AudioEncoder(
        sample_rate=spec.sample_rate,
        n_fft=spec.n_fft,
        hop_length=spec.hop_length,
        n_mels=spec.mel_bins,
    )
    return encoder.to(device=selected_device, dtype=torch.float32)


__all__ = [
    "ACT_ARCHITECTURE",
    "AUDIO_ARCHITECTURE",
    "MODEL_CONFIG_SCHEMA_VERSION",
    "ActModelSpec",
    "AudioModelSpec",
    "build_act_encoder",
    "build_audio_encoder",
    "load_act_model_spec",
    "load_audio_model_spec",
]
