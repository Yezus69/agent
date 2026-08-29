"""Validated configuration for the local culture-model seat.

The culture process is a client of an already-running llama.cpp server.  This
module describes that boundary; it never locates model files or starts a
server process.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import yaml

MODEL_CONFIG_SCHEMA_VERSION = 1
CULTURE_BACKEND = "llama_cpp_openai_v1"
MAX_MALFORMED_OUTPUT_ATTEMPTS = 3

_PINNED_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_CULTURE_SEATS = frozenset({"vlm"})
_MODEL_KEYS = frozenset(
    {
        "backend",
        "model_id",
        "revision",
        "model_file",
        "projector_file",
        "local_files_only",
        "base_url",
        "request_timeout_seconds",
        "max_attempts",
    }
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class CultureConfigurationError(RuntimeError):
    """The configured culture-model occupant violates its fixed boundary."""


@dataclass(frozen=True, slots=True)
class CultureModelSpec:
    """One immutable, locally served vision-language model occupant."""

    backend: str
    model_id: str
    revision: str
    model_file: str
    projector_file: str
    local_files_only: bool
    base_url: str
    request_timeout_seconds: float
    max_attempts: int

    @property
    def chat_completions_url(self) -> str:
        """The single OpenAI-compatible endpoint used by this client."""

        return f"{self.base_url}/v1/chat/completions"


def _default_config_path() -> Path:
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        candidate = parent / "configs" / "models.yaml"
        if candidate.is_file():
            return candidate
    return module_path.parents[3] / "configs" / "models.yaml"


def _mapping(value: object, location: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CultureConfigurationError(f"{location} must be a mapping")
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
    raise CultureConfigurationError(f"{location} has unknown {label}: {rendered}")


def _nonblank_string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise CultureConfigurationError(
            f"{location} must be a non-blank, trimmed string"
        )
    return value


def _positive_integer(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CultureConfigurationError(f"{location} must be a positive integer")
    return value


def _finite_number(value: object, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CultureConfigurationError(f"{location} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise CultureConfigurationError(f"{location} must be a finite number")
    return result


def _gguf_filename(value: object, location: str) -> str:
    filename = _nonblank_string(value, location)
    if "/" in filename or "\\" in filename or not filename.endswith(".gguf"):
        raise CultureConfigurationError(
            f"{location} must be a GGUF basename, not a filesystem path"
        )
    return filename


def _local_base_url(value: object, location: str) -> str:
    base_url = _nonblank_string(value, location)
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
    except ValueError as error:
        raise CultureConfigurationError(
            f"{location} is not a valid URL: {error}"
        ) from error
    if (
        parsed.scheme != "http"
        or parsed.hostname not in _LOOPBACK_HOSTS
        or port is None
        or not 1 <= port <= 65_535
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise CultureConfigurationError(
            f"{location} must be an explicit loopback HTTP origin with no path"
        )
    return base_url.rstrip("/")


def _parse_model_spec(value: object, *, location: str) -> CultureModelSpec:
    raw = _mapping(value, location)
    _reject_unknown_keys(raw, allowed=_MODEL_KEYS, location=location)
    try:
        backend = _nonblank_string(raw["backend"], f"{location}.backend")
        model_id = _nonblank_string(raw["model_id"], f"{location}.model_id")
        revision = _nonblank_string(raw["revision"], f"{location}.revision")
        model_file = _gguf_filename(raw["model_file"], f"{location}.model_file")
        projector_file = _gguf_filename(
            raw["projector_file"], f"{location}.projector_file"
        )
        local_files_only = raw["local_files_only"]
        base_url = _local_base_url(raw["base_url"], f"{location}.base_url")
        timeout = _finite_number(
            raw["request_timeout_seconds"],
            f"{location}.request_timeout_seconds",
        )
        max_attempts = _positive_integer(
            raw["max_attempts"], f"{location}.max_attempts"
        )
    except KeyError as error:
        raise CultureConfigurationError(
            f"{location} is missing required key {error.args[0]!r}"
        ) from error

    if backend != CULTURE_BACKEND:
        raise CultureConfigurationError(
            f"{location}.backend must be {CULTURE_BACKEND!r}, got {backend!r}"
        )
    if _MODEL_ID.fullmatch(model_id) is None:
        raise CultureConfigurationError(
            f"{location}.model_id must be an owner/repository identifier"
        )
    if _PINNED_REVISION.fullmatch(revision) is None:
        raise CultureConfigurationError(
            f"{location}.revision must be a pinned 40-character lowercase commit"
        )
    if timeout <= 0.0:
        raise CultureConfigurationError(
            f"{location}.request_timeout_seconds must be greater than zero"
        )
    if max_attempts > MAX_MALFORMED_OUTPUT_ATTEMPTS:
        raise CultureConfigurationError(
            f"{location}.max_attempts cannot exceed {MAX_MALFORMED_OUTPUT_ATTEMPTS}"
        )
    if local_files_only is not True:
        raise CultureConfigurationError(
            f"{location}.local_files_only must be true; model acquisition is forbidden"
        )
    if model_file == projector_file:
        raise CultureConfigurationError(
            f"{location}.model_file and projector_file must be distinct"
        )
    if not projector_file.startswith("mmproj-"):
        raise CultureConfigurationError(
            f"{location}.projector_file must start with 'mmproj-'"
        )
    return CultureModelSpec(
        backend=backend,
        model_id=model_id,
        revision=revision,
        model_file=model_file,
        projector_file=projector_file,
        local_files_only=True,
        base_url=base_url,
        request_timeout_seconds=timeout,
        max_attempts=max_attempts,
    )


def load_culture_model_spec(
    config_path: str | os.PathLike[str] | None = None,
) -> CultureModelSpec:
    """Load and strictly validate the canonical ``culture.vlm`` model seat."""

    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else _default_config_path()
    )
    if not path.is_file():
        raise CultureConfigurationError(f"culture model config does not exist: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise CultureConfigurationError(
            f"cannot read culture model config {path}: {error}"
        ) from error

    root = _mapping(payload, str(path))
    version = root.get("schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != MODEL_CONFIG_SCHEMA_VERSION
    ):
        raise CultureConfigurationError(
            "schema_version must be integer "
            f"{MODEL_CONFIG_SCHEMA_VERSION}, got {version!r}"
        )
    try:
        culture = _mapping(root["culture"], "culture")
        _reject_unknown_keys(culture, allowed=_CULTURE_SEATS, location="culture")
        seat = culture["vlm"]
    except KeyError as error:
        raise CultureConfigurationError(
            f"models config must define culture.vlm (missing {error.args[0]!r})"
        ) from error
    return _parse_model_spec(seat, location="culture.vlm")


__all__ = [
    "CULTURE_BACKEND",
    "MAX_MALFORMED_OUTPUT_ATTEMPTS",
    "CultureConfigurationError",
    "CultureModelSpec",
    "load_culture_model_spec",
]
