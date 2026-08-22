"""Small, shared PyTorch accelerator selection.

CUDA remains the first choice on NVIDIA hosts.  Apple Silicon uses the MPS
backend, and CPU is the portable last resort.
"""

from __future__ import annotations

import os
from typing import Any

import torch


def mps_available() -> bool:
    """Return whether this PyTorch build can use the current Mac's GPU."""

    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def _requested_device(value: Any) -> str:
    if value is None:
        return "auto"
    if isinstance(value, bool):
        raise TypeError("device must be a name or CUDA ordinal")
    if isinstance(value, int) or str(value).strip().isdigit():
        return f"cuda:{int(value)}"
    return str(value).strip().lower()


def _validate_explicit_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"requested {device}, but CUDA is unavailable")
        ordinal = 0 if device.index is None else int(device.index)
        if not 0 <= ordinal < torch.cuda.device_count():
            raise RuntimeError(
                f"requested cuda:{ordinal}, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are visible"
            )
        return torch.device(f"cuda:{ordinal}")
    if device.type == "mps" and not mps_available():
        raise RuntimeError(
            "requested MPS, but this PyTorch/macOS combination does not "
            "expose the Apple GPU"
        )
    return device


def pick_device(
    name: str | int | torch.device | None = "auto",
    *,
    env_var: str | None = "SM64RL_DEVICE",
    prefer_cuda_name: str | None = None,
    prefer_free_cuda: bool = False,
) -> torch.device:
    """Choose CUDA, then Apple MPS, then CPU without changing CUDA policy.

    An explicit ``name`` wins.  When it is ``auto``, ``env_var`` may override
    it.  ``prefer_cuda_name='4090'`` preserves the original multi-GPU routing;
    if the named devices are absent, CUDA ordinal zero remains the fallback.
    """

    requested = _requested_device(name)
    if requested in ("", "auto") and env_var:
        override = os.environ.get(env_var)
        if override is not None and override.strip():
            requested = _requested_device(override)
    if requested not in ("", "auto"):
        return _validate_explicit_device(requested)

    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        candidates = list(range(count))
        if prefer_cuda_name:
            wanted = prefer_cuda_name.casefold()
            named = [
                ordinal
                for ordinal in candidates
                if wanted in torch.cuda.get_device_name(ordinal).casefold()
            ]
            if named:
                candidates = named
            else:
                candidates = [0]
        if prefer_free_cuda and len(candidates) > 1:
            free_by_device: list[tuple[int, int]] = []
            for ordinal in candidates:
                try:
                    free, _total = torch.cuda.mem_get_info(ordinal)
                except (RuntimeError, TypeError):
                    free = -1
                free_by_device.append((int(free), ordinal))
            best = max(free_by_device, key=lambda item: item[0])
            return torch.device(f"cuda:{best[1]}")
        return torch.device(f"cuda:{candidates[0]}")

    if mps_available():
        return torch.device("mps")
    return torch.device("cpu")


__all__ = ["mps_available", "pick_device"]
