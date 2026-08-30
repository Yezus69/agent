"""Name-based CUDA placement for the heterogeneous local GPU set."""

from __future__ import annotations

import torch


class NamedCudaDeviceUnavailableError(RuntimeError):
    pass


def cuda_devices_by_name(name_fragment: str) -> tuple[torch.device, ...]:
    """Return explicit CUDA devices whose runtime names contain a fragment."""

    if not isinstance(name_fragment, str) or not name_fragment.strip():
        raise ValueError("name_fragment must be a non-blank string")
    wanted = name_fragment.casefold()
    matches: list[torch.device] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            if wanted in torch.cuda.get_device_name(index).casefold():
                matches.append(torch.device("cuda", index))
    return tuple(matches)


def select_cuda_device_by_name(
    name_fragment: str = "RTX 4090",
    *,
    occurrence: int = 0,
) -> torch.device:
    """Select a GPU by its queried name, never by assumed PCI/runtime ordinal."""

    if isinstance(occurrence, bool) or not isinstance(occurrence, int):
        raise TypeError("occurrence must be a nonnegative integer")
    if occurrence < 0:
        raise ValueError("occurrence must be a nonnegative integer")
    matches = cuda_devices_by_name(name_fragment)
    if occurrence >= len(matches):
        visible = tuple(
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        )
        raise NamedCudaDeviceUnavailableError(
            f"no occurrence {occurrence} of CUDA device name containing "
            f"{name_fragment!r}; visible devices: {visible!r}"
        )
    return matches[occurrence]


def require_indexed_cuda_device(device: torch.device | str) -> torch.device:
    """Reject ambiguous ``cuda`` handles at every construction boundary."""

    selected = torch.device(device)
    if selected.type != "cuda" or selected.index is None:
        raise ValueError("world-model CUDA device must have an explicit index")
    if selected.index < 0 or selected.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {selected.index} is not visible")
    return selected


__all__ = [
    "NamedCudaDeviceUnavailableError",
    "cuda_devices_by_name",
    "require_indexed_cuda_device",
    "select_cuda_device_by_name",
]
