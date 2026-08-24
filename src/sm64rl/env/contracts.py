"""Validate exact data shapes at the native boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class ContractError(ValueError):
    """Raised when a native boundary assertion fails."""


def require_exact_fields(
    value: object,
    *,
    fields: Sequence[str],
    path: str,
) -> Mapping[str, Any]:
    """Return a mapping only when its keys exactly equal ``fields``."""

    if not isinstance(value, Mapping):
        raise ContractError(f"{path} must be a mapping")
    expected = set(fields)
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ContractError(
            f"{path} fields differ: missing={missing}, extra={extra}"
        )
    return value


__all__ = [
    "ContractError",
    "require_exact_fields",
]
