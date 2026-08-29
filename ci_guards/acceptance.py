"""Canonical access to numeric acceptance thresholds.

Tests should read thresholds through this module (or directly from the YAML)
instead of copying numeric values into assertions.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def _default_root() -> Path:
    return Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def load_acceptance(root: str | Path | None = None) -> dict[str, Any]:
    repo_root = _default_root() if root is None else Path(root).resolve()
    path = repo_root / "configs" / "acceptance.yaml"
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping")
    return loaded


def threshold(
    section: str,
    key: str,
    *,
    root: str | Path | None = None,
) -> int | float:
    """Return one numeric threshold from the single source of truth."""

    config = load_acceptance(root)
    try:
        value = config[section][key]
    except (KeyError, TypeError) as error:
        raise KeyError(f"unknown acceptance threshold {section}.{key}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"acceptance threshold {section}.{key} is not numeric")
    return value


__all__ = ["load_acceptance", "threshold"]
