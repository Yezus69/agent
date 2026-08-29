"""Mechanical architecture guards for the AUTODIDACT source tree."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .model import Finding


def run_checks(
    root: str | Path | None = None,
    *,
    selected: Iterable[str] | None = None,
) -> tuple[Finding, ...]:
    """Load the CLI implementation lazily so ``python -m`` stays warning-free."""

    from .check import run_checks as _run_checks

    return _run_checks(root, selected=selected)


__all__ = ["Finding", "run_checks"]
