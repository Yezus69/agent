"""Shared goals, rewards, state projection, and game adapters.

Importing the package also makes ``src`` available to direct core scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

for _entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

__all__ = ["REPO"]
