"""The learning agent shared by training and evaluation.

Its policy sees pixels, a goal image, and compact agent state; raw native
telemetry is reduced to explicit events before it reaches the learner.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

__all__ = ["REPO"]
