"""The v3 learner stack: env -> reward -> learner -> practice -> claim.

Everything in this package is GAME-AGNOSTIC except `rl.games.*`, which
holds one adapter + reset script per game (architecture v3 rule 7).
The package is imported as `rl.<module>` with `scripts/core` on
sys.path; importing it puts `src/` (the sm64rl substrate) and
`scripts/core` (the retained instruments) on the path so submodules can
be run from anywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

for _entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

__all__ = ["REPO"]
