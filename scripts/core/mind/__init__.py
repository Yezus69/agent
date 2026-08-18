"""THE MIND — the learning agent (2026-08-18 rebuild, owner-directed).

The 2026-08-18 audit's verdict on the previous line: outcome-weighted
cloning of a frozen reasoner optimizes proxies and cannot learn
action -> consequence -> changed choice. This package is the cure, and
its one law is the DEPLOYMENT CONTRACT: every input the policy sees in
practice is built by the same code object at evaluation — pixels, a
goal image, and a declared vector of agent-internal signals (previous
executed action, previous reward, event flags, goal metadata, place-
memory retrieval). Nothing privileged, nothing that disappears at
fresh boot.

The organs, each in its own module:
  obs.py         the contract's shapes (pixel obs, goal image, VEC_DIM)
  config.py      MindConfig, one flat dataclass + the reward economy audit
  fleet.py       the ONE boundary to the native pool (or MockFleet)
  replay.py      transition-centric sequence replay, persistent, stratified
  worldmodel.py  RSSM world model: latent dynamics, reward, continuation
  policy.py      imagination actor-critic (lambda returns, percentile norm)
  placegraph.py  persistent spatial+episodic memory, consulted at act time
  director.py    goals, leg starts, banking, outcome ledger
  vlm_role.py    the BOUNDED reasoner: names and binds, never ranks (L-7)
  agent_loop.py  the one act path (train == eval)
  trainer.py     the whole loop, continual-learning checkpoints
  evaluate.py    sealed fresh-boot evaluation
  mockworld.py   synthetic fleet proving the loop learns, no emulator

Reuses the paid-for rl/ layer: adapter contract, RewardEngine (telescoping
potentials, farm-proofed), GoalBank/GoalPotential/HindsightRelabeler,
SavestateRing/RingMinter/GoalMinter. NORTHSTAR laws bind throughout.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

__all__ = ["REPO"]
