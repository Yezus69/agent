"""Attempt scoring and advantage weights, extracted and testable.

The rules this module owns (each paid for):
- ZERO ADVANTAGE TEACHES ZERO (L-21's silent-batch law, applied at
  the attempt level): an attempt teaches only in proportion to how
  much it beat a baseline.
- THE COLD START IS NOT FREE CREDIT (owner's audit, 2026-08-18): the
  old rule paid the first two attempts from every anchor aw=0.5
  regardless of outcome -- three identical zero-score failures earned
  [0.5, 0.5, 0.0], and with thousands of once-visited route starts
  most of broad training became unconditional self-imitation. Now an
  anchor without its own baseline is judged against the GLOBAL
  trailing distribution of attempt scores, so a failure teaches zero
  from the very first leg.
- SCORES ARE MODE-INDEPENDENT (same audit): only machine-verified
  world outcomes score -- new cells (death-quartered), banks, scene
  entries, boss, counter. VLM-claimed arrivals pay NOTHING here: a
  teacher leg and a self-drive leg must be comparable under one
  baseline, and REACHED claims were once an arrival farm (L-37).
"""

from __future__ import annotations

import numpy as np


def attempt_score(new_cells: int, banks: int, bonus: float,
                  died: bool, axis_gain: float = 0.0) -> float:
    """Machine-verified outcomes only. bonus carries scene entries
    (+800), boss (+800) and counter (+2000) credited by the loop;
    axis_gain is the drill's uphill term (0 elsewhere).

    THE ECONOMY PAYS FOR WHAT IT PRICES (night4, disease 8): at
    8/cell + 120/bank, novelty farming on fresh low terrain
    out-scored the run's best summit push 1237 to 858, and 184
    advantage-guided ratchets rationally walked the practice
    downhill for six hours. Novelty is now a TIEBREAKER (max 120)
    and a bank is a checkpoint (30), so no farmable combination
    (<=330) can outweigh a single semantic outcome (scene entry
    800): the search can only win by playing the game."""

    nov_f = 0.25 if died else 1.0
    return (2.0 * min(new_cells, 60) * nov_f
            + 30.0 * banks + max(0.0, axis_gain) + bonus)


def attempt_weight(score: float, hist: list[float],
                   global_hist: list[float],
                   temp: float = 150.0, cap: float = 4.0) -> float:
    """exp((score - baseline)/T) - 1, floored at 0. The baseline is
    this start's own trailing mean when it has one, else the global
    trailing mean, else the score itself (first-ever attempt of a
    fresh run teaches nothing -- there is no evidence it beat
    anything)."""

    if len(hist) >= 2:
        base = float(np.mean(hist))
    elif len(global_hist) >= 8:
        base = float(np.mean(global_hist))
    else:
        return 0.0
    adv = score - base
    return float(np.clip(np.exp(adv / temp) - 1.0, 0.0, cap))
