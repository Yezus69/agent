"""Sticky random exploration over ANY factored action space.

Game-agnostic on purpose: the head names, sizes, neutral values and the
heads a policy may not vary all come from the action spec and the
adapter at runtime. Sticky sampling (hold a sampled value for a few
decisions) is the standard exploration prior for physical games -- a
fresh IID draw every decision cancels its own movement.

Heuristics, generic by construction:
- a BINARY head (two values) is a button: mostly neutral, brief presses;
- a WIDER head (stick direction, magnitude) is a control axis: uniform
  draws held longer.
"""

from __future__ import annotations

import numpy as np


class Babble:
    def __init__(self, heads: dict[str, int], neutral: dict[str, int],
                 masked: set[str], rng: np.random.Generator,
                 press_p: float = 0.25,
                 preferred: dict[str, list[int]] | None = None,
                 p_preferred: float = 0.55,
                 hold_max: int = 13) -> None:
        self.heads = dict(heads)
        self.neutral = dict(neutral)
        self.masked = set(masked)
        self.rng = rng
        self.press_p = float(press_p)
        self.preferred = {k: list(v) for k, v in (preferred or {}).items()}
        self.p_preferred = float(p_preferred)
        self.hold_max = int(hold_max)
        self.current: dict[str, int] = dict(neutral)
        self.hold: dict[str, int] = {name: 0 for name in heads}

    def start_burst(self, hold: int = 30) -> None:
        """Commit to one heading for the first `hold` decisions of a
        rollout: a restore at a corridor mouth is wasted by an immediate
        turn, and eight rollouts try eight headings."""

        for name, size in self.heads.items():
            if name in self.masked or size <= 2:
                continue
            prefer = self.preferred.get(name)
            if prefer:
                self.current[name] = int(self.rng.choice(prefer))
            else:
                self.current[name] = int(self.rng.integers(size))
            self.hold[name] = int(hold)

    def next(self, momentum: bool = False) -> dict[str, int]:
        """One decision's head values. With `momentum`, wide heads keep
        their current value (novelty is flowing; do not turn)."""

        for name, size in self.heads.items():
            if name in self.masked:
                self.current[name] = self.neutral[name]
                continue
            if momentum and size > 2:
                continue
            self.hold[name] -= 1
            if self.hold[name] > 0:
                continue
            if size <= 2:
                if self.rng.random() < self.press_p:
                    choices = [v for v in range(size)
                               if v != self.neutral[name]]
                    self.current[name] = int(self.rng.choice(choices))
                    self.hold[name] = int(self.rng.integers(2, 7))
                else:
                    self.current[name] = self.neutral[name]
                    self.hold[name] = int(self.rng.integers(2, 10))
            else:
                prefer = self.preferred.get(name)
                if prefer and self.rng.random() < self.p_preferred:
                    self.current[name] = int(self.rng.choice(prefer))
                else:
                    self.current[name] = int(self.rng.integers(size))
                self.hold[name] = int(self.rng.integers(4, self.hold_max))
        return dict(self.current)
