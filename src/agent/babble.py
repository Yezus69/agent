"""Babble: coherent random play with a controller. Control discovery, and the
data every other behaviour learns from.

Each axis head (a stick) holds a value for a geometric number of decisions,
sometimes committing to a direction long enough to push through a door or
along a ledge; button heads are tapped briefly and released; button groups
(a camera cluster) are tapped more rarely still, because every tap changes
the view. Nothing here knows the game: the pad comes from the ActionSpace.
"""

from __future__ import annotations

import numpy as np

from agent.gamespec import ActionSpace


class Babble:
    """Momentum-random actions for any factored action space: each head
    holds a value for a geometric number of decisions; two-way heads
    (buttons) are tapped occasionally rather than held."""

    def __init__(self, n: int, rng: np.random.Generator, space: ActionSpace, *,
                 hold_mean: float = 6.0, long_hold_mean: float = 25.0, long_p: float = 0.3,
                 tap_p: float = 0.06, hold_button_p: float = 0.25, hold_button_mean: float = 8.0) -> None:
        self.n = n
        self.rng = rng
        self.space = space
        self.hold = np.zeros((n, space.n_heads), dtype=int)
        self.value = np.zeros((n, space.n_heads), dtype=np.int64)
        self.hold_mean = hold_mean
        self.long_hold_mean = long_hold_mean
        self.long_p = long_p
        self.tap_p = tap_p
        self.hold_button_p = hold_button_p
        self.hold_button_mean = hold_button_mean
        self.ballistic = np.zeros(n, dtype=bool)    # per instance: long straight holds only (leaving a region)

    def reset(self, i: int) -> None:
        self.hold[i] = 0
        self.value[i] = 0

    def draw(self) -> np.ndarray:
        acts = np.zeros((self.n, self.space.n_heads), dtype=np.int64)
        for i in range(self.n):
            for h, head in enumerate(self.space.heads):
                if head.kind != "axis":
                    # a button (or a button group like the camera keys): short taps, otherwise released
                    if self.hold[i, h] > 0:
                        self.hold[i, h] -= 1
                        acts[i, h] = self.value[i, h]
                    elif self.rng.random() < (self.tap_p if head.size <= 2 else 0.4 * self.tap_p):
                        # button groups (a camera cluster) are tapped more rarely: every tap changes the view;
                        # a plain button is sometimes held for a while (a swim stroke, a charged or long move
                        # needs a press the pilot can imitate: live, nothing demonstrated swimming)
                        if head.size <= 2 and self.rng.random() < self.hold_button_p:
                            self.hold[i, h] = int(self.rng.geometric(1.0 / self.hold_button_mean))
                        else:
                            self.hold[i, h] = int(self.rng.integers(0, 3))
                        self.value[i, h] = 1 if head.size <= 2 else int(self.rng.integers(1, head.size))
                        acts[i, h] = self.value[i, h]
                    continue
                if self.hold[i, h] <= 0:
                    # mostly move; sometimes commit to a direction long enough
                    # to push through a door or along a ledge
                    if self.ballistic[i]:
                        self.value[i, h] = int(self.rng.integers(1, head.size))
                        self.hold[i, h] = int(self.rng.geometric(1.0 / (2.0 * self.long_hold_mean)))
                    else:
                        self.value[i, h] = 0 if self.rng.random() < 0.08 else int(self.rng.integers(1, head.size))
                        mean = self.long_hold_mean if self.rng.random() < self.long_p else self.hold_mean
                        self.hold[i, h] = int(self.rng.geometric(1.0 / mean))
                self.hold[i, h] -= 1
                acts[i, h] = self.value[i, h]
        return acts


__all__ = ["Babble"]
