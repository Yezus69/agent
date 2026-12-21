"""Randomized interventions over the adapter's legal motor channels."""

import numpy as np


def motor_basis(cells, center, enabled):
    enabled = np.asarray(enabled, dtype=bool)
    buttons = np.flatnonzero(enabled)
    pads = np.zeros((cells + len(buttons), 1 + len(enabled)), dtype=np.uint8)
    pads[:cells, 0] = np.arange(cells)
    pads[cells:, 0] = center
    pads[cells + np.arange(len(buttons)), 1 + buttons] = 1
    prior = np.zeros(len(pads))
    prior[:cells] = 0.5 / cells
    prior[cells:] = 0.5 / (len(buttons) + 1)
    prior[center] += 0.5 / (len(buttons) + 1)
    return pads, prior


class Probe:
    def __init__(self, basis, seed, span):
        self.pads, self.prior = basis
        self.seed, self.span = seed, span

    def reset(self, n):
        self.rng = np.random.default_rng(self.seed)
        self.left = 0

    def act(self, rgb):
        if self.left == 0:
            self.pad = self.pads[self.rng.choice(len(self.pads), len(rgb), p=self.prior)]
            self.left = self.span
        self.left -= 1
        return self.pad
