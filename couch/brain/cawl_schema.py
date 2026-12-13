"""Randomized controller trials. An action is a choice made before seeing any outcomes."""

from pathlib import Path

import numpy as np

from couch.adapter.base import CELLS

EVENTS = ("objective", "loss", "progress", "hurt", "death")


def alternatives(offered, editable):
    """Delegate, hold a direction with current buttons, or toggle one enabled button."""
    if offered.ndim != 2 or offered.shape[1] != len(editable) + 1:
        raise ValueError("button mask does not match the offered pads")
    cols = 1 + np.flatnonzero(editable)
    k = 1 + CELLS + len(cols)
    options = np.repeat(offered[:, None], k, 1)
    options[:, 1:1+CELLS, 0] = np.arange(CELLS)
    options[:, 1+CELLS+np.arange(len(cols)), cols] ^= 1
    return options


def design(n, editable, probability):
    if not 0 < probability < 1:
        raise ValueError("keep positive probability for both the baseline and interventions")
    nb = int(np.count_nonzero(editable))
    split = 2 if nb else 1
    mu = np.empty((n, 1 + CELLS + nb), np.float32)
    mu[:, 0] = 1 - probability
    mu[:, 1:1+CELLS] = probability / (split * CELLS)
    if nb:
        mu[:, 1+CELLS:] = probability / (split * nb)
    return mu


def draw(mu, rng):
    sums = np.cumsum(mu, axis=-1, dtype=np.float64)
    return (rng.random((len(mu), 1)) * sums[:, -1:] >= sums).sum(-1)


class Schedule:
    """The reactive policy keeps observing every frame, even while a different pad is held."""

    def __init__(self, n, editable, rng, durations=(2, 4, 6, 8)):
        self.rng = rng
        self.editable = editable
        if not durations or min(durations) < 1:
            raise ValueError("each decision must last at least one tick")
        self.durations = durations
        self.remaining = np.zeros(n, np.int32)
        self.held = np.zeros((n, len(editable) + 1), np.uint8)
        self.changed = np.zeros(n, bool)

    def step(self, offered, first, eligible, choose):
        self.remaining[first] = 0
        bodies = np.flatnonzero((self.remaining == 0) & eligible)
        if len(bodies):
            hold = self.rng.choice(self.durations, len(bodies))
            options = alternatives(offered[bodies], self.editable)
            selection = choose(bodies, hold, options)
            self.remaining[bodies] = hold
            self.changed[bodies] = selection != 0
            self.held[bodies] = options[np.arange(len(selection)), selection]
        output = offered.copy()
        active = self.remaining > 0
        take = self.changed & active
        output[take] = self.held[take]
        self.remaining[active] -= 1
        return output


def read_transitions(path):
    with np.load(Path(path) / "transitions.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def validate(data):
    """Rebuild commands, including interruptions and the reactive control arm."""
    pad, offered, first = (data[k] for k in ("pad", "offered", "first"))
    ticks, n, d = pad.shape
    if offered.shape != pad.shape or first.shape != (ticks+1, n) or not first[0].all():
        raise ValueError("a record needs a start and a final observation")
    if first.dtype != np.bool_ or pad.dtype != np.uint8 or offered.dtype != np.uint8:
        raise ValueError("invalid transition dtypes")
    t, b, h, c, mu, a = (data[k] for k in ("tick", "body", "hold", "candidates", "mu", "action"))
    if any(x.shape != (len(t),) for x in (t, b, h, a)) or c.shape != (*mu.shape, d) or len(c) != len(t):
        raise ValueError("inconsistent decision rows")
    if (t < 0).any() or (t >= ticks).any() or (b < 0).any() or (b >= n).any() or (h < 1).any():
        raise ValueError("invalid decision boundary")
    if (a < 0).any() or (a >= c.shape[1]).any() or c.dtype != np.uint8:
        raise ValueError("invalid treatment")
    if not np.isfinite(mu).all() or (mu < 0).any() or not np.allclose(mu.sum(1), 1):
        raise ValueError("invalid randomization probabilities")
    if not (mu[np.arange(len(a)), a] > 0).all() or not np.array_equal(c[:, 0], offered[t, b]):
        raise ValueError("logged support or control does not match offer")
    if (c[..., 0] >= CELLS).any() or (c[..., 1:] > 1).any():
        raise ValueError("invalid pad")
    occupied = np.zeros((ticks, n), bool)
    expected = offered.copy()
    live = np.ones(len(t), bool)
    for offset in range(int(h.max(initial=0))):
        u = t + offset
        live &= (offset < h) & (u < ticks)
        if offset:
            live[live] &= ~first[u[live], b[live]]
        ix = np.flatnonzero(live)
        pairs = (u[ix], b[ix])
        if occupied[pairs].any() or len(np.unique(u[ix]*n+b[ix])) != len(ix):
            raise ValueError("overlapping decisions")
        occupied[pairs] = True
        ix = ix[a[ix] != 0]
        expected[u[ix], b[ix]] = c[ix, a[ix]]
    if not np.array_equal(expected, pad):
        raise ValueError("commands differ from assigned interventions")
