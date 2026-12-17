"""Exact inference and batch experiment design for small sets of binary tolerance rules."""

from itertools import product

import numpy as np
from scipy.special import betaln, softmax


def rules(distances):
    """One rule per combination of thresholds on the supplied trial-by-factor distances."""
    d = np.asarray(distances)
    if d.ndim != 2 or not d.size or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("expected a nonempty matrix of finite nonnegative distances")
    limits = np.array(list(product(*(np.unique(column) for column in d.T))))
    predictions = (d[:, None] <= limits).all(-1)
    return limits, predictions


def posterior(predictions, labels):
    """Uniform prior over rules and a shared per-rule mismatch probability in [0, 1]."""
    y = np.asarray(labels)
    if y.shape != (len(predictions),) or not np.isin(y, [0, 1]).all():
        raise ValueError("expected one binary observation per trial")
    miss = (predictions != y[:, None]).sum(0)
    return softmax(betaln(miss + 1, len(y) - miss + 1))


def choose(predictions, weights, pool, count, rng):
    """Greedily maximize expected disagreement conditional on earlier picks' predicted labels."""
    pool = np.asarray(pool)
    if not 0 < count <= len(pool) or len(np.unique(pool)) != len(pool):
        raise ValueError("need enough distinct candidate indices")
    if (pool < 0).any() or (pool >= len(predictions)).any():
        raise ValueError("candidate outside prediction matrix")
    chosen = []
    mass = np.asarray(weights)[:, None]
    for _ in range(count):
        totals = mass.sum(0)
        p = (predictions[pool] @ mass) / totals
        variance = (p * (1 - p)) @ totals
        i = rng.choice(np.flatnonzero(np.isclose(variance, variance.max())))
        chosen.append(pool[i])
        pool = np.delete(pool, i)
        outcome = predictions[chosen[-1], :, None]
        mass = np.hstack([mass * (1 - outcome), mass * outcome])
        mass = mass[:, mass.sum(0) > 0]
    return np.asarray(chosen)


def split(series):
    """Find the best change of mean under squared error."""
    x = np.asarray(series, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not np.ptp(x):
        raise ValueError("need a varying time series")
    n = np.arange(1, len(x))
    s = x.cumsum()
    gain = s[:-1] ** 2 / n + (s[-1] - s[:-1]) ** 2 / (len(x) - n)
    return int(gain.argmax()) + 1


def displacement(attempts, reference, stride):
    """Find the first shared mismatch and estimate a skip in a faster sampled reference."""
    x, y = np.asarray(attempts), np.asarray(reference)
    if x.ndim < 3 or x.shape[0] < 2 or x.shape[2:] != y.shape[1:] or stride < 1:
        raise ValueError("expected repeated attempts and compatible observations")
    x = x.reshape(*x.shape[:2], -1).astype(np.float32)
    y = y.reshape(len(y), -1).astype(np.float32)
    stable = split(x.std(0).mean(1))
    if len(y[::stride]) < stable:
        raise ValueError("reference too short")
    departure = split(np.abs(x[0, :stable] - y[::stride][:stable]).mean(1))
    # Compare a window as long as the initial agreement. No lead model sees later trials.
    end = min(departure * 2, stable)
    window = np.arange(departure, end)
    errors = [
        np.abs(x[0, window] - y[window * stride + lag]).mean()
        for lag in range(len(y) - stride * end + 1)
    ]
    return departure, int(np.argmin(errors))
