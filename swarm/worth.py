"""What each part of the brain is worth, from all lives of all runs at once. In every life the judge tosses a coin for each part whether it is switched on; the next run asks the same things with all coins turned over.
So every life tells something about every part, and nobody waits for a run of his own."""
from math import erf, sqrt

import numpy as np

PRIOR, APART, DAY = 0.10, 0.32, 0.02  # before anything is known: how much a part changes as a rule, how far questions lie apart, how far runs lie apart (of a mark from 0 to 1)


def weigh(rows, kind=None):
    """rows: dict(run, unit, kind, coins={part: whether it was on}, y=0..1). -> {part: dict(gain, err, sure=how probable it is that it helps, lives)}. A line is fitted to all lives with one height for every question and every run; what is little known stays near nothing"""
    rows = [r for r in rows if kind is None or r["kind"] == kind]
    parts = sorted({p for r in rows for p in r["coins"]})
    if not rows or not parts:
        return {}
    units, runs = sorted({(r["kind"], r["unit"]) for r in rows}), sorted({r["run"] for r in rows})
    at = {("p", p): i for i, p in enumerate(parts)} | {("u", u): len(parts) + i for i, u in enumerate(units)} | {("r", r): len(parts) + len(units) + i for i, r in enumerate(runs)}
    X, y = np.zeros((len(rows), len(at) + 1)), np.array([r["y"] for r in rows], float)
    for x, r in zip(X, rows):
        x[at["u", (r["kind"], r["unit"])]] = x[at["r", r["run"]]] = x[-1] = 1
        for p, on in r["coins"].items():
            x[at["p", p]] = 0.5 if on else -0.5
    hold = np.concatenate([np.full(len(parts), PRIOR**-2), np.full(len(units), APART**-2), np.full(len(runs), DAY**-2), [1e-6]])
    noise = 0.12
    for _ in range(6):
        C = np.linalg.inv(X.T @ X / noise + np.diag(hold))
        w = C @ (X.T @ y) / noise
        free = len(y) - np.trace(C @ (X.T @ X)) / noise  # what is left after the questions have been fitted
        noise = max(0.02, float(((y - X @ w) ** 2).sum() + 4 * 0.12) / (max(free, 0) + 4))
    err = np.sqrt(np.diag(C))
    return {p: dict(gain=float(w[i]), err=float(err[i]), sure=0.5 * (1 + erf(w[i] / err[i] / sqrt(2))), lives=sum(p in r["coins"] for r in rows)) for i, p in enumerate(parts)}


def versus(rows, name):
    """Two brains, asked the same questions equally often: what the one makes more than the other -> dict(gain, err, sure, with, without, pairs). Every game (what stands before the colon) counts the same, however many questions it has. Nothing is assumed beforehand, so nothing is shrunk"""
    by = {}
    for r in rows:
        if name in r["coins"]:
            game = r["unit"].split(":")[0] if ":" in r["unit"] else ""
            by.setdefault(game, {}).setdefault(r["unit"], {}).setdefault(r.get("seed"), ([], []))[0 if r["coins"][name] else 1].append(r["y"])
    games = {}
    for game, units in by.items():
        pairs = {u: [(np.mean(a), np.mean(b)) for a, b in s.values() if a and b] for u, s in units.items()}
        games[game] = np.array([np.mean(p, 0) for p in pairs.values() if p] if len(pairs) > 4 else [x for p in pairs.values() for x in p])  # a question asked again tells little new; where all start alike (Mario) every life does
    games = {g: x for g, x in games.items() if len(x)}
    n = sum(map(len, games.values()))
    if n - len(games) < 1:
        return None
    d = {g: x[:, 0] - x[:, 1] for g, x in games.items()}
    spread = sum(((x - x.mean()) ** 2).sum() for x in d.values()) / (n - len(games))
    gain, err = float(np.mean([x.mean() for x in d.values()])), max(sqrt(spread * sum(1 / len(x) for x in d.values())) / len(d), 1e-3)
    return dict(gain=gain, err=err, sure=0.5 * (1 + erf(gain / err / sqrt(2))), pairs=n, **{"with": float(np.mean([x[:, 0].mean() for x in games.values()])), "without": float(np.mean([x[:, 1].mean() for x in games.values()]))})
