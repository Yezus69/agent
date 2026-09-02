"""Restore without savestates: return to a place by replaying the inputs.

Tier C1. A platform that cannot snapshot state but restarts deterministically
from a fixed point (a save file, a level start, power-on) still lets the
agent go back to any place it has been: press the same buttons again from
the restart. That is how Go-Explore was first done, and it is what a person
with a controller can do. ``ReplayFleet`` makes it transparent to the rest
of the loop: ``save(i)`` returns the input history since the last restart
as the "blob", ``load(i, blob)`` restarts the game and replays it.

Costs and limits, stated plainly:
- a restore takes as long as the route (a cell 2,000 decisions deep costs
  2,000 decisions to reach; blind stepping helps where the platform has it),
  so ladders stay short and starts are reused;
- it needs determinism from the restart. Where the game is stochastic the
  replay lands nearby rather than exactly, and the body's robustness to that
  is exactly what practice trains. Fully non-deterministic platforms (a live
  match) need tier C2: the learned skills themselves as the way back.
"""

from __future__ import annotations

import pickle

import numpy as np


class ReplayFleet:
    """Any fleet, with savestates replaced by input replay from the restart."""

    def __init__(self, fleet, *, log=print) -> None:
        self._fleet = fleet
        self.log = log
        self.n = fleet.n
        self.spec = fleet.spec
        self.hist: list[list[np.ndarray]] = [[] for _ in range(self.n)]
        self.replayed = 0                      # decisions spent replaying, for the record
        self.boot_measure = fleet.boot_measure
        self.boot_blob = self._pack([])        # the root: an empty route

    def __getattr__(self, name):
        if name in ("load_many",):
            raise AttributeError(name)
        return getattr(self._fleet, name)

    # -- routes as blobs ------------------------------------------------
    @staticmethod
    def _pack(route: list[np.ndarray]) -> bytes:
        arr = np.stack(route).astype(np.int16) if route else np.zeros((0, 1), dtype=np.int16)
        return pickle.dumps(arr, protocol=4)

    @staticmethod
    def _unpack(blob: bytes) -> np.ndarray:
        return pickle.loads(blob)

    def save(self, i: int) -> bytes:
        return self._pack(self.hist[i])

    def route_len(self, i: int) -> int:
        return len(self.hist[i])

    # -- stepping (records the history) -----------------------------------
    def step(self, actions, frames_per_decision=None):
        actions = np.asarray(actions, dtype=np.int64)
        for i in range(self.n):
            self.hist[i].append(actions[i].copy())
        return self._fleet.step(actions, frames_per_decision)

    def step_blind(self, actions, frames_per_decision=None):
        blind = getattr(self._fleet, "step_blind")
        actions = np.asarray(actions, dtype=np.int64)
        for i in range(self.n):
            self.hist[i].append(actions[i].copy())
        return blind(actions, frames_per_decision)

    # -- restore = restart + replay -----------------------------------------
    def restart(self, ids: list[int]) -> None:
        """The platform's own restart (here: its boot state). No history."""
        self._fleet.load_many([(i, self._fleet.boot_blob) for i in ids])
        for i in ids:
            self.hist[i] = []

    def load(self, i: int, blob: bytes) -> None:
        self.load_many([(i, blob)])

    def load_many(self, pairs) -> None:
        pairs = list(pairs)
        if not pairs:
            return
        ids = [int(i) for i, _ in pairs]
        routes = [self._unpack(b) for _, b in pairs]
        self.restart(ids)
        longest = max((len(r) for r in routes), default=0)
        if longest == 0:
            return
        blind = getattr(self._fleet, "step_blind", None)
        subset = getattr(self._fleet, "step_subset", None)
        neutral = self.spec.actions.neutral()
        for t in range(longest):
            active = [k for k, r in enumerate(routes) if t < len(r)]
            acts = np.stack([routes[k][t] if t < len(routes[k]) else neutral for k in range(len(routes))]).astype(np.int64)
            if subset is not None:
                subset([ids[k] for k in active], acts[active], blind=blind is not None)
            else:
                # no subset stepping: every instance advances, so only whole-fleet restores are exact
                full = np.stack([neutral] * self.n).astype(np.int64)
                for k in active:
                    full[ids[k]] = acts[k]
                (blind or self._fleet.step)(full)
            for k in active:
                self.hist[ids[k]].append(acts[k].copy())
            self.replayed += len(active)


__all__ = ["ReplayFleet"]
