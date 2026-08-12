"""Sequence replay: one contiguous ring per environment.

Sequences may cross episode boundaries. That is deliberate and matches
DreamerV3: every stored step carries `is_first`, and the model resets
its latent state at those flags inside the sequence, so a window that
spans a reset teaches the reset rather than teleportation.

Stored per step, in the DreamerV3 convention:
  obs         the observation at time t
  action      the action that LED to obs (a_{t-1})
  reward      the reward received with obs
  is_first    obs is the first frame of an episode
  is_terminal obs is an absorbing terminal (do not bootstrap past it)
  goal_ref    which entry of the caller's goal bank this step was
              pursuing, or -1 for none

A GOAL IS STORED AS A POINTER, NEVER AS A PICTURE. The goal an owner
relabels a window with in hindsight is a frame from THAT WINDOW, which
is already in `obs`, so hindsight costs exactly zero extra memory. Goals
that came from elsewhere are an index into an image array the owner
hands in whole. Nothing here knows what a goal means; it is an integer
and a picture.

`sample()` returns the (env, row) addresses it drew alongside the
arrays, which is the only thing an outside relabeller needs to answer
"what reward would these steps have earned for a different goal?".
"""

from __future__ import annotations

import numpy as np


class SequenceReplay:
    __slots__ = ("n_envs", "capacity", "obs_shape", "n_heads", "obs", "action",
                 "reward", "is_first", "is_terminal", "goal_ref", "pointer",
                 "count", "total_added")

    def __init__(self, n_envs: int, capacity: int, obs_shape: tuple,
                 n_heads: int) -> None:
        if n_envs < 1 or capacity < 2:
            raise ValueError("replay needs at least one env and two slots")
        self.n_envs = int(n_envs)
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.n_heads = int(n_heads)
        shape = (self.n_envs, self.capacity)
        self.obs = np.zeros(shape + self.obs_shape, dtype=np.uint8)
        self.action = np.zeros(shape + (self.n_heads,), dtype=np.int64)
        self.reward = np.zeros(shape, dtype=np.float32)
        self.is_first = np.zeros(shape, dtype=bool)
        self.is_terminal = np.zeros(shape, dtype=bool)
        self.goal_ref = np.full(shape, -1, dtype=np.int64)
        self.pointer = np.zeros(self.n_envs, dtype=np.int64)
        self.count = np.zeros(self.n_envs, dtype=np.int64)
        self.total_added = 0

    def __len__(self) -> int:
        return int(self.count.sum())

    @property
    def nbytes(self) -> int:
        return int(self.obs.nbytes + self.action.nbytes + self.reward.nbytes
                   + self.is_first.nbytes + self.is_terminal.nbytes)

    def add(self, env_index: int, obs: np.ndarray, action: np.ndarray,
            reward: float, is_first: bool, is_terminal: bool,
            goal_ref: int = -1) -> int:
        """Store one step. Returns the slot it landed in.

        The slot is returned so an owner can keep its own array in step
        with this one at the same address.
        """

        slot = int(self.pointer[env_index])
        self.obs[env_index, slot] = obs
        self.action[env_index, slot] = action
        self.reward[env_index, slot] = reward
        self.is_first[env_index, slot] = is_first
        self.is_terminal[env_index, slot] = is_terminal
        self.goal_ref[env_index, slot] = int(goal_ref)
        self.pointer[env_index] = (slot + 1) % self.capacity
        if self.count[env_index] < self.capacity:
            self.count[env_index] += 1
        self.total_added += 1
        return slot

    def can_sample(self, length: int) -> bool:
        return bool((self.count >= length).any())

    def sample(self, batch_size: int, length: int,
               rng: np.random.Generator) -> dict:
        """-> dict of arrays shaped [batch, length, ...]."""

        eligible = np.flatnonzero(self.count >= length)
        if eligible.size == 0:
            raise ValueError(f"no env has {length} stored steps yet")
        envs = rng.choice(eligible, size=batch_size, replace=True)
        rows = np.empty((batch_size, length), dtype=np.int64)
        for row, env_index in enumerate(envs):
            count = int(self.count[env_index])
            base = int(self.pointer[env_index] - count) % self.capacity
            start = int(rng.integers(0, count - length + 1))
            rows[row] = (base + start + np.arange(length)) % self.capacity
        envs_column = envs[:, None]
        return {
            "obs": self.obs[envs_column, rows],
            "action": self.action[envs_column, rows],
            "reward": self.reward[envs_column, rows],
            "is_first": self.is_first[envs_column, rows],
            "is_terminal": self.is_terminal[envs_column, rows],
            "goal_ref": self.goal_ref[envs_column, rows],
            # The ADDRESSES, so an owner can answer questions about these
            # exact steps without this module knowing what it is answering.
            "envs": envs,
            "rows": rows,
        }

    # -- persistence ---------------------------------------------------
    def state(self) -> dict:
        """Small state only -- the pixel arrays are deliberately not saved."""

        return {
            "pointer": self.pointer.copy(),
            "count": self.count.copy(),
            "total_added": self.total_added,
        }


__all__ = ["SequenceReplay"]
