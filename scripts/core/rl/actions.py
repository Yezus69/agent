"""The factored action space, as the learner sees it.

Game-agnostic and console-agnostic: a tuple of independent categorical
heads with fixed cardinalities. The learner only ever handles index
vectors of shape [n_heads]; turning those into whatever the native
environment wants happens here, once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sm64rl.env.actions import (
    ACTION_HEAD_CARDINALITIES,
    ACTION_HEAD_NAMES,
    BERNOULLI_ACTION_HEADS,
    FactoredAction,
)


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """Independent categorical heads. Nothing here names a game."""

    head_names: tuple[str, ...]
    cardinalities: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.head_names) != len(self.cardinalities):
            raise ValueError("head names and cardinalities must line up")
        if any(c < 2 for c in self.cardinalities):
            raise ValueError("every head needs at least two categories")

    @property
    def n_heads(self) -> int:
        return len(self.head_names)

    @property
    def onehot_dim(self) -> int:
        return int(sum(self.cardinalities))

    def neutral(self) -> np.ndarray:
        return np.zeros(self.n_heads, dtype=np.int64)

    def uniform(self, rng: np.random.Generator) -> np.ndarray:
        return np.array([int(rng.integers(0, c)) for c in self.cardinalities],
                        dtype=np.int64)

    def onehot(self, indices: np.ndarray) -> np.ndarray:
        """[..., n_heads] index array -> [..., onehot_dim] float32."""

        indices = np.asarray(indices)
        flat = indices.reshape(-1, self.n_heads)
        out = np.zeros((flat.shape[0], self.onehot_dim), dtype=np.float32)
        offset = 0
        for head, cardinality in enumerate(self.cardinalities):
            out[np.arange(flat.shape[0]), offset + flat[:, head]] = 1.0
            offset += cardinality
        return out.reshape(*indices.shape[:-1], self.onehot_dim)


N64_ACTION_SPEC = ActionSpec(
    head_names=tuple(ACTION_HEAD_NAMES),
    cardinalities=tuple(ACTION_HEAD_CARDINALITIES[name]
                        for name in ACTION_HEAD_NAMES),
)


def indices_to_factored(indices) -> FactoredAction:
    """One index vector -> the substrate's validated FactoredAction."""

    values = [int(v) for v in indices]
    if len(values) != len(ACTION_HEAD_NAMES):
        raise ValueError(
            f"expected {len(ACTION_HEAD_NAMES)} heads, got {len(values)}")
    fields = dict(zip(ACTION_HEAD_NAMES, values))
    return FactoredAction(
        stick_index=fields["stick"],
        a=bool(fields["A"]),
        b=bool(fields["B"]),
        z=bool(fields["Z"]),
        start=bool(fields["Start"]),
        c_index=fields["C"],
    )


def factored_to_indices(action: FactoredAction) -> np.ndarray:
    row = action.as_dict()
    return np.array(
        [int(row[name]) if name not in BERNOULLI_ACTION_HEADS
         else int(bool(row[name]))
         for name in ACTION_HEAD_NAMES],
        dtype=np.int64,
    )


__all__ = [
    "ActionSpec",
    "N64_ACTION_SPEC",
    "factored_to_indices",
    "indices_to_factored",
]
