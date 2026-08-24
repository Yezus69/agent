"""The policy observation contract shared by training and evaluation.

The policy receives a world image, a goal image, and a 65-value agent-owned
vector; raw telemetry never enters it. The vector contains the previous action
(36), reward (1), events (4), goal state (8), and persistent place memory (16).
Reserved goal slots keep replay and checkpoint shapes stable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from sm64rl.env.actions import FactoredAction

# -- the policy's action space (Start excluded by construction) ----------
POLICY_HEAD_NAMES = ("stick", "A", "B", "Z", "C")
POLICY_HEAD_SIZES = (25, 2, 2, 2, 5)
ACTION_DIM = sum(POLICY_HEAD_SIZES)          # 36, one-hot width
_HEAD_OFFSETS = tuple(
    sum(POLICY_HEAD_SIZES[:i]) for i in range(len(POLICY_HEAD_SIZES)))

# -- the vector block ------------------------------------------------------
VEC_ACT = slice(0, 36)
VEC_REWARD = 36
VEC_EVENTS = slice(37, 41)
VEC_GOAL = slice(41, 49)
VEC_MEMORY = slice(49, 65)
VEC_DIM = 65
EVENTS_DIM = 4
GOAL_META_DIM = 8
MEMORY_DIM = 16

def symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def downscale(frame: np.ndarray, size: int) -> np.ndarray:
    """Native RGB frame -> (size, size, 3) uint8, the stack's obs_small path."""

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    return np.asarray(image.resize((size, size), Image.BILINEAR),
                      dtype=np.uint8)


def indices_to_action(indices, allow_c: bool = True) -> FactoredAction:
    """Policy head indices -> FactoredAction. Start is ALWAYS 0."""

    stick, a, b, z, c = (int(v) for v in indices)
    return FactoredAction(stick_index=stick, a=bool(a), b=bool(b),
                          z=bool(z), start=False,
                          c_index=c if allow_c else 0)


def onehot_action(indices) -> np.ndarray:
    """Policy head indices -> (ACTION_DIM,) f32 one-hot concatenation."""

    out = np.zeros(ACTION_DIM, dtype=np.float32)
    for offset, size, value in zip(_HEAD_OFFSETS, POLICY_HEAD_SIZES, indices):
        value = int(value)
        if not 0 <= value < size:
            raise ValueError(f"head index {value} out of range {size}")
        out[offset + value] = 1.0
    return out


def goal_meta(has_goal: bool, ticks_since_goal: int) -> np.ndarray:
    """The 8-dim goal-meta block: [has_goal, 6 zeros, age/1000].

    Slots 1..6 stay zero: a goal's provenance is not a policy input.
    """

    out = np.zeros(GOAL_META_DIM, dtype=np.float32)
    if not has_goal:
        return out
    out[0] = 1.0
    out[7] = min(1.0, max(0, int(ticks_since_goal)) / 1000.0)
    return out


def goal_meta_hindsight(ticks_since_goal: int = 0) -> np.ndarray:
    """The block a hindsight-relabelled step trains under.

    The age is the caller's: a relabelled window's goal is assigned at
    the window's first step, so step t is `t` decisions old -- which is
    what an acted goal's age looks like. Pinning it to 0 in training
    while it rose in the wild was the other half of L-71.
    """

    return goal_meta(True, ticks_since_goal)


def build_vec(prev_action_indices, prev_reward: float, events: np.ndarray,
              goal: np.ndarray, memory: np.ndarray) -> np.ndarray:
    """Assemble the (VEC_DIM,) block. prev_action_indices None = first step."""

    vec = np.zeros(VEC_DIM, dtype=np.float32)
    if prev_action_indices is not None:
        vec[VEC_ACT] = onehot_action(prev_action_indices)
    vec[VEC_REWARD] = symlog(float(prev_reward))
    events = np.asarray(events, dtype=np.float32)
    if events.shape != (EVENTS_DIM,):
        raise ValueError(f"events must be ({EVENTS_DIM},), got {events.shape}")
    vec[VEC_EVENTS] = events
    goal = np.asarray(goal, dtype=np.float32)
    if goal.shape != (GOAL_META_DIM,):
        raise ValueError(f"goal meta must be ({GOAL_META_DIM},), got {goal.shape}")
    vec[VEC_GOAL] = goal
    memory = np.asarray(memory, dtype=np.float32)
    if memory.shape != (MEMORY_DIM,):
        raise ValueError(f"memory must be ({MEMORY_DIM},), got {memory.shape}")
    vec[VEC_MEMORY] = memory
    return vec


@dataclass(frozen=True, slots=True)
class MindObs:
    """One decision's full observation. Every field feeds the model."""

    pixels: np.ndarray          # (S, S, 3) uint8
    goal: np.ndarray            # (S, S, 3) uint8 (zeros = no goal)
    vec: np.ndarray             # (VEC_DIM,) float32
    valid: bool = True

    def __post_init__(self) -> None:
        for name, image in (("pixels", self.pixels), ("goal", self.goal)):
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                raise TypeError(f"{name} must be a uint8 array")
            if image.ndim != 3 or image.shape[2] != 3 \
                    or image.shape[0] != image.shape[1]:
                raise ValueError(f"{name} must be square [S,S,3], got "
                                 f"{image.shape}")
        if self.goal.shape != self.pixels.shape:
            raise ValueError("goal image must match the observation shape")
        if not isinstance(self.vec, np.ndarray) or self.vec.dtype != np.float32 \
                or self.vec.shape != (VEC_DIM,):
            raise ValueError(f"vec must be float32 ({VEC_DIM},)")


__all__ = [
    "ACTION_DIM", "EVENTS_DIM", "GOAL_META_DIM",
    "MEMORY_DIM", "MindObs", "POLICY_HEAD_NAMES", "POLICY_HEAD_SIZES",
    "VEC_ACT", "VEC_DIM", "VEC_EVENTS", "VEC_GOAL", "VEC_MEMORY",
    "VEC_REWARD", "build_vec", "downscale",
    "goal_meta", "goal_meta_hindsight", "indices_to_action",
    "onehot_action", "symlog",
]
