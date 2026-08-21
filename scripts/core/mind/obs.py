"""The deployment contract's shapes: what the policy is allowed to see.

Every number here is part of the honest observation. The policy receives,
at EVERY decision, in practice and in evaluation, built by the same code:

  pixels  (S, S, 3) uint8   the world, PIL-BILINEAR downscale of 240x320
  goal    (S, S, 3) uint8   the picture it is trying to bring about
                            (zeros when no goal — rl.ring2's insight: a
                            new objective is a new PICTURE, not new code)
  vec     (VEC_DIM,) f32    agent-internal signals, layout pinned below

The vec is NOT telemetry. It is what a Sutton agent knows about itself:
the action it actually executed, the reward it just received, the events
that just happened to it, what it is currently trying to do, and what its
own memory says about where it stands. The place-memory block is derived
from position telemetry INSIDE the memory system (the map is the agent's
hippocampus, not its eyes); the owner's 2026-08-18 directive resolves
NORTHSTAR open item #1 (the policy consults the map at act time) in favor
of exactly this channel. Raw position never appears here.

Layout (import the slices; never hardcode offsets elsewhere):
  [0:36)   prev EXECUTED action one-hots (stick 25, A 2, B 2, Z 2, C 5).
           Start is not an input: it is not a gameplay control (adapter
           mask, measured 2026-08-12). All-zero on an episode's first step.
  [36]     prev reward, symlog compressed.
  [37:41)  prev-step event flags: [died, scene_changed, counter_gain,
           is_first].
  [41:49)  goal meta: [has_goal, 6 reserved zeros, ticks_since_goal/1000].
  [49:65)  place-memory features (mind.placegraph.PlaceGraph.features).

L-71 (2026-08-21): THE GOAL-SOURCE ONE-HOTS ARE GONE, ZEROED IN PLACE.
They were a DOMAIN MARKER, not information: vec[42] (hindsight) read 1
on ~80% of training rows and 0.0000 across all 153,140 acted rows, while
vec[44] (novelty) read 0.96 acting and ~0 training. The model could tell
training from acting by reading one number, which is the definition of a
train/deploy gap -- and where a goal came from is not a fact the policy
should behave differently about anyway. The slots stay reserved so the
vector's width, the replay shards and the checkpoints keep one shape.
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

#: RETIRED (L-71): kept as documentation of what slots 1..6 used to
#: carry. Nothing writes them now; `goal_meta` zeroes the block.
GOAL_META_SOURCES = ("hindsight", "reasoner", "novelty", "frontier", "ring")


def symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def downscale(frame: np.ndarray, size: int) -> np.ndarray:
    """Native RGB frame -> (size, size, 3) uint8, the stack's obs_small path."""

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    return np.asarray(image.resize((size, size), Image.BILINEAR),
                      dtype=np.uint8)


def action_to_indices(action: FactoredAction) -> np.ndarray:
    """FactoredAction -> the 5 policy head indices (Start dropped)."""

    return np.array([action.stick_index, int(action.a), int(action.b),
                     int(action.z), action.c_index], dtype=np.int16)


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


def goal_meta(has_goal: bool, source: str, ticks_since_goal: int) -> np.ndarray:
    """The 8-dim goal-meta block: [has_goal, 6 zeros, age/1000].

    `source` is accepted and DELIBERATELY NOT ENCODED (L-71): it was a
    perfect marker of train-vs-act and carried no decision value.
    """

    del source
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

    return goal_meta(True, "", ticks_since_goal)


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
    "ACTION_DIM", "EVENTS_DIM", "GOAL_META_DIM", "GOAL_META_SOURCES",
    "MEMORY_DIM", "MindObs", "POLICY_HEAD_NAMES", "POLICY_HEAD_SIZES",
    "VEC_ACT", "VEC_DIM", "VEC_EVENTS", "VEC_GOAL", "VEC_MEMORY",
    "VEC_REWARD", "action_to_indices", "build_vec", "downscale",
    "goal_meta", "goal_meta_hindsight", "indices_to_action",
    "onehot_action", "symlog",
]
