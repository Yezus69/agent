"""The ring boundary, enforced by types (architecture v3 §1, rule 4).

Ring 1 (claim) and ring 3 (practice) both feed the policy exactly one
thing: `PolicyObservation`, and EVERY FIELD OF IT IS AN IMAGE. There is
no telemetry field on that type, so a policy cannot read telemetry by
accident, by refactor, or by a future contributor's shortcut.

The type carried exactly one image until 2026-08-12, when the policy
became GOAL-CONDITIONED and gained a second one. The invariant did not
weaken and the wording of it changed by replacement: it is now "every
field is a uint8 image of the observation's own shape", proved
constructively in `__post_init__` and statically in
tests/test_rl_ring2.py. A GOAL IMAGE IS PIXELS -- the same kind of thing
a human or a reasoner sees, and legal in ring 1 for exactly that reason.
The ring-2 STATE a goal image was captured at is a different object
entirely (`rl.goals.Goal`), it lives on the reward side, and the learner
package is forbidden from importing the module that defines it.

Game telemetry travels a separate, named channel: `Ring2Batch`. It is
opaque until a caller states which declared consumer it is
(`batch.open("reward_adapter")`), which both fails closed for undeclared
consumers and leaves a greppable record of every legal reader.

The learner package (`rl.learner`) must never import this module's
telemetry half; `tests/test_rl_ring2.py` verifies that statically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Every legal ring-2 reader in the v3 stack. Reward computation,
# evaluator scoring, practice bookkeeping, and reset plumbing -- never
# the policy.
RING2_CONSUMERS = frozenset({
    "reward_adapter",      # rl.reward: dense practice reward
    "claim_scorer",        # rl.claim: evaluator-side scoring of ring-1 runs
    "ring_minter",         # rl.rings: savestate ring placement + targets
    "experience_log",      # rl.experience: frames beside abstract state
    "bridge",              # rl.bridge: turns a nominated frame into a target
    "goal_setter",         # rl.goals: goal states + hindsight relabelling
    "practice_logger",     # rl.practice: metrics written to runs/
    "reset_script",        # rl.games.*: power-on -> in-world plumbing
    "substrate_probe",     # rl.m0: substrate measurement
    "showcase",            # rl.showcase: captions beside recorded frames
})


class Ring2Error(PermissionError):
    """An undeclared consumer tried to read ring-2 telemetry."""


def require_ring2_consumer(consumer: object) -> str:
    if consumer not in RING2_CONSUMERS:
        raise Ring2Error(f"undeclared ring-2 consumer: {consumer!r}")
    return str(consumer)


def _check_image(array: object, what: str) -> np.ndarray:
    """A uint8 RGB square, or a TypeError/ValueError saying why not."""

    if not isinstance(array, np.ndarray):
        raise TypeError(f"observation {what} must be a numpy array")
    if array.dtype != np.uint8:
        raise TypeError(f"observation {what} must be uint8, got {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"observation {what} must be [H, W, 3], got {array.shape}")
    if array.shape[0] != array.shape[1]:
        raise ValueError(
            f"observation {what} must be square, got {array.shape}")
    return array


@dataclass(frozen=True, slots=True)
class PolicyObservation:
    """Everything the policy is ever allowed to see. Images. That is all.

    `pixels` is a uint8 RGB square at the configured observation size,
    already downscaled from the native 240x320 capture.

    `goal` is a second image of the SAME shape: what the policy is
    currently trying to bring about. It is an ordinary picture -- a frame
    the agent itself stored, or a crop a reasoner drew a box around --
    which is the whole point: a new objective is a new PICTURE, not new
    code. None means "no goal this episode", and the reward side then
    pays nothing for goal progress.

    Both fields are validated as images. There is deliberately no way to
    put a number in here.
    """

    pixels: np.ndarray
    goal: np.ndarray | None = None

    def __post_init__(self) -> None:
        _check_image(self.pixels, "pixels")
        if self.goal is None:
            return
        _check_image(self.goal, "goal")
        if self.goal.shape != self.pixels.shape:
            raise ValueError(
                f"goal image {self.goal.shape} must match the observation "
                f"{self.pixels.shape}")

    @property
    def has_goal(self) -> bool:
        return self.goal is not None


@dataclass(frozen=True, slots=True)
class Ring2Sample:
    """One instance's game telemetry at one decision (TELEMv1 projection).

    `valid` is False when the instance produced no frame this decision;
    every other field is then meaningless and consumers must skip it.
    """

    valid: bool
    native_frame: int
    level_id: int
    area_id: int
    star_count: int
    x: float
    y: float
    z: float
    is_paused: bool
    is_death_anim: bool
    game_complete: bool

    @classmethod
    def missing(cls) -> "Ring2Sample":
        return cls(False, 0, -1, -1, 0, 0.0, 0.0, 0.0, False, False, False)

    @classmethod
    def from_telem_v1(cls, parsed: object) -> "Ring2Sample":
        return cls(
            valid=True,
            native_frame=int(parsed.native_frame_idx),
            level_id=int(parsed.level_id),
            area_id=int(parsed.area_id),
            star_count=int(parsed.star_count),
            x=float(parsed.mario_x),
            y=float(parsed.mario_y),
            z=float(parsed.mario_z),
            is_paused=bool(parsed.is_paused),
            is_death_anim=bool(parsed.is_death_anim),
            game_complete=bool(parsed.game_complete),
        )

    @property
    def position(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def as_row(self) -> dict:
        return {
            "valid": self.valid, "frame": self.native_frame,
            "level": self.level_id, "area": self.area_id,
            "stars": self.star_count, "xyz": [self.x, self.y, self.z],
            "paused": self.is_paused, "death": self.is_death_anim,
            "complete": self.game_complete,
        }


class Ring2Batch:
    """One decision's telemetry for the whole fleet, opened by consumer."""

    __slots__ = ("_samples",)

    def __init__(self, samples: tuple[Ring2Sample, ...]) -> None:
        if not isinstance(samples, tuple) or any(
                not isinstance(s, Ring2Sample) for s in samples):
            raise TypeError("Ring2Batch takes a tuple of Ring2Sample")
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def open(self, consumer: str) -> tuple[Ring2Sample, ...]:
        """Return the telemetry, naming the declared consumer reading it."""

        require_ring2_consumer(consumer)
        return self._samples


__all__ = [
    "PolicyObservation",
    "RING2_CONSUMERS",
    "Ring2Batch",
    "Ring2Error",
    "Ring2Sample",
    "require_ring2_consumer",
]
