"""Pixel-only scene gates for durable SM64 course anchors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from autodidact.contracts import Observation

from .pilot import StructuredCultureClient
from .transport import CultureOutputError


_CANONICAL_FRAME_SHAPES = frozenset({(90, 160, 3), (360, 640, 3)})
DEFAULT_SCENE_GATE_SAMPLES = 3
DEFAULT_SCENE_GATE_REQUIRED = 2


class InCourseScene(BaseModel):
    """A grounded, current-frame judgment that Mario is inside a course."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mario_visible: bool = Field(strict=True)
    gameplay_hud_visible: bool = Field(strict=True)
    playable_course_world_visible: bool = Field(strict=True)
    course_landmark_visible: bool = Field(strict=True)
    blocking_overlay_visible: bool = Field(strict=True)
    castle_or_menu_visible: bool = Field(strict=True)
    in_course: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
    ]

    @model_validator(mode="after")
    def grounded_positive(self) -> "InCourseScene":
        grounded = (
            self.mario_visible
            and self.gameplay_hud_visible
            and self.playable_course_world_visible
            and self.course_landmark_visible
            and not self.blocking_overlay_visible
            and not self.castle_or_menu_visible
        )
        if self.in_course and not grounded:
            raise ValueError(
                "an in-course scene requires Mario, HUD, playable course geometry, "
                "a visible course landmark, and no overlay, castle, or menu"
            )
        return self


@dataclass(frozen=True, slots=True)
class SceneGateResult:
    """Complete evidence for one quorum decision."""

    accepted: bool
    samples: int
    required: int
    votes: tuple[InCourseScene, ...]
    invalid_samples: int

    def __post_init__(self) -> None:
        if self.samples <= 0:
            raise ValueError("samples must be positive")
        if not 1 <= self.required <= self.samples:
            raise ValueError("required must be in [1, samples]")
        if len(self.votes) + self.invalid_samples != self.samples:
            raise ValueError("scene-gate evidence must account for every sample")
        positives = sum(vote.in_course for vote in self.votes)
        if self.accepted != (positives >= self.required):
            raise ValueError("accepted does not match the recorded quorum")

    def as_json(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "samples": self.samples,
            "required": self.required,
            "invalid_samples": self.invalid_samples,
            "votes": [vote.model_dump(mode="json") for vote in self.votes],
        }


_IN_COURSE_PROMPT = (
    "Use only this current Super Mario 64 framebuffer. Decide whether Mario is "
    "visibly alive and controllable inside a playable course. Judge every field "
    "independently. A course landmark must be a visible object or geometry that "
    "belongs to the playable level, such as an enemy, coin, cannon, bridge, gate, "
    "distinctive platform, mountain, or course-specific terrain. The title screen, "
    "file select, intro pipe, castle grounds, castle rooms, painting or mission "
    "screens, dialog, pause, result screens, and loading transitions are false. "
    "Ordinary camera HUD icons are not course landmarks. Set in_course true only "
    "when all positive requirements are visibly met in this frame."
)


def owned_scene_frame(observation: Observation) -> np.ndarray:
    """Return an immutable owned copy of the best canonical frame."""

    if not isinstance(observation, Observation):
        raise TypeError("observation must be the canonical Observation contract")
    source = (
        observation.frame_hi_u8
        if observation.frame_hi_u8 is not None
        else observation.frame_u8
    )
    frame = np.array(source, dtype=np.uint8, copy=True, order="C")
    if frame.shape not in _CANONICAL_FRAME_SHAPES:
        raise ValueError(f"unexpected canonical frame shape {frame.shape!r}")
    if int(np.ptp(frame)) <= 1:
        raise ValueError("scene-gate frame is visually degenerate")
    frame.setflags(write=False)
    return frame


def verify_in_course_scene(
    client: StructuredCultureClient,
    observation: Observation,
    *,
    samples: int = DEFAULT_SCENE_GATE_SAMPLES,
    required: int = DEFAULT_SCENE_GATE_REQUIRED,
) -> SceneGateResult:
    """Run a fail-closed quorum over independent structured judgments."""

    if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
        raise ValueError("samples must be a positive integer")
    if (
        isinstance(required, bool)
        or not isinstance(required, int)
        or not 1 <= required <= samples
    ):
        raise ValueError("required must be an integer in [1, samples]")
    frame = owned_scene_frame(observation)
    votes: list[InCourseScene] = []
    invalid = 0
    positives = 0
    for _ in range(samples):
        try:
            vote = client.complete_model(
                (frame,),
                _IN_COURSE_PROMPT,
                InCourseScene,
                max_tokens=256,
            )
        except CultureOutputError:
            invalid += 1
        else:
            votes.append(vote)
            positives += int(vote.in_course)
    return SceneGateResult(
        accepted=positives >= required,
        samples=samples,
        required=required,
        votes=tuple(votes),
        invalid_samples=invalid,
    )


__all__ = [
    "DEFAULT_SCENE_GATE_REQUIRED",
    "DEFAULT_SCENE_GATE_SAMPLES",
    "InCourseScene",
    "SceneGateResult",
    "owned_scene_frame",
    "verify_in_course_scene",
]
