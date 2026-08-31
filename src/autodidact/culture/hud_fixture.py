"""Build and validate the zero-skill SM64 HUD capability fixture.

The required path has no gameplay pilot and no route.  A fresh native process
replays the certified declarative boot record; file-select frames are restored
only from checkpoints captured along that verified trajectory. Gameplay frames
are restored from one runtime-earned in-course anchor. Pixel OCR and the Auditor
establish the HUD readings; the anchor itself makes no counter-value claim.
Differential examples come from bounded, random pad babble and carry both
endpoints of the same segment.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Annotated, Literal, Protocol, TypeVar
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from autodidact.contracts import Action, EpisodeMeta, Observation
from autodidact.device import DeviceError
from autodidact.device.sm64 import SM64_NATIVE_HZ, Sm64Fleet

from .config import CultureConfigurationError, CultureModelSpec
from .hud_ocr import (
    SM64_HUD_OCR_IDENTITY,
    HudOcrAssetError,
    HudReadout as DeterministicHudReadout,
    Sm64HudOcr,
)
from .macros import SM64_CONTROLLER
from .pilot import StructuredCultureClient
from .prompts import PromptName, render_prompt
from .scene_anchor import (
    DurableAnchorDevice,
    LoadedSceneAnchor,
    SceneAnchorError,
    load_scene_anchor,
)
from .scene_gate import InCourseScene, verify_in_course_scene
from .sm64 import sm64_hud_evidence
from .transport import (
    CultureClient,
    CultureOutputError,
    CultureTransportError,
    ImageInput,
)


ARTIFACT_DIR_ENV = "AUTODIDACT_CULTURE_ARTIFACT_DIR"
ANCHOR_ENV = "AUTODIDACT_SM64_SCENE_ANCHOR"
MANIFEST_NAME = "manifest.json"
CAPTURE_CONFIG_NAME = "capture-config.json"
FRAME_DIRECTORY = "frames"
FIXTURE_SOURCE = "self_generated_zero_skill_runtime"
FIXTURE_SCHEMA_VERSION = 3
FIXTURE_CASES = 20
FILE_SELECT_CASES = 4
COURSE_ENTRY_CASES = 4
BABBLE_PAIRS = 6
DEFAULT_MAX_WALL_SECONDS = 600
DEFAULT_MENU_MAX_SIMULATED_MS = 180_000
DEFAULT_MENU_MAX_DECISIONS = 360
DEFAULT_FRAME_ATTEMPTS = 3
DEFAULT_PAIR_ATTEMPTS = 3
DEFAULT_SPEED_X = 1.0
DEFAULT_BABBLE_SEED = 0x04C
DEFAULT_BOOT_RECORD = (
    Path(__file__).resolve().parents[3] / "configs" / "boot" / "sm64_menu_v1.yaml"
)
AUDIT_SAMPLES = 3
AUDIT_REQUIRED = 2
VISUAL_GATE_SAMPLES = 3
VISUAL_GATE_REQUIRED = 2
OCR_IDENTITY = SM64_HUD_OCR_IDENTITY
_CANONICAL_HIGH_SHAPE = (360, 640, 3)
_SHA256_LENGTH = 64
_ANCHOR_ID_PREFIX = "anchor_"

HudContext = Literal["file_select", "course_entry", "babble"]
HudField = Literal["star_count", "coin_count"]
SegmentOrder = Literal["before", "after"]
NonBlank = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
]
ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


class HudFixtureError(RuntimeError):
    """A fixture could not be generated or validated truthfully."""


class HudReadings(BaseModel):
    """The two supported counters; ``None`` means the field was not requested."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    star_count: int | None = Field(default=None, ge=0, le=120)
    coin_count: int | None = Field(default=None, ge=0, le=999)

    @model_validator(mode="after")
    def at_least_one_field(self) -> "HudReadings":
        if self.star_count is None and self.coin_count is None:
            raise ValueError("at least one HUD reading is required")
        return self


class HudAuditReply(BaseModel):
    """One untrusted structured reading returned by the culture model."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    readings: dict[str, int | None]
    evidence: list[NonBlank] = Field(min_length=1, max_length=8)
    uncertain: list[NonBlank] = Field(max_length=2)


class HudAuditSample(BaseModel):
    """One accounted-for sample, including malformed or unusable responses."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    valid: bool = Field(strict=True)
    readings: HudReadings | None
    evidence: tuple[NonBlank, ...]
    uncertain: tuple[NonBlank, ...]

    @model_validator(mode="after")
    def valid_samples_have_readings(self) -> "HudAuditSample":
        if self.valid != (self.readings is not None):
            raise ValueError("valid must agree with the presence of readings")
        return self


class HudAuditEvidence(BaseModel):
    """A fail-closed sample quorum from the pinned culture model."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    authority: NonBlank
    requested_fields: tuple[HudField, ...]
    required: int = Field(strict=True)
    samples: tuple[HudAuditSample, ...]
    consensus: HudReadings

    @model_validator(mode="after")
    def consensus_has_recorded_quorum(self) -> "HudAuditEvidence":
        if len(self.samples) != AUDIT_SAMPLES or self.required != AUDIT_REQUIRED:
            raise ValueError("HUD audit evidence must be a 2-of-3 sample quorum")
        if not self.requested_fields or len(set(self.requested_fields)) != len(
            self.requested_fields
        ):
            raise ValueError("requested_fields must be unique and non-empty")
        for field in ("star_count", "coin_count"):
            value = getattr(self.consensus, field)
            if field in self.requested_fields:
                if value is None:
                    raise ValueError(f"consensus is missing requested field {field}")
                votes = sum(
                    sample.valid
                    and sample.readings is not None
                    and getattr(sample.readings, field) == value
                    for sample in self.samples
                )
                if votes < self.required:
                    raise ValueError(f"consensus for {field} lacks a quorum")
            elif value is not None:
                raise ValueError(f"unrequested field {field} must be null")
        return self


class FileSelectScene(BaseModel):
    """Pixel-only proof that an interactive fresh file is visible."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    select_file_text_visible: bool = Field(strict=True)
    file_panels_visible: bool = Field(strict=True)
    fresh_file_visible: bool = Field(strict=True)
    interactive_cursor_visible: bool = Field(strict=True)
    gameplay_hud_visible: bool = Field(strict=True)
    file_select: bool = Field(strict=True)
    visible_evidence: NonBlank

    @model_validator(mode="after")
    def grounded_positive(self) -> "FileSelectScene":
        grounded = (
            self.select_file_text_visible
            and self.file_panels_visible
            and self.fresh_file_visible
            and self.interactive_cursor_visible
            and not self.gameplay_hud_visible
        )
        if self.file_select and not grounded:
            raise ValueError("file_select requires the complete fresh-file UI")
        return self


class FileSelectGateEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["fresh_file_select"]
    accepted: bool = Field(strict=True)
    samples_planned: int = Field(gt=0, strict=True)
    samples_run: int = Field(gt=0, strict=True)
    required: int = Field(gt=0, strict=True)
    invalid_samples: int = Field(ge=0, strict=True)
    votes: tuple[FileSelectScene, ...]

    @model_validator(mode="after")
    def recorded_quorum(self) -> "FileSelectGateEvidence":
        if (
            self.samples_planned != VISUAL_GATE_SAMPLES
            or self.required != VISUAL_GATE_REQUIRED
            or self.samples_run > self.samples_planned
        ):
            raise ValueError("file-select gate has invalid sample bounds")
        if len(self.votes) + self.invalid_samples != self.samples_run:
            raise ValueError("file-select gate must account for every run sample")
        positives = sum(vote.file_select for vote in self.votes)
        if self.accepted != (positives >= self.required):
            raise ValueError("file-select gate accepted flag does not match its votes")
        return self


class InCourseGateEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["in_course"]
    accepted: bool = Field(strict=True)
    samples: int = Field(gt=0, strict=True)
    required: int = Field(gt=0, strict=True)
    invalid_samples: int = Field(ge=0, strict=True)
    votes: tuple[InCourseScene, ...]

    @model_validator(mode="after")
    def recorded_quorum(self) -> "InCourseGateEvidence":
        if self.samples != VISUAL_GATE_SAMPLES or self.required != VISUAL_GATE_REQUIRED:
            raise ValueError("in-course gate evidence must be a 2-of-3 quorum")
        if len(self.votes) + self.invalid_samples != self.samples:
            raise ValueError("in-course gate must account for every sample")
        positives = sum(vote.in_course for vote in self.votes)
        if self.accepted != (positives >= self.required):
            raise ValueError("in-course gate accepted flag does not match its votes")
        return self


HudVisualGate = Annotated[
    FileSelectGateEvidence | InCourseGateEvidence,
    Field(discriminator="kind"),
]


class HudFixtureFrame(BaseModel):
    """One immutable fixture frame and all evidence supporting its label."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    frame_id: NonBlank
    image: NonBlank
    image_sha256: str
    context: HudContext
    expected: HudReadings
    ocr: HudReadings | None
    auditor: HudAuditEvidence
    visual_gate: HudVisualGate
    episode_meta: EpisodeMeta
    frame_index: int = Field(ge=0, strict=True)
    t_game_ms: int = Field(ge=0, strict=True)
    segment_id: str | None
    segment_order: SegmentOrder | None

    @model_validator(mode="after")
    def evidence_matches_context(self) -> "HudFixtureFrame":
        _require_sha256(self.image_sha256, "image_sha256")
        if self.episode_meta.source != "director_seed" or "sm64" not in (
            self.episode_meta.adapter.lower()
        ):
            raise ValueError("fixture frames require self-generated SM64 provenance")
        if not self.visual_gate.accepted:
            raise ValueError("visual_gate must be accepted")
        if self.context == "file_select" and not isinstance(
            self.visual_gate, FileSelectGateEvidence
        ):
            raise ValueError("file-select frames require a fresh-file visual gate")
        if self.context != "file_select" and not isinstance(
            self.visual_gate, InCourseGateEvidence
        ):
            raise ValueError("gameplay frames require an in-course visual gate")
        if self.auditor.consensus != self.expected:
            raise ValueError("auditor consensus does not match expected readings")
        if self.context == "file_select":
            if self.expected != HudReadings(star_count=0, coin_count=None):
                raise ValueError("fresh file-select frames must bind star_count=0")
            if self.ocr is not None:
                raise ValueError("gameplay HUD OCR does not apply at file select")
            if self.episode_meta.save_slot_origin is not None:
                raise ValueError("file-select frames cannot claim an anchor origin")
            if self.segment_id is not None or self.segment_order is not None:
                raise ValueError("file-select frames cannot belong to babble segments")
        else:
            origin = self.episode_meta.save_slot_origin
            if origin is None:
                raise ValueError("gameplay frames require an earned anchor origin")
            _require_anchor_id(origin, "save_slot_origin")
            if self.ocr != self.expected:
                raise ValueError(
                    "gameplay labels require exact deterministic OCR agreement"
                )
            if self.expected.star_count is None or self.expected.coin_count is None:
                raise ValueError("gameplay frames require both HUD counters")
            if self.context == "course_entry":
                if self.expected != HudReadings(star_count=0, coin_count=0):
                    raise ValueError(
                        "fresh course-entry frames must bind zero HUD values"
                    )
                if self.segment_id is not None or self.segment_order is not None:
                    raise ValueError(
                        "course-entry frames cannot belong to babble segments"
                    )
            elif self.segment_id is None or self.segment_order is None:
                raise ValueError("babble frames require segment identity and order")
        return self


class HudDifferentialPair(BaseModel):
    """A same-segment structural relation used by the capability score."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    segment_id: NonBlank
    before_frame_id: NonBlank
    after_frame_id: NonBlank
    nondecreasing_fields: tuple[HudField, ...]

    @model_validator(mode="after")
    def fixed_relation(self) -> "HudDifferentialPair":
        if self.before_frame_id == self.after_frame_id:
            raise ValueError("differential endpoints must be distinct")
        if self.nondecreasing_fields != ("star_count", "coin_count"):
            raise ValueError("both HUD counters must be checked for nondecrease")
        return self


class HudFixtureManifest(BaseModel):
    """Closed schema for the complete 20-frame fixture."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: int = Field(strict=True)
    source: str
    capture_config: str
    capture_config_sha256: str
    frames: tuple[HudFixtureFrame, ...]
    differential_pairs: tuple[HudDifferentialPair, ...]

    @model_validator(mode="after")
    def closed_fixture(self) -> "HudFixtureManifest":
        if self.schema_version != FIXTURE_SCHEMA_VERSION:
            raise ValueError("unsupported HUD fixture schema_version")
        if self.source != FIXTURE_SOURCE:
            raise ValueError(
                "HUD fixture source is not self-generated zero-skill runtime"
            )
        _require_sha256(self.capture_config_sha256, "capture_config_sha256")
        if len(self.frames) != FIXTURE_CASES:
            raise ValueError(f"fixture requires exactly {FIXTURE_CASES} frames")
        counts = Counter(frame.context for frame in self.frames)
        if counts != {
            "file_select": FILE_SELECT_CASES,
            "course_entry": COURSE_ENTRY_CASES,
            "babble": BABBLE_PAIRS * 2,
        }:
            raise ValueError("fixture context distribution is not 4/4/12")
        frame_ids = [frame.frame_id for frame in self.frames]
        images = [frame.image for frame in self.frames]
        if len(set(frame_ids)) != len(frame_ids):
            raise ValueError("frame_id values must be unique")
        if len(set(images)) != len(images):
            raise ValueError("image paths must be unique")
        references = [
            (frame.episode_meta.episode_id, frame.frame_index) for frame in self.frames
        ]
        if len(set(references)) != len(references):
            raise ValueError("episode frame references must be unique")
        if any(
            frame.episode_meta.config_hash != self.capture_config_sha256
            for frame in self.frames
        ):
            raise ValueError("every EpisodeMeta must bind the capture config digest")
        if len(self.differential_pairs) != BABBLE_PAIRS:
            raise ValueError(f"fixture requires exactly {BABBLE_PAIRS} pairs")

        by_id = {frame.frame_id: frame for frame in self.frames}
        covered: list[str] = []
        segment_ids: set[str] = set()
        for pair in self.differential_pairs:
            if pair.segment_id in segment_ids:
                raise ValueError("segment_id values must be unique")
            segment_ids.add(pair.segment_id)
            try:
                before = by_id[pair.before_frame_id]
                after = by_id[pair.after_frame_id]
            except KeyError as error:
                raise ValueError(
                    "differential pair references an unknown frame"
                ) from error
            if before.context != "babble" or after.context != "babble":
                raise ValueError("differential pairs may reference only babble frames")
            if (
                before.segment_id != pair.segment_id
                or after.segment_id != pair.segment_id
                or before.segment_order != "before"
                or after.segment_order != "after"
                or before.episode_meta.episode_id != after.episode_meta.episode_id
            ):
                raise ValueError(
                    "differential endpoints must share one ordered segment"
                )
            for field in pair.nondecreasing_fields:
                before_value = getattr(before.expected, field)
                after_value = getattr(after.expected, field)
                if (
                    before_value is None
                    or after_value is None
                    or after_value < before_value
                ):
                    raise ValueError(f"{field} decreased within {pair.segment_id}")
            covered.extend((before.frame_id, after.frame_id))
        babble_ids = [
            frame.frame_id for frame in self.frames if frame.context == "babble"
        ]
        if sorted(covered) != sorted(babble_ids) or len(set(covered)) != len(covered):
            raise ValueError("every babble frame must belong to exactly one pair")
        return self


@dataclass(frozen=True, slots=True)
class LoadedHudFixture:
    manifest_path: Path
    manifest: HudFixtureManifest
    config_path: Path
    image_paths: Mapping[str, Path]


@dataclass(frozen=True, slots=True)
class GenerationLimits:
    """Independent hard bounds prevent a stalled model or scene from looping."""

    max_wall_seconds: int = DEFAULT_MAX_WALL_SECONDS
    menu_max_simulated_ms: int = DEFAULT_MENU_MAX_SIMULATED_MS
    menu_max_decisions: int = DEFAULT_MENU_MAX_DECISIONS
    frame_attempts: int = DEFAULT_FRAME_ATTEMPTS
    pair_attempts: int = DEFAULT_PAIR_ATTEMPTS

    def __post_init__(self) -> None:
        for name, value in (
            ("max_wall_seconds", self.max_wall_seconds),
            ("menu_max_simulated_ms", self.menu_max_simulated_ms),
            ("menu_max_decisions", self.menu_max_decisions),
            ("frame_attempts", self.frame_attempts),
            ("pair_attempts", self.pair_attempts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_wall_seconds > DEFAULT_MAX_WALL_SECONDS:
            raise ValueError("max_wall_seconds cannot exceed the 10-minute DoD")
        if self.menu_max_simulated_ms > DEFAULT_MENU_MAX_SIMULATED_MS:
            raise ValueError("menu simulated-time limit cannot exceed acceptance")
        if self.menu_max_decisions > DEFAULT_MENU_MAX_DECISIONS:
            raise ValueError("menu decision limit cannot exceed acceptance")
        if self.frame_attempts > DEFAULT_FRAME_ATTEMPTS:
            raise ValueError("frame_attempts cannot exceed the bounded default")
        if self.pair_attempts > DEFAULT_PAIR_ATTEMPTS:
            raise ValueError("pair_attempts cannot exceed the bounded default")


class FixtureCultureClient(StructuredCultureClient, Protocol):
    @property
    def spec(self) -> CultureModelSpec: ...


class HudOcr(Protocol):
    """Injectable deterministic pixel reader used by the generator."""

    @property
    def identity(self) -> str: ...

    def read(self, frame: np.ndarray) -> DeterministicHudReadout: ...


class FixtureDevice(DurableAnchorDevice, Protocol):
    def caps(self) -> Mapping[str, object]: ...

    def reset(self, tier: object, slot: str | None = None) -> None: ...


class FleetLike(Protocol):
    @property
    def devices(self) -> tuple[FixtureDevice, ...]: ...


FleetContextFactory = Callable[[Path], AbstractContextManager[FleetLike]]


class FixtureBootReplayer(Protocol):
    """Certified boot authority injected by the owning runtime."""

    @property
    def record(self) -> object: ...

    def replay(self, device: object) -> object: ...


@dataclass(frozen=True, slots=True)
class _BootCheckpoint:
    observation_index: int
    state_path: Path
    observation: Observation


class _BootCheckpointDevice:
    """Transparent boot target that snapshots only declarative menu states."""

    def __init__(
        self,
        device: FixtureDevice,
        root: Path,
        observation_indices: frozenset[int],
    ) -> None:
        self._device = device
        self._root = root
        self._indices = observation_indices
        self._read_index = 0
        self.checkpoints: list[_BootCheckpoint] = []

    def caps(self) -> Mapping[str, object]:
        return self._device.caps()

    def reset(self, tier: object, slot: str | None = None) -> None:
        self._device.reset(tier, slot)

    def write(self, action: Action) -> None:
        self._device.write(action)

    def read(self) -> Observation:
        observation = self._device.read()
        index = self._read_index
        self._read_index += 1
        if index in self._indices:
            state_path = self._root / f"menu-observation-{index:03d}.state"
            self._device.save_anchor(state_path)
            if not state_path.is_file():
                raise HudFixtureError(
                    "boot checkpoint device did not publish its opaque state"
                )
            self.checkpoints.append(
                _BootCheckpoint(
                    observation_index=index,
                    state_path=state_path,
                    observation=_owned_observation(observation),
                )
            )
        return observation


@dataclass(frozen=True, slots=True)
class _CapturedFrame:
    frame_id: str
    pixels: np.ndarray
    context: HudContext
    expected: HudReadings
    ocr: HudReadings | None
    auditor: HudAuditEvidence
    visual_gate: HudVisualGate
    episode_key: str
    frame_index: int
    t_game_ms: int
    segment_id: str | None = None
    segment_order: SegmentOrder | None = None


@dataclass(frozen=True, slots=True)
class _Deadline:
    started: float
    seconds: int
    clock: Callable[[], float]
    cancelled: Callable[[], bool] = lambda: False

    def _elapsed(self) -> float:
        elapsed = self.clock() - self.started
        if not math.isfinite(elapsed) or elapsed < 0:
            raise HudFixtureError("fixture clock returned an invalid elapsed time")
        return elapsed

    def check(self, activity: str) -> None:
        if self.cancelled():
            raise HudFixtureError(f"fixture cancelled during {activity}")
        elapsed = self._elapsed()
        if elapsed > self.seconds:
            raise HudFixtureError(
                f"fixture exceeded {self.seconds}s wall limit during {activity}"
            )

    def remaining(self, activity: str) -> float:
        if self.cancelled():
            raise HudFixtureError(f"fixture cancelled during {activity}")
        elapsed = self._elapsed()
        remaining = self.seconds - elapsed
        if remaining <= 0.0:
            raise HudFixtureError(
                f"fixture exhausted its {self.seconds}s wall limit during {activity}"
            )
        return remaining


@dataclass(frozen=True, slots=True)
class _DeadlineCultureClient:
    """Apply the generator deadline to every Menu Pilot model decision."""

    client: FixtureCultureClient
    deadline: _Deadline

    @property
    def spec(self) -> CultureModelSpec:
        return self.client.spec

    def complete_model(
        self,
        images: Sequence[ImageInput],
        prompt: str,
        response_model: type[ResponseModelT],
        *,
        max_tokens: int | None = None,
    ) -> ResponseModelT:
        activity = "culture model decision"
        remaining = self.deadline.remaining(activity)
        budgeted_completion = getattr(
            self.client,
            "complete_model_with_budget",
            None,
        )
        if callable(budgeted_completion):
            result = budgeted_completion(
                images,
                prompt,
                response_model,
                time_budget_seconds=remaining,
                max_tokens=max_tokens,
            )
        else:
            result = self.client.complete_model(
                images,
                prompt,
                response_model,
                max_tokens=max_tokens,
            )
        self.deadline.check(activity)
        return result


_FILE_SELECT_PROMPT = (
    "Use only this current Super Mario 64 framebuffer. Set file_select true only "
    "for the interactive SELECT FILE screen: the SELECT FILE heading, four file "
    "panels, a visible hand/cursor, and at least one fresh panel marked NEW are "
    "all visible. A title screen, intro, transition, gameplay, or a screen without "
    "an interactive cursor is false. NEW is visible proof that this file has zero "
    "stars. Describe the visible UI in visible_evidence."
)


def _require_sha256(value: str, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256")


def _require_anchor_id(value: str, name: str) -> None:
    digest = value.removeprefix(_ANCHOR_ID_PREFIX) if isinstance(value, str) else ""
    if (
        not isinstance(value, str)
        or not value.startswith(_ANCHOR_ID_PREFIX)
        or len(digest) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError(f"{name} must be a content-addressed anchor_id")


def _canonical_json(value: object) -> bytes:
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise HudFixtureError(
            f"fixture metadata is not canonical JSON: {error}"
        ) from error
    return (encoded + "\n").encode("utf-8")


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise HudFixtureError(
            f"cannot hash fixture artifact {path}: {error}"
        ) from error


def _positive_speed(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError("speed_x must be a finite positive number")
    return float(value)


def _owned_high_frame(observation: Observation) -> np.ndarray:
    if not isinstance(observation, Observation):
        raise HudFixtureError("device returned a non-canonical observation")
    if observation.frame_hi_u8 is None:
        raise HudFixtureError("fixture capture requires a high-resolution keyframe")
    pixels = np.array(observation.frame_hi_u8, dtype=np.uint8, copy=True, order="C")
    if pixels.shape != _CANONICAL_HIGH_SHAPE:
        raise HudFixtureError(f"unexpected high-resolution shape {pixels.shape!r}")
    if int(np.ptp(pixels)) <= 1:
        raise HudFixtureError("captured frame is visually degenerate")
    pixels.setflags(write=False)
    return pixels


def _owned_observation(observation: Observation) -> Observation:
    if type(observation) is not Observation:
        raise HudFixtureError("device returned a non-canonical observation")

    def owned(value: np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        snapshot = np.array(value, copy=True, order="C")
        snapshot.setflags(write=False)
        return snapshot

    return Observation(
        frame_u8=owned(observation.frame_u8),
        frame_hi_u8=owned(observation.frame_hi_u8),
        audio_i16=owned(observation.audio_i16),
        t_game_ms=observation.t_game_ms,
    )


def _boot_menu_observation_indices(
    replayer: FixtureBootReplayer,
) -> frozenset[int]:
    replay = getattr(replayer, "replay", None)
    record = getattr(replayer, "record", None)
    steps = getattr(record, "steps", None)
    if not callable(replay) or not isinstance(steps, Sequence):
        raise TypeError("boot_replayer must expose replay(device) and record.steps")
    action_index = 0
    menu_indices = {0}
    saw_intro = False
    for step in steps:
        phase = getattr(step, "phase", None)
        repeat = getattr(step, "repeat", None)
        if phase not in {"menu", "intro"}:
            raise HudFixtureError("boot replayer contains an invalid phase")
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat <= 0:
            raise HudFixtureError("boot replayer contains an invalid repeat count")
        if phase == "intro":
            saw_intro = True
        elif saw_intro:
            raise HudFixtureError("boot replayer returns from intro to menu")
        for _ in range(repeat):
            action_index += 1
            if phase == "menu":
                menu_indices.add(action_index)
    if len(menu_indices) == 1:
        raise HudFixtureError("certified boot has no declarative menu actions")
    return frozenset(menu_indices)


def _boot_capture_identity(replayer: FixtureBootReplayer) -> dict[str, object]:
    record = getattr(replayer, "record", None)
    certification = getattr(record, "certification", None)
    executable_sha256 = getattr(certification, "executable_sha256", None)
    device_manifest_sha256 = getattr(certification, "device_manifest_sha256", None)
    status = getattr(certification, "status", None)
    for name, value in (
        ("executable_sha256", executable_sha256),
        ("device_manifest_sha256", device_manifest_sha256),
    ):
        if (
            not isinstance(value, str)
            or len(value) != _SHA256_LENGTH
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise HudFixtureError(f"certified boot has an invalid {name}")
    if status != "certified":
        raise HudFixtureError("HUD measurement requires a certified boot record")
    return {
        "status": status,
        "executable_sha256": executable_sha256,
        "device_manifest_sha256": device_manifest_sha256,
        "menu_observation_indices": sorted(_boot_menu_observation_indices(replayer)),
    }


def _neutral(ticks: int) -> Action:
    return Action(stick=(0.0, 0.0), buttons=0, chunk_len=ticks)


def _fresh_high_observation(device: FixtureDevice, *, ticks: int) -> Observation:
    device.write(_neutral(ticks))
    observation = device.read()
    if observation.frame_hi_u8 is None:
        device.write(_neutral(SM64_NATIVE_HZ))
        observation = device.read()
    _owned_high_frame(observation)
    return observation


def _file_select_gate(
    client: StructuredCultureClient,
    observation: Observation,
    deadline: _Deadline,
) -> FileSelectGateEvidence:
    frame = _owned_high_frame(observation)
    votes: list[FileSelectScene] = []
    invalid = 0
    positives = 0
    for sample in range(VISUAL_GATE_SAMPLES):
        deadline.check("file-select visual gate")
        try:
            vote = client.complete_model(
                (frame,),
                _FILE_SELECT_PROMPT,
                FileSelectScene,
                max_tokens=192,
            )
        except CultureOutputError:
            invalid += 1
        else:
            votes.append(vote)
            positives += int(vote.file_select)
        deadline.check("file-select visual gate")
        remaining = VISUAL_GATE_SAMPLES - sample - 1
        if (
            positives >= VISUAL_GATE_REQUIRED
            or positives + remaining < VISUAL_GATE_REQUIRED
        ):
            break
    accepted = positives >= VISUAL_GATE_REQUIRED
    # Account for samples skipped after a conclusive result without pretending
    # they were model judgments.
    return FileSelectGateEvidence(
        kind="fresh_file_select",
        accepted=accepted,
        samples_planned=VISUAL_GATE_SAMPLES,
        samples_run=len(votes) + invalid,
        required=VISUAL_GATE_REQUIRED,
        invalid_samples=invalid,
        votes=tuple(votes),
    )


def _restore_file_select_from_certified_boot(
    client: FixtureCultureClient,
    device: FixtureDevice,
    replayer: FixtureBootReplayer,
    checkpoint_root: Path,
    deadline: _Deadline,
) -> Path:
    """Replay I6 boot, then restore a pixel-proven menu checkpoint it reached."""

    indices = _boot_menu_observation_indices(replayer)
    checkpoint_root.mkdir()
    checkpoint_device = _BootCheckpointDevice(device, checkpoint_root, indices)
    deadline.check("certified declarative boot replay")
    replayer.replay(checkpoint_device)
    deadline.check("certified declarative boot replay")
    if not checkpoint_device.checkpoints:
        raise HudFixtureError("certified boot emitted no menu checkpoints")

    # File select is expected near the menu/intro boundary, but the choice is
    # still authorized solely by pixels. No action index carries a scene label.
    for checkpoint in reversed(checkpoint_device.checkpoints):
        deadline.check("certified boot file-select checkpoint search")
        gate = _file_select_gate(client, checkpoint.observation, deadline)
        if not gate.accepted:
            continue
        device.restore_anchor(checkpoint.state_path)
        restored = device.read()
        if restored.frame_hi_u8 is None:
            restored = _fresh_high_observation(device, ticks=1)
        restored_gate = _file_select_gate(client, restored, deadline)
        if restored_gate.accepted:
            return checkpoint.state_path
    raise HudFixtureError(
        "certified declarative boot trajectory contained no pixel-proven "
        "file-select checkpoint"
    )


def _audit_prompt(fields: tuple[HudField, ...], *, file_select: bool) -> str:
    if file_select:
        frame_context = (
            "The single image is the interactive SM64 SELECT FILE screen. Read the "
            "star total for a visibly fresh panel. A panel marked NEW has exactly "
            "zero stars. Do not infer coin_count and return no unrequested keys."
        )
    else:
        crop_order = tuple(
            field for field in ("coin_count", "star_count") if field in fields
        )
        frame_context = (
            "The first image is one current SM64 gameplay framebuffer. Remaining "
            "images are pixel-only close-ups from that exact frame in order "
            f"{json.dumps(crop_order, separators=(',', ':'))}. coin_count is the "
            "orange numeral after the coin icon and gray multiplication sign near "
            "the top middle. star_count is the orange numeral after the star icon "
            "near the top right. Do not read lives or the camera icon."
        )
    return render_prompt(
        PromptName.HUD_READING,
        requested_fields=json.dumps(fields, separators=(",", ":")),
        frame_context=frame_context,
    )


def _sample_readings(
    reply: HudAuditReply,
    requested: tuple[HudField, ...],
) -> HudReadings | None:
    supported = {"star_count", "coin_count"}
    if not set(reply.readings).issubset(supported) or not set(requested).issubset(
        reply.readings
    ):
        return None
    if any(reply.readings[field] is None for field in requested):
        return None
    if any(
        value is not None
        for field, value in reply.readings.items()
        if field not in requested
    ):
        return None
    if any(field in reply.uncertain for field in requested):
        return None
    return HudReadings(
        star_count=reply.readings.get("star_count"),
        coin_count=reply.readings.get("coin_count"),
    )


def _audit_frame(
    client: FixtureCultureClient,
    pixels: np.ndarray,
    requested: tuple[HudField, ...],
    *,
    file_select: bool,
    deadline: _Deadline,
) -> HudAuditEvidence:
    images = (pixels,) if file_select else sm64_hud_evidence(pixels, list(requested))
    prompt = _audit_prompt(requested, file_select=file_select)
    samples: list[HudAuditSample] = []
    for _sample in range(AUDIT_SAMPLES):
        deadline.check("HUD Auditor sample")
        try:
            reply = client.complete_model(images, prompt, HudAuditReply, max_tokens=192)
        except CultureOutputError:
            samples.append(
                HudAuditSample(
                    valid=False,
                    readings=None,
                    evidence=(),
                    uncertain=("malformed_output",),
                )
            )
        else:
            readings = _sample_readings(reply, requested)
            samples.append(
                HudAuditSample(
                    valid=readings is not None,
                    readings=readings,
                    evidence=tuple(reply.evidence),
                    uncertain=tuple(reply.uncertain),
                )
            )
        deadline.check("HUD Auditor sample")

    consensus_values: dict[str, int | None] = {
        "star_count": None,
        "coin_count": None,
    }
    for field in requested:
        votes = Counter(
            getattr(sample.readings, field)
            for sample in samples
            if sample.valid and sample.readings is not None
        )
        if not votes:
            raise HudFixtureError(f"HUD Auditor produced no valid {field} reading")
        value, count = votes.most_common(1)[0]
        if value is None or count < AUDIT_REQUIRED:
            raise HudFixtureError(f"HUD Auditor lacked a quorum for {field}")
        consensus_values[field] = value

    spec = client.spec
    return HudAuditEvidence(
        authority=(
            f"{spec.model_id}@{spec.revision}:"
            f"sample-quorum-{AUDIT_REQUIRED}-of-{AUDIT_SAMPLES}"
        ),
        requested_fields=requested,
        required=AUDIT_REQUIRED,
        samples=tuple(samples),
        consensus=HudReadings(**consensus_values),
    )


def _ocr_read(ocr: HudOcr, pixels: np.ndarray) -> HudReadings:
    result = ocr.read(pixels)
    if result.star_count is None or result.coin_count is None:
        missing = [
            name
            for name, value in (
                ("star_count", result.star_count),
                ("coin_count", result.coin_count),
            )
            if value is None
        ]
        raise HudFixtureError(f"deterministic OCR could not read {', '.join(missing)}")
    return HudReadings(
        star_count=result.star_count.count,
        coin_count=result.coin_count.count,
    )


def _gameplay_evidence(
    client: FixtureCultureClient,
    ocr: HudOcr,
    observation: Observation,
    *,
    expected: HudReadings | None,
    deadline: _Deadline,
) -> tuple[np.ndarray, HudReadings, HudAuditEvidence, InCourseGateEvidence]:
    deadline.check("in-course scene gate")
    gate = verify_in_course_scene(
        client,
        observation,
        samples=VISUAL_GATE_SAMPLES,
        required=VISUAL_GATE_REQUIRED,
    )
    deadline.check("in-course scene gate")
    if not gate.accepted:
        raise HudFixtureError("gameplay frame failed the in-course scene gate")
    pixels = _owned_high_frame(observation)
    ocr_readings = _ocr_read(ocr, pixels)
    audit = _audit_frame(
        client,
        pixels,
        ("star_count", "coin_count"),
        file_select=False,
        deadline=deadline,
    )
    selected = audit.consensus if expected is None else expected
    if ocr_readings != selected or audit.consensus != selected:
        raise HudFixtureError(
            "deterministic OCR, Auditor quorum, and structural label disagree"
        )
    return (
        pixels,
        selected,
        audit,
        InCourseGateEvidence(
            kind="in_course",
            accepted=gate.accepted,
            samples=gate.samples,
            required=gate.required,
            invalid_samples=gate.invalid_samples,
            votes=gate.votes,
        ),
    )


def _capture_file_select(
    client: FixtureCultureClient,
    device: FixtureDevice,
    checkpoint: Path,
    limits: GenerationLimits,
    deadline: _Deadline,
    used_pixel_digests: set[str],
) -> list[_CapturedFrame]:
    device.restore_anchor(checkpoint)
    deadline.check("certified boot file-select restore")

    captures: list[_CapturedFrame] = []
    expected = HudReadings(star_count=0, coin_count=None)
    for index in range(FILE_SELECT_CASES):
        errors: list[str] = []
        for attempt in range(1, limits.frame_attempts + 1):
            deadline.check("file-select capture")
            observation = _fresh_high_observation(
                device,
                ticks=index * limits.frame_attempts + attempt,
            )
            pixels = _owned_high_frame(observation)
            digest = _digest_bytes(pixels.tobytes())
            if digest in used_pixel_digests:
                errors.append(f"attempt {attempt}: duplicate pixels")
                continue
            gate = _file_select_gate(client, observation, deadline)
            if not gate.accepted:
                errors.append(f"attempt {attempt}: file-select gate rejected")
                continue
            try:
                audit = _audit_frame(
                    client,
                    pixels,
                    ("star_count",),
                    file_select=True,
                    deadline=deadline,
                )
            except HudFixtureError as error:
                errors.append(f"attempt {attempt}: {error}")
                continue
            if audit.consensus != expected:
                errors.append(f"attempt {attempt}: fresh-file audit was not zero")
                continue
            used_pixel_digests.add(digest)
            captures.append(
                _CapturedFrame(
                    frame_id=f"file-select-{index:02d}",
                    pixels=pixels,
                    context="file_select",
                    expected=expected,
                    ocr=None,
                    auditor=audit,
                    visual_gate=gate,
                    episode_key="file-select",
                    frame_index=index,
                    t_game_ms=observation.t_game_ms,
                )
            )
            break
        else:
            raise HudFixtureError(
                f"file-select frame {index} failed after bounded attempts: "
                + "; ".join(errors)
            )
    return captures


def _restore_anchor_observation(
    device: FixtureDevice,
    anchor: LoadedSceneAnchor,
    *,
    ticks: int,
) -> Observation:
    device.restore_anchor(anchor.state_path)
    return _fresh_high_observation(device, ticks=ticks)


def _capture_course_entry(
    client: FixtureCultureClient,
    ocr: HudOcr,
    device: FixtureDevice,
    anchor: LoadedSceneAnchor,
    limits: GenerationLimits,
    deadline: _Deadline,
    used_pixel_digests: set[str],
) -> list[_CapturedFrame]:
    expected = HudReadings(star_count=0, coin_count=0)
    captures: list[_CapturedFrame] = []
    for index in range(COURSE_ENTRY_CASES):
        errors: list[str] = []
        for attempt in range(1, limits.frame_attempts + 1):
            deadline.check("fresh course-entry capture")
            observation = _restore_anchor_observation(
                device,
                anchor,
                ticks=index * limits.frame_attempts + attempt,
            )
            try:
                pixels, readings, audit, gate = _gameplay_evidence(
                    client,
                    ocr,
                    observation,
                    expected=expected,
                    deadline=deadline,
                )
            except HudFixtureError as error:
                errors.append(f"attempt {attempt}: {error}")
                continue
            digest = _digest_bytes(pixels.tobytes())
            if digest in used_pixel_digests:
                errors.append(f"attempt {attempt}: duplicate pixels")
                continue
            used_pixel_digests.add(digest)
            captures.append(
                _CapturedFrame(
                    frame_id=f"course-entry-{index:02d}",
                    pixels=pixels,
                    context="course_entry",
                    expected=readings,
                    ocr=readings,
                    auditor=audit,
                    visual_gate=gate,
                    episode_key="course-entry",
                    frame_index=index,
                    t_game_ms=observation.t_game_ms,
                )
            )
            break
        else:
            raise HudFixtureError(
                f"course-entry frame {index} failed after bounded attempts: "
                + "; ".join(errors)
            )
    return captures


_BABBLE_STICKS = (
    (0.0, 0.0),
    (0.0, 0.65),
    (0.0, -0.65),
    (0.65, 0.0),
    (-0.65, 0.0),
    (0.45, 0.45),
    (-0.45, 0.45),
)
_BABBLE_BUTTONS = (0, SM64_CONTROLLER.buttons["A"], SM64_CONTROLLER.buttons["B"])


def _babble_actions(seed: int, segment: int, attempt: int) -> tuple[Action, ...]:
    rng = random.Random(f"wp04c:{seed}:{segment}:{attempt}")
    actions = [
        Action(
            stick=rng.choice(_BABBLE_STICKS),
            buttons=rng.choice(_BABBLE_BUTTONS),
            chunk_len=rng.randint(6, 15),
        )
        for _ in range(4)
    ]
    actions.append(_neutral(rng.randint(2, 6)))
    return tuple(actions)


def _capture_babble_pairs(
    client: FixtureCultureClient,
    ocr: HudOcr,
    device: FixtureDevice,
    anchor: LoadedSceneAnchor,
    limits: GenerationLimits,
    deadline: _Deadline,
    used_pixel_digests: set[str],
    *,
    seed: int,
) -> list[_CapturedFrame]:
    captures: list[_CapturedFrame] = []
    for segment in range(BABBLE_PAIRS):
        segment_id = f"babble-{segment:02d}"
        errors: list[str] = []
        for attempt in range(1, limits.pair_attempts + 1):
            deadline.check(f"{segment_id} capture")
            before_observation = _restore_anchor_observation(
                device,
                anchor,
                ticks=(
                    COURSE_ENTRY_CASES * limits.frame_attempts
                    + segment * limits.pair_attempts
                    + attempt
                ),
            )
            try:
                before = _gameplay_evidence(
                    client,
                    ocr,
                    before_observation,
                    expected=None,
                    deadline=deadline,
                )
            except HudFixtureError as error:
                errors.append(f"attempt {attempt} before: {error}")
                continue
            before_digest = _digest_bytes(before[0].tobytes())
            if before_digest in used_pixel_digests:
                errors.append(f"attempt {attempt}: duplicate before pixels")
                continue
            for action in _babble_actions(seed, segment, attempt):
                device.write(action)
            after_observation = device.read()
            if after_observation.frame_hi_u8 is None:
                after_observation = _fresh_high_observation(device, ticks=1)
            try:
                after = _gameplay_evidence(
                    client,
                    ocr,
                    after_observation,
                    expected=None,
                    deadline=deadline,
                )
            except HudFixtureError as error:
                errors.append(f"attempt {attempt} after: {error}")
                continue

            before_pixels, before_readings, before_audit, before_gate = before
            after_pixels, after_readings, after_audit, after_gate = after
            before_star = before_readings.star_count
            before_coin = before_readings.coin_count
            after_star = after_readings.star_count
            after_coin = after_readings.coin_count
            if None in (before_star, before_coin, after_star, after_coin):
                raise HudFixtureError("gameplay evidence omitted a required counter")
            if after_star < before_star or after_coin < before_coin:
                errors.append(f"attempt {attempt}: HUD counter decreased")
                continue
            after_digest = _digest_bytes(after_pixels.tobytes())
            if (
                before_digest == after_digest
                or before_digest in used_pixel_digests
                or after_digest in used_pixel_digests
            ):
                errors.append(f"attempt {attempt}: duplicate endpoint pixels")
                continue
            used_pixel_digests.update((before_digest, after_digest))
            captures.extend(
                (
                    _CapturedFrame(
                        frame_id=f"{segment_id}-before",
                        pixels=before_pixels,
                        context="babble",
                        expected=before_readings,
                        ocr=before_readings,
                        auditor=before_audit,
                        visual_gate=before_gate,
                        episode_key=segment_id,
                        frame_index=0,
                        t_game_ms=before_observation.t_game_ms,
                        segment_id=segment_id,
                        segment_order="before",
                    ),
                    _CapturedFrame(
                        frame_id=f"{segment_id}-after",
                        pixels=after_pixels,
                        context="babble",
                        expected=after_readings,
                        ocr=after_readings,
                        auditor=after_audit,
                        visual_gate=after_gate,
                        episode_key=segment_id,
                        frame_index=1,
                        t_game_ms=after_observation.t_game_ms,
                        segment_id=segment_id,
                        segment_order="after",
                    ),
                )
            )
            break
        else:
            raise HudFixtureError(
                f"{segment_id} failed after bounded attempts: " + "; ".join(errors)
            )
    return captures


def _capture_config(
    client: FixtureCultureClient,
    anchor: LoadedSceneAnchor,
    boot_replayer: FixtureBootReplayer,
    *,
    run_id: str,
    speed_x: float,
    limits: GenerationLimits,
    babble_seed: int,
    caps: Mapping[str, object],
) -> dict[str, object]:
    spec = client.spec
    return {
        "schema_version": 1,
        "generator": "autodidact.culture.hud_fixture",
        "run_id": run_id,
        "source": FIXTURE_SOURCE,
        "workflow": {
            "boot_scope": "certified_declarative_record_to_playable",
            "file_select_access": "restored_verified_boot_trajectory_checkpoint",
            "course_access": "durable_anchor_restore",
            "gameplay_actions": "bounded_seeded_babble",
            "routes": False,
        },
        "boot": _boot_capture_identity(boot_replayer),
        "anchor": {
            "anchor_id": anchor.manifest.anchor_id,
            "manifest_sha256": anchor.manifest_sha256,
            "state_sha256": anchor.manifest.state_sha256,
            "context": anchor.manifest.context,
        },
        "model": {
            "model_id": spec.model_id,
            "revision": spec.revision,
            "model_file": spec.model_file,
            "projector_file": spec.projector_file,
            "temperature": 0,
        },
        "verification": {
            "ocr": OCR_IDENTITY,
            "auditor": f"sample-quorum-{AUDIT_REQUIRED}-of-{AUDIT_SAMPLES}",
            "visual_gate": (
                f"sample-quorum-{VISUAL_GATE_REQUIRED}-of-{VISUAL_GATE_SAMPLES}"
            ),
            "differential": "same-segment-star-and-coin-nondecrease",
        },
        "adapter": {
            "name": str(caps.get("adapter", "sm64")),
            "speed_x": speed_x,
            "save_states": bool(caps.get("save_states", False)),
            "frame_hi_u8_shape": list(caps.get("frame_hi_u8_shape", ())),
            "keyframe_interval_ms": int(caps.get("keyframe_interval_ms", 1)),
        },
        "limits": {
            "max_wall_seconds": limits.max_wall_seconds,
            "menu_max_simulated_ms": limits.menu_max_simulated_ms,
            "menu_max_decisions": limits.menu_max_decisions,
            "frame_attempts": limits.frame_attempts,
            "pair_attempts": limits.pair_attempts,
        },
        "fixture": {
            "frames": FIXTURE_CASES,
            "file_select_frames": FILE_SELECT_CASES,
            "course_entry_frames": COURSE_ENTRY_CASES,
            "babble_pairs": BABBLE_PAIRS,
            "babble_seed": babble_seed,
        },
    }


def _publish_fixture(
    staging: Path,
    captures: Sequence[_CapturedFrame],
    config_bytes: bytes,
    *,
    run_id: str,
    speed_x: float,
    anchor_id: str,
) -> None:
    if len(captures) != FIXTURE_CASES:
        raise HudFixtureError(
            f"generator produced {len(captures)} frames, expected {FIXTURE_CASES}"
        )
    frames_root = staging / FRAME_DIRECTORY
    frames_root.mkdir()
    config_path = staging / CAPTURE_CONFIG_NAME
    config_path.write_bytes(config_bytes)
    config_sha256 = _digest_bytes(config_bytes)
    frames: list[HudFixtureFrame] = []
    for capture in captures:
        relative = f"{FRAME_DIRECTORY}/{capture.frame_id}.png"
        path = staging / Path(relative)
        with Image.fromarray(capture.pixels) as image:
            image.save(path, format="PNG", optimize=False)
        save_origin = None if capture.context == "file_select" else anchor_id
        episode = EpisodeMeta(
            episode_id=f"hud-{run_id}-{capture.episode_key}",
            source="director_seed",
            config_hash=config_sha256,
            adapter="sm64-native",
            speed_x=speed_x,
            save_slot_origin=save_origin,
        )
        frames.append(
            HudFixtureFrame(
                frame_id=capture.frame_id,
                image=relative,
                image_sha256=_digest_file(path),
                context=capture.context,
                expected=capture.expected,
                ocr=capture.ocr,
                auditor=capture.auditor,
                visual_gate=capture.visual_gate,
                episode_meta=episode,
                frame_index=capture.frame_index,
                t_game_ms=capture.t_game_ms,
                segment_id=capture.segment_id,
                segment_order=capture.segment_order,
            )
        )
    pairs = tuple(
        HudDifferentialPair(
            segment_id=f"babble-{index:02d}",
            before_frame_id=f"babble-{index:02d}-before",
            after_frame_id=f"babble-{index:02d}-after",
            nondecreasing_fields=("star_count", "coin_count"),
        )
        for index in range(BABBLE_PAIRS)
    )
    manifest = HudFixtureManifest(
        schema_version=FIXTURE_SCHEMA_VERSION,
        source=FIXTURE_SOURCE,
        capture_config=CAPTURE_CONFIG_NAME,
        capture_config_sha256=config_sha256,
        frames=tuple(frames),
        differential_pairs=pairs,
    )
    (staging / MANIFEST_NAME).write_bytes(
        _canonical_json(manifest.model_dump(mode="json"))
    )


def _resolve_member(root: Path, relative: str, *, label: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise HudFixtureError(f"fixture {label} path is blank")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise HudFixtureError(f"fixture {label} escapes or is missing")
    return candidate


def load_hud_fixture(manifest_path: str | Path) -> LoadedHudFixture:
    """Load a published fixture and revalidate every byte and pixel relation."""

    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = HudFixtureManifest.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except Exception as error:
        raise HudFixtureError(
            f"cannot load HUD fixture manifest {path}: {error}"
        ) from error
    root = path.parent
    config_path = _resolve_member(root, manifest.capture_config, label="capture config")
    if _digest_file(config_path) != manifest.capture_config_sha256:
        raise HudFixtureError("fixture capture-config digest does not match")

    images: dict[str, Path] = {}
    pixel_digests: set[str] = set()
    for frame in manifest.frames:
        image_path = _resolve_member(root, frame.image, label=f"image {frame.frame_id}")
        if _digest_file(image_path) != frame.image_sha256:
            raise HudFixtureError(
                f"fixture image digest does not match: {frame.frame_id}"
            )
        try:
            with Image.open(image_path) as image:
                if image.mode != "RGB" or image.size != (640, 360):
                    raise HudFixtureError(
                        f"fixture image {frame.frame_id} is not canonical RGB 640x360"
                    )
                pixels = np.array(image, dtype=np.uint8, copy=True)
        except (OSError, ValueError) as error:
            raise HudFixtureError(
                f"cannot decode fixture image {frame.frame_id}: {error}"
            ) from error
        if int(np.ptp(pixels)) <= 1:
            raise HudFixtureError(f"fixture image {frame.frame_id} is degenerate")
        pixel_digest = _digest_bytes(pixels.tobytes())
        if pixel_digest in pixel_digests:
            raise HudFixtureError("fixture contains duplicate canonical pixels")
        pixel_digests.add(pixel_digest)
        images[frame.frame_id] = image_path
    return LoadedHudFixture(path, manifest, config_path, images)


def _default_destination() -> Path:
    configured = os.environ.get(ARTIFACT_DIR_ENV)
    root = (
        Path(configured).expanduser()
        if configured
        else Path.home() / "autodidact-culture-artifacts"
    )
    return root / f"hud-fixture-{uuid4().hex}"


def _default_anchor() -> Path:
    configured = os.environ.get(ANCHOR_ENV)
    if not configured:
        raise HudFixtureError(f"--anchor is required unless {ANCHOR_ENV} is set")
    return Path(configured).expanduser()


def _default_boot_replayer(client: FixtureCultureClient) -> FixtureBootReplayer:
    # Local imports keep the culture boundary free of an import-time dependency
    # on orchestration while preserving a safe standalone CLI.
    from autodidact.orchestrator.boot import BootRecordReplayer, load_boot_record

    from .boot_terminal import Sm64BootTerminalVerifier

    return BootRecordReplayer(
        load_boot_record(DEFAULT_BOOT_RECORD),
        Sm64BootTerminalVerifier(client),
        # The checked-in trajectory was certified with the native device at
        # 4x.  Fixture collection may run gameplay at 1x, but its boot still
        # needs to satisfy the certification's independent 60-second bound.
        pacing_speed_x=4.0,
    )


def generate_hud_fixture(
    output_dir: str | Path | None = None,
    *,
    anchor_manifest: str | Path | None = None,
    speed_x: float = DEFAULT_SPEED_X,
    limits: GenerationLimits = GenerationLimits(),
    babble_seed: int = DEFAULT_BABBLE_SEED,
    client: FixtureCultureClient | None = None,
    ocr: HudOcr | None = None,
    fleet_factory: FleetContextFactory | None = None,
    boot_replayer: FixtureBootReplayer | None = None,
    clock: Callable[[], float] = time.monotonic,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Generate and atomically publish the bounded 20-frame zero-skill fixture."""

    selected_speed = _positive_speed(speed_x)
    if not isinstance(limits, GenerationLimits):
        raise TypeError("limits must be GenerationLimits")
    if isinstance(babble_seed, bool) or not isinstance(babble_seed, int):
        raise TypeError("babble_seed must be an integer")
    if not callable(clock):
        raise TypeError("clock must be callable")
    selected_cancelled = (lambda: False) if cancelled is None else cancelled
    if not callable(selected_cancelled):
        raise TypeError("cancelled must be callable")
    deadline = _Deadline(
        clock(),
        limits.max_wall_seconds,
        clock,
        selected_cancelled,
    )
    deadline.check("generator startup")
    anchor = load_scene_anchor(
        _default_anchor() if anchor_manifest is None else anchor_manifest
    )
    deadline.check("anchor loading")

    destination = (
        _default_destination() if output_dir is None else Path(output_dir).expanduser()
    ).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise HudFixtureError(f"output directory already exists: {destination}")

    selected_client = CultureClient() if client is None else client
    selected_ocr = Sm64HudOcr() if ocr is None else ocr
    if not callable(getattr(selected_ocr, "read", None)):
        raise TypeError("ocr must expose a callable read(frame) method")
    if getattr(selected_ocr, "identity", None) != OCR_IDENTITY:
        raise ValueError(f"ocr identity must be {OCR_IDENTITY!r}")
    deadline.check("client and OCR initialization")
    bounded_client = _DeadlineCultureClient(selected_client, deadline)
    selected_boot = (
        _default_boot_replayer(bounded_client)
        if boot_replayer is None
        else boot_replayer
    )
    _boot_capture_identity(selected_boot)
    if fleet_factory is None:

        def fleet_factory(runtime_root: Path) -> Sm64Fleet:
            return Sm64Fleet(
                runtime_root,
                instances=1,
                speed_x=selected_speed,
                keyframe_interval_ms=1,
            )

    run_id = uuid4().hex
    staging = destination.parent / f".{destination.name}.staging-{run_id}"
    staging.mkdir()
    published = False
    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{destination.name}.runtime-",
            dir=destination.parent,
        ) as runtime_name:
            with fleet_factory(Path(runtime_name)) as fleet:
                if len(fleet.devices) != 1:
                    raise HudFixtureError(
                        "fixture generation requires exactly one device"
                    )
                device = fleet.devices[0]
                caps = device.caps()
                if caps.get("adapter") != "sm64" or caps.get("save_states") is not True:
                    raise HudFixtureError(
                        "fixture requires the public SM64 save-state adapter"
                    )
                file_select_checkpoint = _restore_file_select_from_certified_boot(
                    bounded_client,
                    device,
                    selected_boot,
                    Path(runtime_name) / "boot-menu-checkpoints",
                    deadline,
                )
                config_bytes = _canonical_json(
                    _capture_config(
                        bounded_client,
                        anchor,
                        selected_boot,
                        run_id=run_id,
                        speed_x=selected_speed,
                        limits=limits,
                        babble_seed=babble_seed,
                        caps=caps,
                    )
                )
                used_pixel_digests: set[str] = set()
                captures = _capture_file_select(
                    bounded_client,
                    device,
                    file_select_checkpoint,
                    limits,
                    deadline,
                    used_pixel_digests,
                )
                captures.extend(
                    _capture_course_entry(
                        bounded_client,
                        selected_ocr,
                        device,
                        anchor,
                        limits,
                        deadline,
                        used_pixel_digests,
                    )
                )
                captures.extend(
                    _capture_babble_pairs(
                        bounded_client,
                        selected_ocr,
                        device,
                        anchor,
                        limits,
                        deadline,
                        used_pixel_digests,
                        seed=babble_seed,
                    )
                )
                deadline.check("capture completion")

        _publish_fixture(
            staging,
            captures,
            config_bytes,
            run_id=run_id,
            speed_x=selected_speed,
            anchor_id=anchor.manifest.anchor_id,
        )
        # Publication validates the serialized form, not just in-memory models.
        load_hud_fixture(staging / MANIFEST_NAME)
        deadline.check("fixture publication")
        staging.rename(destination)
        published = True
        return destination / MANIFEST_NAME
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m autodidact.culture.hud_fixture",
        description=(
            "Build the zero-skill SM64 HUD fixture from file select, a durable "
            "runtime-earned anchor, and bounded same-segment pad babble."
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--anchor", type=Path)
    parser.add_argument("--speed-x", type=float, default=DEFAULT_SPEED_X)
    parser.add_argument(
        "--max-wall-seconds",
        type=int,
        default=DEFAULT_MAX_WALL_SECONDS,
    )
    parser.add_argument("--babble-seed", type=int, default=DEFAULT_BABBLE_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        manifest = generate_hud_fixture(
            args.output_dir,
            anchor_manifest=args.anchor,
            speed_x=args.speed_x,
            limits=GenerationLimits(max_wall_seconds=args.max_wall_seconds),
            babble_seed=args.babble_seed,
        )
    except (
        CultureConfigurationError,
        CultureTransportError,
        DeviceError,
        HudFixtureError,
        HudOcrAssetError,
        SceneAnchorError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        parser.exit(1, f"HUD fixture generation failed: {error}\n")
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ANCHOR_ENV",
    "ARTIFACT_DIR_ENV",
    "BABBLE_PAIRS",
    "COURSE_ENTRY_CASES",
    "DEFAULT_MAX_WALL_SECONDS",
    "FILE_SELECT_CASES",
    "FIXTURE_CASES",
    "FIXTURE_SCHEMA_VERSION",
    "FIXTURE_SOURCE",
    "GenerationLimits",
    "HudAuditEvidence",
    "HudAuditReply",
    "HudDifferentialPair",
    "HudFixtureError",
    "HudFixtureFrame",
    "HudFixtureManifest",
    "HudOcr",
    "HudReadings",
    "FileSelectGateEvidence",
    "InCourseGateEvidence",
    "LoadedHudFixture",
    "generate_hud_fixture",
    "load_hud_fixture",
    "main",
]
