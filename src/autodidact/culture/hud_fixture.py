"""Generate the self-owned SM64 HUD capability fixture from live pixels.

The generator deliberately stays on the public culture/device boundary.  It
boots a new native save through the fixture-only closed-loop bootstrap, earns
its non-zero HUD values through :class:`SeedPlayer`, branches only with public save states, and
persists exact canonical ``Observation`` pixels.  It never reads emulator
state, save data, telemetry, or an external image.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Annotated, Protocol, TypeVar
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from autodidact.contracts import Action, EpisodeMeta, Observation
from autodidact.device import DeviceError, GameDevice, ResetTier
from autodidact.device.sm64 import SM64_NATIVE_HZ, Sm64Fleet

from .config import CultureConfigurationError, CultureModelSpec
from .fixture_tools.sm64_bootstrap import (
    Sm64BootstrapError,
    Sm64FixtureBootstrap,
    load_sm64_boot_manifest,
    vlm_ground_nav_to_waypoint,
)
from .macros import SM64_CONTROLLER
from .pilot import PilotRunResult, StructuredCultureClient
from .prompts import PromptName, render_prompt
from .sm64 import (
    SM64_HUD_CROP_BOXES,
    build_sm64_seed_player,
    sm64_hud_evidence,
)
from .transport import CultureClient, CultureOutputError, CultureTransportError


ARTIFACT_DIR_ENV = "AUTODIDACT_CULTURE_ARTIFACT_DIR"
MANIFEST_NAME = "manifest.json"
CAPTURE_CONFIG_NAME = "capture-config.json"
FRAME_DIRECTORY = "frames"
FIXTURE_SOURCE = "self_generated_runtime"
FIXTURE_CASES = 20
DEFAULT_MENU_MAX_SIMULATED_MS = 180_000
DEFAULT_MENU_MAX_DECISIONS = 360
DEFAULT_SEED_MAX_SIMULATED_MS = 900_000
DEFAULT_SEED_MAX_DECISIONS = 900
DEFAULT_MILESTONE_ATTEMPTS = 3
DEFAULT_SPEED_X = 1.0
_HUD_CONFIRMATION_SAMPLES = 3
_HUD_CONFIRMATION_REQUIRED = 2
_SCENE_CONFIRMATION_SAMPLES = 3
_SCENE_CONFIRMATION_REQUIRED = 2
_CAPTURE_COUNTS = (7, 7, 6)
_CANONICAL_FRAME_SHAPES = frozenset({(90, 160, 3), (360, 640, 3)})
_TEMPORAL_ANCHOR_SAMPLES = 2
_CAPTURE_BRANCH_ATTEMPTS = 3
_WAYPOINT_MAX_SIMULATED_MS = 45_000
_WAYPOINT_MAX_DECISIONS = 45

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


def _progress(message: str) -> None:
    print(f"[hud-fixture] {message}", file=sys.stderr, flush=True)


class HudFixtureError(RuntimeError):
    """The live run could not establish or publish a truthful fixture."""


class HudReadout(BaseModel):
    """Pixel-only HUD reading used to verify a controlled milestone."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    readings: dict[str, int | None]
    evidence: list[str]
    uncertain: list[str]


class PlayableBobOmbScene(BaseModel):
    """Independent terminal check for an untrusted bootstrap stop request."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mario_visible: bool = Field(strict=True)
    gameplay_hud_visible: bool = Field(strict=True)
    recognizable_battlefield_view: bool = Field(strict=True)
    bob_omb_landmark_visible: bool = Field(strict=True)
    text_overlay_visible: bool = Field(strict=True)
    castle_or_intro_pipe_visible: bool = Field(strict=True)
    in_bob_omb_battlefield: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]

    @model_validator(mode="after")
    def grounded_positive_terminal(self) -> "PlayableBobOmbScene":
        grounded = (
            self.mario_visible
            and self.gameplay_hud_visible
            and self.recognizable_battlefield_view
            and self.bob_omb_landmark_visible
            and not self.text_overlay_visible
            and not self.castle_or_intro_pipe_visible
        )
        if self.in_bob_omb_battlefield and not grounded:
            raise ValueError(
                "a playable Bob-omb terminal requires Mario, HUD, recognizable "
                "battlefield terrain, an actual landmark, no text, and no castle"
            )
        return self


class StarResultScene(BaseModel):
    """Pixel-only proof that a Power Star was actually collected."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    star_acquisition_or_result_visible: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]


class BlockingGameplayText(BaseModel):
    """Pixel-only proof that a gameplay dialog must be dismissed."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    blocking_text_visible: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]


class FleetLike(Protocol):
    """Small injectable surface used by the live generator."""

    @property
    def devices(self) -> tuple[GameDevice, ...]: ...


FleetContextFactory = Callable[[Path], AbstractContextManager[FleetLike]]


class FixtureCultureClient(StructuredCultureClient, Protocol):
    """Structured client plus the immutable model pin recorded in provenance."""

    @property
    def spec(self) -> CultureModelSpec: ...


@dataclass(frozen=True, slots=True)
class GenerationLimits:
    """Hard simulation and retry bounds for one fixture run."""

    menu_max_simulated_ms: int = DEFAULT_MENU_MAX_SIMULATED_MS
    menu_max_decisions: int = DEFAULT_MENU_MAX_DECISIONS
    seed_max_simulated_ms: int = DEFAULT_SEED_MAX_SIMULATED_MS
    seed_max_decisions: int = DEFAULT_SEED_MAX_DECISIONS
    milestone_attempts: int = DEFAULT_MILESTONE_ATTEMPTS

    def __post_init__(self) -> None:
        for name, value in (
            ("menu_max_simulated_ms", self.menu_max_simulated_ms),
            ("menu_max_decisions", self.menu_max_decisions),
            ("seed_max_simulated_ms", self.seed_max_simulated_ms),
            ("seed_max_decisions", self.seed_max_decisions),
            ("milestone_attempts", self.milestone_attempts),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class HudAnchor:
    """One save-state-backed HUD truth established by controlled play."""

    name: str
    star_count: int
    coin_count: int
    slot: str
    case_count: int


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    """One exact canonical observation selected for publication."""

    anchor: HudAnchor
    pixels: np.ndarray
    t_game_ms: int
    branch_index: int


def _positive_speed(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError("speed_x must be a finite positive number")
    return float(value)


def _canonical_json_bytes(value: object) -> bytes:
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise HudFixtureError(f"capture metadata is not canonical JSON: {error}") from error
    return (encoded + "\n").encode("utf-8")


def _owned_frame(observation: Observation, *, require_high: bool = False) -> np.ndarray:
    if not isinstance(observation, Observation):
        raise HudFixtureError("SM64 adapter returned a non-canonical observation")
    source = observation.frame_hi_u8
    if source is None:
        if require_high:
            raise HudFixtureError("SM64 adapter did not emit a high-resolution keyframe")
        source = observation.frame_u8
    pixels = np.array(source, dtype=np.uint8, copy=True, order="C")
    if pixels.shape not in _CANONICAL_FRAME_SHAPES:
        raise HudFixtureError(f"unexpected canonical frame shape {pixels.shape!r}")
    if int(np.ptp(pixels)) <= 1:
        raise HudFixtureError("captured frame is visually degenerate")
    pixels.setflags(write=False)
    return pixels


def _hud_prompt(fields: Sequence[str], *, t_game_ms: int) -> str:
    crop_order = tuple(
        field for field in ("coin_count", "star_count") if field in fields
    )
    context = (
        f"one current SM64 framebuffer at t_game_ms={t_game_ms}. The first "
        "image is the complete framebuffer. Its following images are pixel-only "
        "close-ups cropped from that exact frame, in this order: "
        f"{json.dumps(crop_order, separators=(',', ':'))}. In the active "
        "gameplay HUD, coin_count is the orange numeral immediately after the "
        "gold coin icon near the upper middle; star_count is the orange numeral "
        "immediately after the gold star icon near the upper right. Do not use "
        "the Mario-head lives counter at upper left or the camera icon at lower "
        "right. The small gray x after each icon is only a multiplication sign, "
        "not the count. Read the orange glyph after x: 0 is a closed angular "
        "oval and 1 is a thin vertical stroke. Do not count the gold icon or x "
        "as 1, and carefully distinguish 0 from 6."
    )
    return render_prompt(
        PromptName.HUD_READING,
        requested_fields=json.dumps(tuple(fields), separators=(",", ":")),
        frame_context=context,
    )


def _read_hud(
    client: StructuredCultureClient,
    observation: Observation,
    fields: Sequence[str],
) -> Mapping[str, int | None]:
    requested = tuple(fields)
    frame = _owned_frame(observation)
    response = client.complete_model(
        sm64_hud_evidence(frame, list(requested)),
        _hud_prompt(requested, t_game_ms=observation.t_game_ms),
        HudReadout,
        max_tokens=192,
    )
    return response.readings


def _hud_matches(
    client: StructuredCultureClient,
    observation: Observation,
    expected: Mapping[str, int],
    *,
    samples: int,
    required: int,
) -> bool:
    matches = 0
    fields = tuple(sorted(expected))
    for sample in range(samples):
        try:
            readings = _read_hud(client, observation, fields)
        except CultureOutputError:
            readings = {}
        if all(readings.get(field) == value for field, value in expected.items()):
            matches += 1
        if matches >= required:
            return True
        if matches + samples - sample - 1 < required:
            return False
    return False


_PLAYABLE_SCENE_PROMPT = (
    "Use only this current SM64 framebuffer. Judge each required feature "
    "separately. recognizable_battlefield_view requires playable outdoor Course "
    "1 terrain, not a title card or close-up. bob_omb_landmark_visible requires "
    "an actual pink/black Bob-omb, Chain Chomp/post, wooden bridge or fence, "
    "Goomba, cannon, or unmistakable gray summit; camera HUD icons are false. "
    "Set in_bob_omb_battlefield true only when Mario, the gameplay HUD, that "
    "terrain, and an actual landmark are all visible, with no text overlay and "
    "no castle or intro pipe. Title, file select, castle grounds/lobby/room, "
    "painting or mission screen, dialog, pause, and loading are false."
)


def _scene_is_playable_bob(
    client: StructuredCultureClient,
    observation: Observation,
) -> bool:
    matches = 0
    for sample in range(_SCENE_CONFIRMATION_SAMPLES):
        try:
            result = client.complete_model(
                [_owned_frame(observation)],
                _PLAYABLE_SCENE_PROMPT,
                PlayableBobOmbScene,
                max_tokens=256,
            )
        except CultureOutputError:
            result = PlayableBobOmbScene(
                mario_visible=False,
                gameplay_hud_visible=False,
                recognizable_battlefield_view=False,
                bob_omb_landmark_visible=False,
                text_overlay_visible=False,
                castle_or_intro_pipe_visible=False,
                in_bob_omb_battlefield=False,
                visible_evidence="structured verifier output was invalid",
            )
        if (
            result.in_bob_omb_battlefield
            and result.mario_visible
            and result.gameplay_hud_visible
            and result.recognizable_battlefield_view
            and result.bob_omb_landmark_visible
            and not result.text_overlay_visible
            and not result.castle_or_intro_pipe_visible
        ):
            matches += 1
        if matches >= _SCENE_CONFIRMATION_REQUIRED:
            return True
        if (
            matches + _SCENE_CONFIRMATION_SAMPLES - sample - 1
            < _SCENE_CONFIRMATION_REQUIRED
        ):
            return False
    return False


_BLOCKING_GAMEPLAY_TEXT_PROMPT = (
    "Use only this current SM64 framebuffer. Report blocking_text_visible true "
    "only when a large readable dialog, tutorial, sign, or message box visibly "
    "covers the gameplay view and prevents ordinary control. Ordinary HUD digits, "
    "camera icons, a course title card, a mission-selection screen, and unobscured "
    "gameplay are false. Describe the exact visible box or text in evidence."
)


def _blocking_gameplay_text_visible(
    client: StructuredCultureClient,
    observation: Observation,
) -> bool:
    positives = 0
    negatives = 0
    for _sample in range(_SCENE_CONFIRMATION_SAMPLES):
        try:
            result = client.complete_model(
                [_owned_frame(observation)],
                _BLOCKING_GAMEPLAY_TEXT_PROMPT,
                BlockingGameplayText,
                max_tokens=192,
            )
        except CultureOutputError:
            continue
        else:
            if result.blocking_text_visible:
                positives += 1
            else:
                negatives += 1
        if positives >= _SCENE_CONFIRMATION_REQUIRED:
            return True
        if negatives >= _SCENE_CONFIRMATION_REQUIRED:
            return False
    raise HudFixtureError(
        "blocking-text verifier did not return a valid pixel quorum"
    )


def _clear_blocking_gameplay_text(
    client: StructuredCultureClient,
    device: GameDevice,
    observation: Observation,
) -> tuple[Observation, bool]:
    cleared = False
    for page in range(1, 4):
        if not _blocking_gameplay_text_visible(client, observation):
            return observation, cleared
        cleared = True
        device.write(
            Action(
                stick=(0.0, 0.0),
                buttons=SM64_CONTROLLER.buttons["A"],
                chunk_len=1,
            )
        )
        device.write(
            Action(
                stick=(0.0, 0.0),
                buttons=0,
                chunk_len=SM64_NATIVE_HZ // 2,
            )
        )
        observation = device.read()
        _progress(f"dismissed pixel-verified gameplay text page {page}")
    if _blocking_gameplay_text_visible(client, observation):
        raise HudFixtureError(
            "pixel-verified gameplay text remained after three bounded dismissals"
        )
    return observation, cleared


_STAR_RESULT_PROMPT = (
    "Use only this current SM64 framebuffer. Report true only when pixels show "
    "that Mario has actually collected a Power Star: either Mario is visibly "
    "holding the large glowing Star during the acquisition celebration, or a "
    "course-result/save overlay visibly reports the collected Star. The small "
    "gold star_count HUD icon at upper right is never sufficient. Ordinary "
    "gameplay, a distant uncollected Star, mission selection, castle rooms, "
    "dialog, pause, and loading are false."
)


def _scene_is_star_result(
    client: StructuredCultureClient,
    observation: Observation,
) -> bool:
    matches = 0
    for sample in range(_SCENE_CONFIRMATION_SAMPLES):
        try:
            result = client.complete_model(
                [_owned_frame(observation)],
                _STAR_RESULT_PROMPT,
                StarResultScene,
                max_tokens=192,
            )
        except CultureOutputError:
            matched = False
        else:
            matched = result.star_acquisition_or_result_visible
        if matched:
            matches += 1
        if matches >= _SCENE_CONFIRMATION_REQUIRED:
            return True
        if (
            matches + _SCENE_CONFIRMATION_SAMPLES - sample - 1
            < _SCENE_CONFIRMATION_REQUIRED
        ):
            return False
    return False


def _fresh_keyframe(device: GameDevice, slot: str) -> Observation:
    device.reset(ResetTier.A, slot)
    observation = device.read()
    if observation.frame_hi_u8 is None:
        raise HudFixtureError("save-state restore did not force a high-resolution frame")
    return observation


def _advance_to_keyframe(device: GameDevice) -> Observation:
    """Advance one neutral second so the public adapter emits a fresh keyframe."""

    device.write(
        Action(
            stick=(0.0, 0.0),
            buttons=0,
            chunk_len=SM64_NATIVE_HZ,
        )
    )
    observation = device.read()
    if observation.frame_hi_u8 is None:
        raise HudFixtureError(
            "SM64 adapter did not emit a high-resolution frame after one second"
        )
    return observation


def _reach_playable_bob(
    client: StructuredCultureClient,
    device: GameDevice,
    *,
    expected_stars: int,
    limits: GenerationLimits,
) -> tuple[PilotRunResult, str]:
    bootstrap = Sm64FixtureBootstrap(client)
    result = bootstrap.run(
        device,
        max_simulated_ms=limits.menu_max_simulated_ms,
        max_decisions=limits.menu_max_decisions,
    )
    expected = {"star_count": expected_stars, "coin_count": 0}
    if not result.declared_done:
        raise HudFixtureError(
            "fixture bootstrap exhausted before a verified playable Bob-omb "
            "Battlefield frame "
            f"(status={result.status.value}, target={result.last_target!r})"
        )

    errors: list[str] = []
    observation = device.read()
    for attempt in range(1, limits.milestone_attempts + 1):
        if observation.frame_hi_u8 is None:
            observation = _advance_to_keyframe(device)
        stable = True
        for temporal_sample in range(_TEMPORAL_ANCHOR_SAMPLES):
            observation, _cleared = _clear_blocking_gameplay_text(
                client,
                device,
                observation,
            )
            scene_ok = _scene_is_playable_bob(client, observation)
            hud_ok = _hud_matches(
                client,
                observation,
                expected,
                samples=_HUD_CONFIRMATION_SAMPLES,
                required=_HUD_CONFIRMATION_REQUIRED,
            )
            if not (scene_ok and hud_ok):
                stable = False
                errors.append(
                    f"attempt {attempt}, temporal sample {temporal_sample + 1}: "
                    f"scene_ok={scene_ok}, hud_ok={hud_ok}"
                )
                break
            if temporal_sample + 1 < _TEMPORAL_ANCHOR_SAMPLES:
                observation = _advance_to_keyframe(device)

        if stable:
            candidate_slot = device.save_state()
            restored = _fresh_keyframe(device, candidate_slot)
            restored, _cleared = _clear_blocking_gameplay_text(
                client,
                device,
                restored,
            )
            restored_scene_ok = _scene_is_playable_bob(client, restored)
            restored_hud_ok = _hud_matches(
                client,
                restored,
                expected,
                samples=_HUD_CONFIRMATION_SAMPLES,
                required=_HUD_CONFIRMATION_REQUIRED,
            )
            if restored_scene_ok and restored_hud_ok:
                # Save the exact re-verified state. Capture branches begin from
                # this checkpoint instead of the earlier marginal terminal.
                return result, device.save_state()
            errors.append(
                f"attempt {attempt}, restored checkpoint: "
                f"scene_ok={restored_scene_ok}, hud_ok={restored_hud_ok}"
            )

        try:
            observation = vlm_ground_nav_to_waypoint(
                client,
                device,
                waypoint=(
                    "Mario is visibly controllable in Bob-omb Battlefield with "
                    "the gameplay HUD unobscured, no text overlay, and an actual "
                    "Bob-omb, Goomba, Chain Chomp/post, wooden bridge or fence, "
                    "cannon, or unmistakable gray summit visible. Avoid every "
                    "coin, enemy, Star, loading boundary, and exit so HUD counters "
                    "remain unchanged."
                ),
                allowed_buttons=("C_LEFT", "C_RIGHT"),
                max_simulated_ms=_WAYPOINT_MAX_SIMULATED_MS,
                max_decisions=_WAYPOINT_MAX_DECISIONS,
            )
        except Sm64BootstrapError as error:
            errors.append(f"attempt {attempt}, pixel repair: {error}")
            observation = device.read()

    detail = "; ".join(errors)
    raise HudFixtureError(
        "playable Bob-omb Battlefield did not remain scene/HUD-stable across "
        f"time and save-state restore for {expected}: {detail}"
    )


def _action_duration_ms(actions: Sequence[Action]) -> int:
    frames = sum(action.chunk_len for action in actions)
    return (frames * 1_000 + SM64_NATIVE_HZ - 1) // SM64_NATIVE_HZ


def _drive_seed_until_hud(
    client: StructuredCultureClient,
    device: GameDevice,
    *,
    goal: str,
    expected: Mapping[str, int],
    require_playable_bob: bool,
    require_star_result: bool = False,
    limits: GenerationLimits,
) -> Observation:
    pilot = build_sm64_seed_player(client, goal)
    pilot.reset()
    observation = device.read()
    first_ms = observation.t_game_ms
    false_terminal_requests = 0

    for decision_number in range(limits.seed_max_decisions):
        elapsed = observation.t_game_ms - first_ms
        if elapsed < 0:
            raise HudFixtureError("seed-play observation time regressed")
        if elapsed >= limits.seed_max_simulated_ms:
            break

        # A naturally emitted high-resolution frame can prove that play already
        # established the requested counter even when the actor has not yet
        # trusted its own stop decision.  The cheap single vote is only a gate;
        # publication still requires a new settled frame and quorum below.
        if (
            decision_number > 0
            and decision_number % 10 == 0
            and observation.frame_hi_u8 is not None
            and _hud_matches(client, observation, expected, samples=1, required=1)
        ):
            if elapsed + 1_000 > limits.seed_max_simulated_ms:
                break
            settled = _advance_to_keyframe(device)
            observation = settled
            hud_stable = _hud_matches(
                client,
                settled,
                expected,
                samples=_HUD_CONFIRMATION_SAMPLES,
                required=_HUD_CONFIRMATION_REQUIRED,
            )
            scene_stable = (
                (not require_playable_bob or _scene_is_playable_bob(client, settled))
                and (
                    not require_star_result
                    or _scene_is_star_result(client, settled)
                )
            )
            if hud_stable and scene_stable:
                return settled
            elapsed = observation.t_game_ms - first_ms
            if elapsed >= limits.seed_max_simulated_ms:
                break

        decision = pilot.decide(observation)
        if decision.command.declared_done:
            candidate = observation
            if candidate.frame_hi_u8 is None:
                if elapsed + 1_000 > limits.seed_max_simulated_ms:
                    break
                candidate = _advance_to_keyframe(device)
            observation = candidate
            hud_ready = _hud_matches(
                client,
                candidate,
                expected,
                samples=_HUD_CONFIRMATION_SAMPLES,
                required=_HUD_CONFIRMATION_REQUIRED,
            )
            if hud_ready:
                candidate_elapsed = candidate.t_game_ms - first_ms
                if candidate_elapsed + 1_000 > limits.seed_max_simulated_ms:
                    break
                settled = _advance_to_keyframe(device)
                observation = settled
                hud_stable = _hud_matches(
                    client,
                    settled,
                    expected,
                    samples=_HUD_CONFIRMATION_SAMPLES,
                    required=_HUD_CONFIRMATION_REQUIRED,
                )
                scene_stable = (
                    (
                        not require_playable_bob
                        or _scene_is_playable_bob(client, settled)
                    )
                    and (
                        not require_star_result
                        or _scene_is_star_result(client, settled)
                    )
                )
                if hud_stable and scene_stable:
                    return settled

            false_terminal_requests += 1
            if false_terminal_requests >= 3:
                raise HudFixtureError(
                    "Seed Player repeatedly declared completion before a stable "
                    f"pixel terminal showed {dict(expected)}"
                )
            correction = (
                " A separate pixel-only check rejected your previous completion "
                f"request: a stable terminal must still show HUD {dict(expected)}"
                + (
                    " in a playable Bob-omb Battlefield view."
                    if require_playable_bob
                    else " in the requested terminal state."
                )
                + " Continue from the newest pixels and do not declare done early."
            )
            pilot = build_sm64_seed_player(client, goal + correction)
            correction_elapsed = observation.t_game_ms - first_ms
            if correction_elapsed + 1_000 > limits.seed_max_simulated_ms:
                break
            observation = _advance_to_keyframe(device)
            continue

        if elapsed + _action_duration_ms(decision.actions) > limits.seed_max_simulated_ms:
            break
        for action in decision.actions:
            device.write(action)
        observation = device.read()

    raise HudFixtureError(
        "Seed Player exhausted its bounded run before a stable pixel terminal "
        "showed "
        f"{dict(expected)}"
    )


_YELLOW_COIN_GOAL = (
    "In the current playable Bob-omb Battlefield, collect exactly one yellow "
    "coin and no Power Star. A separate pixel-conditioned navigator has already "
    "established a visible view of the brown dirt path and first small wooden "
    "bridge; do not assume any hidden position. Follow the visible path only until "
    "just before the first small wooden "
    "bridge. Find one brown Goomba on or beside the path, jump on exactly that "
    "one Goomba with A, then walk into the one yellow coin it drops. Do not "
    "cross the bridge, enter a cannon, pick up a black Bob-omb, or collect a "
    "second coin. If the same close wall fills two observations, back away and "
    "turn instead of repeating forward. Declare done immediately when the "
    "visible gameplay HUD shows star x0 and coin x1."
)

_CHAIN_CHOMP_STAR_GOAL = (
    "In the current playable Bob-omb Battlefield, collect exactly the Power "
    "Star Behind Chain Chomp's Gate. A separate pixel-conditioned navigator "
    "has already established a visible view of the brown dirt path and first "
    "small wooden bridge; do not assume any hidden position. Follow the visible "
    "path with short forward macros across the "
    "first small wooden bridge, then "
    "immediately turn left into the grassy Chain "
    "Chomp clearing. Do not continue toward the wooden seesaw or moving "
    "platforms; seeing either, a cannon, or a close cliff wall means backtrack "
    "to the bridge and turn toward grass. Visually identify the huge black "
    "toothy Chain Chomp tethered to a wooden post. After it lunges away, reach "
    "the post and ground-pound the post three times. Every ground pound uses "
    "two separate decisions: first press A alone; only when the very next "
    "immediate pixels visibly show Mario airborne, press Z alone. Never press "
    "A and Z in the same macro, and verify the post sinks after each impact. "
    "When the gate opens, collect the released Power Star. Declare done when "
    "pixels show the star-acquisition or result display with total star x1. Do "
    "not choose the save option; fixture bootstrap owns SAVE & CONTINUE and re-entry."
)

_PATH_ENTRY_WAYPOINT = (
    "Mario is visibly controllable on safe open ground in Bob-omb Battlefield, "
    "with the brown dirt path and the first small wooden bridge identifiable "
    "ahead or ahead-left. Mario is not pressed against the spawn mound, a wall, "
    "or a cliff. No coin, Star, enemy contact, cannon, text overlay, or loading "
    "transition is visible."
)


def _earn_anchor(
    client: StructuredCultureClient,
    device: GameDevice,
    *,
    origin_slot: str,
    goal: str,
    expected: Mapping[str, int],
    require_playable_bob: bool,
    require_star_result: bool = False,
    lead_in_waypoint: str | None = None,
    limits: GenerationLimits,
) -> str:
    errors: list[str] = []
    for attempt in range(1, limits.milestone_attempts + 1):
        _fresh_keyframe(device, origin_slot)
        try:
            if lead_in_waypoint is not None:
                vlm_ground_nav_to_waypoint(
                    client,
                    device,
                    waypoint=lead_in_waypoint,
                    allowed_buttons=("A", "C_LEFT", "C_RIGHT"),
                    max_simulated_ms=_WAYPOINT_MAX_SIMULATED_MS,
                    max_decisions=_WAYPOINT_MAX_DECISIONS,
                )
            _drive_seed_until_hud(
                client,
                device,
                goal=goal,
                expected=expected,
                require_playable_bob=require_playable_bob,
                require_star_result=require_star_result,
                limits=limits,
            )
        except (HudFixtureError, Sm64BootstrapError, CultureOutputError) as error:
            errors.append(f"attempt {attempt}: {error}")
            continue
        return device.save_state()
    detail = "; ".join(errors)
    raise HudFixtureError(
        f"could not establish HUD milestone {dict(expected)} after "
        f"{limits.milestone_attempts} attempt(s): {detail}"
    )


def _capture_anchor(
    client: StructuredCultureClient,
    device: GameDevice,
    anchor: HudAnchor,
    *,
    seen_pixel_digests: set[str],
) -> tuple[CapturedFrame, ...]:
    captures: list[CapturedFrame] = []
    for branch_index in range(anchor.case_count):
        expected = {
            "star_count": anchor.star_count,
            "coin_count": anchor.coin_count,
        }
        accepted: tuple[Observation, np.ndarray, str] | None = None
        branch_errors: list[str] = []
        for attempt in range(1, _CAPTURE_BRANCH_ATTEMPTS + 1):
            observation = _fresh_keyframe(device, anchor.slot)

            # Produce a distinct native frame with only a short neutral idle.
            # Saving and restoring the candidate forces a high-resolution frame
            # one native tick later; there is no blind one-second drift and no
            # camera mutation that can rotate the landmark out of view.
            device.write(
                Action(
                    stick=(0.0, 0.0),
                    buttons=0,
                    chunk_len=branch_index + attempt,
                )
            )
            candidate_slot = device.save_state()
            observation = _fresh_keyframe(device, candidate_slot)

            scene_ok = _scene_is_playable_bob(client, observation)
            hud_ok = _hud_matches(
                client,
                observation,
                expected,
                samples=_HUD_CONFIRMATION_SAMPLES,
                required=_HUD_CONFIRMATION_REQUIRED,
            )
            if not (scene_ok and hud_ok):
                branch_errors.append(
                    f"attempt {attempt}: scene_ok={scene_ok}, hud_ok={hud_ok}"
                )
                if attempt == _CAPTURE_BRANCH_ATTEMPTS - 1:
                    try:
                        observation = vlm_ground_nav_to_waypoint(
                            client,
                            device,
                            waypoint=(
                                "Mario is visibly controllable in Bob-omb "
                                "Battlefield with an unobscured gameplay HUD, no "
                                "text overlay, and an actual course landmark. "
                                "Use camera controls or a cautious safe-ground "
                                "step only; avoid coins, enemies, Stars, exits, "
                                "and loading transitions."
                            ),
                            allowed_buttons=("C_LEFT", "C_RIGHT"),
                            max_simulated_ms=_WAYPOINT_MAX_SIMULATED_MS,
                            max_decisions=_WAYPOINT_MAX_DECISIONS,
                        )
                        repaired_slot = device.save_state()
                        observation = _fresh_keyframe(device, repaired_slot)
                        scene_ok = _scene_is_playable_bob(client, observation)
                        hud_ok = _hud_matches(
                            client,
                            observation,
                            expected,
                            samples=_HUD_CONFIRMATION_SAMPLES,
                            required=_HUD_CONFIRMATION_REQUIRED,
                        )
                    except Sm64BootstrapError as error:
                        branch_errors.append(f"pixel repair: {error}")
                    if not (scene_ok and hud_ok):
                        continue
                else:
                    continue

            pixels = _owned_frame(observation, require_high=True)
            digest = hashlib.sha256(
                f"{pixels.shape}".encode("ascii") + pixels.tobytes()
            ).hexdigest()
            if digest in seen_pixel_digests:
                branch_errors.append(f"attempt {attempt}: duplicate pixel digest")
                continue
            accepted = (observation, pixels, digest)
            break

        if accepted is None:
            detail = "; ".join(branch_errors)
            raise HudFixtureError(
                f"capture branch {branch_index} for {anchor.name!r} did not "
                f"retain a distinct, visibly playable HUD {expected}: {detail}"
            )
        observation, pixels, digest = accepted
        seen_pixel_digests.add(digest)
        captures.append(
            CapturedFrame(
                anchor=anchor,
                pixels=pixels,
                t_game_ms=observation.t_game_ms,
                branch_index=branch_index,
            )
        )
    return tuple(captures)


def _capture_config_payload(
    client: FixtureCultureClient,
    *,
    run_id: str,
    speed_x: float,
    limits: GenerationLimits,
    device_caps: Mapping[str, object],
) -> dict[str, object]:
    loaded_bootstrap = load_sm64_boot_manifest()
    return {
        "schema_version": 1,
        "generator": "autodidact.culture.hud_fixture",
        "run_id": run_id,
        "source": FIXTURE_SOURCE,
        "pixels_only": True,
        "external_images": False,
        "fixture_bootstrap": {
            "schema_version": loaded_bootstrap.manifest.schema_version,
            "game_id": loaded_bootstrap.manifest.game_id,
            "game_revision": loaded_bootstrap.manifest.game_revision,
            "manifest_sha256": loaded_bootstrap.sha256,
            "closed_loop": True,
            "segment_attempts": loaded_bootstrap.manifest.segment_attempts,
            "fallback_max_decisions": (
                loaded_bootstrap.manifest.fallback_max_decisions
            ),
            "fallback_max_hold_ms": loaded_bootstrap.manifest.fallback_max_hold_ms,
        },
        "model": {
            "model_id": client.spec.model_id,
            "revision": client.spec.revision,
            "model_file": client.spec.model_file,
            "projector_file": client.spec.projector_file,
            "temperature": 0,
        },
        "adapter": {
            "name": str(device_caps.get("adapter", "sm64")),
            "speed_x": speed_x,
            "reset_tier": str(device_caps.get("reset_tier", "A")),
            "save_states": bool(device_caps.get("save_states", False)),
            "frame_u8_shape": list(device_caps.get("frame_u8_shape", ())),
            "frame_hi_u8_shape": list(device_caps.get("frame_hi_u8_shape", ())),
            "keyframe_interval_ms": int(
                device_caps.get("keyframe_interval_ms", 1_000)
            ),
        },
        "hud_evidence": {
            "full_frame_first": True,
            "derived_closeups": {
                field: list(box) for field, box in SM64_HUD_CROP_BOXES
            },
            "resized": False,
            "published": False,
        },
        "limits": {
            "menu_max_simulated_ms": limits.menu_max_simulated_ms,
            "menu_max_decisions": limits.menu_max_decisions,
            "seed_max_simulated_ms": limits.seed_max_simulated_ms,
            "seed_max_decisions": limits.seed_max_decisions,
            "milestone_attempts": limits.milestone_attempts,
        },
        "anchors": [
            {"name": "fresh_bob", "star_count": 0, "coin_count": 0, "cases": 7},
            {"name": "one_yellow_coin", "star_count": 0, "coin_count": 1, "cases": 7},
            {"name": "one_star_bob", "star_count": 1, "coin_count": 0, "cases": 6},
        ],
    }


def _publish_fixture(
    staging: Path,
    captures: Sequence[CapturedFrame],
    *,
    run_id: str,
    speed_x: float,
    config_bytes: bytes,
) -> Path:
    if len(captures) != FIXTURE_CASES:
        raise HudFixtureError(
            f"generator produced {len(captures)} frames, expected {FIXTURE_CASES}"
        )
    frames_root = staging / FRAME_DIRECTORY
    frames_root.mkdir()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    (staging / CAPTURE_CONFIG_NAME).write_bytes(config_bytes)
    cases: list[dict[str, object]] = []

    for index, capture in enumerate(captures):
        image_name = f"{index:03d}.png"
        image_path = frames_root / image_name
        with Image.fromarray(capture.pixels, mode="RGB") as image:
            image.save(image_path, format="PNG", optimize=False)
        image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        episode_meta = EpisodeMeta(
            episode_id=(
                f"hud-{run_id}-{capture.anchor.name}-branch-"
                f"{capture.branch_index:02d}"
            ),
            source="director_seed",
            config_hash=config_hash,
            adapter="sm64-native",
            speed_x=speed_x,
            save_slot_origin=capture.anchor.slot,
        )
        cases.append(
            {
                "image": f"{FRAME_DIRECTORY}/{image_name}",
                "image_sha256": image_hash,
                "expected": {
                    "star_count": capture.anchor.star_count,
                    "coin_count": capture.anchor.coin_count,
                },
                "episode_meta": episode_meta.model_dump(mode="json"),
                "frame_index": 0,
                "t_game_ms": capture.t_game_ms,
            }
        )

    manifest = staging / MANIFEST_NAME
    manifest.write_bytes(
        _canonical_json_bytes({"source": FIXTURE_SOURCE, "cases": cases})
    )
    return manifest


def _default_destination() -> Path:
    configured = os.environ.get(ARTIFACT_DIR_ENV)
    root = (
        Path(configured).expanduser()
        if configured
        else Path.home() / "autodidact-culture-artifacts"
    )
    return root / f"hud-fixture-{uuid4().hex}"


def generate_hud_fixture(
    output_dir: str | Path | None = None,
    *,
    speed_x: float = DEFAULT_SPEED_X,
    limits: GenerationLimits = GenerationLimits(),
    client: FixtureCultureClient | None = None,
    fleet_factory: FleetContextFactory | None = None,
) -> Path:
    """Drive a fresh native save and atomically publish its HUD manifest."""

    selected_speed = _positive_speed(speed_x)
    if not isinstance(limits, GenerationLimits):
        raise TypeError("limits must be a GenerationLimits")
    destination = (
        _default_destination()
        if output_dir is None
        else Path(output_dir).expanduser()
    ).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise HudFixtureError(f"output directory already exists: {destination}")

    selected_client = CultureClient() if client is None else client
    if fleet_factory is None:
        def build_fleet(runtime_root: Path) -> Sm64Fleet:
            return Sm64Fleet(
                runtime_root,
                instances=1,
                speed_x=selected_speed,
                # Waypoint checks must inspect each segment's own full-resolution
                # pixels without forcing a save-state restore.  A restore advances
                # one neutral native tick and would perturb the calibrated route.
                keyframe_interval_ms=1,
            )

        fleet_factory = build_fleet

    run_id = uuid4().hex
    staging = destination.parent / f".{destination.name}.{run_id}.staging"
    staging.mkdir()
    published = False
    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{destination.name}.{run_id}.runtime-",
            dir=destination.parent,
        ) as runtime_name:
            with fleet_factory(Path(runtime_name)) as fleet:
                if len(fleet.devices) != 1:
                    raise HudFixtureError("HUD fixture generation requires one device")
                device = fleet.devices[0]
                caps = device.caps()
                if caps.get("adapter") != "sm64" or caps.get("save_states") is not True:
                    raise HudFixtureError(
                        "HUD fixture generation requires the public SM64 save-state adapter"
                    )

                _menu_result, zero_slot = _reach_playable_bob(
                    selected_client,
                    device,
                    expected_stars=0,
                    limits=limits,
                )
                _progress("verified temporally stable fresh Bob-omb anchor")
                zero_anchor = HudAnchor("fresh_bob", 0, 0, zero_slot, _CAPTURE_COUNTS[0])
                seen: set[str] = set()
                captures = list(
                    _capture_anchor(
                        selected_client,
                        device,
                        zero_anchor,
                        seen_pixel_digests=seen,
                    )
                )
                _progress("captured seven fresh Bob-omb HUD branches")

                _progress("starting one-yellow-coin milestone")
                yellow_coin_slot = _earn_anchor(
                    selected_client,
                    device,
                    origin_slot=zero_slot,
                    goal=_YELLOW_COIN_GOAL,
                    expected={"star_count": 0, "coin_count": 1},
                    require_playable_bob=True,
                    lead_in_waypoint=_PATH_ENTRY_WAYPOINT,
                    limits=limits,
                )
                yellow_coin_anchor = HudAnchor(
                    "one_yellow_coin", 0, 1, yellow_coin_slot, _CAPTURE_COUNTS[1]
                )
                captures.extend(
                    _capture_anchor(
                        selected_client,
                        device,
                        yellow_coin_anchor,
                        seen_pixel_digests=seen,
                    )
                )
                _progress("captured seven one-yellow-coin HUD branches")

                _progress("starting one-star milestone")
                star_result_slot = _earn_anchor(
                    selected_client,
                    device,
                    origin_slot=zero_slot,
                    goal=_CHAIN_CHOMP_STAR_GOAL,
                    expected={"star_count": 1},
                    require_playable_bob=False,
                    require_star_result=True,
                    lead_in_waypoint=_PATH_ENTRY_WAYPOINT,
                    limits=limits,
                )
                # Restore the verified result branch before fixture bootstrap handles
                # the save dialog/castle/course-entry sequence.
                _fresh_keyframe(device, star_result_slot)
                _menu_result, one_star_slot = _reach_playable_bob(
                    selected_client,
                    device,
                    expected_stars=1,
                    limits=limits,
                )
                _progress("verified temporally stable one-star Bob-omb anchor")
                one_star_anchor = HudAnchor(
                    "one_star_bob", 1, 0, one_star_slot, _CAPTURE_COUNTS[2]
                )
                captures.extend(
                    _capture_anchor(
                        selected_client,
                        device,
                        one_star_anchor,
                        seen_pixel_digests=seen,
                    )
                )
                _progress("captured six one-star HUD branches")

                config_bytes = _canonical_json_bytes(
                    _capture_config_payload(
                        selected_client,
                        run_id=run_id,
                        speed_x=selected_speed,
                        limits=limits,
                        device_caps=caps,
                    )
                )

        _publish_fixture(
            staging,
            captures,
            run_id=run_id,
            speed_x=selected_speed,
            config_bytes=config_bytes,
        )
        if destination.exists():
            raise HudFixtureError(
                f"output directory appeared before publication: {destination}"
            )
        staging.rename(destination)
        published = True
        return destination / MANIFEST_NAME
    finally:
        if not published and staging.is_dir():
            shutil.rmtree(staging)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m autodidact.culture.hud_fixture",
        description=(
            "Drive a fresh native SM64 save through the fixture-only, pixel-gated "
            "bootstrap and Seed Player, then emit the 20-frame live HUD manifest."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "new directory to publish; defaults to a unique child of "
            f"{ARTIFACT_DIR_ENV} or ~/autodidact-culture-artifacts"
        ),
    )
    parser.add_argument("--speed-x", type=float, default=DEFAULT_SPEED_X)
    parser.add_argument(
        "--seed-max-sim-seconds",
        type=int,
        default=DEFAULT_SEED_MAX_SIMULATED_MS // 1_000,
    )
    parser.add_argument(
        "--seed-max-decisions",
        type=int,
        default=DEFAULT_SEED_MAX_DECISIONS,
    )
    parser.add_argument(
        "--milestone-attempts",
        type=int,
        default=DEFAULT_MILESTONE_ATTEMPTS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; import and ``--help`` never touch native or network I/O."""

    parser = _argument_parser()
    args = parser.parse_args(argv)
    try:
        limits = GenerationLimits(
            seed_max_simulated_ms=args.seed_max_sim_seconds * 1_000,
            seed_max_decisions=args.seed_max_decisions,
            milestone_attempts=args.milestone_attempts,
        )
        manifest = generate_hud_fixture(
            args.output_dir,
            speed_x=args.speed_x,
            limits=limits,
        )
    except (
        CultureConfigurationError,
        CultureTransportError,
        DeviceError,
        HudFixtureError,
        Sm64BootstrapError,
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
    "BlockingGameplayText",
    "CapturedFrame",
    "FixtureCultureClient",
    "GenerationLimits",
    "HudAnchor",
    "HudFixtureError",
    "HudReadout",
    "PlayableBobOmbScene",
    "StarResultScene",
    "generate_hud_fixture",
    "main",
]
