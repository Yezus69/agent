"""Closed-loop, fixture-only SM64 boot choreography.

The fixed actions in ``sm64_boot_v1.json`` are bootstrap fixture data, not a
runtime pilot.  Each segment is gated by a current-pixel waypoint verdict.  A
failed segment is replayed from a public save-state checkpoint; repeated
failure switches to bounded, single-frame VLM navigation toward the same
visible waypoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import resources
import json
import math
import os
from pathlib import Path
import sys
from typing import Annotated, Literal

import numpy as np
from PIL import Image
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from autodidact.contracts import Observation
from autodidact.device import GameDevice, ResetTier
from autodidact.device.sm64 import SM64_NATIVE_HZ

from ..macros import MAX_MACRO_MS, MIN_MACRO_MS, MacroCompiler, SM64_CONTROLLER
from ..pilot import PilotRunResult, PilotRunStatus, StructuredCultureClient
from ..prompts import PromptName, render_prompt
from ..sm64 import sm64_macro_contract
from ..transport import CultureOutputError


_MANIFEST_RESOURCE = "sm64_boot_v1.json"
_DEBUG_DIR_ENV = "AUTODIDACT_CULTURE_FIXTURE_DEBUG_DIR"
_REQUIRED_SCENE_ACTIONS = frozenset(
    {
        "neutral_wait",
        "cinematic_wait",
        "title_screen",
        "file_select",
        "advance_dialog",
        "close_pause",
        "select_mission",
    }
)
_REQUIRED_ROUTES = frozenset(
    {
        "grounds_pre_camera",
        "grounds_post_camera",
        "lobby_to_painting",
        "painting_to_mission",
    }
)
_WAYPOINT_SAMPLES = 3
_WAYPOINT_REQUIRED = 2
_TERMINAL_SAMPLES = 3
_CANONICAL_FRAME_SHAPES = frozenset({(90, 160, 3), (360, 640, 3)})


def _progress(message: str) -> None:
    print(f"[hud-fixture] {message}", file=sys.stderr, flush=True)


class Sm64BootstrapError(RuntimeError):
    """The fixture bootstrap could not reach a pixel-verified waypoint."""


Sm64FixtureSceneName = Literal[
    "title_screen",
    "file_select",
    "dialog_letter_or_save_menu",
    "opening_castle_flyover",
    "castle_pipe_cinematic",
    "castle_path_ready",
    "castle_doors_close",
    "castle_lobby",
    "bob_omb_painting_room",
    "bob_omb_mission_select",
    "bob_omb_loading_or_title_card",
    "playable_bob_omb_battlefield",
    "pause_overlay",
    "unknown",
]


class BootMacroSpec(BaseModel):
    """One validated action loaded from the versioned fixture manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stick: tuple[float, float]
    hold_ms: int = Field(ge=MIN_MACRO_MS, le=MAX_MACRO_MS)
    press: tuple[str, ...] = ()
    target: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

    @field_validator("stick")
    @classmethod
    def finite_stick(cls, value: tuple[float, float]) -> tuple[float, float]:
        if any(not math.isfinite(axis) or not -1.0 <= axis <= 1.0 for axis in value):
            raise ValueError("stick axes must be finite and between -1 and 1")
        return (float(value[0]), float(value[1]))

    @field_validator("press")
    @classmethod
    def known_unique_buttons(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)) or any(
            button not in SM64_CONTROLLER.buttons for button in value
        ):
            raise ValueError("press must contain unique SM64 controller buttons")
        return value


class RouteSegmentSpec(BootMacroSpec):
    """A fixed candidate whose destination must be visible before proceeding."""

    id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
    expected_after: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]
    fallback_buttons: tuple[str, ...] = ()
    require_safe_to_continue: bool = True
    allow_preexisting: bool = False
    allow_blocking_text: bool = False
    clear_blocking_text: bool = False
    fallback_guard: Annotated[
        str | None,
        StringConstraints(strip_whitespace=True, min_length=1),
    ] = None
    fallback_max_decisions: int | None = Field(default=None, ge=1, le=8)
    fallback_max_hold_ms: int | None = Field(
        default=None,
        ge=MIN_MACRO_MS,
        le=1_000,
    )
    retry_actions: tuple[BootMacroSpec, ...] = Field(default=(), max_length=7)
    required_scene: Sm64FixtureSceneName | None = None

    @model_validator(mode="after")
    def coherent_overlay_policy(self) -> "RouteSegmentSpec":
        if self.allow_blocking_text and self.require_safe_to_continue:
            raise ValueError(
                "allow_blocking_text requires require_safe_to_continue=false"
            )
        if self.allow_blocking_text and self.clear_blocking_text:
            raise ValueError(
                "a segment cannot both accept and clear blocking text"
            )
        if self.clear_blocking_text and self.fallback_guard is None:
            raise ValueError(
                "clear_blocking_text requires a pixel-visible fallback_guard"
            )
        physical_candidates = [
            (candidate.stick, candidate.hold_ms, frozenset(candidate.press))
            for candidate in (self, *self.retry_actions)
        ]
        if len(physical_candidates) != len(set(physical_candidates)):
            raise ValueError("scripted route retry actions must be physically unique")
        return self

    @field_validator("fallback_buttons")
    @classmethod
    def known_fallback_buttons(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)) or any(
            button not in SM64_CONTROLLER.buttons for button in value
        ):
            raise ValueError(
                "fallback_buttons must contain unique SM64 controller buttons"
            )
        return value


class Sm64BootManifest(BaseModel):
    """Strict schema for replayable fixture bootstrap data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    game_id: Literal["sm64"]
    game_revision: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]
    controller: Literal["sm64-n64"]
    tick_hz: Literal[30]
    objective: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    segment_attempts: int = Field(ge=1, le=3)
    fallback_max_decisions: int = Field(ge=1, le=32)
    fallback_max_hold_ms: int = Field(ge=MIN_MACRO_MS, le=1_000)
    scene_actions: dict[str, BootMacroSpec]
    routes: dict[str, tuple[RouteSegmentSpec, ...]]

    @model_validator(mode="after")
    def closed_manifest_surface(self) -> "Sm64BootManifest":
        if set(self.scene_actions) != _REQUIRED_SCENE_ACTIONS:
            raise ValueError("scene_actions do not match the closed bootstrap surface")
        if set(self.routes) != _REQUIRED_ROUTES:
            raise ValueError("routes do not match the closed bootstrap surface")
        ids = [segment.id for route in self.routes.values() for segment in route]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("route segment ids must be nonempty and globally unique")
        if any(not route for route in self.routes.values()):
            raise ValueError("every bootstrap route must contain at least one segment")
        return self


@dataclass(frozen=True, slots=True)
class LoadedSm64BootManifest:
    """Validated manifest plus the digest bound into fixture provenance."""

    manifest: Sm64BootManifest
    sha256: str


def load_sm64_boot_manifest() -> LoadedSm64BootManifest:
    """Load and validate the packaged bootstrap manifest without native I/O."""

    target = resources.files(__package__).joinpath(_MANIFEST_RESOURCE)
    try:
        raw = target.read_bytes()
    except (FileNotFoundError, OSError) as error:
        raise Sm64BootstrapError(
            f"cannot read packaged fixture bootstrap {_MANIFEST_RESOURCE!r}: {error}"
        ) from error
    try:
        payload = json.loads(raw.decode("utf-8", errors="strict"))
        manifest = Sm64BootManifest.model_validate(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise Sm64BootstrapError(
            f"packaged fixture bootstrap {_MANIFEST_RESOURCE!r} is invalid: {error}"
        ) from error
    return LoadedSm64BootManifest(
        manifest=manifest,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


class VisibleSm64FixtureScene(BaseModel):
    """Current-pixel scene classifier used only by fixture choreography."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    scene: Sm64FixtureSceneName
    mario_visible: bool = Field(strict=True)
    gameplay_hud_visible: bool = Field(strict=True)
    text_overlay_visible: bool = Field(strict=True)
    pause_word_visible: bool = Field(strict=True)
    lakitu_camera_visible: bool = Field(strict=True)
    actual_bob_omb_landmark_visible: bool = Field(strict=True)
    castle_or_intro_pipe_visible: bool = Field(strict=True)
    course_one_text_visible: bool = Field(strict=True)
    bob_omb_painting_visible: bool = Field(strict=True)
    painting_room_interior_visible: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]

    @model_validator(mode="after")
    def grounded_scene(self) -> "VisibleSm64FixtureScene":
        if self.scene == "playable_bob_omb_battlefield" and not (
            self.mario_visible
            and self.gameplay_hud_visible
            and not self.text_overlay_visible
            and self.actual_bob_omb_landmark_visible
            and not self.castle_or_intro_pipe_visible
        ):
            raise ValueError(
                "playable Bob-omb Battlefield needs Mario, HUD, an actual "
                "landmark, no overlay, and no castle/intro pipe"
            )
        if self.scene in {"castle_path_ready", "castle_doors_close"} and not (
            self.mario_visible
            and self.gameplay_hud_visible
            and not self.text_overlay_visible
            and self.castle_or_intro_pipe_visible
        ):
            raise ValueError(
                "an outdoor castle scene needs Mario, HUD, no overlay, and "
                "visible exterior castle/pipe evidence"
            )
        if self.scene == "castle_lobby" and self.castle_or_intro_pipe_visible:
            raise ValueError("castle_lobby cannot contain exterior evidence")
        if self.scene == "bob_omb_mission_select" and not self.course_one_text_visible:
            raise ValueError(
                "bob_omb_mission_select requires literal COURSE 1 or mission-title "
                "evidence"
            )
        if self.scene == "bob_omb_painting_room" and not (
            self.bob_omb_painting_visible and self.painting_room_interior_visible
        ):
            raise ValueError(
                "bob_omb_painting_room requires the black Bob-omb painting and "
                "its indoor carpet/checkered-platform geometry"
            )
        return self


class WaypointVerdict(BaseModel):
    """Independent current-pixel gate for one fixture route segment."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    at_waypoint: bool = Field(strict=True)
    safe_to_continue: bool = Field(strict=True)
    blocking_text_visible: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]


class VisibleBobOmbTerminal(BaseModel):
    """Strict terminal proof independent from the bootstrap controller."""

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
    def grounded_positive_terminal(self) -> "VisibleBobOmbTerminal":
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
                "playable Bob-omb terminal requires Mario, HUD, recognizable "
                "terrain, an actual landmark, no text, and no castle"
            )
        return self


_SCENE_PROMPT = (
    "Classify only this newest Super Mario 64 framebuffer into exactly one "
    "visible scene. title_screen requires the giant SUPER MARIO 64 logo or "
    "Mario-head title. file_select visibly says SELECT FILE and shows save "
    "portraits and a white glove. dialog_letter_or_save_menu requires visible "
    "letter, dialog, tutorial, or SAVE text. opening_castle_flyover is the "
    "uncontrolled Lakitu exterior cinematic with no text. castle_pipe_cinematic "
    "shows the large green intro pipe or Mario's uncontrolled arrival. "
    "castle_path_ready requires controllable Mario outdoors on the sandy path "
    "with distant castle entrance. castle_doors_close is a later exterior "
    "bridge/ramp approach near gray masonry and the wooden entrance. "
    "castle_lobby requires interior checker floor, red carpets, cloud murals, "
    "stairs, railings, or Toad. bob_omb_painting_room requires both the framed "
    "black-Bob-omb picture and its indoor red-carpet/checkered-platform/low-brick "
    "geometry; Peach stained glass or an exterior castle alcove is false. "
    "bob_omb_mission_select "
    "is the white COURSE 1 screen. bob_omb_loading_or_title_card is a title, "
    "loading, or camera sequence without controllable Mario. pause_overlay "
    "requires the literal word PAUSE. playable_bob_omb_battlefield requires "
    "Mario, gameplay HUD, no text, and an actual visible pink/black Bob-omb, "
    "Chain Chomp/post, wooden bridge/fence, Goomba, cannon, or unmistakable gray "
    "summit. Camera HUD icons are not landmarks. castle masonry, Peach glass, "
    "moat, shore, or the green intro pipe is never Course 1. Set "
    "course_one_text_visible only when literal COURSE 1 or a Course 1 mission "
    "title is readable; castle-arrival tutorial text is false. Set "
    "bob_omb_painting_visible only for the large framed black Bob-omb image, and "
    "painting_room_interior_visible only when its indoor carpet, checkered "
    "platform, or low brick rails are also visible. Set "
    "lakitu_camera_visible only for the large world-space Lakitu/camera, not a "
    "HUD icon. Use unknown unless current pixels positively meet a definition."
)

_TERMINAL_PROMPT = (
    "Act as a blinded capability verifier using only this current SM64 "
    "framebuffer. Judge separately whether Mario's body is visibly present, "
    "the gameplay HUD is visible, and the view contains recognizable Bob-omb "
    "Battlefield terrain and an actual Bob-omb character or landmark. Report "
    "true only when all are visible, no text overlay is present, and Princess "
    "Peach's castle or the intro green pipe is not visible. Title, file select, "
    "castle grounds, lobby, painting room, mission screen, title card, loading, "
    "or a close-up without a recognizable level view are false. The bottom-"
    "right camera/Lakitu HUD icons are never Bob-omb landmarks."
)

_GENERIC_NAV_CONTEXT = (
    "Attached input is exactly one newest canonical framebuffer. There is no "
    "RAM, coordinate, telemetry, prior action, or hidden-state input."
)
_LOBBY_ROUTE_ENTRY = (
    "Pixels positively show Mario just inside the castle entrance or in the main "
    "lobby: red carpet and interior stone walls plus either the wooden entrance "
    "doors or the open checker floor, cloud murals, central stairs/railings, or "
    "Toad are visible. Exterior sky, outdoor castle grounds, stained glass viewed "
    "from outdoors, and the rear courtyard are false."
)
_PAINTING_ROUTE_ENTRY = (
    "Pixels positively show Mario inside the Bob-omb painting room with both the "
    "large framed black-Bob-omb painting and its indoor red carpet, checkered "
    "platform, or low brick rails. Princess Peach stained glass, an exterior "
    "alcove, or castle masonry without the room geometry is false."
)
_BLOCKING_GAMEPLAY_TEXT = (
    "A large dialog, tutorial, sign, locked-door message, or other text box is "
    "visibly covering the gameplay view. The literal PAUSE menu, ordinary HUD "
    "digits, and bottom-right camera icons alone are false."
)


def _owned_frame(observation: Observation) -> np.ndarray:
    if not isinstance(observation, Observation):
        raise TypeError("device must return the canonical Observation contract")
    source = (
        observation.frame_hi_u8
        if observation.frame_hi_u8 is not None
        else observation.frame_u8
    )
    frame = np.array(source, dtype=np.uint8, copy=True, order="C")
    if frame.shape not in _CANONICAL_FRAME_SHAPES:
        raise Sm64BootstrapError(f"unexpected canonical frame shape {frame.shape!r}")
    frame.setflags(write=False)
    return frame


def _is_near_black(frame: np.ndarray) -> bool:
    bright = np.max(frame, axis=2) > 24
    return bool(np.count_nonzero(bright) <= bright.size // 500)


@dataclass(slots=True)
class _RunBudget:
    max_simulated_ms: int
    max_decisions: int
    simulated_ms: int = 0
    decisions: int = 0
    last_target: str | None = None

    def status(self) -> PilotRunStatus | None:
        if self.simulated_ms >= self.max_simulated_ms:
            return PilotRunStatus.SIM_TIME_BUDGET
        if self.decisions >= self.max_decisions:
            return PilotRunStatus.DECISION_BUDGET
        return None

    def charge_reset_tick(self) -> None:
        self.simulated_ms += (1_000 + SM64_NATIVE_HZ - 1) // SM64_NATIVE_HZ

    def execute(
        self,
        device: GameDevice,
        compiler: MacroCompiler,
        command: object,
    ) -> Observation:
        if self.decisions >= self.max_decisions:
            raise _BudgetStop(PilotRunStatus.DECISION_BUDGET)
        actions = compiler.compile(command)  # type: ignore[arg-type]
        frames = sum(action.chunk_len for action in actions)
        duration_ms = (frames * 1_000 + compiler.tick_hz - 1) // compiler.tick_hz
        if self.simulated_ms + duration_ms > self.max_simulated_ms:
            raise _BudgetStop(PilotRunStatus.SIM_TIME_BUDGET)
        for action in actions:
            device.write(action)
        self.simulated_ms += duration_ms
        self.decisions += 1
        self.last_target = command.target  # type: ignore[attr-defined]
        observation = device.read()
        if not isinstance(observation, Observation):
            raise TypeError("device must return the canonical Observation contract")
        return observation


class _BudgetStop(Exception):
    def __init__(self, status: PilotRunStatus) -> None:
        self.status = status
        super().__init__(status.value)


class Sm64FixtureBootstrap:
    """Interpret the fixture manifest with checkpointed pixel gates."""

    def __init__(
        self,
        client: StructuredCultureClient,
        loaded: LoadedSm64BootManifest | None = None,
    ) -> None:
        self._client = client
        self.loaded_manifest = load_sm64_boot_manifest() if loaded is None else loaded
        self._manifest = self.loaded_manifest.manifest
        self._compiler = MacroCompiler(SM64_CONTROLLER, tick_hz=SM64_NATIVE_HZ)
        self._phase = "boot"
        self._grounds_instruction_seen = False
        self._pre_camera_completed = False
        self._bridge_camera_seen = False
        self._post_camera_completed = False
        self._last_waypoint_evidence = "no waypoint verdict was returned"
        self._last_blocking_text_visible = False
        configured_debug = os.environ.get(_DEBUG_DIR_ENV)
        self._debug_dir = (
            None
            if configured_debug is None
            else Path(configured_debug).expanduser().resolve()
        )
        self._debug_sequence = 0
        if self._debug_dir is not None:
            self._debug_dir.mkdir(parents=True, exist_ok=True)
        self._menu_prompt = render_prompt(
            PromptName.MENU_PILOT,
            objective=self._manifest.objective,
            available_actions=sm64_macro_contract(),
            visual_context=_GENERIC_NAV_CONTEXT,
        )

    def _debug_frame(self, label: str, observation: Observation) -> None:
        if self._debug_dir is None:
            return
        self._debug_sequence += 1
        safe_label = "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in label
        )
        target = self._debug_dir / f"{self._debug_sequence:04d}-{safe_label}.png"
        Image.fromarray(_owned_frame(observation), mode="RGB").save(target)

    def run(
        self,
        device: GameDevice,
        *,
        max_simulated_ms: int,
        max_decisions: int,
    ) -> PilotRunResult:
        """Reach a strictly verified playable Course 1 view within hard bounds."""

        for name, value in (
            ("max_simulated_ms", max_simulated_ms),
            ("max_decisions", max_decisions),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        budget = _RunBudget(max_simulated_ms, max_decisions)
        observation = device.read()
        if not isinstance(observation, Observation):
            raise TypeError("device must return the canonical Observation contract")

        try:
            while budget.status() is None:
                frame = _owned_frame(observation)
                if _is_near_black(frame):
                    observation = self._execute_scene_action(
                        device, budget, "neutral_wait"
                    )
                    continue

                scene = self._classify_scene(observation)
                name = scene.scene
                _progress(
                    f"scene {name} in phase {self._phase}: "
                    f"{scene.visible_evidence}"
                )
                if name == "title_screen":
                    observation = self._execute_scene_action(
                        device, budget, "title_screen"
                    )
                    continue
                if name == "file_select":
                    self._phase = "intro"
                    observation = self._execute_scene_action(
                        device, budget, "file_select"
                    )
                    continue
                if name == "pause_overlay" and scene.pause_word_visible:
                    observation = self._execute_scene_action(
                        device, budget, "close_pause"
                    )
                    continue
                if name == "dialog_letter_or_save_menu" or scene.text_overlay_visible:
                    if self._phase == "grounds" and scene.lakitu_camera_visible:
                        self._bridge_camera_seen = True
                    elif self._phase == "grounds" and not self._pre_camera_completed:
                        self._grounds_instruction_seen = True
                    observation = self._execute_scene_action(
                        device, budget, "advance_dialog"
                    )
                    continue
                if name == "bob_omb_mission_select":
                    self._phase = "course_loading"
                    observation = self._execute_scene_action(
                        device, budget, "select_mission"
                    )
                    continue
                if name in {
                    "opening_castle_flyover",
                    "castle_pipe_cinematic",
                    "bob_omb_loading_or_title_card",
                }:
                    if name == "opening_castle_flyover":
                        self._phase = "intro"
                    elif name == "castle_pipe_cinematic":
                        self._phase = "grounds"
                    elif self._phase in {"painting", "course_loading", "bob_omb"}:
                        self._phase = "course_loading"
                    observation = self._execute_scene_action(
                        device, budget, "cinematic_wait"
                    )
                    continue

                if (
                    self._phase == "grounds"
                    and scene.lakitu_camera_visible
                    and not self._bridge_camera_seen
                ):
                    self._bridge_camera_seen = True
                    observation = self._execute_scene_action(
                        device, budget, "neutral_wait"
                    )
                    continue
                if (
                    self._phase == "grounds"
                    and self._bridge_camera_seen
                    and not self._post_camera_completed
                    and not scene.text_overlay_visible
                ):
                    if self._waypoint_matches(
                        observation,
                        _BLOCKING_GAMEPLAY_TEXT,
                        require_safe=False,
                        allow_blocking_text=True,
                    ):
                        observation = self._execute_scene_action(
                            device,
                            budget,
                            "advance_dialog",
                        )
                        continue
                    observation = self._run_route(
                        device, observation, "grounds_post_camera", budget
                    )
                    self._post_camera_completed = True
                    continue
                if (
                    self._phase == "grounds"
                    and self._grounds_instruction_seen
                    and not self._pre_camera_completed
                    and not scene.text_overlay_visible
                ):
                    observation = self._run_route(
                        device, observation, "grounds_pre_camera", budget
                    )
                    self._pre_camera_completed = True
                    # The route's final destination is independently verified
                    # as the bridge/camera waypoint. Treat that stronger pixel
                    # evidence as phase progress even if the coarse scene model
                    # does not separately recognize Lakitu on the next frame.
                    self._bridge_camera_seen = True
                    # The final route waypoint now positively proves the fresh-
                    # save Lakitu tutorial is on screen.  Advance it once, then
                    # let the next loop independently confirm whether any text
                    # remains before the post-camera route can begin.
                    observation = self._execute_scene_action(
                        device,
                        budget,
                        "advance_dialog",
                    )
                    continue
                if name == "castle_lobby":
                    if self._phase not in {"grounds", "lobby"}:
                        observation = self._generic_menu_step(
                            device,
                            observation,
                            budget,
                            correction=(
                                "The coarse classifier reported castle_lobby "
                                f"during phase {self._phase!r}; do not restart "
                                "lobby choreography from this ambiguous frame."
                            ),
                        )
                        continue
                    if not self._waypoint_matches(observation, _LOBBY_ROUTE_ENTRY):
                        observation = self._generic_menu_step(
                            device,
                            observation,
                            budget,
                            correction=(
                                "An independent pixel gate rejected the apparent "
                                "castle lobby. Do not start a memorized route; "
                                "continue from the current visible scene."
                            ),
                        )
                        continue
                    self._phase = "lobby"
                    observation = self._run_route(
                        device, observation, "lobby_to_painting", budget
                    )
                    self._phase = "painting"
                    if not self._waypoint_matches(
                        observation,
                        _PAINTING_ROUTE_ENTRY,
                    ):
                        observation = self._ground_nav_until(
                            device,
                            observation,
                            budget,
                            waypoint=_PAINTING_ROUTE_ENTRY,
                            label="painting_route_entry",
                            allowed_buttons=("A",),
                            max_decisions=self._manifest.fallback_max_decisions,
                            max_hold_ms=self._manifest.fallback_max_hold_ms,
                        )
                    observation = self._run_route(
                        device,
                        observation,
                        "painting_to_mission",
                        budget,
                    )
                    self._phase = "course_loading"
                    continue
                if name == "bob_omb_painting_room":
                    if not self._waypoint_matches(
                        observation,
                        _PAINTING_ROUTE_ENTRY,
                    ):
                        observation = self._generic_menu_step(
                            device,
                            observation,
                            budget,
                            correction=(
                                "An independent pixel gate rejected the apparent "
                                "Bob-omb painting room. Do not start a memorized "
                                "route; continue from the current visible scene."
                            ),
                        )
                        continue
                    self._phase = "painting"
                    observation = self._run_route(
                        device, observation, "painting_to_mission", budget
                    )
                    self._phase = "course_loading"
                    continue
                if name == "playable_bob_omb_battlefield":
                    if self._phase in {"course_loading", "bob_omb"} and (
                        self._terminal_is_playable(observation)
                    ):
                        self._phase = "bob_omb"
                        return PilotRunResult(
                            status=PilotRunStatus.MODEL_DECLARED_DONE,
                            decisions=budget.decisions,
                            simulated_ms=budget.simulated_ms,
                            last_target=(
                                "visibly playable Bob-omb Battlefield with an "
                                "actual landmark"
                            ),
                        )
                    observation = self._generic_menu_step(
                        device,
                        observation,
                        budget,
                        correction=(
                            "A separate pixel verifier rejected the apparent "
                            "terminal. Continue until a clear Course 1 landmark "
                            "and Mario's HUD are both visible."
                        ),
                    )
                    continue

                if (
                    name in {"castle_path_ready", "castle_doors_close"}
                    and self._phase == "grounds"
                    and not self._grounds_instruction_seen
                ):
                    observation = self._execute_scene_action(
                        device,
                        budget,
                        "neutral_wait",
                    )
                    continue
                if (
                    name == "unknown"
                    and self._phase == "intro"
                    and not scene.mario_visible
                    and not scene.gameplay_hud_visible
                    and not scene.text_overlay_visible
                ):
                    observation = self._execute_scene_action(
                        device,
                        budget,
                        "cinematic_wait",
                    )
                    continue
                if (
                    name == "unknown"
                    and self._phase == "grounds"
                    and scene.mario_visible
                    and scene.gameplay_hud_visible
                    and not self._grounds_instruction_seen
                ):
                    observation = self._execute_scene_action(
                        device,
                        budget,
                        "neutral_wait",
                    )
                    continue

                observation = self._generic_menu_step(
                    device,
                    observation,
                    budget,
                    correction=(
                        f"The newest scene classifier reported {name!r} with "
                        f"evidence: {scene.visible_evidence}. Continue toward the "
                        "objective from only these pixels."
                    ),
                )
        except _BudgetStop as stop:
            status = stop.status
        else:
            status = budget.status() or PilotRunStatus.DECISION_BUDGET
        return PilotRunResult(
            status=status,
            decisions=budget.decisions,
            simulated_ms=budget.simulated_ms,
            last_target=budget.last_target,
        )

    def _classify_scene(self, observation: Observation) -> VisibleSm64FixtureScene:
        return self._client.complete_model(
            (_owned_frame(observation),),
            _SCENE_PROMPT,
            VisibleSm64FixtureScene,
            max_tokens=192,
        )

    def _required_scene_matches(
        self,
        observation: Observation,
        required_scene: Sm64FixtureSceneName,
    ) -> bool:
        matches = 0
        for sample in range(_WAYPOINT_SAMPLES):
            try:
                response = self._classify_scene(observation)
            except CultureOutputError:
                self._last_waypoint_evidence = (
                    "structured required-scene output was invalid"
                )
            else:
                self._last_waypoint_evidence = response.visible_evidence
                if response.scene == required_scene:
                    matches += 1
            remaining = _WAYPOINT_SAMPLES - sample - 1
            if (
                matches >= _WAYPOINT_REQUIRED
                or matches + remaining < _WAYPOINT_REQUIRED
            ):
                break
        if matches < _WAYPOINT_REQUIRED:
            self._last_waypoint_evidence = (
                f"required scene {required_scene!r} was not independently "
                f"visible: {self._last_waypoint_evidence}"
            )
            return False
        return True

    def _terminal_is_playable(self, observation: Observation) -> bool:
        for _sample in range(_TERMINAL_SAMPLES):
            try:
                response = self._client.complete_model(
                    (_owned_frame(observation),),
                    _TERMINAL_PROMPT,
                    VisibleBobOmbTerminal,
                    max_tokens=256,
                )
            except CultureOutputError:
                return False
            if not (
                response.mario_visible
                and response.gameplay_hud_visible
                and response.recognizable_battlefield_view
                and response.bob_omb_landmark_visible
                and not response.text_overlay_visible
                and not response.castle_or_intro_pipe_visible
                and response.in_bob_omb_battlefield
            ):
                return False
        return True

    def _manifest_command(self, spec: BootMacroSpec) -> object:
        return self._compiler.response_model.model_validate(
            {
                "stick": spec.stick,
                "hold_ms": spec.hold_ms,
                "press": spec.press,
                "hold": (),
                "target": spec.target,
                "declared_done": False,
            }
        )

    def _execute_scene_action(
        self,
        device: GameDevice,
        budget: _RunBudget,
        name: str,
    ) -> Observation:
        return budget.execute(
            device,
            self._compiler,
            self._manifest_command(self._manifest.scene_actions[name]),
        )

    def _restore(
        self,
        device: GameDevice,
        slot: str,
        budget: _RunBudget,
    ) -> Observation:
        device.reset(ResetTier.A, slot)
        budget.charge_reset_tick()
        if budget.simulated_ms > budget.max_simulated_ms:
            raise _BudgetStop(PilotRunStatus.SIM_TIME_BUDGET)
        observation = device.read()
        if not isinstance(observation, Observation):
            raise TypeError("device must return the canonical Observation contract")
        if observation.frame_hi_u8 is None:
            raise Sm64BootstrapError(
                "fixture checkpoint restore did not force a high-resolution frame"
            )
        return observation

    def _run_route(
        self,
        device: GameDevice,
        observation: Observation,
        route_name: str,
        budget: _RunBudget,
    ) -> Observation:
        for segment in self._manifest.routes[route_name]:
            if segment.allow_preexisting and self._waypoint_matches(
                observation,
                segment.expected_after,
                require_safe=segment.require_safe_to_continue,
                allow_blocking_text=segment.allow_blocking_text,
                required_scene=segment.required_scene,
            ):
                _progress(
                    f"route {route_name}: waypoint {segment.id} was already "
                    "visible; skipped scripted candidate"
                )
                continue
            _progress(f"route {route_name}: trying segment {segment.id}")
            verified_source_slot = device.save_state()
            source_slot = verified_source_slot
            accepted = False
            failed_candidates = 0
            overlay_replays = 0
            candidate_number = 0
            restore_before_candidate = False
            if segment.retry_actions:
                scripted_candidates: tuple[BootMacroSpec, ...] = (
                    segment,
                    *segment.retry_actions,
                )
            else:
                scripted_candidates = (segment,) * self._manifest.segment_attempts
            while failed_candidates < len(scripted_candidates):
                candidate_number += 1
                candidate = scripted_candidates[failed_candidates]
                # Preserve the continuous calibrated trajectory on the first
                # attempt.  The public restore path advances one neutral native
                # tick, so it belongs only on an actual retry.
                if restore_before_candidate:
                    observation = self._restore(device, source_slot, budget)
                observation = budget.execute(
                    device, self._compiler, self._manifest_command(candidate)
                )
                self._debug_frame(
                    f"{route_name}-{segment.id}-script-{candidate_number}",
                    observation,
                )
                if self._waypoint_matches(
                    observation,
                    segment.expected_after,
                    require_safe=segment.require_safe_to_continue,
                    allow_blocking_text=segment.allow_blocking_text,
                    required_scene=segment.required_scene,
                ):
                    accepted = True
                    _progress(
                        f"route {route_name}: verified {segment.id} "
                        f"on scripted candidate {candidate_number}"
                    )
                    break
                if (
                    self._last_blocking_text_visible
                    and not segment.allow_blocking_text
                ):
                    if not segment.clear_blocking_text:
                        failed_candidates += 1
                        restore_before_candidate = True
                        _progress(
                            f"route {route_name}: rejected unexpected blocking "
                            f"text for {segment.id}: "
                            f"{self._last_waypoint_evidence}"
                        )
                        continue
                    if overlay_replays >= 3:
                        source_slot = verified_source_slot
                        failed_candidates = len(scripted_candidates)
                        _progress(
                            f"route {route_name}: {segment.id} repeatedly "
                            "triggered blocking text after three bounded clears; "
                            "using VLM fallback from the verified source"
                        )
                        break
                    overlay_replays += 1
                    _progress(
                        f"route {route_name}: clearing blocking text after "
                        f"{segment.id} scripted candidate {candidate_number}"
                    )
                    observation = self._clear_blocking_text(
                        device,
                        observation,
                        budget,
                        label=f"{route_name}-{segment.id}",
                    )
                    _matched_after_clear, safe_after_clear = self._waypoint_status(
                        observation,
                        segment.expected_after,
                        require_safe=False,
                        allow_blocking_text=False,
                        required_scene=segment.required_scene,
                    )
                    clear_evidence = self._last_waypoint_evidence
                    guard_matches = True
                    if segment.fallback_guard is not None:
                        guard_matches = self._waypoint_matches(
                            observation,
                            segment.fallback_guard,
                            require_safe=True,
                        )
                        if not guard_matches:
                            clear_evidence = self._last_waypoint_evidence
                    if not safe_after_clear or not guard_matches:
                        failed_candidates += 1
                        restore_before_candidate = True
                        self._last_waypoint_evidence = clear_evidence
                        _progress(
                            f"route {route_name}: rejected cleared state for "
                            f"{segment.id}: {clear_evidence}"
                        )
                        continue
                    # A dialog can swallow part or all of the candidate action.
                    # Checkpoint only an independently safe, unobscured state and
                    # replay this same segment instead of accepting pixels exposed
                    # merely by dismissing the dialog.
                    source_slot = device.save_state()
                    restore_before_candidate = False
                    continue
                failed_candidates += 1
                restore_before_candidate = True
                _progress(
                    f"route {route_name}: rejected {segment.id} scripted "
                    f"candidate {candidate_number}: {self._last_waypoint_evidence}"
                )
            if accepted:
                continue
            observation = self._restore(device, source_slot, budget)
            _progress(
                f"route {route_name}: falling back to pixel-grounded VLM "
                f"navigation for {segment.id}"
            )
            try:
                observation = self._ground_nav_until(
                    device,
                    observation,
                    budget,
                    waypoint=segment.expected_after,
                    label=segment.id,
                    allowed_buttons=segment.fallback_buttons,
                    max_decisions=(
                        segment.fallback_max_decisions
                        or self._manifest.fallback_max_decisions
                    ),
                    max_hold_ms=(
                        segment.fallback_max_hold_ms
                        or self._manifest.fallback_max_hold_ms
                    ),
                    allow_stick=any(
                        candidate.stick != (0.0, 0.0)
                        for candidate in scripted_candidates
                    ),
                    require_safe=segment.require_safe_to_continue,
                    allow_blocking_text=segment.allow_blocking_text,
                    guard=segment.fallback_guard,
                    required_scene=segment.required_scene,
                )
            except Sm64BootstrapError:
                self._restore(device, verified_source_slot, budget)
                raise
        return observation

    def _clear_blocking_text(
        self,
        device: GameDevice,
        observation: Observation,
        budget: _RunBudget,
        *,
        label: str,
    ) -> Observation:
        for page in range(1, 4):
            observation = self._execute_scene_action(
                device,
                budget,
                "advance_dialog",
            )
            self._debug_frame(f"{label}-overlay-{page}", observation)
            if not self._waypoint_matches(
                observation,
                _BLOCKING_GAMEPLAY_TEXT,
                require_safe=False,
                allow_blocking_text=True,
            ):
                return observation
        raise Sm64BootstrapError(
            f"blocking gameplay text for {label!r} remained visible after "
            "three bounded dismissals"
        )

    def _waypoint_matches(
        self,
        observation: Observation,
        waypoint: str,
        *,
        require_safe: bool = True,
        allow_blocking_text: bool = False,
        required_scene: Sm64FixtureSceneName | None = None,
    ) -> bool:
        matched, _safe = self._waypoint_status(
            observation,
            waypoint,
            require_safe=require_safe,
            allow_blocking_text=allow_blocking_text,
            required_scene=required_scene,
        )
        return matched

    def _waypoint_status(
        self,
        observation: Observation,
        waypoint: str,
        *,
        require_safe: bool = True,
        allow_blocking_text: bool = False,
        required_scene: Sm64FixtureSceneName | None = None,
    ) -> tuple[bool, bool]:
        prompt = (
            "Judge only this one current Super Mario 64 framebuffer. The required "
            f"visible waypoint is: {waypoint} Report at_waypoint true only when "
            "the described evidence is positively visible now. Report "
            "safe_to_continue true only when Mario is not visibly stuck against "
            "a wall, rail, tree, moat, or wrong doorway and no blocking text is "
            "present. Report blocking_text_visible independently whenever a "
            "large dialog, tutorial, sign, locked-door message, or other text box "
            "covers gameplay, even when the waypoint itself requires that text. "
            "Do not infer progress from likely timing."
        )
        matches = 0
        safe_samples = 0
        blocking_samples = 0
        for sample in range(_WAYPOINT_SAMPLES):
            try:
                result = self._client.complete_model(
                    (_owned_frame(observation),),
                    prompt,
                    WaypointVerdict,
                    max_tokens=128,
                )
            except CultureOutputError:
                matched = False
                safe = False
                blocking = False
                self._last_waypoint_evidence = "structured waypoint output was invalid"
            else:
                matched = result.at_waypoint and (
                    result.safe_to_continue or not require_safe
                ) and (allow_blocking_text or not result.blocking_text_visible)
                safe = result.safe_to_continue
                blocking = result.blocking_text_visible
                self._last_waypoint_evidence = result.visible_evidence
            if matched:
                matches += 1
            if safe:
                safe_samples += 1
            if blocking:
                blocking_samples += 1
            remaining = _WAYPOINT_SAMPLES - sample - 1
            match_decided = (
                matches >= _WAYPOINT_REQUIRED
                or matches + remaining < _WAYPOINT_REQUIRED
            )
            safety_decided = (
                safe_samples >= _WAYPOINT_REQUIRED
                or safe_samples + remaining < _WAYPOINT_REQUIRED
            )
            blocking_decided = (
                blocking_samples >= _WAYPOINT_REQUIRED
                or blocking_samples + remaining < _WAYPOINT_REQUIRED
            )
            if match_decided and safety_decided and blocking_decided:
                break
        self._last_blocking_text_visible = (
            blocking_samples >= _WAYPOINT_REQUIRED
        )
        waypoint_matches = matches >= _WAYPOINT_REQUIRED
        if waypoint_matches and required_scene is not None:
            waypoint_matches = self._required_scene_matches(
                observation,
                required_scene,
            )
        return waypoint_matches, safe_samples >= _WAYPOINT_REQUIRED

    def _ground_nav_until(
        self,
        device: GameDevice,
        observation: Observation,
        budget: _RunBudget,
        *,
        waypoint: str,
        label: str,
        allowed_buttons: tuple[str, ...],
        max_decisions: int,
        max_hold_ms: int,
        allow_stick: bool = True,
        require_safe: bool = True,
        allow_blocking_text: bool = False,
        guard: str | None = None,
        required_scene: Sm64FixtureSceneName | None = None,
    ) -> Observation:
        target_matches = self._waypoint_matches(
            observation,
            waypoint,
            require_safe=require_safe,
            allow_blocking_text=allow_blocking_text,
            required_scene=required_scene,
        )
        guard_matches = guard is None or self._waypoint_matches(
            observation,
            guard,
            require_safe=require_safe,
            allow_blocking_text=allow_blocking_text,
        )
        if target_matches and guard_matches:
            return observation
        allowed = frozenset(allowed_buttons)
        correction = ""
        for decision in range(1, max_decisions + 1):
            prompt = (
                "Use only this one current Super Mario 64 framebuffer. Navigate "
                "cautiously toward this immediately visible waypoint: "
                f"{waypoint} Return exactly one controller macro, inspect new "
                f"pixels after it, use hold_ms at most {max_hold_ms}, and never "
                "declare_done. Positive x moves right and positive y moves "
                    "forward. Permitted buttons for this waypoint are "
                f"{json.dumps(sorted(allowed))}; use no other button. The target "
                "must name current visible evidence, not hidden position. If "
                "Mario is visibly airborne, use a neutral, buttonless wait until "
                "he lands instead of jumping again."
                f"{correction}"
            )
            proposed = self._client.complete_model(
                (_owned_frame(observation),),
                prompt,
                self._compiler.response_model,
                max_tokens=192,
            )
            press = tuple(button for button in proposed.press if button in allowed)
            hold = tuple(button for button in proposed.hold if button in allowed)
            command = self._compiler.response_model.model_validate(
                {
                    "stick": proposed.stick if allow_stick else (0.0, 0.0),
                    "hold_ms": min(max_hold_ms, proposed.hold_ms),
                    "press": () if proposed.declared_done else press,
                    "hold": () if proposed.declared_done else hold,
                    "target": f"pixel-grounded {label}: {proposed.target}",
                    "declared_done": False,
                }
            )
            _progress(
                f"VLM navigation proposing {label} step {decision}: "
                f"stick={command.stick}, hold_ms={command.hold_ms}, "
                f"press={command.press}, hold={command.hold}"
            )
            safe_slot = device.save_state()
            observation = budget.execute(device, self._compiler, command)
            if press or hold:
                settle = self._compiler.response_model.model_validate(
                    {
                        "stick": (0.0, 0.0),
                        "hold_ms": 500,
                        "press": (),
                        "hold": (),
                        "target": f"settle after pixel-grounded {label} button step",
                        "declared_done": False,
                    }
                )
                observation = budget.execute(device, self._compiler, settle)
            self._debug_frame(f"{label}-vlm-{decision}", observation)
            matched, safe = self._waypoint_status(
                observation,
                waypoint,
                require_safe=require_safe,
                allow_blocking_text=allow_blocking_text,
                required_scene=required_scene,
            )
            evidence = self._last_waypoint_evidence
            guard_matches = True
            if guard is not None:
                guard_matches = self._waypoint_matches(
                    observation,
                    guard,
                    require_safe=require_safe,
                    allow_blocking_text=allow_blocking_text,
                )
                if not guard_matches:
                    evidence = self._last_waypoint_evidence
            if matched and guard_matches:
                _progress(f"VLM navigation verified waypoint {label}")
                return observation
            if not safe or not guard_matches:
                observation = self._restore(device, safe_slot, budget)
                correction = (
                    " The previous proposal was rolled back because the next "
                    f"pixels left the safe route envelope: {evidence}. Choose a "
                    "different, shorter direction from the restored frame."
                )
                _progress(
                    f"VLM navigation rejected and rolled back {label} step "
                    f"{decision}: {evidence}"
                )
            else:
                correction = (
                    " The previous safe step did not yet reach the waypoint. "
                    f"Newest visible evidence: {evidence}."
                )
                _progress(
                    f"VLM navigation kept safe {label} step {decision}: {evidence}"
                )
        raise Sm64BootstrapError(
            f"fixture segment {label!r} exhausted bounded VLM ground navigation "
            f"before pixels verified waypoint {waypoint!r}; last visible "
            f"evidence: {self._last_waypoint_evidence}"
        )

    def _generic_menu_step(
        self,
        device: GameDevice,
        observation: Observation,
        budget: _RunBudget,
        *,
        correction: str,
    ) -> Observation:
        command = self._client.complete_model(
            (_owned_frame(observation),),
            f"{self._menu_prompt}\n{correction}",
            self._compiler.response_model,
            max_tokens=192,
        )
        if command.declared_done:
            command = self._compiler.response_model.model_validate(
                {
                    "stick": (0.0, 0.0),
                    "hold_ms": 1_000,
                    "press": (),
                    "hold": (),
                    "target": "terminal rejected; wait for new visible evidence",
                    "declared_done": False,
                }
            )
        return budget.execute(device, self._compiler, command)


def vlm_ground_nav_to_waypoint(
    client: StructuredCultureClient,
    device: GameDevice,
    *,
    waypoint: str,
    allowed_buttons: tuple[str, ...] = (),
    max_simulated_ms: int = 30_000,
    max_decisions: int = 30,
) -> Observation:
    """Fixture-only, single-frame closed-loop navigation with no fixed route."""

    if not isinstance(waypoint, str) or not waypoint.strip():
        raise ValueError("waypoint must be non-blank")
    for name, value in (
        ("max_simulated_ms", max_simulated_ms),
        ("max_decisions", max_decisions),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    loaded = load_sm64_boot_manifest()
    bootstrap = Sm64FixtureBootstrap(client, loaded)
    budget = _RunBudget(max_simulated_ms, max_decisions)
    observation = device.read()
    if not isinstance(observation, Observation):
        raise TypeError("device must return the canonical Observation contract")
    return bootstrap._ground_nav_until(
        device,
        observation,
        budget,
        waypoint=waypoint.strip(),
        label="fixture_waypoint",
        allowed_buttons=allowed_buttons,
        max_decisions=max_decisions,
        max_hold_ms=loaded.manifest.fallback_max_hold_ms,
        allow_stick=True,
        require_safe=True,
        allow_blocking_text=False,
    )


__all__ = [
    "BootMacroSpec",
    "LoadedSm64BootManifest",
    "RouteSegmentSpec",
    "Sm64BootManifest",
    "Sm64BootstrapError",
    "Sm64FixtureBootstrap",
    "VisibleBobOmbTerminal",
    "VisibleSm64FixtureScene",
    "WaypointVerdict",
    "load_sm64_boot_manifest",
    "vlm_ground_nav_to_waypoint",
]
