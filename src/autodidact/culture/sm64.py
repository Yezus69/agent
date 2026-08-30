"""Thin SM64 wiring for culture prompts and the universal macro pilot."""

from __future__ import annotations

from collections import deque
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from autodidact.contracts import Observation
from autodidact.device.sm64 import SM64_NATIVE_HZ

from .macros import (
    MAX_MACRO_MS,
    MIN_MACRO_MS,
    MacroCommand,
    MacroCompiler,
    SM64_CONTROLLER,
)
from .pilot import (
    MenuPilot,
    PilotDecision,
    SeedPlayer,
    StructuredCultureClient,
    TerminalVerifier,
)
from .prompts import PromptName, render_prompt


SM64_MENU_OBJECTIVE = (
    "From a fresh boot, select a visible save file, enter the castle, and reach "
    "a visually confirmed playable Bob-omb Battlefield scene."
)
_VISUAL_CONTEXT = (
    "Attached images are recent canonical framebuffer observations in oldest-to-"
    "newest order. There is no game state or telemetry beyond these pixels."
)
_MENU_TERMINAL_SAMPLES = 3
_CANONICAL_FRAME_SHAPES = frozenset({(90, 160, 3), (360, 640, 3)})
SM64_HUD_CROP_BOXES = (
    ("coin_count", (0.5, 0.0, 0.75, 0.25)),
    ("star_count", (0.75, 0.0, 1.0, 0.25)),
)
_HUD_HORIZONTAL_BOUNDS = {
    field: (box[0], box[2]) for field, box in SM64_HUD_CROP_BOXES
}
_MENU_TERMINAL_PROMPT = (
    "Act as a blinded capability verifier using only this current SM64 "
    "framebuffer. Judge separately whether Mario's body is visibly present, "
    "the gameplay HUD is visible, and the view contains recognizable Bob-omb "
    "Battlefield terrain and at least one Bob-omb-specific character or landmark. "
    "Also report whether Princess Peach's castle or the intro green pipe is "
    "visible. Set the overall result true only when Mario, HUD, recognizable "
    "battlefield, and a Bob-omb landmark are true and castle/pipe is false. "
    "Gray castle masonry, a red tile roof, Peach's stained-glass window, moat, "
    "bridge, or green intro pipe always means castle grounds and false. The title screen, file "
    "select, Princess letter, opening Lakitu castle flyover, castle grounds, "
    "lobby, painting room, mission screen, title card, loading transition, "
    "and a close-up without a recognizable level view are false. You are not "
    "given the acting model's stop decision. The bottom-right camera and "
    "Lakitu-head HUD icons are not Bob-omb landmarks. Require an actual visible "
    "pink or black Bob-omb, Chain Chomp/post, wooden bridge or fence, Goomba, "
    "cannon, or unmistakable gray summit."
)

Sm64MenuSceneName = Literal[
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

_MENU_SCENE_PROMPT = (
    "Classify only the newest attached Super Mario 64 framebuffer into exactly "
    "one visible scene. Use title_screen only for the giant SUPER MARIO 64 logo "
    "or Mario-head title. file_select visibly says SELECT FILE and shows save "
    "portraits and a white glove. dialog_letter_or_save_menu requires visible "
    "letter, dialog, tutorial, or SAVE text. opening_castle_flyover is the "
    "uncontrolled Lakitu exterior cinematic with no text. castle_pipe_cinematic "
    "shows the large green intro pipe or Mario's uncontrolled arrival. "
    "castle_path_ready requires Mario visibly controllable from behind on the "
    "outdoor sandy path with the distant dark castle entrance centered; when "
    "those features are visible this is mandatory even though no Course 1 "
    "landmark exists. castle_doors_close covers any later outdoor bridge or "
    "ramp approach beside gray castle masonry once the small wooden entrance "
    "doors or their recessed stone arch are visible. Gray exterior masonry, "
    "blue sky, bridge walls, moat, or red roof can never be castle_lobby. "
    "castle_lobby requires the interior checker floor, red carpets, cloud "
    "murals, stairs, railings, or Toad. bob_omb_painting_room requires the "
    "interior room's framed picture of black Bob-ombs and its carpet/checkered "
    "platform. bob_omb_mission_select is the white COURSE 1 screen with a blue "
    "star and BOB-OMB BATTLEFIELD text. bob_omb_loading_or_title_card is a course "
    "title/loading/camera sequence without controllable Mario. pause_overlay "
    "requires the literal word PAUSE visibly over gameplay. Set "
    "pause_word_visible true only when those PAUSE letters are visible; "
    "tutorial text saying 'Press A to resume play' is not the PAUSE overlay. "
    "playable_bob_omb_battlefield "
    "requires Mario's body, the gameplay HUD, no text overlay, and an actual "
    "visible pink/black Bob-omb or another unmistakable Course 1 landmark such "
    "as the Chain Chomp/post, wooden bridge/fence, Goomba, cannon, or gray "
    "summit. The bottom-right camera and Lakitu-head HUD icons never count as a "
    "landmark. Set castle_or_intro_pipe_visible true for either outdoor castle "
    "scene above and false for the interior lobby. Set lakitu_camera_visible "
    "true only when the large yellow Lakitu and/or his held camera is visibly "
    "present in the world; the small bottom-right camera HUD icon is false. "
    "Castle masonry, Peach glass, moat, sandy shore, a covered "
    "castle-grounds cannon, or the green intro pipe is not Course 1. Use unknown "
    "when the pixels do not positively meet one definition. Report literal "
    "visible evidence, not the likely next or previous state."
)

_GROUND_NAV_PROMPT = (
    "Use only this current Super Mario 64 framebuffer. Mario is outside Peach's "
    "castle and must reach the actual orange wooden double doors without entering "
    "the moat. Navigate around the center tree and around the open sand end of a "
    "raised gray bridge side wall before turning onto its walkable gray surface. "
    "Choose exactly one cautious buttonless controller step of at most 1000 ms, "
    "then inspect new pixels. Positive x moves right and positive y moves forward. "
    "Never press or hold a button and never declare done. Name the immediate visible "
    "waypoint in target."
)

_NEUTRAL = ((0.0, 0.0), 1_000, (), "wait for a visibly different menu scene")
_LOBBY_ROUTE = (
    ((0.0, 0.0), 3_000, (), "let the castle lobby camera settle"),
    ((0.0, 1.0), 1_000, (), "move away from the exterior doors into the lobby"),
    ((0.0, 1.0), 4_000, (), "cross the lobby toward the left course landing"),
    ((1.0, 0.0), 2_000, (), "round the central staircase rail"),
    ((-1.0, 0.0), 2_000, (), "cross to the first unnumbered left landing"),
    ((0.0, 1.0), 4_000, (), "climb the left red-carpet staircase"),
    ((0.0, 1.0), 3_000, (), "approach the unnumbered course door"),
    ((0.0, 0.0), 3_000, (), "wait at the course door"),
    ((0.0, 1.0), 2_000, (), "finish crossing the course doorway"),
    ((0.0, 0.0), 2_000, (), "wait for the painting room"),
)
_PAINTING_ROUTE = (
    ((0.0, 1.0), 2_000, (), "approach the Bob-omb painting platform"),
    ((-1.0, 1.0), 1_000, ("A",), "jump across the right brick lip"),
    ((0.0, 1.0), 1_000, ("A",), "jump toward the black-Bob-omb painting"),
    ((0.0, 1.0), 1_000, ("A",), "enter the black-Bob-omb painting"),
    ((0.0, 0.0), 3_000, (), "wait for the Course 1 mission screen"),
)
_PRE_CAMERA_ROUTE = (
    ((0.0, 1.0), 2_000, (), "leave the tutorial sign on the center lawn"),
    ((-0.35, 1.0), 667, (), "curve around the first center tree"),
    ((0.35, 1.0), 1_000, (), "straighten toward the castle-side fence"),
    ((0.0, 1.0), 2_000, (), "follow the sand beside the castle-side fence"),
    ((1.0, 1.0), 1_500, (), "round the open sand end of the bridge wall"),
    ((0.0, 1.0), 3_000, (), "step onto the gray bridge camera trigger"),
)
_POST_CAMERA_ROUTE = (
    ((0.0, 1.0), 4_000, (), "cross the gray bridge toward the orange doors"),
    ((-1.0, 0.0), 333, (), "turn from the right wall onto the red door mat"),
    ((0.0, 1.0), 1_500, (), "cross the orange wooden double doors"),
    ((0.0, 0.0), 2_000, (), "wait for the interior lobby"),
)


class VisibleBobOmbScene(BaseModel):
    """Strict pixel-only terminal response for Menu Pilot stop requests."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mario_visible: bool = Field(strict=True)
    gameplay_hud_visible: bool = Field(strict=True)
    recognizable_battlefield_view: bool = Field(strict=True)
    bob_omb_landmark_visible: bool = Field(strict=True)
    castle_or_intro_pipe_visible: bool = Field(strict=True)
    in_bob_omb_battlefield: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]


class VisibleSm64MenuScene(BaseModel):
    """Grounded current-frame classification used by the SM64 Menu Pilot."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    scene: Sm64MenuSceneName
    mario_visible: bool = Field(strict=True)
    gameplay_hud_visible: bool = Field(strict=True)
    text_overlay_visible: bool = Field(strict=True)
    pause_word_visible: bool = Field(strict=True)
    lakitu_camera_visible: bool = Field(strict=True)
    actual_bob_omb_landmark_visible: bool = Field(strict=True)
    castle_or_intro_pipe_visible: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]

    @model_validator(mode="after")
    def playable_terminal_is_visually_consistent(self) -> "VisibleSm64MenuScene":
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
                "an outdoor castle route needs Mario, HUD, no overlay, and "
                "visible exterior castle/pipe evidence"
            )
        if self.scene == "castle_lobby" and self.castle_or_intro_pipe_visible:
            raise ValueError("castle_lobby cannot contain exterior castle/pipe evidence")
        return self


def sm64_hud_evidence(
    pixels: np.ndarray,
    fields: tuple[str, ...] | list[str],
) -> tuple[np.ndarray, ...]:
    """Return one framebuffer plus ordered, pixel-derived HUD close-ups.

    The first image is always an owned copy of the complete canonical frame.
    It is followed by a top-quarter crop for each requested field, ordered as
    ``coin_count`` then ``star_count``.  Cropping improves small-glyph reading
    without introducing any image, label, or state outside the framebuffer.
    """

    if not isinstance(pixels, np.ndarray):
        raise TypeError("pixels must be a NumPy array")
    if pixels.dtype != np.uint8 or pixels.shape not in _CANONICAL_FRAME_SHAPES:
        raise ValueError("pixels must be a canonical uint8 SM64 RGB frame")
    if isinstance(fields, (str, bytes)) or not isinstance(fields, (tuple, list)):
        raise TypeError("fields must be a tuple or list of HUD field names")
    requested = tuple(fields)
    if len(set(requested)) != len(requested) or any(
        not isinstance(field, str) or field not in _HUD_HORIZONTAL_BOUNDS
        for field in requested
    ):
        raise ValueError("fields must contain unique star_count/coin_count names")

    frame = np.array(pixels, dtype=np.uint8, copy=True, order="C")
    frame.setflags(write=False)
    images = [frame]
    height, width, _channels = frame.shape
    crop_height = max(1, height // 4)
    for field, _box in SM64_HUD_CROP_BOXES:
        if field not in requested:
            continue
        left_fraction, right_fraction = _HUD_HORIZONTAL_BOUNDS[field]
        left = int(width * left_fraction)
        right = min(width, max(left + 1, int(width * right_fraction)))
        crop = np.array(
            frame[:crop_height, left:right, :],
            dtype=np.uint8,
            copy=True,
            order="C",
        )
        crop.setflags(write=False)
        images.append(crop)
    return tuple(images)


def _menu_terminal_verifier(
    client: StructuredCultureClient,
) -> TerminalVerifier:
    def verify(observation: Observation) -> bool:
        source = (
            observation.frame_hi_u8
            if observation.frame_hi_u8 is not None
            else observation.frame_u8
        )
        frame = np.array(source, dtype=np.uint8, copy=True, order="C")
        frame.setflags(write=False)
        for _sample in range(_MENU_TERMINAL_SAMPLES):
            response = client.complete_model(
                (frame,),
                _MENU_TERMINAL_PROMPT,
                VisibleBobOmbScene,
                max_tokens=128,
            )
            if not (
                response.mario_visible
                and response.gameplay_hud_visible
                and response.recognizable_battlefield_view
                and response.bob_omb_landmark_visible
                and not response.castle_or_intro_pipe_visible
                and response.in_bob_omb_battlefield
            ):
                return False
        return True

    return verify


def _is_near_black(frame: np.ndarray) -> bool:
    bright = np.max(frame, axis=2) > 24
    return bool(np.count_nonzero(bright) <= bright.size // 500)


class Sm64MenuPilot(MenuPilot):
    """Pixel-classified SM64 menu pilot with observed deterministic routes.

    The model classifies only the current framebuffer. Controller sequences are
    then selected from visible states; the two short 3-D routes were measured on
    the same public device adapter and contain no templates, RAM, or telemetry.
    """

    def __init__(
        self,
        client: StructuredCultureClient,
        compiler: MacroCompiler,
        prompt: str,
        *,
        history_frames: int,
        max_tokens: int,
        require_high_resolution: bool,
        terminal_verifier: TerminalVerifier,
    ) -> None:
        self._scene_client = client
        self._scene_max_tokens = max_tokens
        self._script: deque[MacroCommand] = deque()
        self._phase = "boot"
        self._grounds_instruction_seen = False
        self._pre_camera_route_started = False
        self._bridge_camera_tutorial_seen = False
        self._bridge_camera_tutorial_completed = False
        super().__init__(
            client,
            compiler,
            prompt,
            history_frames=history_frames,
            max_tokens=max_tokens,
            require_high_resolution=require_high_resolution,
            terminal_verifier=terminal_verifier,
        )

    def reset(self) -> None:
        super().reset()
        self._script.clear()
        self._phase = "boot"
        self._grounds_instruction_seen = False
        self._pre_camera_route_started = False
        self._bridge_camera_tutorial_seen = False
        self._bridge_camera_tutorial_completed = False

    def _needs_keyframe(self, observation: Observation) -> bool:
        # Calibrated routes are continuous native controller trajectories.  A
        # one-second neutral refresh between their short segments changes the
        # route, while the final segment always produces a fresh keyframe.
        return not self._script and super()._needs_keyframe(observation)

    def decide(self, observation: Observation) -> PilotDecision:
        if not isinstance(observation, Observation):
            raise TypeError("observation must be the canonical Observation contract")
        source = (
            observation.frame_hi_u8
            if observation.frame_hi_u8 is not None
            else observation.frame_u8
        )
        frame = np.array(source, dtype=np.uint8, copy=True, order="C")
        frame.setflags(write=False)

        if self._script:
            command = self._script.popleft()
        elif _is_near_black(frame):
            command = self._command(*_NEUTRAL)
        else:
            scene = self._scene_client.complete_model(
                (frame,),
                _MENU_SCENE_PROMPT,
                VisibleSm64MenuScene,
                max_tokens=self._scene_max_tokens,
            )
            command = self._command_for_scene(scene, frame)

        return PilotDecision(
            observed_at_ms=observation.t_game_ms,
            command=command,
            actions=self._compiler.compile(command),
        )

    def _command_for_scene(
        self,
        scene: VisibleSm64MenuScene,
        frame: np.ndarray,
    ) -> MacroCommand:
        name = scene.scene
        if (
            self._phase == "grounds"
            and scene.lakitu_camera_visible
            and not self._bridge_camera_tutorial_seen
        ):
            self._bridge_camera_tutorial_seen = True
            if not scene.text_overlay_visible:
                return self._command(
                    (0.0, 0.0),
                    1_000,
                    (),
                    "wait for the visible Lakitu camera tutorial text",
                )
        if name == "title_screen":
            return self._command(
                (0.0, 0.0), 50, ("START",), "advance the visible title screen"
            )
        if name == "file_select":
            self._phase = "intro"
            return self._command(
                (0.0, 0.0), 50, ("A",), "select the visible fresh MARIO A file"
            )
        if name == "bob_omb_mission_select":
            self._phase = "course_loading"
            return self._command(
                (0.0, 0.0), 1_000, ("A",), "select the visible Course 1 mission"
            )
        if name == "pause_overlay" and scene.pause_word_visible:
            return self._command(
                (0.0, 0.0), 1_000, ("START",), "close the visible PAUSE overlay"
            )
        if name == "dialog_letter_or_save_menu" or scene.text_overlay_visible:
            if self._phase == "grounds" and scene.lakitu_camera_visible:
                self._bridge_camera_tutorial_seen = True
            elif self._phase == "grounds" and not self._pre_camera_route_started:
                self._grounds_instruction_seen = True
            return self._command(
                (0.0, 0.0),
                1_000,
                ("A",),
                "advance the visible letter, dialog, tutorial, or save menu",
            )
        if name in {
            "opening_castle_flyover",
            "castle_pipe_cinematic",
            "bob_omb_loading_or_title_card",
        }:
            if name == "opening_castle_flyover":
                self._phase = "intro"
            elif name == "castle_pipe_cinematic":
                self._phase = "grounds"
            else:
                self._phase = "course_loading"
            return self._command(
                (0.0, 0.0), 5_000, (), "wait through the visible cinematic"
            )
        if (
            self._phase == "grounds"
            and self._bridge_camera_tutorial_seen
            and not scene.text_overlay_visible
        ):
            self._bridge_camera_tutorial_seen = False
            self._bridge_camera_tutorial_completed = True
            self._enqueue(_POST_CAMERA_ROUTE)
            return self._script.popleft()
        if (
            self._phase == "grounds"
            and self._grounds_instruction_seen
            and not self._pre_camera_route_started
            and not scene.text_overlay_visible
        ):
            self._pre_camera_route_started = True
            self._enqueue(_PRE_CAMERA_ROUTE)
            return self._script.popleft()
        if name == "castle_path_ready":
            self._phase = "grounds"
            if not self._grounds_instruction_seen:
                return self._command(*_NEUTRAL)
            if (
                self._pre_camera_route_started
                and not self._bridge_camera_tutorial_seen
                and not self._bridge_camera_tutorial_completed
            ):
                return self._command(*_NEUTRAL)
            return self._ground_navigation(frame)
        if name == "castle_doors_close":
            self._phase = "grounds"
            if not self._grounds_instruction_seen:
                return self._command(*_NEUTRAL)
            if (
                self._pre_camera_route_started
                and not self._bridge_camera_tutorial_seen
                and not self._bridge_camera_tutorial_completed
            ):
                return self._command(*_NEUTRAL)
            return self._ground_navigation(frame)
        if name == "castle_lobby":
            if (
                self._phase == "grounds"
                and not self._bridge_camera_tutorial_completed
            ):
                return self._command(
                    (0.0, 0.0),
                    1_000,
                    (),
                    "await the required outdoor Lakitu camera tutorial",
                )
            self._phase = "lobby"
            self._enqueue(_LOBBY_ROUTE)
            return self._script.popleft()
        if name == "bob_omb_painting_room":
            self._phase = "painting"
            self._enqueue(_PAINTING_ROUTE)
            return self._script.popleft()
        if name == "playable_bob_omb_battlefield":
            if self._phase not in {"course_loading", "bob_omb"}:
                return self._command(*_NEUTRAL)
            self._phase = "bob_omb"
            return self._command(
                (0.0, 0.0),
                1_000,
                (),
                "visibly playable Bob-omb Battlefield with an actual landmark",
                declared_done=True,
            )
        if (
            name == "unknown"
            and self._phase == "intro"
            and not scene.mario_visible
            and not scene.gameplay_hud_visible
            and not scene.text_overlay_visible
        ):
            return self._command(
                (0.0, 0.0), 5_000, (), "wait through the visible intro flyover"
            )
        if (
            name == "unknown"
            and self._phase == "grounds"
            and scene.mario_visible
            and scene.gameplay_hud_visible
        ):
            if not self._grounds_instruction_seen:
                return self._command(*_NEUTRAL)
            if (
                self._pre_camera_route_started
                and not self._bridge_camera_tutorial_seen
                and not self._bridge_camera_tutorial_completed
            ):
                return self._command(*_NEUTRAL)
            return self._ground_navigation(frame)
        return self._command(*_NEUTRAL)

    def _ground_navigation(self, frame: np.ndarray) -> MacroCommand:
        navigation = self._scene_client.complete_model(
            (frame,),
            _GROUND_NAV_PROMPT,
            self._compiler.response_model,
            max_tokens=self._scene_max_tokens,
        )
        return self._command(
            (float(navigation.stick[0]), float(navigation.stick[1])),
            min(1_000, navigation.hold_ms),
            (),
            f"pixel-grounded exterior: {navigation.target}",
        )

    def _enqueue(
        self,
        route: tuple[tuple[tuple[float, float], int, tuple[str, ...], str], ...],
    ) -> None:
        self._script.extend(self._command(*spec) for spec in route)

    def _command(
        self,
        stick: tuple[float, float],
        hold_ms: int,
        press: tuple[str, ...],
        target: str,
        *,
        declared_done: bool = False,
    ) -> MacroCommand:
        return self._compiler.response_model.model_validate(
            {
                "stick": (0.0, 0.0) if declared_done else stick,
                "hold_ms": hold_ms,
                "press": () if declared_done else press,
                "hold": (),
                "target": target,
                "declared_done": declared_done,
            }
        )


def sm64_macro_contract() -> str:
    """Describe the exact response vocabulary supplied to the VLM."""

    buttons = ", ".join(SM64_CONTROLLER.buttons)
    return (
        "Return one controller macro as JSON. `stick` is [x, y] with each axis "
        "from -1 to 1; positive y moves forward and positive x moves right. "
        f"`hold_ms` is an integer from {MIN_MACRO_MS} to {MAX_MACRO_MS}. "
        f"`press` and `hold` are disjoint lists using only: {buttons}. "
        "`target` names visible evidence for the action. `declared_done` is true "
        "only when the acting model sees pixels that support stopping; it is not "
        "a verified verdict, and the command must be neutral."
    )


def build_sm64_menu_pilot(
    client: StructuredCultureClient,
    *,
    history_frames: int = 1,
    max_tokens: int = 192,
) -> MenuPilot:
    """Build the config-independent SM64 Menu Pilot role."""

    prompt = render_prompt(
        PromptName.SM64_MENU_PILOT,
        objective=SM64_MENU_OBJECTIVE,
        available_actions=sm64_macro_contract(),
        visual_context=_VISUAL_CONTEXT,
    )
    return Sm64MenuPilot(
        client,
        MacroCompiler(SM64_CONTROLLER, tick_hz=SM64_NATIVE_HZ),
        prompt,
        history_frames=history_frames,
        max_tokens=max_tokens,
        require_high_resolution=True,
        terminal_verifier=_menu_terminal_verifier(client),
    )


def build_sm64_seed_player(
    client: StructuredCultureClient,
    goal_text: str,
    *,
    history_frames: int = 4,
    max_tokens: int = 192,
) -> SeedPlayer:
    """Build an SM64 Seed Player grounded by a human-readable goal."""

    if not isinstance(goal_text, str) or not goal_text.strip():
        raise ValueError("seed goal text must be non-blank")
    prompt = render_prompt(
        PromptName.SM64_SEED_PLAYER,
        objective=goal_text.strip(),
        available_actions=sm64_macro_contract(),
        visual_context=_VISUAL_CONTEXT,
    )
    return SeedPlayer(
        client,
        MacroCompiler(SM64_CONTROLLER, tick_hz=SM64_NATIVE_HZ),
        prompt,
        history_frames=history_frames,
        max_tokens=max_tokens,
    )


__all__ = [
    "SM64_HUD_CROP_BOXES",
    "SM64_MENU_OBJECTIVE",
    "Sm64MenuPilot",
    "VisibleBobOmbScene",
    "VisibleSm64MenuScene",
    "build_sm64_menu_pilot",
    "build_sm64_seed_player",
    "sm64_hud_evidence",
    "sm64_macro_contract",
]
