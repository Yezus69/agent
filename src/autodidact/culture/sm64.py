"""Thin SM64 data bindings for generic pixel-conditioned culture pilots."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from autodidact.contracts import Observation
from autodidact.device.sm64 import SM64_NATIVE_HZ

from .macros import (
    MAX_MACRO_MS,
    MIN_MACRO_MS,
    MacroCompiler,
    SM64_CONTROLLER,
)
from .pilot import (
    MenuPilot,
    SeedPlayer,
    StructuredCultureClient,
    TerminalVerifier,
)
from .prompts import PromptName, render_prompt


SM64_MENU_OBJECTIVE = (
    "From a fresh boot, operate menus only: reach file select, choose a visible "
    "save file, and stop at the first visibly controllable post-menu game scene. "
    "Do not navigate once gameplay begins."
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
    "Using only this current SM64 framebuffer, decide whether the boot objective "
    "is visibly complete. Set objective_satisfied true only when file selection "
    "has finished and Mario is visibly alive and controllable in the first "
    "post-menu game scene, with the gameplay HUD and recognizable world geometry "
    "visible. Castle grounds are a positive terminal. Title, file select, dialog, "
    "letter, cinematic, pause, loading, and any other overlay are false. Never "
    "require entering the castle or a course. Report only evidence present in this "
    "frame; you are not given the acting model's stop decision."
)


class _VisibleMenuTerminal(BaseModel):
    """Minimal pixel-only verification of the generic pilot's stop request."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    objective_satisfied: bool = Field(strict=True)
    visible_evidence: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]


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
                _VisibleMenuTerminal,
                max_tokens=128,
            )
            if not response.objective_satisfied:
                return False
        return True

    return verify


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
        PromptName.MENU_PILOT,
        objective=SM64_MENU_OBJECTIVE,
        available_actions=sm64_macro_contract(),
        visual_context=_VISUAL_CONTEXT,
    )
    return MenuPilot(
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
    "build_sm64_menu_pilot",
    "build_sm64_seed_player",
    "sm64_hud_evidence",
    "sm64_macro_contract",
]
