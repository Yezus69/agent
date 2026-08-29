"""Thin SM64 wiring for culture prompts and the universal macro pilot."""

from __future__ import annotations

from autodidact.device.sm64 import SM64_NATIVE_HZ

from .macros import (
    MAX_MACRO_MS,
    MIN_MACRO_MS,
    MacroCompiler,
    SM64_CONTROLLER,
)
from .pilot import MenuPilot, SeedPlayer, StructuredCultureClient
from .prompts import PromptName, render_prompt


SM64_MENU_OBJECTIVE = (
    "From a fresh boot, select a visible save file, enter the castle, and reach "
    "a visually confirmed playable Bob-omb Battlefield scene."
)
_VISUAL_CONTEXT = (
    "Attached images are recent canonical framebuffer observations in oldest-to-"
    "newest order. There is no game state or telemetry beyond these pixels."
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
    history_frames: int = 4,
    max_tokens: int = 192,
) -> MenuPilot:
    """Build the config-independent SM64 Menu Pilot role."""

    prompt = render_prompt(
        PromptName.SM64_MENU_PILOT,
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
    "SM64_MENU_OBJECTIVE",
    "build_sm64_menu_pilot",
    "build_sm64_seed_player",
    "sm64_macro_contract",
]
