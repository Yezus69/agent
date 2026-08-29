"""Validated VLM macro commands compiled to the universal pad ABI.

Culture emits human-scale commands (move for a bounded duration, tap a
button, hold a button).  This module is the deliberately small boundary that
turns those commands into canonical :class:`~autodidact.contracts.Action`
objects.  It contains controller vocabulary, not game policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Annotated, Literal, Mapping

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    create_model,
    model_validator,
)

from autodidact.contracts import Action


MIN_MACRO_MS = 50
MAX_MACRO_MS = 5_000
DEFAULT_PRESS_MS = 100

Axis = Annotated[float, Field(ge=-1.0, le=1.0, allow_inf_nan=False)]
ButtonName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]
TargetName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]


def _tuple_from_json_array(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


class MacroCommand(BaseModel):
    """One bounded, legible controller directive from a culture role."""

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
    )

    stick: Annotated[
        tuple[Axis, Axis],
        BeforeValidator(_tuple_from_json_array),
    ]
    hold_ms: Annotated[int, Field(strict=True, ge=MIN_MACRO_MS, le=MAX_MACRO_MS)]
    press: Annotated[
        tuple[ButtonName, ...],
        BeforeValidator(_tuple_from_json_array),
    ] = ()
    hold: Annotated[
        tuple[ButtonName, ...],
        BeforeValidator(_tuple_from_json_array),
    ] = ()
    target: TargetName
    declared_done: bool = Field(strict=True)

    @model_validator(mode="after")
    def buttons_are_unambiguous_and_terminal_is_safe(self) -> "MacroCommand":
        if len(set(self.press)) != len(self.press):
            raise ValueError("press buttons must be unique")
        if len(set(self.hold)) != len(self.hold):
            raise ValueError("hold buttons must be unique")
        overlap = set(self.press) & set(self.hold)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(f"buttons cannot be both pressed and held: {names}")
        if self.declared_done and (self.stick != (0.0, 0.0) or self.press or self.hold):
            raise ValueError("a declared-done command must be controller-neutral")
        return self


@dataclass(frozen=True, slots=True)
class ControllerLayout:
    """Immutable mapping from prompt-visible button names to ABI bits."""

    name: str
    buttons: Mapping[str, int]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("controller layout name must be non-blank")
        if not isinstance(self.buttons, Mapping) or not self.buttons:
            raise ValueError("controller layout needs at least one button")

        copied: dict[str, int] = {}
        masks: set[int] = set()
        for raw_name, raw_mask in self.buttons.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("controller button names must be non-blank strings")
            name = raw_name.strip()
            if name != raw_name:
                raise ValueError(
                    f"controller button name {raw_name!r} is not canonical"
                )
            if name in copied:
                raise ValueError(f"duplicate controller button name {name!r}")
            if (
                isinstance(raw_mask, bool)
                or not isinstance(raw_mask, int)
                or not 0 < raw_mask <= 0xFFFF
                or raw_mask & (raw_mask - 1)
            ):
                raise ValueError(f"controller mask for {name!r} must be one uint16 bit")
            if raw_mask in masks:
                raise ValueError(f"controller mask 0x{raw_mask:04x} is reused")
            copied[name] = raw_mask
            masks.add(raw_mask)

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "buttons", MappingProxyType(copied))

    def mask(self, names: tuple[str, ...]) -> int:
        """Resolve button names, failing closed on model-invented controls."""

        unknown = sorted(set(names) - self.buttons.keys())
        if unknown:
            rendered = ", ".join(repr(name) for name in unknown)
            raise MacroCompilationError(
                f"unknown button(s) for {self.name}: {rendered}"
            )
        result = 0
        for name in names:
            result |= self.buttons[name]
        return result


class MacroCompilationError(ValueError):
    """A command cannot be represented by the selected controller layout."""


@lru_cache(maxsize=32)
def _command_model_for_buttons(
    button_names: tuple[str, ...],
    tick_hz: int,
) -> type[MacroCommand]:
    """Build a response model whose JSON schema enumerates valid buttons."""

    button_literal = Literal.__getitem__(button_names)
    button_tuple = Annotated[
        tuple[button_literal, ...],  # type: ignore[valid-type]
        BeforeValidator(_tuple_from_json_array),
    ]

    def buttons_leave_time_for_release(command: MacroCommand) -> MacroCommand:
        if (command.press or command.hold) and _milliseconds_to_frames(
            command.hold_ms, tick_hz
        ) < 2:
            raise ValueError(
                f"button commands at {tick_hz} Hz must span at least two ticks"
            )
        return command

    release_validator = model_validator(mode="after")(buttons_leave_time_for_release)
    return create_model(
        "ControllerMacroCommand",
        __base__=MacroCommand,
        __validators__={"buttons_leave_time_for_release": release_validator},
        press=(button_tuple, ()),
        hold=(button_tuple, ()),
    )


def macro_command_model(
    layout: ControllerLayout,
    *,
    tick_hz: int,
) -> type[MacroCommand]:
    """Return the structured-output model for one controller and tick rate."""

    if not isinstance(layout, ControllerLayout):
        raise TypeError("layout must be a ControllerLayout")
    if isinstance(tick_hz, bool) or not isinstance(tick_hz, int) or tick_hz <= 0:
        raise ValueError("tick_hz must be a positive integer")
    return _command_model_for_buttons(tuple(layout.buttons), tick_hz)


@dataclass(frozen=True, slots=True)
class MacroCompiler:
    """Compile duration-based culture commands into exact native ticks."""

    layout: ControllerLayout
    tick_hz: int
    press_ms: int = DEFAULT_PRESS_MS

    def __post_init__(self) -> None:
        if not isinstance(self.layout, ControllerLayout):
            raise TypeError("layout must be a ControllerLayout")
        for name, value in (("tick_hz", self.tick_hz), ("press_ms", self.press_ms)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def compile(self, command: MacroCommand) -> tuple[Action, ...]:
        """Return actions whose chunk lengths exactly cover the command."""

        if not isinstance(command, MacroCommand):
            raise TypeError("command must be a validated MacroCommand")
        if command.declared_done:
            return ()

        total_frames = _milliseconds_to_frames(command.hold_ms, self.tick_hz)
        hold_mask = self.layout.mask(command.hold)
        press_mask = self.layout.mask(command.press)
        stick = (float(command.stick[0]), float(command.stick[1]))

        if press_mask == 0 and hold_mask == 0:
            return (Action(stick=stick, buttons=0, chunk_len=total_frames),)

        if total_frames < 2:
            raise MacroCompilationError(
                "a button command must span at least two ticks so it can be released"
            )

        active_frames = total_frames - 1
        actions: list[Action] = []
        if press_mask:
            pressed_frames = min(
                active_frames,
                _milliseconds_to_frames(self.press_ms, self.tick_hz),
            )
            actions.append(
                Action(
                    stick=stick,
                    buttons=hold_mask | press_mask,
                    chunk_len=pressed_frames,
                )
            )
            active_frames -= pressed_frames
        if hold_mask and active_frames:
            actions.append(
                Action(stick=stick, buttons=hold_mask, chunk_len=active_frames)
            )
            active_frames = 0
        # Any press-only time after its edge and the mandatory final tick are
        # one released phase. Every macro therefore leaves buttons up.
        actions.append(Action(stick=stick, buttons=0, chunk_len=active_frames + 1))
        return tuple(actions)

    @property
    def response_model(self) -> type[MacroCommand]:
        """Pydantic model that makes this compiler's constraints retryable."""

        return macro_command_model(self.layout, tick_hz=self.tick_hz)

    @property
    def minimum_button_ms(self) -> int:
        """Shortest integer duration that spans a press and release tick."""

        return max(MIN_MACRO_MS, 1_000 // self.tick_hz + 1)


def _milliseconds_to_frames(milliseconds: int, tick_hz: int) -> int:
    return max(1, (milliseconds * tick_hz + 999) // 1_000)


SM64_CONTROLLER = ControllerLayout(
    name="sm64-n64",
    buttons={
        "A": 0x8000,
        "B": 0x4000,
        "Z": 0x2000,
        "START": 0x1000,
        "C_UP": 0x0008,
        "C_DOWN": 0x0004,
        "C_LEFT": 0x0002,
        "C_RIGHT": 0x0001,
    },
)


__all__ = [
    "DEFAULT_PRESS_MS",
    "MAX_MACRO_MS",
    "MIN_MACRO_MS",
    "MacroCommand",
    "MacroCompilationError",
    "MacroCompiler",
    "ControllerLayout",
    "SM64_CONTROLLER",
    "macro_command_model",
]
