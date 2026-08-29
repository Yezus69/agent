"""Culture macro commands stay bounded and compile to the canonical pad ABI."""

from __future__ import annotations

import json

from pydantic import ValidationError
import pytest

from autodidact.contracts import Action
from autodidact.culture.macros import (
    ControllerLayout,
    MacroCommand,
    MacroCompilationError,
    MacroCompiler,
    SM64_CONTROLLER,
    macro_command_model,
)


def _command(**changes: object) -> MacroCommand:
    values: dict[str, object] = {
        "stick": (0.25, 1.0),
        "hold_ms": 1_000,
        "press": (),
        "hold": (),
        "target": "the visible doorway",
        "declared_done": False,
    }
    values.update(changes)
    return MacroCommand.model_validate(values)


def test_macro_command_accepts_json_arrays_and_is_frozen() -> None:
    command = MacroCommand.model_validate_json(
        json.dumps(
            {
                "stick": [0, 1],
                "hold_ms": 750,
                "press": ["A"],
                "hold": ["Z"],
                "target": "  bridge  ",
                "declared_done": False,
            }
        )
    )
    assert command.stick == (0.0, 1.0)
    assert command.press == ("A",)
    assert command.hold == ("Z",)
    assert command.target == "bridge"
    with pytest.raises(ValidationError):
        command.hold_ms = 50  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"stick": (1.01, 0.0)},
        {"stick": (float("nan"), 0.0)},
        {"hold_ms": 49},
        {"hold_ms": 5_001},
        {"hold_ms": True},
        {"press": ("A", "A")},
        {"hold": ("B", "B")},
        {"press": ("A",), "hold": ("A",)},
        {"target": "   "},
        {"declared_done": True, "stick": (0.0, 1.0)},
        {"declared_done": True, "stick": (0.0, 0.0), "press": ("A",)},
    ],
)
def test_macro_command_rejects_ambiguous_or_unsafe_values(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        _command(**changes)


def test_controller_layout_copies_and_freezes_single_bit_masks() -> None:
    source = {"ONE": 0x0001, "TWO": 0x0002}
    layout = ControllerLayout("test", source)
    source["THREE"] = 0x0004
    assert dict(layout.buttons) == {"ONE": 0x0001, "TWO": 0x0002}
    with pytest.raises(TypeError):
        layout.buttons["THREE"] = 0x0004  # type: ignore[index]

    with pytest.raises(ValueError, match="one uint16 bit"):
        ControllerLayout("bad", {"COMBINED": 0x0003})
    with pytest.raises(ValueError, match="reused"):
        ControllerLayout("bad", {"ONE": 1, "ALSO_ONE": 1})


def test_sm64_layout_includes_camera_controls_with_native_masks() -> None:
    assert dict(SM64_CONTROLLER.buttons) == {
        "A": 0x8000,
        "B": 0x4000,
        "Z": 0x2000,
        "START": 0x1000,
        "C_UP": 0x0008,
        "C_DOWN": 0x0004,
        "C_LEFT": 0x0002,
        "C_RIGHT": 0x0001,
    }
    actions = MacroCompiler(SM64_CONTROLLER, tick_hz=30).compile(
        _command(press=("C_LEFT",), hold_ms=100)
    )
    assert actions[0].buttons == 0x0002
    assert actions[-1].buttons == 0


def test_compiler_emits_edge_press_then_release_with_exact_duration() -> None:
    compiler = MacroCompiler(SM64_CONTROLLER, tick_hz=30, press_ms=100)
    actions = compiler.compile(_command(press=("A",), hold=("B",), hold_ms=1_001))
    assert actions == (
        Action(stick=(0.25, 1.0), buttons=0xC000, chunk_len=3),
        Action(stick=(0.25, 1.0), buttons=0x4000, chunk_len=27),
        Action(stick=(0.25, 1.0), buttons=0, chunk_len=1),
    )
    assert sum(action.chunk_len for action in actions) == 31


def test_compiler_never_creates_a_zero_length_release() -> None:
    compiler = MacroCompiler(SM64_CONTROLLER, tick_hz=30, press_ms=100)
    actions = compiler.compile(_command(press=("START",), hold_ms=50))
    assert actions == (
        Action(stick=(0.25, 1.0), buttons=0x1000, chunk_len=1),
        Action(stick=(0.25, 1.0), buttons=0, chunk_len=1),
    )


def test_compiler_releases_holds_and_stops_on_declared_done_command() -> None:
    compiler = MacroCompiler(SM64_CONTROLLER, tick_hz=30)
    assert compiler.compile(_command(hold=("Z",), hold_ms=500)) == (
        Action(stick=(0.25, 1.0), buttons=0x2000, chunk_len=14),
        Action(stick=(0.25, 1.0), buttons=0, chunk_len=1),
    )
    declared_done = _command(
        stick=(0.0, 0.0),
        target="Bob-omb Battlefield loaded",
        declared_done=True,
    )
    assert compiler.compile(declared_done) == ()


def test_compiler_fails_closed_on_unknown_buttons_and_invalid_setup() -> None:
    compiler = MacroCompiler(SM64_CONTROLLER, tick_hz=30)
    with pytest.raises(MacroCompilationError, match="DANCE"):
        compiler.compile(_command(press=("DANCE",)))
    with pytest.raises(ValueError, match="tick_hz"):
        MacroCompiler(SM64_CONTROLLER, tick_hz=0)
    with pytest.raises(TypeError, match="validated MacroCommand"):
        compiler.compile(object())  # type: ignore[arg-type]


def test_layout_specific_response_model_enumerates_and_validates_buttons() -> None:
    response_model = macro_command_model(SM64_CONTROLLER, tick_hz=30)
    schema = response_model.model_json_schema()
    assert schema["properties"]["press"]["items"]["enum"] == [
        "A",
        "B",
        "Z",
        "START",
        "C_UP",
        "C_DOWN",
        "C_LEFT",
        "C_RIGHT",
    ]
    parsed = response_model.model_validate_json(
        json.dumps(
            {
                "stick": [0, 1],
                "hold_ms": 500,
                "press": ["A"],
                "hold": [],
                "target": "door",
                "declared_done": False,
            }
        )
    )
    assert isinstance(parsed, MacroCommand)
    with pytest.raises(ValidationError, match="DANCE"):
        response_model.model_validate_json(
            json.dumps(
                {
                    "stick": [0, 1],
                    "hold_ms": 500,
                    "press": ["DANCE"],
                    "hold": [],
                    "target": "door",
                    "declared_done": False,
                }
            )
        )

    slow_model = macro_command_model(SM64_CONTROLLER, tick_hz=10)
    with pytest.raises(ValidationError, match="at least two ticks"):
        slow_model.model_validate(_command(hold_ms=50, press=("A",)).model_dump())
    assert MacroCompiler(SM64_CONTROLLER, tick_hz=10).minimum_button_ms == 101
