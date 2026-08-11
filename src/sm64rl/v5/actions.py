"""Pinned V5 factored-action and native-controller contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from sm64rl.v5.contracts import V5ContractError, require_exact_fields


ACTION_HEAD_NAMES = ("stick", "A", "B", "Z", "Start", "C")
"""Factored heads in the normative table order."""

ACTION_HEAD_CARDINALITIES: Mapping[str, int] = MappingProxyType(
    {
        "stick": 25,
        "A": 2,
        "B": 2,
        "Z": 2,
        "Start": 2,
        "C": 5,
    }
)
"""Number of selected values exposed by each factored head."""

BERNOULLI_ACTION_HEADS = ("A", "B", "Z", "Start")
C_HEAD_VALUES = ("none", "L", "R", "U", "D")
"""Native C-button selection indexed exactly from 0 through 4."""

STICK_DIRECTION_NAMES = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
"""Appendix A6's direction order; north is positive stick Y."""

STICK_NATIVE_MAGNITUDES = (44, 89, 127)
"""Appendix A6's integer magnitudes for the three radial categories."""

NATIVE_FRAMES_PER_ACTION_DECISION = 3
ACTION_DECISIONS_PER_SECOND = 10
ACTION_EMBEDDING_OUTPUT_DIM = 64

A_BUTTON = 0x8000
B_BUTTON = 0x4000
Z_TRIG = 0x2000
START_BUTTON = 0x1000
U_CBUTTONS = 0x0008
D_CBUTTONS = 0x0004
L_CBUTTONS = 0x0002
R_CBUTTONS = 0x0001

BERNOULLI_BUTTON_MASKS: Mapping[str, int] = MappingProxyType(
    {
        "A": A_BUTTON,
        "B": B_BUTTON,
        "Z": Z_TRIG,
        "Start": START_BUTTON,
    }
)
C_BUTTON_MASKS = (
    0,
    L_CBUTTONS,
    R_CBUTTONS,
    U_CBUTTONS,
    D_CBUTTONS,
)
"""Native masks in the exact C-head category order."""

STICK_DIAGONAL_COMPONENTS = (31, 63, 90)
"""Pinned results of ``int(round(magnitude * sqrt(2) / 2))``."""


def _require_category_index(
    value: object,
    *,
    head: str,
    cardinality: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise V5ContractError(
            f"action head {head!r} must be an integer category index"
        )
    if not 0 <= value < cardinality:
        raise V5ContractError(
            f"action head {head!r} index must be in "
            f"[0, {cardinality - 1}], got {value}"
        )
    return value


@dataclass(frozen=True, slots=True)
class StickCategory:
    """Semantic decomposition of one pinned stick-head category."""

    index: int
    direction_index: int | None
    direction: str | None
    magnitude_index: int | None
    native_magnitude: int

    def __post_init__(self) -> None:
        index = _require_category_index(
            self.index,
            head="stick",
            cardinality=ACTION_HEAD_CARDINALITIES["stick"],
        )
        if index == 0:
            expected = (None, None, None, 0)
        else:
            direction_index, magnitude_index = divmod(index - 1, 3)
            expected = (
                direction_index,
                STICK_DIRECTION_NAMES[direction_index],
                magnitude_index,
                STICK_NATIVE_MAGNITUDES[magnitude_index],
            )
        actual = (
            self.direction_index,
            self.direction,
            self.magnitude_index,
            self.native_magnitude,
        )
        if actual != expected:
            raise V5ContractError(
                "stick category fields do not match the Appendix A6 index"
            )

    @property
    def neutral(self) -> bool:
        return self.index == 0


def decode_stick_category(value: object) -> StickCategory:
    """Decode ``0`` or ``1 + direction * 3 + magnitude`` without guessing axes."""

    index = _require_category_index(
        value,
        head="stick",
        cardinality=ACTION_HEAD_CARDINALITIES["stick"],
    )
    if index == 0:
        return StickCategory(
            index=0,
            direction_index=None,
            direction=None,
            magnitude_index=None,
            native_magnitude=0,
        )

    direction_index, magnitude_index = divmod(index - 1, 3)
    return StickCategory(
        index=index,
        direction_index=direction_index,
        direction=STICK_DIRECTION_NAMES[direction_index],
        magnitude_index=magnitude_index,
        native_magnitude=STICK_NATIVE_MAGNITUDES[magnitude_index],
    )


def decode_c_category(value: object) -> str:
    """Return the Appendix A6 semantic name for one C-head category."""

    index = _require_category_index(
        value,
        head="C",
        cardinality=ACTION_HEAD_CARDINALITIES["C"],
    )
    return C_HEAD_VALUES[index]


def decode_stick_axes(value: object) -> tuple[int, int]:
    """Map one stick category to the pinned native integer axes."""

    category = decode_stick_category(value)
    if category.neutral:
        return (0, 0)
    assert category.direction_index is not None
    assert category.magnitude_index is not None

    magnitude = category.native_magnitude
    diagonal = STICK_DIAGONAL_COMPONENTS[category.magnitude_index]
    return (
        (magnitude, 0),
        (diagonal, diagonal),
        (0, magnitude),
        (-diagonal, diagonal),
        (-magnitude, 0),
        (-diagonal, -diagonal),
        (0, -magnitude),
        (diagonal, -diagonal),
    )[category.direction_index]


_STICK_INDEX_BY_NATIVE_AXES: Mapping[tuple[int, int], int] = MappingProxyType(
    {
        decode_stick_axes(stick_index): stick_index
        for stick_index in range(ACTION_HEAD_CARDINALITIES["stick"])
    }
)
_C_INDEX_BY_NATIVE_MASK: Mapping[int, int] = MappingProxyType(
    {
        native_mask: c_index
        for c_index, native_mask in enumerate(C_BUTTON_MASKS)
    }
)
_KNOWN_NATIVE_BUTTON_MASK = (
    A_BUTTON
    | B_BUTTON
    | Z_TRIG
    | START_BUTTON
    | U_CBUTTONS
    | D_CBUTTONS
    | L_CBUTTONS
    | R_CBUTTONS
)
_NATIVE_C_BUTTON_MASK = (
    U_CBUTTONS | D_CBUTTONS | L_CBUTTONS | R_CBUTTONS
)


def encode_native_controller(
    value: object,
) -> tuple[int, int, int]:
    """Convert one factored action to ``(stick_x, stick_y, buttons)``."""

    action = validate_factored_action(value)
    stick_x, stick_y = decode_stick_axes(action["stick"])
    buttons = C_BUTTON_MASKS[action["C"]]
    for head in BERNOULLI_ACTION_HEADS:
        if action[head]:
            buttons |= BERNOULLI_BUTTON_MASKS[head]
    return stick_x, stick_y, buttons


def validate_factored_action(value: object) -> Mapping[str, object]:
    """Validate one selected factored action in the pinned native ordering.

    Stick 0 is neutral; non-neutral values follow ``1 + direction * 3 +
    magnitude`` with A6's direction and magnitude order. C values index
    :data:`C_HEAD_VALUES`. The four Bernoulli selections must be actual
    :class:`bool` values rather than integer stand-ins.
    """

    action = require_exact_fields(
        value,
        fields=ACTION_HEAD_NAMES,
        path="factored action",
    )
    _require_category_index(
        action["stick"],
        head="stick",
        cardinality=ACTION_HEAD_CARDINALITIES["stick"],
    )
    _require_category_index(
        action["C"],
        head="C",
        cardinality=ACTION_HEAD_CARDINALITIES["C"],
    )
    for head in BERNOULLI_ACTION_HEADS:
        if not isinstance(action[head], bool):
            raise V5ContractError(
                f"action head {head!r} must be a bool selection"
            )
    return action


@dataclass(frozen=True, slots=True)
class FactoredAction:
    """Typed action using the pinned native stick and C category indices."""

    stick_index: int
    a: bool
    b: bool
    z: bool
    start: bool
    c_index: int

    def __post_init__(self) -> None:
        validate_factored_action(self.as_dict())

    def as_dict(self) -> dict[str, object]:
        """Return the action keyed and ordered like the normative table."""

        result: dict[str, object] = {
            "stick": self.stick_index,
            "A": self.a,
            "B": self.b,
            "Z": self.z,
            "Start": self.start,
            "C": self.c_index,
        }
        validate_factored_action(result)
        return result

    def as_native_controller(self) -> tuple[int, int, int]:
        """Return the exact native axes and button bitmask."""

        return encode_native_controller(self.as_dict())

    @classmethod
    def from_native_controller(
        cls,
        stick_x: object,
        stick_y: object,
        buttons: object,
    ) -> FactoredAction:
        """Construct an action only from its exact canonical native encoding."""

        action = decode_native_controller(stick_x, stick_y, buttons)
        if cls is FactoredAction:
            return action
        return cls(
            stick_index=action.stick_index,
            a=action.a,
            b=action.b,
            z=action.z,
            start=action.start,
            c_index=action.c_index,
        )


def _require_native_integer(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise V5ContractError(f"native controller {field} must be an integer")
    return value


def decode_native_controller(
    stick_x: object,
    stick_y: object,
    buttons: object,
) -> FactoredAction:
    """Invert an exact canonical ``(stick_x, stick_y, buttons)`` encoding.

    Native axes are accepted only when they exactly equal one of the 25
    pinned stick encodings. Button masks may contain the four Bernoulli bits
    and zero or one C-button bit; every other representation fails closed.
    """

    native_axes = (
        _require_native_integer(stick_x, field="stick_x"),
        _require_native_integer(stick_y, field="stick_y"),
    )
    try:
        stick_index = _STICK_INDEX_BY_NATIVE_AXES[native_axes]
    except KeyError as exc:
        raise V5ContractError(
            "native controller stick axes are not a canonical V5 encoding: "
            f"{native_axes}"
        ) from exc

    native_buttons = _require_native_integer(buttons, field="buttons")
    if not 0 <= native_buttons <= 0xFFFF:
        raise V5ContractError(
            "native controller buttons must be in [0, 65535]"
        )
    unknown_bits = native_buttons & ~_KNOWN_NATIVE_BUTTON_MASK
    if unknown_bits:
        raise V5ContractError(
            "native controller buttons contain unknown bits: "
            f"0x{unknown_bits:04x}"
        )

    c_mask = native_buttons & _NATIVE_C_BUTTON_MASK
    try:
        c_index = _C_INDEX_BY_NATIVE_MASK[c_mask]
    except KeyError as exc:
        raise V5ContractError(
            "native controller buttons select multiple C directions"
        ) from exc

    return FactoredAction(
        stick_index=stick_index,
        a=bool(native_buttons & A_BUTTON),
        b=bool(native_buttons & B_BUTTON),
        z=bool(native_buttons & Z_TRIG),
        start=bool(native_buttons & START_BUTTON),
        c_index=c_index,
    )


__all__ = [
    "ACTION_DECISIONS_PER_SECOND",
    "ACTION_EMBEDDING_OUTPUT_DIM",
    "ACTION_HEAD_CARDINALITIES",
    "ACTION_HEAD_NAMES",
    "A_BUTTON",
    "BERNOULLI_BUTTON_MASKS",
    "BERNOULLI_ACTION_HEADS",
    "B_BUTTON",
    "C_BUTTON_MASKS",
    "C_HEAD_VALUES",
    "D_CBUTTONS",
    "FactoredAction",
    "L_CBUTTONS",
    "NATIVE_FRAMES_PER_ACTION_DECISION",
    "R_CBUTTONS",
    "START_BUTTON",
    "STICK_DIAGONAL_COMPONENTS",
    "STICK_DIRECTION_NAMES",
    "STICK_NATIVE_MAGNITUDES",
    "StickCategory",
    "U_CBUTTONS",
    "Z_TRIG",
    "decode_c_category",
    "decode_native_controller",
    "decode_stick_axes",
    "decode_stick_category",
    "encode_native_controller",
    "validate_factored_action",
]
