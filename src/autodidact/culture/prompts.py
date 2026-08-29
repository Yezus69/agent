"""Closed, validated access to packaged culture prompt templates.

Prompt callers select an enum member rather than a filesystem path. Templates
use ``${name}`` placeholders and declare their complete variable surface here;
rendering fails when a caller omits a variable or supplies an unexpected one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, unique
from importlib import resources
from string import Template
from types import MappingProxyType
from typing import Final


class PromptAssetError(RuntimeError):
    """A packaged prompt asset is missing or violates its static contract."""


class PromptRenderError(ValueError):
    """A caller supplied values that do not match a prompt's variable contract."""


@unique
class PromptName(str, Enum):
    """Every prompt template that culture code is allowed to load."""

    MENU_PILOT = "menu_pilot"
    SEED_PLAYER = "seed_player"
    GOAL_PROPOSER = "goal_proposer"
    CLIP_JUDGE = "clip_judge"
    CHECKER_AUTHOR = "checker_author"
    NAMER = "namer"
    HUD_READING = "hud_reading"
    SM64_MENU_PILOT = "sm64_menu_pilot"
    SM64_SEED_PLAYER = "sm64_seed_player"


AssetPath = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _PromptSpec:
    assets: tuple[AssetPath, ...]
    variable_names: tuple[str, ...]


_MENU_VARIABLES = ("objective", "available_actions", "visual_context")
_SEED_VARIABLES = ("objective", "available_actions", "visual_context")

_PROMPT_SPECS: Final = MappingProxyType(
    {
        PromptName.MENU_PILOT: _PromptSpec(
            assets=(("prompts", "generic", "menu_pilot.txt"),),
            variable_names=_MENU_VARIABLES,
        ),
        PromptName.SEED_PLAYER: _PromptSpec(
            assets=(("prompts", "generic", "seed_player.txt"),),
            variable_names=_SEED_VARIABLES,
        ),
        PromptName.GOAL_PROPOSER: _PromptSpec(
            assets=(("prompts", "generic", "goal_proposer.txt"),),
            variable_names=(
                "frontier_context",
                "skill_statistics",
                "place_context",
                "goal_spec_schema",
            ),
        ),
        PromptName.CLIP_JUDGE: _PromptSpec(
            assets=(("prompts", "generic", "clip_judge.txt"),),
            variable_names=("goal_spec", "clip_context", "verdict_schema"),
        ),
        PromptName.CHECKER_AUTHOR: _PromptSpec(
            assets=(("prompts", "generic", "checker_author.txt"),),
            variable_names=(
                "checker_request",
                "checker_contract",
                "labeled_examples",
            ),
        ),
        PromptName.NAMER: _PromptSpec(
            assets=(("prompts", "generic", "namer.txt"),),
            variable_names=("subject_kind", "visual_context", "existing_names"),
        ),
        PromptName.HUD_READING: _PromptSpec(
            assets=(("prompts", "capability", "hud_reading.txt"),),
            variable_names=("requested_fields", "frame_context"),
        ),
        PromptName.SM64_MENU_PILOT: _PromptSpec(
            assets=(
                ("prompts", "generic", "menu_pilot.txt"),
                ("prompts", "sm64", "menu_pilot.txt"),
            ),
            variable_names=_MENU_VARIABLES,
        ),
        PromptName.SM64_SEED_PLAYER: _PromptSpec(
            assets=(
                ("prompts", "generic", "seed_player.txt"),
                ("prompts", "sm64", "seed_player.txt"),
            ),
            variable_names=_SEED_VARIABLES,
        ),
    }
)


def _asset_label(parts: AssetPath) -> str:
    return "/".join(parts)


def _read_asset_bytes(parts: AssetPath) -> bytes:
    target = resources.files(__package__)
    for component in parts:
        target = target.joinpath(component)
    try:
        return target.read_bytes()
    except (FileNotFoundError, OSError) as error:
        raise PromptAssetError(
            f"cannot read packaged prompt asset {_asset_label(parts)!r}: {error}"
        ) from error


def _decode_asset(data: bytes, parts: AssetPath) -> str:
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise PromptAssetError(
            f"packaged prompt asset {_asset_label(parts)!r} is not valid UTF-8"
        ) from error
    if not text.strip():
        raise PromptAssetError(
            f"packaged prompt asset {_asset_label(parts)!r} is empty"
        )
    return text.strip()


def _template_identifiers(text: str, *, prompt: PromptName) -> tuple[str, ...]:
    identifiers: list[str] = []
    for match in Template.pattern.finditer(text):
        if match.group("invalid") is not None:
            raise PromptAssetError(
                f"prompt {prompt.value!r} contains an invalid template placeholder"
            )
        identifier = match.group("named") or match.group("braced")
        if identifier is not None and identifier not in identifiers:
            identifiers.append(identifier)
    return tuple(identifiers)


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A validated prompt and its exact named-variable contract."""

    name: PromptName
    text: str
    variable_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.name) is not PromptName:
            raise TypeError("name must be a PromptName enum member")
        if not isinstance(self.text, str) or not self.text.strip():
            raise PromptAssetError("prompt template text must be nonempty")
        if not isinstance(self.variable_names, tuple) or len(
            self.variable_names
        ) != len(set(self.variable_names)):
            raise PromptAssetError(
                "prompt template variable_names must be a unique tuple"
            )
        actual = set(_template_identifiers(self.text, prompt=self.name))
        expected = set(self.variable_names)
        if actual != expected:
            missing = sorted(expected - actual)
            undeclared = sorted(actual - expected)
            raise PromptAssetError(
                f"prompt {self.name.value!r} variable declaration mismatch: "
                f"missing={missing!r}, undeclared={undeclared!r}"
            )

    def render(self, /, **variables: str) -> str:
        """Render with exactly the declared string variables."""

        expected = set(self.variable_names)
        provided = set(variables)
        missing = [name for name in self.variable_names if name not in provided]
        unexpected = sorted(provided - expected)
        if missing or unexpected:
            details: list[str] = []
            if missing:
                details.append(f"missing={missing!r}")
            if unexpected:
                details.append(f"unexpected={unexpected!r}")
            raise PromptRenderError(
                f"variables for prompt {self.name.value!r} do not match its contract: "
                + ", ".join(details)
            )
        non_strings = [
            name for name in self.variable_names if not isinstance(variables[name], str)
        ]
        if non_strings:
            raise PromptRenderError(
                f"prompt variables must be strings: {non_strings!r}"
            )
        try:
            return Template(self.text).substitute(variables)
        except (KeyError, ValueError) as error:  # Defensive against asset drift.
            raise PromptAssetError(
                f"validated prompt {self.name.value!r} could not be rendered"
            ) from error


def load_prompt(name: PromptName) -> PromptTemplate:
    """Load one prompt from its closed enum identifier.

    Strings are intentionally not coerced into ``PromptName``. This keeps
    resource selection separate from all caller-controlled path-like values.
    """

    if type(name) is not PromptName:
        raise TypeError("name must be a PromptName enum member")
    spec = _PROMPT_SPECS[name]
    parts = tuple(_decode_asset(_read_asset_bytes(path), path) for path in spec.assets)
    text = "\n\n".join(parts)
    return PromptTemplate(name=name, text=text, variable_names=spec.variable_names)


def render_prompt(name: PromptName, /, **variables: str) -> str:
    """Load and strictly render one packaged prompt."""

    return load_prompt(name).render(**variables)


if set(_PROMPT_SPECS) != set(PromptName):
    raise RuntimeError("every PromptName must have exactly one packaged prompt spec")


__all__ = [
    "PromptAssetError",
    "PromptName",
    "PromptRenderError",
    "PromptTemplate",
    "load_prompt",
    "render_prompt",
]
