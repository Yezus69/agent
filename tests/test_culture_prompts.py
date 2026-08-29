from __future__ import annotations

from pathlib import Path

import pytest

import autodidact.culture.prompts as prompt_module
from autodidact.culture.macros import MacroCommand
from autodidact.culture.prompts import (
    PromptAssetError,
    PromptName,
    PromptRenderError,
    PromptTemplate,
    load_prompt,
    render_prompt,
)

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility.
    import tomli as tomllib


REPO_ROOT = Path(__file__).resolve().parents[1]


def _values_for(name: PromptName) -> dict[str, str]:
    return {
        variable: f"<{name.value}:{variable}>"
        for variable in load_prompt(name).variable_names
    }


def test_prompt_enum_is_closed_and_every_asset_loads_as_nonempty_utf8() -> None:
    assert {item.value for item in PromptName} == {
        "menu_pilot",
        "seed_player",
        "goal_proposer",
        "clip_judge",
        "checker_author",
        "namer",
        "hud_reading",
        "sm64_menu_pilot",
        "sm64_seed_player",
    }
    for name in PromptName:
        prompt = load_prompt(name)
        assert prompt.name is name
        assert prompt.text.strip()
        assert "\ufffd" not in prompt.text
        assert prompt.text.encode("utf-8").decode("utf-8") == prompt.text


def test_loader_rejects_strings_and_path_like_tricks_by_construction() -> None:
    with pytest.raises(TypeError, match="PromptName"):
        load_prompt("menu_pilot")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PromptName"):
        load_prompt("../contracts/schemas/action.schema.json")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PromptName("../../outside")


@pytest.mark.parametrize("name", list(PromptName))
def test_rendering_requires_exact_explicit_string_variables(name: PromptName) -> None:
    prompt = load_prompt(name)
    values = _values_for(name)
    rendered = render_prompt(name, **values)

    assert rendered.strip()
    assert "${" not in rendered
    for value in values.values():
        assert value in rendered

    missing = dict(values)
    missing.pop(prompt.variable_names[0])
    with pytest.raises(PromptRenderError, match="missing"):
        prompt.render(**missing)

    with pytest.raises(PromptRenderError, match="unexpected"):
        prompt.render(**values, undeclared="not allowed")

    invalid = dict(values)
    invalid[prompt.variable_names[0]] = 1  # type: ignore[assignment]
    with pytest.raises(PromptRenderError, match="must be strings"):
        prompt.render(**invalid)  # type: ignore[arg-type]


def test_sm64_knowledge_is_confined_to_sm64_menu_and_seed_supplements() -> None:
    generic_names = {
        PromptName.MENU_PILOT,
        PromptName.SEED_PLAYER,
        PromptName.GOAL_PROPOSER,
        PromptName.CLIP_JUDGE,
        PromptName.CHECKER_AUTHOR,
        PromptName.NAMER,
        PromptName.HUD_READING,
    }
    game_terms = (
        "super mario",
        "sm64",
        "mario",
        "bob-omb",
        "king bob-omb",
        "file select",
        "painting",
    )
    for name in generic_names:
        text = load_prompt(name).text.casefold()
        assert not any(term in text for term in game_terms)

    menu = load_prompt(PromptName.SM64_MENU_PILOT).text.casefold()
    seed = load_prompt(PromptName.SM64_SEED_PLAYER).text.casefold()
    assert "super mario 64" in menu and "file select" in menu
    assert "super mario 64" in seed and "king bob-omb" in seed
    assert (
        load_prompt(PromptName.MENU_PILOT).text
        in load_prompt(PromptName.SM64_MENU_PILOT).text
    )
    assert (
        load_prompt(PromptName.SEED_PLAYER).text
        in load_prompt(PromptName.SM64_SEED_PLAYER).text
    )


def test_menu_and_seed_prompts_require_the_exact_macro_command_fields() -> None:
    expected_fields = set(MacroCommand.model_fields)
    assert expected_fields == {
        "stick",
        "hold_ms",
        "press",
        "hold",
        "target",
        "declared_done",
    }
    for name in (
        PromptName.MENU_PILOT,
        PromptName.SEED_PLAYER,
        PromptName.SM64_MENU_PILOT,
        PromptName.SM64_SEED_PLAYER,
    ):
        text = load_prompt(name).text
        for field in expected_fields:
            assert f'"{field}"' in text
        assert '"action_id"' not in text
        assert '"reason"' not in text


def test_loader_fails_closed_on_invalid_or_empty_asset_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prompt_module, "_read_asset_bytes", lambda _path: b"\xff")
    with pytest.raises(PromptAssetError, match="UTF-8"):
        load_prompt(PromptName.HUD_READING)

    monkeypatch.setattr(prompt_module, "_read_asset_bytes", lambda _path: b" \r\n\t")
    with pytest.raises(PromptAssetError, match="empty"):
        load_prompt(PromptName.HUD_READING)


def test_prompt_template_cannot_be_constructed_with_an_invalid_contract() -> None:
    with pytest.raises(PromptAssetError, match="declaration mismatch"):
        PromptTemplate(
            name=PromptName.NAMER,
            text="Use ${declared} and ${undeclared}",
            variable_names=("declared",),
        )
    with pytest.raises(PromptAssetError, match="invalid template placeholder"):
        PromptTemplate(
            name=PromptName.NAMER,
            text="Use ${nested.attribute}",
            variable_names=("nested",),
        )


def test_pyproject_packages_every_prompt_asset_directory() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    package_data = project["tool"]["setuptools"]["package-data"]
    assert package_data["autodidact.culture"] == [
        "prompts/capability/*.txt",
        "prompts/generic/*.txt",
        "prompts/sm64/*.txt",
    ]
