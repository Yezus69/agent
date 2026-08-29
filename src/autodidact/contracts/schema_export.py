"""Generate or verify the committed JSON Schema contract artifacts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from .models import PUBLIC_MODELS, ContractModel

SCHEMA_DIRECTORY = Path(__file__).with_name("schemas")
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"


def schema_filename(model: type[ContractModel]) -> str:
    """Return the stable artifact name for a public model."""

    characters: list[str] = []
    for index, character in enumerate(model.__name__):
        if index and character.isupper():
            characters.append("-")
        characters.append(character.lower())
    return "".join(characters) + ".schema.json"


def rendered_schemas() -> dict[str, str]:
    """Render every public model deterministically."""

    rendered: dict[str, str] = {}
    for model in PUBLIC_MODELS:
        schema = model.model_json_schema(mode="validation")
        schema["$schema"] = SCHEMA_DIALECT
        rendered[schema_filename(model)] = (
            json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
    return rendered


def write_schemas(directory: Path = SCHEMA_DIRECTORY) -> None:
    """Write the canonical schema set."""

    directory.mkdir(parents=True, exist_ok=True)
    expected = rendered_schemas()
    for filename, content in expected.items():
        (directory / filename).write_text(content, encoding="utf-8", newline="\n")


def schema_differences(
    directory: Path = SCHEMA_DIRECTORY,
) -> Mapping[str, str]:
    """Describe missing, stale, and unexpected schema artifacts."""

    expected = rendered_schemas()
    differences: dict[str, str] = {}
    actual_names = {path.name for path in directory.glob("*.schema.json")}
    for filename, content in expected.items():
        path = directory / filename
        if not path.exists():
            differences[filename] = "missing"
        elif path.read_text(encoding="utf-8") != content:
            differences[filename] = "stale"
    for filename in sorted(actual_names - expected.keys()):
        differences[filename] = "unexpected"
    return differences


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on schema drift")
    parser.add_argument("--output", type=Path, default=SCHEMA_DIRECTORY)
    args = parser.parse_args(argv)

    if args.check:
        differences = schema_differences(args.output)
        if differences:
            for filename, state in sorted(differences.items()):
                print(f"{state}: {filename}")
            return 1
        print(f"schemas current ({len(PUBLIC_MODELS)} models)")
        return 0

    write_schemas(args.output)
    print(f"wrote {len(PUBLIC_MODELS)} schemas to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
