"""Bounded YAML loading with duplicate mappings rejected at every depth."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode


MAX_CONTROL_YAML_BYTES = 1024 * 1024


class ControlYamlError(ValueError):
    """A control document is too large, unreadable, or structurally ambiguous."""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as error:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "mapping keys must be hashable",
                key_node.start_mark,
            ) from error
        if duplicate:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate mapping key {key!r}",
                key_node.start_mark,
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_control_yaml(path: Path, *, label: str) -> object:
    """Read one local control document without accepting ambiguous mappings."""

    try:
        size = path.stat().st_size
        if size <= 0:
            raise ControlYamlError(f"{label} is empty")
        if size > MAX_CONTROL_YAML_BYTES:
            raise ControlYamlError(f"{label} exceeds its size limit")
        with path.open("rb") as source:
            payload = source.read(MAX_CONTROL_YAML_BYTES + 1)
        if len(payload) > MAX_CONTROL_YAML_BYTES:
            raise ControlYamlError(f"{label} exceeds its size limit")
        text = payload.decode("utf-8")
        return yaml.load(text, Loader=_UniqueKeySafeLoader)
    except ControlYamlError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ControlYamlError(f"cannot read {label}: {error}") from error


__all__ = ["ControlYamlError", "MAX_CONTROL_YAML_BYTES", "load_control_yaml"]
