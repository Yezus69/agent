"""Small, dependency-free helpers for semantic Python source inspection."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable

from .model import SourceFile

_WORD_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[^A-Za-z0-9]+")


def words(value: str) -> tuple[str, ...]:
    """Split identifiers into exact lowercase words, including CamelCase."""

    return tuple(part.lower() for part in _WORD_BOUNDARY.split(value) if part)


def dotted_parts(node: ast.AST | None) -> tuple[str, ...] | None:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        parent = dotted_parts(node.value)
        if parent is not None:
            return (*parent, node.attr)
    return None


def import_bindings(source: SourceFile) -> dict[str, tuple[str, ...]]:
    """Map local import names to their fully qualified dotted identities."""

    bindings: dict[str, tuple[str, ...]] = {}
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported = tuple(alias.name.split("."))
                if alias.asname:
                    bindings[alias.asname] = imported
                else:
                    bindings[imported[0]] = (imported[0],)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from(source, node)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                bindings[local] = (*base, *alias.name.split("."))
    return bindings


def resolved_parts(
    node: ast.AST | None,
    bindings: dict[str, tuple[str, ...]],
) -> tuple[str, ...] | None:
    parts = dotted_parts(node)
    if not parts:
        return None
    bound = bindings.get(parts[0])
    if bound is None:
        return parts
    return (*bound, *parts[1:])


def imported_modules(source: SourceFile) -> Iterable[tuple[ast.AST, str]]:
    """Yield concrete imported modules, resolving relative imports."""

    for node in ast.walk(source.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from(source, node)
            for alias in node.names:
                if alias.name != "*":
                    yield node, ".".join((*base, *alias.name.split(".")))
                elif base:
                    yield node, ".".join(base)


def annotation_words(
    node: ast.AST | None,
    bindings: dict[str, tuple[str, ...]],
) -> frozenset[str]:
    found: set[str] = set()
    if node is None:
        return frozenset()
    for child in ast.walk(node):
        parts = resolved_parts(child, bindings)
        if parts:
            for part in parts:
                found.update(words(part))
        elif isinstance(child, ast.Constant) and isinstance(child.value, str):
            found.update(words(child.value))
    return frozenset(found)


def expression_words(node: ast.AST) -> frozenset[str]:
    found: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            found.update(words(child.id))
        elif isinstance(child, ast.Attribute):
            found.update(words(child.attr))
    return frozenset(found)


def _resolve_import_from(
    source: SourceFile,
    node: ast.ImportFrom,
) -> tuple[str, ...]:
    if node.level == 0:
        return tuple((node.module or "").split(".")) if node.module else ()
    package = source.module.split(".")
    if not source.is_package:
        package.pop()
    parents_to_drop = node.level - 1
    if parents_to_drop:
        package = package[:-parents_to_drop]
    if node.module:
        package.extend(node.module.split("."))
    return tuple(package)
