"""Shared repository and diagnostic models for CI guards."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, order=True)
class Finding:
    """One deterministic, source-addressable guard violation."""

    guard: str
    code: str
    path: Path
    line: int
    message: str

    def render(self, root: Path) -> str:
        try:
            display_path = self.path.relative_to(root)
        except ValueError:
            display_path = self.path
        return (
            f"{self.guard} {self.code} "
            f"{display_path.as_posix()}:{self.line}: {self.message}"
        )


@dataclass(frozen=True)
class SourceFile:
    """A parsed Python file with its importable module identity."""

    path: Path
    module: str
    is_package: bool
    tree: ast.Module


@dataclass(frozen=True)
class Repository:
    """The deliberately narrow repository surface guarded by WP-06."""

    root: Path
    sources: tuple[SourceFile, ...]
    first_party: tuple[SourceFile, ...]
    tests: tuple[SourceFile, ...]
    parse_findings: tuple[Finding, ...]

    @classmethod
    def load(cls, root: str | Path) -> "Repository":
        resolved = Path(root).resolve()
        findings: list[Finding] = []
        autodidact_paths = _autodidact_paths(resolved)
        sources = tuple(
            _load_python_files(
                root=resolved,
                base=resolved / "src",
                paths=autodidact_paths,
                findings=findings,
            )
        )
        other_src = tuple(
            _load_python_files(
                root=resolved,
                base=resolved / "src",
                paths=_first_party_paths(
                    resolved / "src",
                    excluded=frozenset(autodidact_paths),
                ),
                findings=findings,
            )
        )
        scripts = tuple(
            _load_python_files(
                root=resolved,
                base=resolved,
                paths=_first_party_paths(resolved / "scripts"),
                findings=findings,
            )
        )
        tests = tuple(
            _load_python_files(
                root=resolved,
                base=resolved,
                paths=_acceptance_test_paths(resolved),
                findings=findings,
            )
        )
        first_party_sources = tuple(
            source
            for source in sources
            if _is_first_party_path(resolved / "src", source.path)
        )
        return cls(
            root=resolved,
            sources=sources,
            first_party=(*first_party_sources, *other_src, *scripts),
            tests=tests,
            parse_findings=tuple(findings),
        )

    def source(self, module: str) -> SourceFile | None:
        return next((item for item in self.sources if item.module == module), None)


def _autodidact_paths(root: Path) -> tuple[Path, ...]:
    package = root / "src" / "autodidact"
    if not package.is_dir():
        return ()
    return tuple(sorted(package.rglob("*.py")))


_FIRST_PARTY_EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "_vendor",
        "__pycache__",
        "build",
        "dist",
        "extern",
        "fixtures",
        "generated",
        "tests",
        "third_party",
        "vendor",
        "vendored",
        "venv",
    }
)


def _first_party_paths(
    base: Path,
    *,
    excluded: frozenset[Path] = frozenset(),
) -> tuple[Path, ...]:
    if not base.is_dir():
        return ()
    return tuple(
        path
        for path in sorted(base.rglob("*.py"))
        if path not in excluded and _is_first_party_path(base, path)
    )


def _is_first_party_path(base: Path, path: Path) -> bool:
    return not (_FIRST_PARTY_EXCLUDED_PARTS & set(path.relative_to(base).parts))


def _acceptance_test_paths(root: Path) -> tuple[Path, ...]:
    tests = root / "tests"
    if not tests.is_dir():
        return ()
    return tuple(
        path
        for path in sorted(tests.rglob("test_*.py"))
        if "fixtures" not in path.relative_to(tests).parts
    )


def _load_python_files(
    *,
    root: Path,
    base: Path,
    paths: Iterable[Path],
    findings: list[Finding],
) -> Iterable[SourceFile]:
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as error:
            line = error.lineno if isinstance(error, SyntaxError) else 1
            findings.append(
                Finding(
                    guard="SOURCE",
                    code="SOURCE-PARSE",
                    path=path,
                    line=line or 1,
                    message=f"cannot parse guarded Python source: {error}",
                )
            )
            continue
        relative = path.relative_to(base).with_suffix("")
        parts = list(relative.parts)
        is_package = parts[-1] == "__init__"
        if is_package:
            parts.pop()
        module = ".".join(parts)
        yield SourceFile(
            path=path,
            module=module,
            is_package=is_package,
            tree=tree,
        )
