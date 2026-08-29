"""Command-line entry point for AUTODIDACT architecture guards."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

from .guards import GUARDS
from .model import Finding, Repository


def run_checks(
    root: str | Path | None = None,
    *,
    selected: Iterable[str] | None = None,
) -> tuple[Finding, ...]:
    """Run selected guards and return stable, de-duplicated findings."""

    repo = Repository.load(Path.cwd() if root is None else root)
    requested = None if selected is None else frozenset(selected)
    known = {name for name, _guard in GUARDS}
    if requested is not None:
        unknown = requested - known
        if unknown:
            raise ValueError(f"unknown guards: {', '.join(sorted(unknown))}")
    findings = list(repo.parse_findings)
    for name, guard in GUARDS:
        if requested is None or name in requested:
            findings.extend(guard(repo))
    return tuple(sorted(set(findings)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="check AUTODIDACT architecture invariants G1-G5"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="repository root (default: current directory)",
    )
    parser.add_argument(
        "--guard",
        action="append",
        choices=[name for name, _guard in GUARDS],
        dest="guards",
        help="run only this guard; may be repeated",
    )
    args = parser.parse_args(argv)
    findings = run_checks(args.root, selected=args.guards)
    if findings:
        for finding in findings:
            print(finding.render(args.root.resolve()))
        print(f"CI guards failed: {len(findings)} violation(s)")
        return 1
    selected = args.guards or [name for name, _guard in GUARDS]
    print(f"CI guards passed: {', '.join(selected)} (0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "run_checks"]
