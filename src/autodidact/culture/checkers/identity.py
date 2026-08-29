"""Stable identities and filesystem locations for compiled checkers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_CHECKER_ID = re.compile(
    r"^(?P<game>[a-z][a-z0-9_]*)/"
    r"(?P<name>[a-z][a-z0-9_]*)@v(?P<version>[1-9][0-9]*)$"
)


class CheckerIdentityError(ValueError):
    """A checker id is not a canonical, path-safe versioned identity."""


@dataclass(frozen=True, slots=True)
class CheckerIdentity:
    """Parsed ``game/name@vN`` identity used by goals and artifacts."""

    game: str
    name: str
    version: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.game, str)
            or not isinstance(self.name, str)
            or isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or _CHECKER_ID.fullmatch(f"{self.game}/{self.name}@v{self.version}") is None
        ):
            raise CheckerIdentityError(
                "checker identity components must form canonical "
                "'game/checker_name@vN' text"
            )

    @classmethod
    def parse(cls, value: str) -> "CheckerIdentity":
        if not isinstance(value, str):
            raise CheckerIdentityError("checker_id must be a string")
        match = _CHECKER_ID.fullmatch(value)
        if match is None:
            raise CheckerIdentityError(
                "checker_id must match 'game/checker_name@vN' using lowercase "
                "letters, digits, and underscores"
            )
        return cls(
            game=match.group("game"),
            name=match.group("name"),
            version=int(match.group("version")),
        )

    @property
    def checker_id(self) -> str:
        return f"{self.game}/{self.name}@v{self.version}"

    @property
    def relative_path(self) -> Path:
        return Path(self.game) / f"{self.name}_v{self.version}.py"


__all__ = ["CheckerIdentity", "CheckerIdentityError"]
