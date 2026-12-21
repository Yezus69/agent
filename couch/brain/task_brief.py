"""Lossless manual evidence. Roles are retrieval hints, never action or reward rules."""

import re
from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class Clause:
    text: str
    heading: str
    roles: frozenset[str]
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class TaskBrief:
    raw: str
    clauses: tuple[Clause, ...]

    def for_role(self, role: str) -> tuple[Clause, ...]:
        return tuple(c for c in self.clauses if role in c.roles)

    @property
    def objectives(self) -> tuple[Clause, ...]:
        return self.for_role("objective")

    def chunks(self, max_words: int = 32) -> tuple[Clause, ...]:
        """Bound individual inputs without truncating the corpus or losing source offsets."""
        if max_words < 1:
            raise ValueError("max_words must be positive")
        parts = []
        for c in self.clauses:
            words = list(re.finditer(r"\S+", c.text))
            for i in range(0, len(words), max_words):
                window = words[i : i + max_words]
                a, b = c.start + window[0].start(), c.start + window[-1].end()
                parts.append(replace(c, text=self.raw[a:b], start=a, end=b))
        return tuple(parts)


_SECTIONS = {
    "objective": r"objectives?|goals?|missions?|tasks?|requests?|aims?|outcomes?|success criteria|win conditions?",
    "constraint": r"constraints?|requirements?|rules?|limits?|restrictions?",
    "persistence": r"persistence|progress|saves?|saving|checkpoints?",
    "hazard": r"hazards?|safety|risks?|dangers?|health|lives|damage|enemies|threats?|failure|warnings?",
    "action": r"controls?|actions?|moves?|buttons?|inputs?|actuators?|abilities",
    "observation": r"hud|sensors?|observations?|displays?|indicators?|counters?",
}
_CUES = {
    "objective": r"(?:your|the|our) (?:goal|objective|task|mission|request) is",
    "constraint": r"must|cannot|never|only|unless|requires?|do not|at (?:least|most)",
    "persistence": r"sav(?:e[ds]?|ing)|persist\w*|retain\w*|kept|resets?|restarts?|checkpoints?|counts? once",
    "hazard": r"hazards?|dangers?|damage|hurt\w*|death|los(?:e|es|ing) a life",
    "action": r"press(?:es|ed|ing)?|buttons?|tap|release",
    "observation": r"hud|counters?|indicators?|gauges?|meters?|displays?",
}
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_BREAK = re.compile(r"(?<=[.!?])(?<!\d\.)\s+|\n[ \t]*\r?\n|\n(?=[ \t]*(?:[-*+•]|\d+[.)])\s+)")


def _roles(patterns, text):
    return {key for key, pattern in patterns.items() if re.search(rf"\b(?:{pattern})\b", text, re.I)}


def _heading(line):
    if _BULLET.match(line):
        return None
    mark = re.search(r"[:：]|\s+[-–—]\s+", line)
    label = line[: mark.start()] if mark else line
    title = label.strip(" \t#*_[]\r\n")
    if not title:
        return None
    structural = line.lstrip().startswith(("#", "[", "**"))
    name = title.split("(")[0].strip()
    roles = _roles(_SECTIONS, name)
    if not structural and not mark:
        if re.search(_CUES["objective"], name, re.I) or name.endswith((".", "!", "?")):
            return None
        if not name.isupper() and not any(re.fullmatch(pattern, name, re.I) for pattern in _SECTIONS.values()):
            return None
    if not (structural or roles or name.isupper() or name.istitle()):
        return None
    offset = mark.end() if mark else len(line)
    if line.lstrip().startswith("**") and line[offset:].startswith("**"):
        offset += 2
    return title, roles, offset


def parse_manual(text: str) -> TaskBrief:
    """Index every section, including unfamiliar ones. Never invent an absent objective."""
    clauses = []
    heading, roles, start, title_pos = "", set(), 0, 0

    def emit(stop):
        a = start
        before = len(clauses)
        for boundary in [*_BREAK.finditer(text, start, stop), None]:
            b = boundary.start() if boundary else stop
            piece = text[a:b]
            if piece.strip():
                lo, hi = a + len(piece) - len(piece.lstrip()), a + len(piece.rstrip())
                body = text[lo:hi]
                tags = roles | _roles(_CUES, " ".join(body.split()))
                clauses.append(Clause(body, heading, frozenset(tags or {"context"}), lo, hi))
            a = boundary.end() if boundary else stop
        if len(clauses) == before and heading:
            clauses.append(
                Clause(heading, heading, frozenset(roles or {"context"}), title_pos, title_pos + len(heading))
            )

    pos = 0
    for line in text.splitlines(keepends=True):
        if parsed := _heading(line):
            emit(pos)
            heading, roles, offset = parsed
            title_pos = pos + line.index(heading)
            start = pos + offset
        pos += len(line)
    emit(len(text))
    return TaskBrief(text, tuple(clauses))
