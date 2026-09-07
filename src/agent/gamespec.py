"""Controller and RGB observation types, with a separate owner-report schema."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class StepResult:
    """Rendered RGB and transport discontinuities; no game-state measurements."""
    frames: np.ndarray
    restarted: list[bool] = field(default_factory=list)
    hi0: np.ndarray | None = None
    full_frames: np.ndarray | None = None


@dataclass(frozen=True)
class ActionHead:
    name: str
    size: int
    labels: tuple[str, ...] = ()
    kind: str = "button"      # "axis": a direction that is held (a stick); "button": tapped, mostly released
    vectors: tuple = ()       # axis heads: the (x, y) the pad reports per value, so the agent can average its own
                              # movement commands over a path (the direct direction to a hindsight goal)


@dataclass(frozen=True)
class ActionSpace:
    heads: tuple[ActionHead, ...]

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(h.size for h in self.heads)

    @property
    def n_heads(self) -> int:
        return len(self.heads)

    @property
    def onehot_dim(self) -> int:
        return int(sum(self.sizes))

    @property
    def offsets(self) -> tuple[int, ...]:
        return tuple(int(v) for v in np.cumsum((0,) + self.sizes[:-1]))

    def neutral(self) -> np.ndarray:
        return np.zeros(self.n_heads, dtype=np.int64)

    @property
    def axis(self) -> int:
        """The movement axis head (the first head of kind "axis"; 0 if none)."""
        return next((k for k, h in enumerate(self.heads) if h.kind == "axis"), 0)

    def axis_vectors(self) -> np.ndarray:
        """(size, 2) float32 unit-scaled vectors of the movement axis' values (zeros without vectors)."""
        h = self.heads[self.axis]
        v = np.zeros((h.size, 2), dtype=np.float32)
        if h.vectors:
            v[:len(h.vectors)] = np.asarray(h.vectors, dtype=np.float32)[:, :2]
            m = float(np.linalg.norm(v, axis=1).max())
            if m > 0:
                v /= m
        return v

    def onehot(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.int64)
        if actions.ndim == 1:
            actions = actions[None]
        out = np.zeros((actions.shape[0], self.onehot_dim), dtype=np.float32)
        rows = np.arange(actions.shape[0])
        for h, off in enumerate(self.offsets):
            out[rows, off + actions[:, h]] = 1.0
        return out

    def describe(self, action: np.ndarray) -> str:
        parts = []
        for h, a in zip(self.heads, action):
            a = int(a)
            if a == 0 and h.size > 1:
                continue
            parts.append(f"{h.name}:{h.labels[a] if a < len(h.labels) else a}")
        return " ".join(parts) or "neutral"


@dataclass(frozen=True)
class MeasureSchema:
    """Formatting for owner evaluation only; never an observation or training target."""
    scene_field: str = "level"                       # discrete scene id
    place_fields: tuple[str, ...] = ("x", "y", "z")  # continuous place coordinates (may be empty)
    progress_fields: tuple[str, ...] = ("stars",)
    death_field: str | None = "dead"
    pause_field: str | None = "paused"
    scene_names: dict = field(default_factory=dict)

    def scene_name(self, scene: int) -> str:
        return self.scene_names.get(int(scene), f"scene_{int(scene)}")

    def summarize(self, m: dict) -> str:
        if not m.get("valid"):
            return "no measure"
        parts = [self.scene_name(m.get(self.scene_field, -1))]
        if "area" in m:
            parts.append(f"area{m['area']}")
        for f in self.progress_fields:
            if f in m:
                parts.append(f"{f}={int(m[f]) if not isinstance(m[f], bool) else int(m[f])}")
        if self.place_fields and all(f in m for f in self.place_fields):
            parts.append("pos=(" + ",".join(f"{float(m[f]):.0f}" for f in self.place_fields) + ")")
        if self.death_field and m.get(self.death_field):
            parts.append("DEAD")
        if self.pause_field and m.get(self.pause_field):
            parts.append("PAUSED")
        return " ".join(parts)


@dataclass(frozen=True)
class GameSpec:
    """What an adapter tells the agent: the pad, and a short brief about the game for the mind.

    ``brief`` is the only game knowledge the agent is handed. It may say anything true of the whole game: its
    name, what progress means ("collect stars", "win the match"), how its controls work and how things are
    entered or used. It never contains routes or scene-specific instructions ("in this room go left"): those the
    agent must find out for itself, and they would have to be rewritten for every scene."""
    name: str
    actions: ActionSpace
    measure: MeasureSchema
    brief: str = ""


__all__ = ["ActionHead", "ActionSpace", "MeasureSchema", "GameSpec", "StepResult"]
