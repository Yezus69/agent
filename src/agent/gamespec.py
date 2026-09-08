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
class Program:
    """What the body does on reaching a thing of this kind, or in a situation: the stick keeps pushing toward the
    point (``push``; ``slow``: at walking magnitude) and a button head (by name) is held ``hold`` decisions every
    ``period`` decisions (0: no button)."""
    name: str
    button: str | None = None
    period: int = 0
    push: bool = True
    hold: int = 1
    slow: bool = False
    approach: str = "direct"   # "behind": a thing that faces the body is gone round first, then taken from its back
    judged: bool = False       # the mind judges the last seconds every so often while it runs (a fight has no cut)


@dataclass(frozen=True)
class GameSpec:
    """What an adapter tells the agent: the pad, a short brief about the game and the mission, for the mind.

    ``brief`` says what is true of the whole game: its name, what progress means ("collect stars", "win the
    match"), how its controls work and how things are entered or used. ``mission`` is the walkthrough a player
    would know before sitting down: the steps, in order, toward the first goal, each naming the visible thing to
    reach and what to do with it. The mind reads both; nothing else in the agent knows the game, so a new game is
    a new adapter and a new brief."""
    name: str
    actions: ActionSpace
    measure: MeasureSchema
    brief: str = ""
    mission: tuple[str, ...] = ()
    programs: tuple[Program, ...] = ()          # the mind's ``how`` vocabulary: what to do on reaching a thing
    reflexes: dict = field(default_factory=dict)  # situation -> Program the body runs on its own
    body: str = "visible"                        # "none": a view through the body's own eyes (no body to track)

    def program(self, name: str) -> Program | None:
        return next((p for p in self.programs if p.name == name), None)


__all__ = ["ActionHead", "ActionSpace", "MeasureSchema", "Program", "GameSpec", "StepResult"]
