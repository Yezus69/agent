"""The per-game contract. Everything outside the adapter reads this.

A game adapter supplies one GameSpec: how the body acts (factored action
heads), what the coach can measure (a schema over the per-step Measure
dict), how places are keyed for the archive, how scenes are named, and how
states are returned to. The coach loop, discovery, ladders, practice, and
PPO never mention a game; they mention the spec.

  SM64 (native port)  : N64 pad heads; telemetry place x/y/z; scenes = level ids;
                        savestates (tier A).
  PC game in a VM     : keyboard+mouse heads; place from a learned embedding
                        and coach-written HUD detectors; VM snapshots (tier A,
                        slow) or game checkpoints (tier B).
  Live-service shooter: same heads; place from embedding; no state control
                        (tier C: return = a navigation skill from a spawn).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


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
    """Which Measure fields mean what. Fields absent from a game are simply
    not listed; the archive and programs adapt."""
    scene_field: str = "level"                       # discrete scene id
    place_fields: tuple[str, ...] = ("x", "y", "z")  # continuous place coordinates (may be empty)
    place_res: tuple[float, ...] = (300.0, 300.0, 300.0)
    height_field: str | None = "y"                   # for "prefer high" and the like
    progress_fields: tuple[str, ...] = ("stars",)    # counters/flags that mark progress (part of the cell key)
    death_field: str | None = "dead"
    pause_field: str | None = "paused"
    place_code_field: str = "place"                  # discrete place code when place_fields are empty (embedding)
    scene_names: dict = field(default_factory=dict)
    first_playable_scene: int = 0                    # scenes below this are menus

    def scene_name(self, scene: int) -> str:
        return self.scene_names.get(int(scene), f"scene_{int(scene)}")

    def playable(self, m: dict) -> bool:
        return bool(m.get("valid")) and int(m.get(self.scene_field, -1)) >= self.first_playable_scene

    def pos(self, m: dict) -> tuple[float, ...]:
        return tuple(float(m[f]) for f in self.place_fields)

    def has_place(self, m: dict) -> bool:
        return all(f in m for f in self.place_fields) and bool(self.place_fields)

    def cell_key(self, m: dict) -> tuple:
        """Go-Explore cell: scene, progress counters, coarse place."""
        if not m.get("valid"):
            return ("invalid",)
        key: list = [int(m.get(self.scene_field, -1))]
        for f in self.progress_fields:
            v = m.get(f, 0)
            key.append(int(v) if not isinstance(v, bool) else int(bool(v)))
        if self.place_fields and self.has_place(m):
            for f, res in zip(self.place_fields, self.place_res):
                key.append(int(math.floor(float(m[f]) / float(res))))
        else:
            key.append(int(m.get(self.place_code_field, -1)))
        return tuple(key)

    def dist(self, a: dict, b: dict) -> float:
        if self.place_fields and self.has_place(a) and self.has_place(b):
            return math.sqrt(sum((float(a[f]) - float(b[f])) ** 2 for f in self.place_fields))
        return 0.0 if a.get(self.place_code_field) == b.get(self.place_code_field) else 1.0

    def summarize(self, m: dict) -> str:
        if not m.get("valid"):
            return "no measure"
        parts = [self.scene_name(m.get(self.scene_field, -1))]
        if "area" in m:
            parts.append(f"area{m['area']}")
        for f in self.progress_fields:
            if f in m:
                parts.append(f"{f}={int(m[f]) if not isinstance(m[f], bool) else int(m[f])}")
        if self.place_fields and self.has_place(m):
            parts.append("pos=(" + ",".join(f"{float(m[f]):.0f}" for f in self.place_fields) + ")")
        elif self.place_code_field in m:
            parts.append(f"place#{m[self.place_code_field]}")
        if self.death_field and m.get(self.death_field):
            parts.append("DEAD")
        if self.pause_field and m.get(self.pause_field):
            parts.append("PAUSED")
        return " ".join(parts)


@dataclass(frozen=True)
class GameSpec:
    name: str
    actions: ActionSpace
    measure: MeasureSchema
    frames_per_decision: int = 3
    policy_hw: tuple[int, int] = (90, 160)
    tier: str = "A"          # A: savestates; B: checkpoints; C: no state control
    notes: str = ""
    camera: str = "third_person"     # how the picture moves with the avatar: "third_person" (a following camera:
                                     # the far field turns with the camera, the stick is camera-relative) or
                                     # "top_down" (the picture slides with the avatar); read by the odometry
    hfov_deg: float | None = None    # horizontal field of view when the adapter knows it (None: a generic 70)


__all__ = ["ActionHead", "ActionSpace", "MeasureSchema", "GameSpec"]
