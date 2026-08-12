"""The agent's remembered experience: frames beside the state they were in.

Game-agnostic. The learner never sees this; it exists so that an OFFLINE
reasoner can be shown what the agent has actually seen, and so that
whatever it points at can be turned back into a state in the adapter's
own abstract space.

A row is (frame on disk, abstract position, scene, counters, tick). The
frame is a pixel record -- the same thing a human would look at. The
position is ring-2 telemetry and therefore stays on the reward side of
the boundary: `rl.ring2` names "experience_log" as a declared consumer,
and nothing in `rl.learner` may import this module (tests/test_rl_ring2
proves the learner's import closure statically).

Farthest-point sampling over the abstract position is how a deck is
drawn: showing a reasoner twelve frames from one corner of the world
wastes twelve calls. Nothing about that is game-specific.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rl.adapter import GameState

FRAME_QUALITY = 88


@dataclass(frozen=True, slots=True)
class ExperienceRow:
    """One remembered observation."""

    frame: Path
    position: tuple[float, ...]
    scene: tuple[int, ...]
    counters: tuple[int, ...]
    tick: int
    env: int
    run: str = ""

    def meta(self) -> dict:
        return {
            "frame": self.frame.name, "position": list(self.position),
            "scene": list(self.scene), "counters": list(self.counters),
            "tick": self.tick, "env": self.env, "run": self.run,
        }


class ExperienceLog:
    """Writes frames + abstract state during a practice session."""

    def __init__(self, directory: Path, run: str = "",
                 every_ticks: int = 50, cap: int = 20_000) -> None:
        self.directory = Path(directory)
        self.frames_dir = self.directory / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.run = run
        self.every_ticks = int(every_ticks)
        self.cap = int(cap)
        self.count = 0
        self._handle = open(self.directory / "frames.jsonl", "a",
                            encoding="ascii")

    def due(self, tick: int) -> bool:
        return (self.every_ticks > 0 and self.count < self.cap
                and tick % self.every_ticks == 0)

    def record(self, native, state: GameState, tick: int, env: int) -> None:
        """Store one native frame beside the abstract state it was in."""

        # A frozen frame is a menu overlay pasted over the world: a bad
        # thing to ask a reasoner about and a bad thing to distil from.
        if (native is None or not state.valid or not state.in_world
                or state.frozen):
            return
        if self.count >= self.cap:
            return
        from PIL import Image

        name = f"f{tick:07d}-e{env:02d}.jpg"
        Image.fromarray(np.asarray(native, dtype=np.uint8), mode="RGB").save(
            self.frames_dir / name, quality=FRAME_QUALITY)
        row = ExperienceRow(
            frame=self.frames_dir / name, position=state.position,
            scene=state.scene, counters=state.counters, tick=int(tick),
            env=int(env), run=self.run)
        self._handle.write(json.dumps(row.meta(), sort_keys=True) + "\n")
        self._handle.flush()
        self.count += 1

    def close(self) -> None:
        try:
            self._handle.close()
        except Exception:
            pass


class ExperienceDeck:
    """Reads one or more experience logs and draws decks from them."""

    def __init__(self, rows: list[ExperienceRow]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    @classmethod
    def load(cls, *directories: Path) -> "ExperienceDeck":
        rows: list[ExperienceRow] = []
        for directory in directories:
            directory = Path(directory)
            index = directory / "frames.jsonl"
            if not index.exists():
                continue
            frames_dir = directory / "frames"
            for line in index.read_text(encoding="ascii").splitlines():
                if not line.strip():
                    continue
                try:
                    meta = json.loads(line)
                except ValueError:
                    continue
                path = frames_dir / meta["frame"]
                if not path.exists():
                    continue
                rows.append(ExperienceRow(
                    frame=path,
                    position=tuple(float(v) for v in meta["position"]),
                    scene=tuple(int(v) for v in meta["scene"]),
                    counters=tuple(int(v) for v in meta.get("counters", ())),
                    tick=int(meta.get("tick", 0)),
                    env=int(meta.get("env", 0)),
                    run=str(meta.get("run", "")),
                ))
        return cls(rows)

    def scenes(self) -> dict[tuple[int, ...], int]:
        counts: dict[tuple[int, ...], int] = {}
        for row in self.rows:
            counts[row.scene] = counts.get(row.scene, 0) + 1
        return counts

    def discovery_order(self) -> list[tuple[int, ...]]:
        """Scenes by when the agent first stood in one, earliest first.

        Read off the frames themselves rather than off scene-change
        events, so the scene an agent starts in is on the list too.
        """

        first: dict[tuple[int, ...], int] = {}
        for row in self.rows:
            if row.scene not in first or row.tick < first[row.scene]:
                first[row.scene] = row.tick
        return [scene for scene, _tick in sorted(first.items(),
                                                 key=lambda kv: kv[1])]

    def in_scene(self, scene: tuple[int, ...]) -> "ExperienceDeck":
        return ExperienceDeck([r for r in self.rows if r.scene == scene])

    def spread(self, count: int, seed: int = 0) -> list[ExperienceRow]:
        """Farthest-point sample in the abstract position space.

        Deterministic given the seed. Greedy k-center: the classic
        coverage heuristic, and the cheapest way to spend a small deck
        of reasoner calls on places that actually differ.
        """

        if count <= 0 or not self.rows:
            return []
        if len(self.rows) <= count:
            return list(self.rows)
        rng = np.random.default_rng(seed)
        points = np.array([row.position for row in self.rows], dtype=np.float64)
        chosen = [int(rng.integers(0, len(self.rows)))]
        best = np.linalg.norm(points - points[chosen[0]], axis=1)
        while len(chosen) < count:
            index = int(np.argmax(best))
            if best[index] <= 0.0:
                break
            chosen.append(index)
            best = np.minimum(best, np.linalg.norm(points - points[index],
                                                   axis=1))
        return [self.rows[i] for i in chosen]

    def nearest(self, position: tuple[float, ...], scene, limit: int = 8) \
            -> list[ExperienceRow]:
        rows = [r for r in self.rows
                if r.scene == scene and len(r.position) == len(position)]
        rows.sort(key=lambda r: math.dist(r.position, position))
        return rows[:limit]


__all__ = ["ExperienceDeck", "ExperienceLog", "ExperienceRow"]
