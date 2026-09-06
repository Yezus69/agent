"""A tiny CPU gym with the fleet interface, for tests and dry runs.

Two scenes. Scene 16 ("grounds") is a field with a moat running north to
south, crossed by one bridge; a door on the far side leads to scene 6
("inside") where a star sits some distance from the entrance. Walking
into the moat kills unless airborne. Frames are an egocentric top-down
window, so a pixel policy must read relative cues.

The mock deliberately has its OWN action space (move x9, jump x2), not the
N64 pad, so the learner is exercised with a different controller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agent.gamespec import ActionHead, ActionSpace, GameSpec, MeasureSchema, StepResult
from agent.measure import invalid_measure

POLICY_HW = (90, 160)

GROUNDS, INSIDE = 16, 6
START = (0.0, 0.0)
MOAT_X = (700.0, 820.0)
BRIDGE_Z = (-90.0, 90.0)
DOOR = (1500.0, 0.0)
DOOR_HALF = 80.0
STAR = (600.0, 0.0)
STAR_R = 60.0
SPEED = 34.0          # units per decision at full stick
JUMP_STEPS = 4
DEATH_STEPS = 3
BOUND = 1800.0
VIEW = 900.0          # egocentric window half-span (units)

# direction index (1..8) -> unit (x, z); 0 = stand still
_MOVE_DIRS = ((0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
MOCK_ACTIONS = ActionSpace((
    ActionHead("move", 9, ("stay", "E", "NE", "N", "NW", "W", "SW", "S", "SE"), kind="axis", vectors=_MOVE_DIRS),
    ActionHead("jump", 2, ("", "jump")),
))
MOCK_SCENES = {GROUNDS: "castle_grounds", INSIDE: "castle_inside"}
MOCK_MEASURE = MeasureSchema(scene_names=dict(MOCK_SCENES))


@dataclass
class _State:
    level: int = GROUNDS
    x: float = START[0]
    z: float = START[1]
    air: int = 0
    dead: int = 0
    stars: int = 0
    tick: int = 0
    star_taken: bool = False
    black: int = 0          # frames of black after a scene change (a load), as real games fade


class MockFleet:
    """Same surface as Sm64Fleet; thousands of steps per second on CPU."""

    def __init__(self, n: int, run_dir=None, *, frames_per_decision: int = 3, seed: int = 0,
                 log=print) -> None:
        self.n = int(n)
        self.run_dir = run_dir
        self.capture = (POLICY_HW[1], POLICY_HW[0])
        self.hi_capture = (POLICY_HW[1] * 2, POLICY_HW[0] * 2)
        self.policy_hw = POLICY_HW
        self.fpd = int(frames_per_decision)
        self.log = log
        self.rng = np.random.default_rng(seed)
        self.spec = GameSpec("mock", MOCK_ACTIONS, MOCK_MEASURE,
                             frames_per_decision=self.fpd, policy_hw=POLICY_HW)
        self.states = [_State() for _ in range(self.n)]
        self.steps = 0
        self.blind_steps = 0
        self.boot_frame = self._render(_State(), self.capture)
        self.native_sha256 = "mock"

    # -- lifecycle -----------------------------------------------------
    def start(self) -> "MockFleet":
        return self

    def close(self) -> None:
        pass

    def __enter__(self) -> "MockFleet":
        return self

    def __exit__(self, *exc) -> None:
        pass

    # -- dynamics ------------------------------------------------------
    def _advance(self, s: _State, a: np.ndarray) -> None:
        s.tick += self.fpd
        if s.black > 0:
            s.black -= 1
        if s.dead > 0:
            s.dead -= 1
            if s.dead == 0:
                s.x, s.z, s.air = (START[0], START[1], 0) if s.level == GROUNDS else (0.0, 0.0, 0)
                s.black = 1                    # the respawn arrives through one more black frame
            return
        dx, dz = _MOVE_DIRS[int(a[0]) % 9]
        norm = (dx * dx + dz * dz) ** 0.5 or 1.0
        if int(a[1]) and s.air == 0:
            s.air = JUMP_STEPS
        s.x = float(np.clip(s.x + SPEED * dx / norm, -BOUND, BOUND))
        s.z = float(np.clip(s.z + SPEED * dz / norm, -BOUND, BOUND))
        if s.air > 0:
            s.air -= 1
        if s.level == GROUNDS:
            in_moat = MOAT_X[0] <= s.x <= MOAT_X[1] and not (BRIDGE_Z[0] <= s.z <= BRIDGE_Z[1])
            if in_moat and s.air == 0:
                s.dead = DEATH_STEPS
                s.black = DEATH_STEPS          # a death fades to black, as the real game does
                return
            if s.x >= DOOR[0] and abs(s.z - DOOR[1]) <= DOOR_HALF:
                s.level = INSIDE
                s.x, s.z, s.air = 0.0, 0.0, 0
                s.black = 2
        elif not s.star_taken and (s.x - STAR[0]) ** 2 + (s.z - STAR[1]) ** 2 <= STAR_R ** 2:
            s.star_taken = True
            s.stars += 1

    def step(self, actions: np.ndarray, frames_per_decision: int | None = None) -> StepResult:
        actions = np.asarray(actions, dtype=np.int64)
        assert actions.shape == (self.n, self.spec.actions.n_heads)
        for s, a in zip(self.states, actions):
            self._advance(s, a)
        self.steps += 1
        return self.observe()

    def step_async(self, actions: np.ndarray, frames_per_decision: int | None = None) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.int64).copy()

    def step_wait(self) -> StepResult:
        return self.step(self._pending_actions)

    def step_blind(self, actions: np.ndarray, frames_per_decision: int | None = None):
        actions = np.asarray(actions, dtype=np.int64)
        for s, a in zip(self.states, actions):
            self._advance(s, a)
        self.blind_steps += 1

    def observe(self) -> StepResult:
        frames = np.stack([self._render(s, self.capture) for s in self.states])
        return StepResult(frames=frames, restarted=[False] * self.n,
                          hi0=self._render(self.states[0], self.hi_capture))

    def measures(self) -> list[dict]:
        """Owner evaluation only, separate from rendered observations."""
        return [self._measure(s) for s in self.states]

    # -- measure / render ---------------------------------------------
    def _measure(self, s: _State) -> dict:
        m = invalid_measure()
        m.update({
            "valid": True, "level": s.level, "area": 1, "stars": s.stars,
            "x": s.x, "y": 30.0 * s.air, "z": s.z, "dead": s.dead > 0,
            "paused": False, "holds_boss": False, "complete": False, "tick": s.tick,
        })
        return m

    @staticmethod
    def _render(s: _State, size: tuple[int, int]) -> np.ndarray:
        w, h = size
        img = np.zeros((h, w, 3), dtype=np.uint8)
        if s.black > 0:
            return img                          # loading: the screen is black
        img[:] = (40, 120, 40) if s.level == GROUNDS else (90, 90, 100)
        scale = w / (2 * VIEW)
        # a faint ground texture (pebbles on a fixed world lattice): real ground has texture, and a flat
        # colour is the one world where self-motion cannot be seen at all
        pitch = 150.0
        gx0 = int(np.floor((s.x - VIEW) / pitch)) * pitch
        gz0 = int(np.floor((s.z - VIEW) / pitch)) * pitch
        for lx in np.arange(gx0, s.x + VIEW + pitch, pitch):
            for lz in np.arange(gz0, s.z + VIEW + pitch, pitch):
                jx = 37.0 * np.sin(0.013 * lx + 0.007 * lz)            # a fixed pseudo-random offset per cell
                jz = 37.0 * np.cos(0.011 * lx - 0.009 * lz)
                px_, py_ = int((lx + jx - s.x) * scale + w / 2), int((lz + jz - s.z) * scale + h / 2)
                if 0 <= px_ < w - 1 and 0 <= py_ < h - 1:
                    img[py_:py_ + 2, px_:px_ + 2] = (70, 150, 70) if s.level == GROUNDS else (120, 120, 130)

        def to_px(x: float, z: float) -> tuple[int, int]:
            return int((x - s.x) * scale + w / 2), int((z - s.z) * scale + h / 2)

        def rect(x0, x1, z0, z1, color):
            px0, py0 = to_px(x0, z0)
            px1, py1 = to_px(x1, z1)
            px0, px1 = max(0, min(px0, px1)), min(w, max(px0, px1) + 1)
            py0, py1 = max(0, min(py0, py1)), min(h, max(py0, py1) + 1)
            if px1 > px0 and py1 > py0:
                img[py0:py1, px0:px1] = color

        if s.level == GROUNDS:
            rect(-BOUND, BOUND, -BOUND, -BOUND + 40, (20, 20, 20))
            rect(-BOUND, BOUND, BOUND - 40, BOUND, (20, 20, 20))
            rect(-BOUND, -BOUND + 40, -BOUND, BOUND, (20, 20, 20))
            rect(BOUND - 40, BOUND, -BOUND, BOUND, (20, 20, 20))
            rect(MOAT_X[0], MOAT_X[1], -BOUND, BOUND, (30, 60, 200))
            rect(MOAT_X[0], MOAT_X[1], BRIDGE_Z[0], BRIDGE_Z[1], (140, 90, 40))
            rect(DOOR[0], DOOR[0] + 60, DOOR[1] - DOOR_HALF, DOOR[1] + DOOR_HALF, (240, 220, 40))
            # a few landmarks so frames differ across the field (a game world is not featureless)
            for lx, lz in ((-1200, -1200), (-400, 900), (300, -700), (-1500, 300), (1200, 1200), (1100, -1300)):
                rect(lx - 40, lx + 40, lz - 40, lz + 40, (200, 200, 200))
        elif not s.star_taken:
            rect(STAR[0] - STAR_R, STAR[0] + STAR_R, STAR[1] - STAR_R, STAR[1] + STAR_R, (255, 240, 60))
        if s.level == INSIDE:
            for lx, lz in ((-900, -900), (900, 900), (-900, 900), (900, -900)):
                rect(lx - 50, lx + 50, lz - 50, lz + 50, (60, 40, 30))
        col = (230, 40, 40) if s.dead == 0 else (120, 120, 120)
        if s.air > 0:
            col = (255, 140, 140)
        rect(s.x - 30, s.x + 30, s.z - 30, s.z + 30, col)
        for k in range(s.stars):
            img[2:6, 2 + 6 * k:6 + 6 * k] = 255
        return img


__all__ = ["MockFleet", "MOCK_ACTIONS", "MOCK_MEASURE", "GROUNDS", "INSIDE", "DOOR", "STAR"]
