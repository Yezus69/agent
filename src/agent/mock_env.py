"""A tiny CPU gym with the fleet interface, and a scripted mind for it, for tests and dry runs.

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
from agent.mind import Mind, Notebook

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
                             brief="A top-down test world: a field with a moat, a bridge and a door to an inner room "
                                   "that holds a star.")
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
        # a ground texture (pebbles on a fixed world lattice): real ground has texture, a flat colour is the one
        # world where self-motion cannot be seen at all, and the event detector must see the world move
        pitch = 90.0
        gx0 = int(np.floor((s.x - VIEW) / pitch)) * pitch
        gz0 = int(np.floor((s.z - VIEW) / pitch)) * pitch
        for lx in np.arange(gx0, s.x + VIEW + pitch, pitch):
            for lz in np.arange(gz0, s.z + VIEW + pitch, pitch):
                jx = 37.0 * np.sin(0.013 * lx + 0.007 * lz)            # a fixed pseudo-random offset per cell
                jz = 37.0 * np.cos(0.011 * lx - 0.009 * lz)
                px_, py_ = int((lx + jx - s.x) * scale + w / 2), int((lz + jz - s.z) * scale + h / 2)
                if 0 <= px_ < w - 2 and 0 <= py_ < h - 2:
                    img[py_:py_ + 3, px_:px_ + 3] = (90, 170, 90) if s.level == GROUNDS else (140, 140, 150)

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
        else:                                   # the star, and the pedestal that stays once it is taken
            rect(STAR[0] - STAR_R, STAR[0] + STAR_R, STAR[1] - STAR_R, STAR[1] + STAR_R,
                 (230, 220, 120) if s.star_taken else (255, 240, 60))
        if s.level == INSIDE:
            for lx, lz in ((-900, -900), (900, 900), (-900, 900), (900, -900)):
                rect(lx - 50, lx + 50, lz - 50, lz + 50, (60, 40, 30))
        col = (230, 40, 40) if s.dead == 0 else (120, 120, 120)
        if s.air > 0:
            col = (255, 140, 140)
        rect(s.x - 30, s.x + 30, s.z - 30, s.z + 30, col)
        for k in range(3):                      # an interface: three outlined slots that never move ...
            img[1:9, 1 + 8 * k:8 + 8 * k] = 200
            img[2:8, 2 + 8 * k:7 + 8 * k] = 30
        for k in range(s.stars):                # ... filled in when a star is taken
            img[2:8, 2 + 8 * k:7 + 8 * k] = 255
        return img



class MockMind:
    """A scripted stand-in for the VLM on the mock world: it sees the red body and the yellow door or star, picks
    the ring nearest the target that does not cross blue water, judges a grey room as progress and a return to the
    green field as a setback. It exercises every path of the body and the life without a model server."""

    def __init__(self, out_dir=None, *, log=print) -> None:
        self.log = log
        self.calls = 0
        self.seconds = 0.0
        self.failures = 0
        self.plans = 0
        self.judgements: dict = {}
        self.notebook = Notebook(None)
        self.experience = self.ground = self.eyes = self.depth = None

    @staticmethod
    def _blob(frame, pick):
        ys, xs = np.nonzero(pick)
        if len(xs) < 3:
            return None
        h, w = frame.shape[:2]
        return np.array([xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h])

    def look(self, frame, context, body_box=None, hud=None, veto=(), connected=None, objective=None, bad=None,
             patches=None, body_track=None):
        self.calls += 1
        f = frame.astype(int)
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        box = self._blob(frame, (r > 200) & (g < 170) & (b < 170))
        target = self._blob(frame, (r > 200) & (g > 200) & (b < 120))
        feet = None if box is None else [(box[0] + box[2]) / 2, box[3]]
        choices = Mind.candidates(frame, box, hud, veto, None, bad)
        water = (b > 150) & (r < 80)
        h, w = frame.shape[:2]

        def wet(point):
            if feet is None:
                return 0
            n = 24
            xs = np.clip((feet[0] + (point[0] - feet[0]) * np.linspace(0, 1, n)) * w, 0, w - 1).astype(int)
            ys = np.clip((feet[1] + (point[1] - feet[1]) * np.linspace(0, 1, n)) * h, 0, h - 1).astype(int)
            return int(water[ys, xs].sum())
        aim = np.array([(target[0] + target[2]) / 2, (target[1] + target[3]) / 2]) if target is not None else np.array([1.2, 0.5])
        dry = [c for c in choices if wet(c["point"]) == 0] or choices
        choice = min(dry, key=lambda c: np.linalg.norm(np.asarray(c["point"]) - aim), default=None)
        result = dict(id=0 if choice is None else choice["id"], point=None if choice is None else choice["point"],
                      cell=(-1, -1) if choice is None else tuple(choice["cell"]),
                      objective_point=None if target is None else aim.tolist(), target_evidence=None,
                      recalled_crossing=None, change_vantage=False, landmark_proposal=None, backtracks=[],
                      objective="the yellow thing" if target is not None else "the way to the right",
                      intent="test" if target is not None else "walk", message="",
                      goal="walk to the ring nearest the yellow target on dry ground", evidence="",
                      avatar=None if box is None else box.tolist(), avatar_point=feet,
                      body_status="corrected" if box is not None else "occluded", no_body=False,
                      body_reply="", body_error=None,
                      independent_body=dict(avatar=None if box is None else box.tolist(), avatar_point=feet),
                      body_tracking=body_track, around="none", overlay="none", body_state="ground", replan=False,
                      feet_clipped=False)
        self.failures += int(choice is None)
        return result

    def plan(self, frame, context, sheet=None, reason=""):
        self.plans += 1
        self.notebook.update(dict(goal="collect the star in the inner room",
                                  plan=["cross the bridge", "enter the door", "reach the star"],
                                  now="the yellow door across the bridge", lessons=["blue water kills"],
                                  controls="unknown", places="a field, a moat, a room"))
        return dict(self.notebook.data)

    def judge(self, key, before, after, context, crop=None):
        self.calls += 1
        f = np.asarray(after).astype(int)
        grey = float(np.abs(f[..., 0] - f[..., 1]).mean()) < 12 and float(f[..., 2].mean()) > 60
        if key.startswith("hud:"):
            out = dict(name="a counter went up", kind="progress", valence=1.0, respawn=False, evidence="a new mark top-left")
            self.judgements[key] = out
            return out
        if grey:
            return dict(name="entered the inner room", kind="progress", valence=1.0, respawn=False, evidence="grey floor")
        return dict(name="back on the field", kind="setback", valence=-0.5, respawn=True, evidence="green field again")

    def summary(self):
        return dict(calls=self.calls, plans=self.plans, failures=self.failures, notebook=self.notebook.brief())

    def close(self):
        pass


__all__ = ["MockFleet", "MockMind", "MOCK_ACTIONS", "MOCK_MEASURE", "GROUNDS", "INSIDE", "DOOR", "STAR"]
