"""The synthetic proof world: a fleet with consequences but no emulator.

WHY THIS EXISTS. The 2026-08-18 audit's core demand is a closed loop:
an environmental event must become a reward, a transition, a value
update, and a CHANGED CHOICE -- and that chain must be provable in a
test, on CPU, in seconds, or the program is back to discovering design
defects by burning GPU nights (the night4 autopsy priced one such
defect at a full run). MockFleet is the instrument: it implements the
EXACT duck type of mind.fleet.Sm64Fleet (size/step/capture/restore/
close, FleetStep out) and the EXACT adapter contract of rl.games.sm64
(GameState projection, reset script, Start masked per L-18), so the
trainer and evaluator run against it unchanged. The world is small but
it has every event class the reward economy prices: a hazard that
kills (death penalty), a portal that changes scene (scene bonus), a
star that increments a monotone counter (THE counter bonus), and a
safe-vs-lethal crossing where a jump (the A burst) survives what
walking dies to -- so "hazard-adjacent value < safe value" and "death
rate falls" are decidable claims here before any console boots.

Honesty constraints carried over from the real stack:
  * telemetry is a valid Ring2Sample EVERY tick (L-42 masking paths
    stay exercised by construction, never faked as invalid);
  * the death animation is a real 8-tick absorbing-ish event with a
    rising edge, like SM64's, so terminal semantics (rl.reward) see
    the same shape of signal they see natively;
  * the render is a PURE function of state -- same state, same pixels --
    which is what makes determinism and savestate-roundtrip tests
    exact instead of statistical;
  * savestates are the whole env state (pickled dict), so restore is
    bit-exact continuation, matching the native SAVEB/LOADB contract.

Physics is deliberately trivial (stick velocity in the WORLD frame at
magnitude*0.4 units/tick, E=+x, N=+z per the harness stick table; the
A button arms a 3-tick x3 burst that clears the hazard) because this
world proves the LEARNER, not the physics: spawn -> portal -> star is
reachable in ~100 decisions by a good policy, and every currency in
the MindConfig economy is earnable inside one episode.
"""

from __future__ import annotations

import math
import pickle

import numpy as np

from mind.fleet import FleetStep
from rl.adapter import GameState
from rl.ring2 import Ring2Sample
from sm64rl.env.actions import FactoredAction, decode_stick_axes

# -- the map (tests cite these constants; do not tune casually) ----------
SCENE_A = (16, 1)               # level/area of the hazard-and-portal field
SCENE_B = (5, 1)                # level/area of the star room
FIRST_PLAYABLE = 4              # mirrors rl.games.sm64.FIRST_PLAYABLE_LEVEL
EXTENT = {"A": 4000.0, "B": 3000.0}
SPAWN_A = (600.0, 2000.0)       # (x, z); y is always 0 in this world
ENTRY_B = (300.0, 1500.0)
HAZARD_X = (1800.0, 2200.0)     # lethal strip, full depth ...
HAZARD_GAP_Z = (1700.0, 2100.0)  # ... except this safe crossing
PORTAL_XZ = (3400.0, 2000.0)
PORTAL_R = 200.0
STAR_XZ = (2600.0, 1500.0)
STAR_R = 200.0

SPEED = 0.4                     # units/tick per native stick unit
BURST_TICKS = 3                 # the A "jump": x3 speed, hazard-immune
BURST_MULT = 3.0
DEATH_TICKS = 8                 # is_death_anim True, position frozen

NEUTRAL = FactoredAction(
    stick_index=0, a=False, b=False, z=False, start=False, c_index=0)

# -- palette (render is part of the observation contract) ----------------
GROUND_RGB = {"A": (22, 84, 30), "B": (18, 26, 96)}   # dark green / blue
GRID_LIFT = 20                  # grid lines: ground + this, 1px
HAZARD_RGB = (198, 34, 30)
PORTAL_RGB = (44, 208, 64)
STAR_RGB = (238, 216, 48)
AGENT_RGB = (255, 255, 255)
GRID_STEP = 500.0
STAR_GLYPH_PX = 8               # drawn size (touch radius stays STAR_R)
AGENT_HALF_PX = 5               # 11px square -- Mario-scale at obs 64
                                # (a 5px dot cost recon ~nothing to ignore
                                # and the posterior dropped the agent
                                # entirely; measured 2026-08-18, linear
                                # probe: embed sep 1.00 -> feats 0.04)
HEADING_TICK_PX = 4
DEATH_TINT_RGB = (200, 24, 16)  # the death anim dominates the screen,
DEATH_TINT_ALPHA = 0.5          # exactly as the real game's does

_STATE_KEYS = ("scene", "x", "z", "hx", "hz", "burst_left", "death_left",
               "star_count", "star_present", "tick", "seed")


def _initial_state(seed: int, env: int) -> dict:
    return {
        "scene": "A", "x": SPAWN_A[0], "z": SPAWN_A[1],
        "hx": 1.0, "hz": 0.0,
        "burst_left": 0, "death_left": 0,
        "star_count": 0, "star_present": True,
        "tick": 0, "seed": int(seed) * 1000003 + int(env),
    }


def _advance(state: dict, action: FactoredAction) -> None:
    """One decision of world time. B/Z/C/Start are not game controls here."""

    state["tick"] += 1
    if state["death_left"] > 0:
        # Position frozen, inputs ignored; the 8th countdown respawns.
        state["death_left"] -= 1
        if state["death_left"] == 0:
            state["x"], state["z"] = SPAWN_A
        return

    if action.a and state["burst_left"] == 0:
        # A arms a fresh burst only from the ground: a jump must land
        # before the next one, so holding A cannot re-arm mid-air.
        state["burst_left"] = BURST_TICKS
    bursting = state["burst_left"] > 0

    stick_x, stick_y = decode_stick_axes(action.stick_index)
    scale = SPEED * (BURST_MULT if bursting else 1.0)
    dx = stick_x * scale
    dz = stick_y * scale            # native stick north = +z (world frame)
    if dx or dz:
        norm = math.hypot(dx, dz)
        state["hx"], state["hz"] = dx / norm, dz / norm

    extent = EXTENT[state["scene"]]
    x = min(max(state["x"] + dx, 0.0), extent)   # walls clamp
    z = min(max(state["z"] + dz, 0.0), extent)
    state["x"], state["z"] = x, z

    if state["scene"] == "A":
        in_strip = (HAZARD_X[0] <= x <= HAZARD_X[1]
                    and not HAZARD_GAP_Z[0] <= z <= HAZARD_GAP_Z[1])
        if in_strip and not bursting:
            state["death_left"] = DEATH_TICKS    # anim True from this tick
        elif ((x - PORTAL_XZ[0]) ** 2 + (z - PORTAL_XZ[1]) ** 2
                <= PORTAL_R ** 2):
            state["scene"] = "B"
            state["x"], state["z"] = ENTRY_B
    else:
        if state["star_present"] and ((x - STAR_XZ[0]) ** 2
                                      + (z - STAR_XZ[1]) ** 2 <= STAR_R ** 2):
            state["star_count"] += 1             # gone until restore/reset
            state["star_present"] = False

    if bursting:
        state["burst_left"] -= 1


def _sample(state: dict) -> Ring2Sample:
    """Honest telemetry: valid every tick, native_frame = the tick count."""

    level, area = SCENE_A if state["scene"] == "A" else SCENE_B
    return Ring2Sample(
        valid=True, native_frame=int(state["tick"]),
        level_id=level, area_id=area,
        star_count=int(state["star_count"]),
        x=float(state["x"]), y=0.0, z=float(state["z"]),
        is_paused=False,
        is_death_anim=state["death_left"] > 0,
        game_complete=False)


# -- rendering (pure function of state; static layers cached per scene) --
def _pixel_centers(scene: str, obs: int) -> tuple[np.ndarray, np.ndarray]:
    """World coordinates of every pixel center. North (+z) renders UP."""

    extent = EXTENT[scene]
    cols = (np.arange(obs, dtype=np.float64) + 0.5) * extent / obs
    rows = (obs - 1 - np.arange(obs, dtype=np.float64) + 0.5) * extent / obs
    x_w = np.broadcast_to(cols[None, :], (obs, obs))
    z_w = np.broadcast_to(rows[:, None], (obs, obs))
    return x_w, z_w


def _to_px(scene: str, obs: int, x: float, z: float) -> tuple[int, int]:
    """World point -> (row, col), clipped inside the image."""

    extent = EXTENT[scene]
    col = min(max(int(x / extent * obs), 0), obs - 1)
    row = min(max(obs - 1 - int(z / extent * obs), 0), obs - 1)
    return row, col


def _base_layer(scene: str, obs: int) -> np.ndarray:
    """Ground + grid + (scene A) hazard and portal. Star/agent are dynamic."""

    ground = GROUND_RGB[scene]
    img = np.empty((obs, obs, 3), dtype=np.uint8)
    img[:, :] = ground
    grid = tuple(min(c + GRID_LIFT, 255) for c in ground)
    extent = EXTENT[scene]
    line = GRID_STEP
    while line < extent:
        row, col = _to_px(scene, obs, line, line)
        img[:, col] = grid
        img[row, :] = grid
        line += GRID_STEP
    if scene == "A":
        x_w, z_w = _pixel_centers(scene, obs)
        strip = ((x_w >= HAZARD_X[0]) & (x_w <= HAZARD_X[1])
                 & ~((z_w >= HAZARD_GAP_Z[0]) & (z_w <= HAZARD_GAP_Z[1])))
        img[strip] = HAZARD_RGB
        portal = ((x_w - PORTAL_XZ[0]) ** 2 + (z_w - PORTAL_XZ[1]) ** 2
                  <= PORTAL_R ** 2)
        img[portal] = PORTAL_RGB
    return img


def _draw_disc(img: np.ndarray, row: int, col: int, radius_px: int,
               rgb: tuple) -> None:
    obs = img.shape[0]
    r0, r1 = max(row - radius_px, 0), min(row + radius_px + 1, obs)
    c0, c1 = max(col - radius_px, 0), min(col + radius_px + 1, obs)
    for r in range(r0, r1):
        for c in range(c0, c1):
            if (r - row) ** 2 + (c - col) ** 2 <= radius_px ** 2:
                img[r, c] = rgb


def _render(state: dict, obs: int, base: dict) -> np.ndarray:
    scene = state["scene"]
    img = base[scene].copy()
    if scene == "B" and state["star_present"]:
        row, col = _to_px(scene, obs, *STAR_XZ)
        _draw_disc(img, row, col, STAR_GLYPH_PX // 2, STAR_RGB)
    row, col = _to_px(scene, obs, state["x"], state["z"])
    r0, r1 = max(row - AGENT_HALF_PX, 0), min(row + AGENT_HALF_PX + 1, obs)
    c0, c1 = max(col - AGENT_HALF_PX, 0), min(col + AGENT_HALF_PX + 1, obs)
    img[r0:r1, c0:c1] = AGENT_RGB
    if state["death_left"] > 0:
        tint = np.asarray(DEATH_TINT_RGB, dtype=np.float32)
        img[:] = ((1.0 - DEATH_TINT_ALPHA) * img.astype(np.float32)
                  + DEATH_TINT_ALPHA * tint).astype(np.uint8)
    for k in range(1, HEADING_TICK_PX + 1):
        dist = AGENT_HALF_PX + k
        r = row - int(round(state["hz"] * dist))   # +z is up: row decreases
        c = col + int(round(state["hx"] * dist))
        if 0 <= r < obs and 0 <= c < obs:
            img[r, c] = AGENT_RGB
    return img


class MockFleet:
    """N independent mock worlds behind the Sm64Fleet duck type."""

    def __init__(self, n_envs: int, seed: int, obs_size: int = 96,
                 obs: int | None = None) -> None:
        # `obs=` accepted as an alias so both spellings in the design
        # coordinate docs construct the same fleet.
        if obs is not None:
            obs_size = obs
        self.size = int(n_envs)
        self.obs_size = int(obs_size)
        self._seed = int(seed)
        self._states = [_initial_state(self._seed, e)
                        for e in range(self.size)]
        self._base = {name: _base_layer(name, self.obs_size)
                      for name in ("A", "B")}
        self._closed = False

    def step(self, actions: list[FactoredAction]) -> list[FleetStep]:
        if self._closed:
            raise RuntimeError("MockFleet is closed")
        if len(actions) != self.size:
            raise ValueError(f"need {self.size} actions, got {len(actions)}")
        steps: list[FleetStep] = []
        for state, action in zip(self._states, actions):
            _advance(state, action)
            steps.append(FleetStep(
                frame=_render(state, self.obs_size, self._base),
                sample=_sample(state),
                restarted=False))
        return steps

    # -- savestates: the WHOLE env state, so restore is exact ------------
    def capture(self, env: int) -> bytes:
        return pickle.dumps(dict(self._states[int(env)]),
                            protocol=pickle.HIGHEST_PROTOCOL)

    def restore(self, env: int, payload: bytes) -> None:
        state = pickle.loads(payload)
        self._states[int(env)] = {key: state[key] for key in _STATE_KEYS}

    def reset_power(self, env: int) -> None:
        """Full reboot: fresh file, menu-less (in_world from tick one)."""

        self._states[int(env)] = _initial_state(self._seed, int(env))

    def close(self) -> None:
        self._closed = True


class TrivialScript:
    """Reset plumbing for a world with no menus: done after 2 NEUTRALs.

    Satisfies rl.adapter.ResetScript so the trainer's boot path runs
    unchanged (script -> handover -> boot-anchor capture)."""

    def __init__(self) -> None:
        self.seed = 0
        self.reset()

    def reset(self) -> None:
        self._ticks = 0
        self._done = False

    @property
    def done(self) -> bool:
        return self._done

    @property
    def failed(self) -> bool:
        return False

    @property
    def ticks(self) -> int:
        return self._ticks

    def act(self, state: GameState) -> FactoredAction:
        if not self._done:
            self._ticks += 1
            if self._ticks >= 2:
                self._done = True
        return NEUTRAL


class MockAdapter:
    """Declarations only, mirroring rl.games.sm64.Sm64Adapter exactly."""

    name = "mock"
    counter_names = ("stars",)
    channel_names = ("x", "y", "z")
    policy_action_mask = {"Start": 0}     # L-18: the menu button is not play

    def read(self, sample: Ring2Sample) -> GameState:
        if not sample.valid:
            return GameState.invalid(n_counters=1, n_channels=3)
        return GameState(
            valid=True,
            position=(sample.x, sample.y, sample.z),
            counters=(sample.star_count,),
            scene=(sample.level_id, sample.area_id),
            alive=not sample.is_death_anim,
            frozen=sample.is_paused,
            in_world=sample.level_id >= FIRST_PLAYABLE,
        )

    def new_reset_script(self, config: object) -> TrivialScript:
        return TrivialScript()


__all__ = [
    "AGENT_RGB", "ENTRY_B", "EXTENT", "FIRST_PLAYABLE", "GROUND_RGB",
    "HAZARD_GAP_Z", "HAZARD_RGB", "HAZARD_X", "MockAdapter", "MockFleet",
    "NEUTRAL", "PORTAL_R", "PORTAL_RGB", "PORTAL_XZ", "SCENE_A", "SCENE_B",
    "SPAWN_A", "SPEED", "STAR_R", "STAR_RGB", "STAR_XZ", "TrivialScript",
]
