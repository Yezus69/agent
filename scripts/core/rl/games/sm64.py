"""Map SM64 telemetry to portable state and drive deterministic boot/reset."""

from __future__ import annotations

import numpy as np

from rl.adapter import GameState
from rl.ring2 import Ring2Sample
from sm64rl.env.actions import FactoredAction

FIRST_PLAYABLE_LEVEL = 4

NEUTRAL_ACTION = FactoredAction(
    stick_index=0, a=False, b=False, z=False, start=False, c_index=0)
START_TAP = FactoredAction(
    stick_index=0, a=False, b=False, z=False, start=True, c_index=0)


class Sm64Adapter:
    """Declarations only. No control logic, no scoring policy."""

    name = "sm64"
    counter_names = ("stars",)
    channel_names = ("x", "y", "z")

    # START is reset/menu plumbing. Exposing it to the policy lets an agent
    # leave a course through the pause menu, so the learned action is fixed off.
    policy_action_mask = {"Start": 0}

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
            in_world=sample.level_id >= FIRST_PLAYABLE_LEVEL,
        )

    def new_reset_script(self, config: object) -> "Sm64ResetScript":
        return Sm64ResetScript(config)

class MenuPolicy:
    """Tap START, sweep the persistent cursor, click A, and dwell."""

    TAP = 3
    D1 = 15            # dwell after START
    PIN = 12           # NW full: corner-pin (edge-bounded)
    SETTLE = 2         # release; cursor persists
    D2 = 25            # dwell after the click
    N_SWEEP = 6

    def __init__(self):
        self.cyc = 0
        self.phase = 0
        self.presses = 0

    def _k(self) -> int:
        return 1 + (self.cyc % self.N_SWEEP)

    def action(self) -> tuple[int, bool, bool]:
        """-> (stick_index, press_a, press_start) for this tick."""
        k = self._k()
        b_start = self.TAP
        b_d1 = b_start + self.D1
        b_pin = b_d1 + self.PIN
        b_sweep = b_pin + k
        b_settle = b_sweep + self.SETTLE
        b_a = b_settle + self.TAP
        b_end = b_a + self.D2
        p = self.phase
        self.phase += 1
        if self.phase >= b_end:
            self.phase = 0
            self.cyc += 1
        if p < b_start:
            return 0, False, True                 # START tap
        if p < b_d1:
            return 0, False, False
        if p < b_pin:
            return 1 + 3 * 3 + 2, False, False    # NW full: pin
        if p < b_sweep:
            return 1 + 7 * 3 + 2, False, False    # SE full: k ticks
        if p < b_settle:
            return 0, False, False
        if p < b_a:
            return 0, True, False                 # A click
        return 0, False, False

    def press_boundary(self) -> bool:
        """True on the tick a press begins (for gap bookkeeping)."""
        p = self.phase - 1
        k = self._k()
        return p == 0 or \
            p == self.TAP + self.D1 + self.PIN + k + self.SETTLE


class ArmBBabble:
    """Random controller actions used to escape the fixed prologue."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.hold = {"a": 0, "b": 0, "z": 0}
        self.probability = {"a": 0.30, "b": 0.30, "z": 0.15}

    def _button(self, name: str) -> bool:
        if self.hold[name] > 0:
            self.hold[name] = max(0, self.hold[name] - 3)
            return True
        if self.rng.random() < self.probability[name]:
            self.hold[name] = int(self.rng.integers(6, 31)) - 3
            return True
        return False

    def draw(self) -> FactoredAction:
        stick = int(self.rng.integers(0, 25))
        a = self._button("a")
        b = self._button("b")
        z = self._button("z")
        start = bool(self.rng.random() < 0.02)
        c_draw = self.rng.random()
        return FactoredAction(
            stick_index=stick,
            a=a,
            b=b,
            z=z,
            start=start,
            c_index=(
                0 if c_draw < 0.6
                else 1 + min(int((c_draw - 0.6) / 0.1), 3)
            ),
        )


class Sm64ResetScript:
    """Drive menus until telemetry reports a stable playable world.

    Phases cycle through MENU and PROLOGUE, then SETTLE and POST before
    handing control to the agent. This is environment plumbing, not policy.
    """

    def __init__(self, config: object, seed: int = 0) -> None:
        self.menu_budget = int(config.reset_menu_budget_ticks)
        self.prologue_ticks = int(config.reset_prologue_ticks)
        self.settle_ticks = int(config.reset_settle_ticks)
        self.post_ticks = int(config.reset_post_ticks)
        self.max_ticks = int(config.reset_max_ticks)
        self._menu_policy_factory = MenuPolicy
        self._babbler_factory = ArmBBabble
        self.seed = int(seed)
        self._cycle = 0
        self.reset()

    # -- lifecycle ----------------------------------------------------
    def reset(self) -> None:
        self._cycle += 1
        self.menu = self._menu_policy_factory()
        self.babbler = self._babbler_factory(
            self.seed * 1013 + self._cycle * 7919)
        self.phase = "MENU"
        self.phase_left = self.menu_budget
        self.settle_run = 0
        self._ticks = 0
        self._done = False
        self._failed = False
        self.menu_cycles = 0
        self.prologue_cycles = 0
        self.first_world_tick: int | None = None

    @property
    def done(self) -> bool:
        return self._done

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def ticks(self) -> int:
        return self._ticks

    def report(self) -> dict:
        return {
            "ticks": self._ticks, "done": self._done, "failed": self._failed,
            "menu_cycles": self.menu_cycles,
            "prologue_cycles": self.prologue_cycles,
            "first_world_tick": self.first_world_tick,
            "menu_presses": self.menu.presses,
        }

    # -- one decision ---------------------------------------------------
    def act(self, state: GameState) -> FactoredAction:
        """Return this decision's action, advancing the script's state."""

        if self._done:
            return NEUTRAL_ACTION
        self._ticks += 1
        if self._ticks > self.max_ticks:
            self._failed = True
            self._done = True
            return NEUTRAL_ACTION

        live = state.valid and state.in_world
        if live and self.first_world_tick is None:
            self.first_world_tick = self._ticks

        if self.phase in ("MENU", "PROLOGUE"):
            if live:
                self.phase, self.phase_left = "SETTLE", 0
                self.settle_run = 0
                return NEUTRAL_ACTION
            if self.phase == "MENU":
                return self._menu_action()
            return self._prologue_action()

        if self.phase == "SETTLE":
            if not live:
                # Lost the world again (game over -> animated title).
                # The reprologue guard: start the menu escape over.
                self.menu = self._menu_policy_factory()
                self.menu_cycles += 1
                self.phase, self.phase_left = "MENU", self.menu_budget
                self.settle_run = 0
                return NEUTRAL_ACTION
            if state.frozen:
                # Paused (a stray START press). Tap START to release.
                self.settle_run = 0
                return START_TAP
            self.settle_run += 1
            if self.settle_run >= self.settle_ticks:
                self.phase, self.phase_left = "POST", self.post_ticks
            return NEUTRAL_ACTION

        # POST: a neutral dwell so the entry cutscene finishes and the
        # first policy observation is a steady in-world frame. A brief A
        # tap every ~2.5 s advances any dialog the cutscene gates on;
        # off a dialog the tap is one harmless jump.
        self.phase_left -= 1
        if not live:
            self.menu = self._menu_policy_factory()
            self.menu_cycles += 1
            self.phase, self.phase_left = "MENU", self.menu_budget
            self.settle_run = 0
            return NEUTRAL_ACTION
        if self.phase_left <= 0:
            self._done = True
        elif self.phase_left % 25 == 0 and self.phase_left > 50:
            # No tap near handover: the boot anchor must not be mid-jump.
            return FactoredAction(stick_index=0, a=True, b=False, z=False,
                                  start=False, c_index=0)
        return NEUTRAL_ACTION

    # -- phases ----------------------------------------------------------
    def _menu_action(self) -> FactoredAction:
        self.phase_left -= 1
        if self.phase_left <= 0:
            self.phase = "PROLOGUE"
            self.phase_left = self.prologue_ticks
            self.prologue_cycles += 1
            return NEUTRAL_ACTION
        stick, press_a, press_start = self.menu.action()
        if self.menu.press_boundary():
            self.menu.presses += 1
        return FactoredAction(
            stick_index=stick, a=press_a, b=False, z=False,
            start=press_start, c_index=0)

    def _prologue_action(self) -> FactoredAction:
        self.phase_left -= 1
        if self.phase_left <= 0:
            self.menu = self._menu_policy_factory()
            self.menu_cycles += 1
            self.phase, self.phase_left = "MENU", self.menu_budget
            return NEUTRAL_ACTION
        return self.babbler.draw()


__all__ = [
    "FIRST_PLAYABLE_LEVEL",
    "NEUTRAL_ACTION",
    "Sm64Adapter",
    "Sm64ResetScript",
]
