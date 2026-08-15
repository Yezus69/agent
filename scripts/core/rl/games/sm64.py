"""Super Mario 64 adapter + reset script (architecture v3 §6, rule 7).

This is the ONLY file in the v3 learner stack that knows what Super
Mario 64 is. It declares:

  state channels   x, y, z world position
  progress counter star count (monotone within a file)
  scene identity   (level_id, area_id)
  terminal events  death animation, scene change
  reset script     power-on -> standing on the castle grounds

There are no routes here, no waypoints, and no per-star reward: the
generic primitives in rl.reward do the arithmetic, and targets come
from the agent's own trajectories (rl.rings).

Level ids are the stock sm64 table. Only three facts about it are used,
and all three are structural rather than task knowledge: level 0 is
"no level", level 1 is the animated title/file-select screen (the
findings.md trap that made pixel-side in-world detection unfixable),
and every id >= 4 is a real playable level.
"""

from __future__ import annotations

import numpy as np

from rl.adapter import GameState
from rl.ring2 import Ring2Sample
from sm64rl.env.actions import FactoredAction

LEVEL_NONE = 0
LEVEL_TITLE = 1                 # animated title + file select
FIRST_PLAYABLE_LEVEL = 4
LEVEL_CASTLE_GROUNDS = 16       # where a fresh file starts

NEUTRAL_ACTION = FactoredAction(
    stick_index=0, a=False, b=False, z=False, start=False, c_index=0)
START_TAP = FactoredAction(
    stick_index=0, a=False, b=False, z=False, start=True, c_index=0)


class Sm64Adapter:
    """Declarations only. No control logic, no scoring policy."""

    name = "sm64"
    counter_names = ("stars",)
    channel_names = ("x", "y", "z")

    # THE MENU BUTTON IS NOT A GAMEPLAY CONTROL, AND MEASUREMENT SAYS SO.
    # 2026-08-12, from a savestate inside a course, four arms replaying
    # ONE shared random action stream with one button masked out of each,
    # 600 decisions: with everything available the agent LEFT THE COURSE
    # at decision 398; with A masked, at 52; with Z masked, at 318; with
    # START masked it never left, and never paused. All three exits
    # landed at the same interior coordinate -- the pause menu's "exit
    # course", not a death and not a fall.
    #
    # So the cheapest scene change in this game is one button, available
    # from any position at any time, and it undoes every course entry the
    # agent will ever make. This is the fifth time in this program a
    # signal has been satisfied by the cheapest available means; it is
    # the first one where the cheapest means was not in the game at all.
    # START stays available to the RESET SCRIPT, whose entire job is
    # menus (`Sm64ResetScript` below uses it), and leaves the policy's.
    policy_action_mask = {"Start": 0}

    # -- historical corpora (offline mining; never in the control loop) --
    # This repo's own pre-v3 episode logs (runs/phase1*, runs/phase2) store
    # telemetry under these array names and DO NOT carry the area id. The
    # mapping from one of those rows to a generic GameState is a fact
    # about this game's logging format, so it lives here with the rest of
    # the game-specific declarations (rule 7) rather than in the generic
    # miner that consumes it.
    history_fields = {"level": "level", "position": "mario",
                      "counters": "stars", "death": "death",
                      "paused": "paused", "area": "area"}
    HISTORY_DEFAULT_AREA = 1

    @classmethod
    def history_state(cls, level: int, position, stars: int = 0,
                      death: int = 0, paused: int = 0,
                      area: int | None = None) -> GameState:
        """One row of a pre-v3 episode log, as the generic state.

        The npz generation of the logs has NO area id; the older per-tick
        telemetry jsonl does. When it is absent the default below is
        used, and the seeding tool discloses which corpus each record
        came from -- a live run then re-observes the same portal with the
        true scene tuple the first time it walks through it.
        """

        level = int(level)
        area = cls.HISTORY_DEFAULT_AREA if area is None else int(area)
        return GameState(
            valid=True,
            position=tuple(float(v) for v in position),
            counters=(int(stars),),
            scene=(level, area),
            alive=not bool(death),
            frozen=bool(paused),
            in_world=level >= FIRST_PLAYABLE_LEVEL,
        )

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

    # -- claim-side helpers (evaluator side; never policy inputs) -----
    @staticmethod
    def scene_name(scene: tuple[int, ...]) -> str:
        if not scene:
            return "none"
        level = scene[0]
        if level == LEVEL_NONE:
            return "none"
        if level == LEVEL_TITLE:
            return "title"
        if level == LEVEL_CASTLE_GROUNDS:
            return "castle_grounds"
        return f"level{level}"


class MenuPolicy:
    """Deterministic menu escape (moved here 2026-08-15 from the
    retired director module; this is game-UI plumbing and belongs with
    the game). Defect lineage, recorded 2026-08-08: v1's rotating
    nudges pinned the cursor in corners; v2/v3's own logs measured the
    REAL mechanics -- the hand cursor is free-moving, PERSISTS on
    release, is edge-bounded, and full deflection crosses the screen in
    well under 20 ticks, so v3's 12-tick click-holds rammed it into the
    top edge above the clickable grid. v4: per cycle, tap START (title
    -> UI), PIN the cursor into the top-left corner (NW full 12 ticks
    -- edge-bounded, position known), walk it back down-right a SHORT
    cycling k = 1 + (cyc % 6) ticks (sweeping the unknown cursor
    speed), release (persists), click A, dwell."""

    TAP = 3
    D1 = 15            # dwell after START
    PIN = 12           # NW full: corner-pin (edge-bounded)
    SETTLE = 2         # release; cursor persists
    D2 = 25            # dwell after the click
    N_SWEEP = 6

    def __init__(self):
        self.i = 0
        self.cyc = 0
        self.phase = 0
        self.presses = 0
        self.verified = 0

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
        self.i += 1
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


class Sm64ResetScript:
    """Deterministic power-on -> standing-in-world driver. PLUMBING.

    Donor code: MenuPolicy v4 above (the START / pin-cursor / A-click
    press pattern whose defect lineage is recorded in its docstring),
    the fixed-prologue babble escape, and the reprologue guard. Boot
    and menus are reset plumbing, not agent competence -- v2 spent a
    program making them a measured skill, and that ends here.

    The one thing v3 changes is the STOP condition. v2 had to decide
    "am I in the world?" from pixels, which the animating title screen
    makes unfixable (findings.md). This script reads ring-2 telemetry
    instead: legal because the reset script is not the agent. It never
    touches the policy's observations, and by the time the policy acts
    the script has already handed over.

    Phases: MENU (MenuPolicy) -> PROLOGUE (babble) -> back to MENU ...
    until telemetry says a playable level is live; then SETTLE (verify
    it stays live and unpaused) -> POST (dwell) -> done.
    """

    def __init__(self, config: object, seed: int = 0) -> None:
        from harness import ArmBBabble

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

        # POST: a fixed neutral dwell so any entry cutscene finishes and
        # the first policy observation is a steady in-world frame.
        self.phase_left -= 1
        if not live:
            self.menu = self._menu_policy_factory()
            self.menu_cycles += 1
            self.phase, self.phase_left = "MENU", self.menu_budget
            self.settle_run = 0
            return NEUTRAL_ACTION
        if self.phase_left <= 0:
            self._done = True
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


def random_action(rng: np.random.Generator) -> FactoredAction:
    """Uniform factored action -- the ring-1 random-policy baseline.

    Game-agnostic in spirit but kept beside the adapter so the claim
    runner's baselines all live with the game they are run against.
    """

    return FactoredAction(
        stick_index=int(rng.integers(0, 25)),
        a=bool(rng.integers(0, 2)),
        b=bool(rng.integers(0, 2)),
        z=bool(rng.integers(0, 2)),
        start=bool(rng.integers(0, 2)),
        c_index=int(rng.integers(0, 5)),
    )


__all__ = [
    "FIRST_PLAYABLE_LEVEL",
    "LEVEL_CASTLE_GROUNDS",
    "LEVEL_NONE",
    "LEVEL_TITLE",
    "NEUTRAL_ACTION",
    "Sm64Adapter",
    "Sm64ResetScript",
    "random_action",
]
