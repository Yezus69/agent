"""The per-game adapter contract (architecture v3 §6).

This module is GAME-AGNOSTIC. It says what a game must declare; it says
nothing about any particular game. One adapter per game lives in
`rl/games/<game>.py` and is, by design, mostly declarations:

  * state channels  -- a continuous vector the generic reward primitives
                       measure distances in (position, velocity, ...);
  * progress counters -- monotone game counters (stars, keys);
  * terminal events -- alive / scene identity, from which the generic
                       engine derives death, level exit, level entry;
  * a reset script  -- power-on to standing-in-world, which is plumbing
                       (v3 §4), not agent competence.

The second-game smoke (M5) is the test of this boundary: a new game must
need a new `rl/games/*.py` and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from rl.ring2 import Ring2Sample


@dataclass(frozen=True, slots=True)
class GameState:
    """The generic projection of one telemetry sample.

    Everything downstream of an adapter -- reward, ring minting, target
    selection, claim scoring -- speaks only this type. Nothing in it
    names a game.
    """

    valid: bool
    position: tuple[float, ...]
    counters: tuple[int, ...]
    scene: tuple[int, ...]
    alive: bool
    frozen: bool
    in_world: bool

    @classmethod
    def invalid(cls, n_counters: int = 1, n_channels: int = 3) -> "GameState":
        return cls(
            valid=False,
            position=tuple(0.0 for _ in range(n_channels)),
            counters=tuple(0 for _ in range(n_counters)),
            scene=(),
            alive=True,
            frozen=True,
            in_world=False,
        )


@runtime_checkable
class ResetScript(Protocol):
    """Deterministic power-on -> standing-in-world driver (plumbing)."""

    @property
    def done(self) -> bool: ...

    @property
    def failed(self) -> bool: ...

    @property
    def ticks(self) -> int: ...

    def reset(self) -> None:
        """Start over from a fresh power-on."""

    def act(self, state: GameState) -> object:
        """Return the FactoredAction to apply for this decision."""


@runtime_checkable
class GameAdapter(Protocol):
    """Everything the generic stack needs to know about one game."""

    name: str
    counter_names: tuple[str, ...]
    channel_names: tuple[str, ...]

    #: Action heads the POLICY may not vary, as {head name: fixed
    #: category}. The generic mechanism is here; WHICH heads is a game
    #: fact and belongs in `rl/games/<game>.py` (rule 7).
    #:
    #: This exists because a controller has buttons that are not part of
    #: the game: menu controls. The reset script needs them -- it is
    #: plumbing whose whole job is menus -- and the policy does not, and
    #: leaving one in the policy's action space hands it a way to
    #: change the world that has nothing to do with playing. Measured
    #: 2026-08-12, see the sm64 adapter's own declaration for the
    #: numbers. An adapter that declares nothing here is unaffected.
    policy_action_mask: dict

    def read(self, sample: Ring2Sample) -> GameState:
        """Project one ring-2 telemetry sample into the generic state."""

    def new_reset_script(self, config: object) -> ResetScript:
        """Build a fresh reset-script driver for one instance."""


def load_adapter(name: str) -> GameAdapter:
    """Resolve a game name to its adapter. The only game-name switch."""

    if name == "sm64":
        from rl.games.sm64 import Sm64Adapter

        return Sm64Adapter()
    raise KeyError(f"no adapter for game {name!r}")


__all__ = ["GameAdapter", "GameState", "ResetScript", "load_adapter"]
