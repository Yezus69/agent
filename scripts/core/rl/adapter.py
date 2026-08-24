"""Define portable game state plus per-game projection and reset contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from rl.ring2 import Ring2Sample


@dataclass(frozen=True, slots=True, eq=False)
class GameState:
    """Portable state plus optional pixel-derived view vector.

    ``position`` is diagnostic telemetry and never a learner input or reward
    distance. Goals, memory, and curriculum measure ``view`` instead. A
    viewless state is unmeasurable; consumers must not fall back to position.
    """

    valid: bool
    position: tuple[float, ...]
    counters: tuple[int, ...]
    scene: tuple[int, ...]
    alive: bool
    frozen: bool
    in_world: bool
    view: object = None            # np.float32[rl.view.VIEW_DIM] | None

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

    #: Action heads held at fixed categories by the policy. Each game adapter
    #: declares its menu-only controls so reset scripts can use them without
    #: exposing them as learned actions.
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
