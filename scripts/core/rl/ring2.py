"""Project one native telemetry record into the sample game adapters consume."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Ring2Sample:
    """Game telemetry for one instance at one decision."""

    valid: bool
    level_id: int
    area_id: int
    star_count: int
    x: float
    y: float
    z: float
    is_paused: bool
    is_death_anim: bool
    #: The avatar is carrying a boss-grade object (native flag). Teacher
    #: scaffolding only — the learned policy never reads telemetry.
    holds_boss: bool = False

    @classmethod
    def missing(cls) -> "Ring2Sample":
        return cls(False, -1, -1, 0, 0.0, 0.0, 0.0, False, False)

    @classmethod
    def from_telem_v1(cls, parsed: object) -> "Ring2Sample":
        return cls(
            valid=True,
            level_id=int(parsed.level_id),
            area_id=int(parsed.area_id),
            star_count=int(parsed.star_count),
            x=float(parsed.mario_x),
            y=float(parsed.mario_y),
            z=float(parsed.mario_z),
            is_paused=bool(parsed.is_paused),
            is_death_anim=bool(parsed.is_death_anim),
            holds_boss=bool(parsed.mario_holds_boss),
        )


__all__ = ["Ring2Sample"]
