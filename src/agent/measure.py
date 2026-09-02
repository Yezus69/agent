"""Measurement: what the gym can tell the coach and the reward programs.

A Measure is a plain dict per instance per step. The body never sees it.
The coach and the reward/success programs it writes may use every field
the environment offers - a privileged coach with a pixel-only student is
how simulation labs train, and how a human coach with a map works.
Games that expose nothing fill only pixel-derived fields (a place code
from a learned embedding, coach-written HUD detectors) and the same
schema machinery adapts.

This module holds the SM64 schema and the telemetry projection; the
generic contract lives in ``agent.gamespec``.
"""

from __future__ import annotations

from agent.gamespec import MeasureSchema

# SM64's own level table (extern/sm64-port/levels/level_defines.h order).
# These are the environment's names for its scenes, not route knowledge.
LEVEL_NAMES = {
    1: "menu", 2: "menu", 3: "menu",
    4: "big_boos_haunt", 5: "cool_cool_mountain", 6: "castle_inside",
    7: "hazy_maze_cave", 8: "shifting_sand_land", 9: "bobomb_battlefield",
    10: "snowmans_land", 11: "wet_dry_world", 12: "jolly_roger_bay",
    13: "tiny_huge_island", 14: "tick_tock_clock", 15: "rainbow_ride",
    16: "castle_grounds", 17: "bowser_1_course", 18: "vanish_cap_moat",
    19: "bowser_2_course", 20: "secret_aquarium", 21: "bowser_3_course",
    22: "lethal_lava_land", 23: "dire_dire_docks", 24: "whomps_fortress",
    25: "ending", 26: "castle_courtyard", 27: "princess_secret_slide",
    28: "metal_cap_cavern", 29: "wing_cap_tower", 30: "bowser_1_fight",
    31: "wing_mario_rainbow", 33: "bowser_2_fight", 34: "bowser_3_fight",
    36: "tall_tall_mountain",
}
FIRST_PLAYABLE_LEVEL = 4

SM64_MEASURE = MeasureSchema(
    scene_field="level",
    place_fields=("x", "y", "z"),
    place_res=(300.0, 300.0, 300.0),
    height_field="y",
    progress_fields=("stars", "holds_boss"),   # stars collected; carrying a boss (grab-and-throw fights)
    death_field="dead",
    pause_field="paused",
    scene_names=dict(LEVEL_NAMES),
    first_playable_scene=FIRST_PLAYABLE_LEVEL,
)


def level_name(level: int) -> str:
    return SM64_MEASURE.scene_name(level)


def invalid_measure() -> dict:
    return {
        "valid": False, "level": -1, "area": -1, "stars": 0,
        "x": 0.0, "y": 0.0, "z": 0.0, "dead": False, "paused": False,
        "holds_boss": False, "complete": False, "tick": -1,
    }


def measure_from_telem(t) -> dict:
    """Project a parsed native TELEMv1 record."""
    return {
        "valid": True,
        "level": int(t.level_id),
        "area": int(t.area_id),
        "stars": int(t.star_count),
        "x": float(t.mario_x),
        "y": float(t.mario_y),
        "z": float(t.mario_z),
        "dead": bool(t.is_death_anim),
        "paused": bool(t.is_paused),
        "holds_boss": bool(t.mario_holds_boss),
        "complete": bool(t.game_complete),
        "tick": int(t.native_frame_idx),
    }


def in_world(m: dict) -> bool:
    return SM64_MEASURE.playable(m)


def dist(a: dict, b: dict) -> float:
    return SM64_MEASURE.dist(a, b)


def dist_xz(a: dict, b: dict) -> float:
    return ((a["x"] - b["x"]) ** 2 + (a["z"] - b["z"]) ** 2) ** 0.5


def cell_key(m: dict) -> tuple:
    return SM64_MEASURE.cell_key(m)


def summarize(m: dict) -> str:
    return SM64_MEASURE.summarize(m)


__all__ = [
    "LEVEL_NAMES", "FIRST_PLAYABLE_LEVEL", "SM64_MEASURE", "level_name", "invalid_measure",
    "measure_from_telem", "in_world", "dist", "dist_xz", "cell_key", "summarize",
]
