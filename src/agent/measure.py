"""Measurement: what the gym can tell the coach and the reward programs.

A Measure is a plain dict per instance per step. The body never sees it.
The coach and the reward/success programs it writes may use every field
the environment offers — a privileged coach with a pixel-only student is
how simulation labs train, and how a human coach with a map works.
Games that expose nothing (a live shooter) fill only the pixel-derived
fields and the coach writes pixel detectors instead.
"""

from __future__ import annotations

import math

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


def level_name(level: int) -> str:
    return LEVEL_NAMES.get(int(level), f"level_{int(level)}")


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
    return bool(m.get("valid")) and int(m.get("level", -1)) >= FIRST_PLAYABLE_LEVEL


def dist(a: dict, b: dict) -> float:
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 + (a["z"] - b["z"]) ** 2)


def dist_xz(a: dict, b: dict) -> float:
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["z"] - b["z"]) ** 2)


def cell_key(m: dict, xz_res: float = 300.0, y_res: float = 300.0) -> tuple:
    """Go-Explore cell: scene plus coarse position. Coarse on purpose: one
    cell means 'about here' (a Mario is ~160 tall), the fine structure is
    found by the rollouts. Finer keys inflated the archive 3x with
    mid-jump duplicates and diluted selection."""
    if not m.get("valid"):
        return ("invalid",)
    return (
        int(m["level"]), int(m["area"]), int(m["stars"]),
        int(math.floor(m["x"] / xz_res)),
        int(math.floor(m["y"] / y_res)),
        int(math.floor(m["z"] / xz_res)),
    )


def summarize(m: dict) -> str:
    if not m.get("valid"):
        return "no telemetry"
    flags = []
    if m["dead"]:
        flags.append("DEAD")
    if m["paused"]:
        flags.append("PAUSED")
    if m["holds_boss"]:
        flags.append("holding-boss")
    return (
        f"{level_name(m['level'])} area{m['area']} stars={m['stars']} "
        f"pos=({m['x']:.0f},{m['y']:.0f},{m['z']:.0f}) {' '.join(flags)}"
    ).strip()


__all__ = [
    "LEVEL_NAMES", "FIRST_PLAYABLE_LEVEL", "level_name", "invalid_measure",
    "measure_from_telem", "in_world", "dist", "dist_xz", "cell_key", "summarize",
]
