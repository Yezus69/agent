"""GOLDEN — rl.tripwire: the pre-registered kill conditions must FIRE.

A tripwire that cannot fire is worse than no tripwire, because it reads
as an all-clear. This suite builds the exact failure each condition was
written for, out of this program's own measured history, and asserts the
condition catches it -- and then asserts a healthy run trips nothing, so
the conditions are not simply always-on.

The failures, and where each number comes from:
  K3 THE GOAL U-TURN. Two arms given a reasoner's construct narrowed
     their own coverage (novelty cells -54% in 2026-08-11, -29% in
     2026-08-12) and nothing in either summary said so.
  K4 THE ARRIVAL FARM. 1409 arrivals in 1508 decisions, mean episode
     return 1691, because a goal was set on a state the agent already
     stood in.
  K5 THE QRL DUAL RUNAWAY. The multiplier climbed 58 -> 299 while the
     metric shrank; a metric that gets worse the longer it trains.
  W4 SCENE REGRESSION. A random policy seeded inside a course leaves it
     through the pause menu in 52-398 decisions: 43 exits in 53
     episodes before the action mask.
  W5 THE RETURN FARM. Mean episode return climbed 2.9 -> 26.6 over five
     hours while distance to the objective did not move at all.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.tripwire import check  # noqa: E402


def write_run(directory: Path, rows: list[dict], config: dict | None = None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
        encoding="ascii")
    (directory / "config.json").write_text(
        json.dumps(config or {"goal_refresh_ticks": 600}), encoding="ascii")
    return directory


def progress(tick, **kw):
    row = {"kind": "progress", "tick": tick, "wall_s": tick * 1.0,
           "episodes": max(1, tick // 100), "restarts": 0,
           "novelty_cells": 100 + tick, "goals_set": tick // 10,
           "goals_reached": tick // 100, "mean_return": 1.0,
           "scene_counts": {"9-1": max(1, tick // 100)}}
    row.update(kw)
    return row


def keys(fired):
    return {row["key"] for row in fired}


def test_a_healthy_run_trips_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t) for t in range(200, 2001, 200)]
        rows += [{"kind": "frontier", "tick": t, "candidates": 24,
                  "scene": [9, 1], "depth_mean": 10.0 + t / 100}
                 for t in range(600, 2001, 600)]
        fired = check(write_run(Path(tmp) / "ok", rows))
        assert not keys(fired), (
            f"a healthy run tripped {keys(fired)}; a tripwire that is always "
            "on is a tripwire nobody will read")


def test_the_goal_uturn_fires():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t) for t in range(200, 2001, 200)]
        # Depth climbs, then the supply turns round -- the signature.
        series = [10.0, 30.0, 60.0, 90.0, 50.0, 20.0, 8.0, 5.0]
        rows += [{"kind": "frontier", "tick": 200 * (i + 1),
                  "candidates": 24, "scene": [9, 1], "depth_mean": v}
                 for i, v in enumerate(series)]
        fired = check(write_run(Path(tmp) / "uturn", rows))
        assert "K3_goal_uturn" in keys(fired), (
            "the goal supply walked the agent home and nothing fired; this "
            "is the failure the last two reasoner arms produced silently")
        row = next(r for r in fired if r["key"] == "K3_goal_uturn")
        assert row["level"] == "KILL"
        assert row["evidence"]["slope"] < 0


def test_a_noisy_but_rising_depth_does_not_fire():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t) for t in range(200, 2001, 200)]
        series = [10.0, 40.0, 25.0, 60.0, 45.0, 80.0, 70.0, 95.0]
        rows += [{"kind": "frontier", "tick": 200 * (i + 1),
                  "candidates": 24, "scene": [9, 1], "depth_mean": v}
                 for i, v in enumerate(series)]
        assert "K3_goal_uturn" not in keys(
            check(write_run(Path(tmp) / "noisy", rows))), (
            "an ordinarily noisy but rising depth series fired the U-turn; "
            "it would kill a healthy overnight run")


def test_a_cold_scene_and_a_scene_switch_do_not_fake_a_uturn():
    """Two ways a healthy run produced a falling depth series on the
    first long arm, neither of which is a U-turn:

      1. a refresh that found only a handful of cells, because the agent
         had just entered a scene. The arm's own log opens with a
         1-candidate proposal at depth 0.0.
      2. round-robin across scenes. A depth in decisions is measured
         from that scene's own anchor, so a series that mixes scenes is
         not a series at all.
    """

    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t) for t in range(200, 2001, 200)]
        healthy = [10.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
        frontier = [{"kind": "frontier", "tick": 200 * (i + 1),
                     "candidates": 24, "scene": [9, 1], "depth_mean": v}
                    for i, v in enumerate(healthy)]
        # a cold 1-candidate refresh, and a whole other scene's series
        frontier.append({"kind": "frontier", "tick": 1600, "candidates": 1,
                         "scene": [6, 1], "depth_mean": 0.0})
        frontier += [{"kind": "frontier", "tick": 1700 + 100 * i,
                      "candidates": 24, "scene": [16, 1], "depth_mean": v}
                     for i, v in enumerate([5.0, 4.0, 3.0])]
        fired = check(write_run(Path(tmp) / "cold", rows + frontier))
        assert "K3_goal_uturn" not in keys(fired), (
            "a cold scene or a scene switch killed a run whose own scene's "
            "depth was climbing the whole time")


def test_a_finished_run_is_not_a_hung_one():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t) for t in range(200, 1001, 200)]
        rows.append({"kind": "summary", "stop_reason": "budget"})
        run = write_run(Path(tmp) / "finished", rows)
        import os
        old = time.time() - 7200
        os.utime(run / "metrics.jsonl", (old, old))
        assert check(run) == [], (
            "a completed arm tripped K1 two hours later; with --halt that "
            "writes the stop file the NEXT arm would start under")


def test_episode_starts_are_not_counted_as_a_regression():
    with tempfile.TemporaryDirectory() as tmp:
        # 76 episodes, 20% of them starting at the boot anchor in another
        # scene: 32 entries is what the schedule itself produces.
        rows = [progress(t, episodes=76,
                         scene_counts={"9-1": 52, "16-1": 32})
                for t in range(200, 1001, 200)]
        run = write_run(Path(tmp) / "starts", rows,
                        {"goal_refresh_ticks": 600,
                         "spawn_start_fraction": 0.2})
        assert "W4_scene_regression" not in keys(check(run)), (
            "the boot-anchor share of episodes was reported as the agent "
            "leaving the scene it is practised in; this fires on every "
            "healthy seeded run")


def test_an_inflating_ruler_cannot_hide_a_uturn():
    """Measured on the first long arm: the metric is trained ONLINE and
    `reach_local` -- its own distance across ONE real decision, which it
    is trying to make 1.0 -- went 1.21 -> 3.11 in 30 minutes. Raw depth
    can therefore RISE while the frontier is actually coming home."""

    with tempfile.TemporaryDirectory() as tmp:
        # True depth halves; the ruler triples; raw depth looks flat-ish.
        true_depth = [300.0, 260.0, 220.0, 180.0, 150.0, 120.0, 100.0]
        scale = [1.0, 1.3, 1.7, 2.1, 2.5, 2.9, 3.3]
        rows, frontier = [], []
        for i, (d, sc) in enumerate(zip(true_depth, scale)):
            tick = 200 * (i + 1)
            rows.append(progress(tick, reach_local=sc))
            frontier.append({"kind": "frontier", "tick": tick,
                             "candidates": 24, "scene": [9, 1],
                             "depth_mean": d * sc})
        raw = [f["depth_mean"] for f in frontier]
        assert raw[-1] > raw[0], (
            "the fixture is wrong: raw depth must RISE, or the test does "
            "not exercise the masking it is about")
        assert "K3_goal_uturn" in keys(
            check(write_run(Path(tmp) / "ruler", rows + frontier))), (
            "an inflating ruler hid a goal supply that was halving its "
            "own reach; K3 must divide by the metric's one-decision scale")


def test_the_arrival_farm_fires():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t, episodes=30, goals_reached=200)
                for t in range(200, 1001, 200)]
        assert "K4_arrival_farm" in keys(
            check(write_run(Path(tmp) / "farm", rows))), (
            "200 arrivals over 30 episodes did not fire; this exact shape "
            "cost a five-minute smoke its whole reward signal")


def test_the_reach_dual_runaway_fires():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t) for t in range(200, 801, 200)]
        rows += [progress(1000, reach_lambda=100.0, reach_spread=500.0),
                 progress(1200, reach_lambda=100.0, reach_spread=400.0),
                 progress(1400, reach_lambda=100.0, reach_spread=330.0)]
        assert "K5_reach_runaway" in keys(
            check(write_run(Path(tmp) / "dual", rows))), (
            "the multiplier was pinned while the spread fell and nothing "
            "fired; that is a metric getting worse the longer it trains")


def test_scene_regression_fires():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t, episodes=53,
                         scene_counts={"9-1": 47, "6-1": 43})
                for t in range(200, 1001, 200)]
        fired = check(write_run(Path(tmp) / "regress", rows))
        assert "W4_scene_regression" in keys(fired), (
            "43 exits in 53 episodes did not fire; that is the measured "
            "pause-menu exit rate the action mask exists to stop")
        assert next(r for r in fired
                    if r["key"] == "W4_scene_regression")["level"] == "WARN"


def test_the_return_farm_fires():
    with tempfile.TemporaryDirectory() as tmp:
        # Five hours at one row per 200 s, coverage pinned, return
        # climbing 2.9 -> 26.6 -- portal-1's own numbers.
        rows = []
        steps = 90
        for i in range(steps):
            rows.append(progress(200 * (i + 1), wall_s=200.0 * (i + 1),
                                 novelty_cells=13000,
                                 mean_return=2.9 + i * (23.7 / (steps - 1))))
        assert "W5_return_farm" in keys(
            check(write_run(Path(tmp) / "rfarm", rows))), (
            "the return climbed while coverage did not move and nothing "
            "fired; that is portal-1's five hours in one line")


def test_objective_liveness_fires():
    with tempfile.TemporaryDirectory() as tmp:
        rows = [progress(t) for t in range(200, 5001, 200)]
        assert "W1_no_objectives" in keys(
            check(write_run(Path(tmp) / "dead", rows))), (
            "5000 vec-steps with no goal proposal is a run with no "
            "objectives, and it must not look like a quiet success")


def test_a_run_with_no_rows_yet_is_not_a_failure():
    with tempfile.TemporaryDirectory() as tmp:
        assert check(write_run(Path(tmp) / "empty", [])) == [], (
            "a run that has not written its first row yet was reported as "
            "broken; the watcher would halt every launch")


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_tripwire")
