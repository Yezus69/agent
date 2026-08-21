"""Sealed fresh-boot evaluation: the bar's number, measured honestly.

This module OWNS the evaluation protocol and nothing else: it does not
build the agent, the fleet, or the adapter (trainer.py's CLI and the
golden tests do), and it treats the agent as a BLACK BOX -- no learning
calls, no savestates, no minting, no VLM. What it measures is therefore
entitlement: what the weights plus the memory the agent carries can do
from power-on, which is the program's one scoreboard (NORTHSTAR bar;
the 2026-08-18 audit made fresh-boot the only admissible arena after a
trained line proved structurally unevaluatable).

Laws priced into this file:
  * Sealed seeds. A sampled policy is part of the measurement: an
    unseeded eval cannot be reproduced, so two runs of one checkpoint
    were two different experiments (audit 2026-08-18). Every env gets
    np.random.default_rng(seed*331+i); reset scripts get seed*131+i;
    the caller seeds torch before handing the agent in.
  * Teleports are not travel (metric v2, audit 2026-08-18). A death
    respawn, a scene warp, or a console restart moves the avatar
    without the agent moving it, and the old single-reference
    displacement paid dying off a cliff better than walking. Here
    displacement and path length are scored strictly WITHIN alive,
    same-scene segments, each re-anchored at its own first sample.
  * Deaths are rising edges. A death animation spans several decisions
    of alive=False; counting rows instead of edges multiplied every
    death by its animation length.
  * L-42: a decision with no frame is masked -- the fleet gets NEUTRAL
    and the tick is not counted as a play decision.
  * L-26/L-29: `<out>/STOP` is honored every fleet decision; results
    are FILES (eval.json, frames, mp4), never pipes.
  * L-52 kinship: the node/revisit metrics are voxel-keyed at
    cfg.memory_cell, the same tolerant key the place memory uses.

Per-env flow: reset-script phase (script.act until done; failed =>
script.reset(); restarted => the whole phase restarts and the metrics
row notes it), then agent.reset_env + agent.begin_episode at handover,
then EXACTLY `ticks` play decisions (one agent.act call each), then
NEUTRAL until the whole fleet is done. A play decision eaten by a
console restart is dropped, not counted: a fresh console ate its
outcome, so it was never gameplay.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from rl.adapter import GameState
from rl.ring2 import Ring2Sample
from sm64rl.env.actions import FactoredAction

#: The idle action: stick centered, nothing pressed. Sent during the
#: post-budget dwell and on masked (frameless) decisions.
NEUTRAL = FactoredAction(stick_index=0, a=False, b=False, z=False,
                         start=False, c_index=0)

#: The protocol's one-line honesty statement, written into every report.
DISCLOSURE = "fresh-boot, sealed seeds, no savestates, no VLM"


def _voxel_key(pos, scene, cell: float) -> tuple:
    """The place memory's tolerant key (L-52): scene + floor(pos/cell)."""

    scene_part = tuple(int(v) for v in (scene or ()))
    return scene_part + tuple(int(math.floor(float(c) / cell)) for c in pos)


def _env_metrics(env: int, series: list, played: int, reached: bool,
                 restarts: int, cell: float) -> dict:
    """Score one env's telemetry stream under metric v3.

    `series` rows are per play decision; a restart marker row (pos None,
    restart True) breaks segmentation but is excluded from the play
    stream, so a console reboot is neither travel nor a death.

    L-68 (2026-08-21) -- THE HEADLINE IS THE MISSION, NOT THE WALK.
    `max_displacement` re-anchors at every scene change (it must: two
    scenes are two coordinate frames), and the castle interior's whole
    extent is 2,624 units against a grounds ceiling of 14,171 -- so
    ENTERING THE CASTLE LOWERED THE SCORE. Measured on the one sealed
    env that ever did: 7,964 against an outdoor sibling's 12,353. The
    scoreboard was anti-aligned with the mission it was selecting for.
    Displacement stays, as a LOCOMOTION instrument; `scene_entries` and
    `stars` are the mission columns and the aggregate leads with them.
    """

    play_rows = [r for r in series if not r.get("restart")]

    # -- alive, same-scene segments; each re-anchored at its own start --
    segments: list[list[dict]] = []
    current: list[dict] = []
    prev = None
    for row in series:
        if row.get("restart") or row["pos"] is None or not row["alive"]:
            if current:
                segments.append(current)
            current, prev = [], None
            continue
        if prev is not None and row["scene"] != prev["scene"]:
            segments.append(current)
            current = []
        current.append(row)
        prev = row
    if current:
        segments.append(current)

    max_disp = 0.0
    path_len = 0.0
    for segment in segments:
        pts = np.asarray([r["pos"] for r in segment], dtype=np.float64)
        max_disp = max(max_disp,
                       float(np.linalg.norm(pts - pts[0], axis=1).max()))
        if len(pts) > 1:
            path_len += float(
                np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    scenes: list[str] = []          # ordered unique scene keys
    for row in play_rows:
        if row["scene"] is None:
            continue
        key = "-".join(str(v) for v in row["scene"])
        if key not in scenes:
            scenes.append(key)

    counters = [r["counter"] for r in play_rows if r["counter"] is not None]
    stars = int(sum(max(0, b - a) for a, b in zip(counters, counters[1:])))
    deaths = int(sum(1 for a, b in zip(play_rows, play_rows[1:])
                     if a["alive"] and not b["alive"]))

    # THE MISSION COLUMN: how many times the agent crossed into a
    # structurally new place. Unlike `scenes_visited` this counts
    # RE-entries too, because entering the castle six times is six
    # demonstrations of the act the mission is about.
    scene_entries = 0
    previous = None
    for row in play_rows:
        if row["scene"] is None or not row["alive"]:
            continue
        current = tuple(row["scene"])
        if previous is not None and current != previous:
            scene_entries += 1
        previous = current

    # Displacement inside the FIRST scene only: the one number that is
    # comparable across every env whatever it went on to enter.
    origin_scene = next((r["scene"] for r in play_rows
                         if r["scene"] is not None), None)
    first_scene = [r for r in play_rows
                   if r["pos"] is not None and r["alive"]
                   and r["scene"] == origin_scene] \
        if origin_scene is not None else []
    if first_scene:
        pts = np.asarray([r["pos"] for r in first_scene], dtype=np.float64)
        entry_disp = float(np.linalg.norm(pts - pts[0], axis=1).max())
    else:
        entry_disp = 0.0

    keys = [_voxel_key(r["pos"], r["scene"], cell) for r in play_rows
            if r["pos"] is not None and r["alive"]]
    tail = keys[-500:]
    revisit = (1.0 - len(set(tail)) / len(tail)) if tail else 0.0

    return {
        "env": int(env),
        "reached_world": bool(reached),
        "decisions": int(played),
        "restarts": int(restarts),
        "max_displacement": round(max_disp, 1),
        "path_length": round(path_len, 1),
        "scenes_visited": scenes,
        "stars": stars,
        "deaths": deaths,
        "scene_entries": scene_entries,
        "first_scene_displacement": round(entry_disp, 1),
        "nodes": int(len(set(keys))),
        "revisit_ratio": round(float(revisit), 4),
    }


def _median_iqr(values: list) -> tuple:
    if not values:
        return None, None
    q1, med, q3 = (float(v) for v in np.percentile(values, [25.0, 50.0, 75.0]))
    return round(med, 1), round(q3 - q1, 1)


def _bootstrap_ci_median(values: list, rng: np.random.Generator,
                         resamples: int = 1000) -> list | None:
    """Seeded bootstrap 90% CI of the median (5th/95th pct of resamples)."""

    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    picks = rng.integers(0, arr.size, size=(int(resamples), arr.size))
    medians = np.median(arr[picks], axis=1)
    return [round(float(np.percentile(medians, 5.0)), 1),
            round(float(np.percentile(medians, 95.0)), 1)]


def wilson_interval(successes: int, trials: int, z: float = 1.645) -> list:
    """90% Wilson score interval for a proportion (L-68's error bar).

    The audit's power calculation, made standing: at run4's own
    teacher-driven castle-entry rate, P(observe 0 entries in 4 sealed
    envs | the student matches the teacher) = 0.44. A zero was the modal
    outcome under BOTH hypotheses, so the exam could not distinguish
    "learned nothing" from "learned everything". An interval printed
    beside every rate makes that visible instead of inferable.
    """

    if trials <= 0:
        return [0.0, 1.0]
    p = successes / trials
    d = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / d
    half = z * math.sqrt(p * (1.0 - p) / trials
                         + z * z / (4 * trials * trials)) / d
    return [round(max(0.0, centre - half), 4),
            round(min(1.0, centre + half), 4)]


def pool_reports(reports: list, seed: int) -> dict:
    """Pool R sealed repeats into one report with error bars (L-68).

    n=4 with no replicates cannot distinguish "learned nothing" from
    "learned everything": at run4's own teacher-driven entry rate,
    P(observe 0 castle entries | the student matches the teacher) =
    0.44, so a zero was the modal outcome under both hypotheses. Every
    env of every repeat is one sealed observation and they pool.
    """

    rows = [row for report in reports for row in report["rows"]]
    scored = [r for r in rows if r["reached_world"]]
    rng = np.random.default_rng(seed * 9973 + 7)

    def _agg(name: str) -> dict:
        values = [r[name] for r in scored]
        med, iqr = _median_iqr(values)
        return {"median": med, "iqr": iqr,
                "mean": (round(float(np.mean(values)), 3)
                         if values else None),
                "ci90_median": _bootstrap_ci_median(values, rng)}

    return {
        "module": "mind.evaluate",
        "rows": rows,
        "repeats": len(reports),
        "envs_scored": len(scored),
        # THE MISSION COLUMNS FIRST.
        "headline": {
            "stars_total": int(sum(r["stars"] for r in scored)),
            "scene_entries": _agg("scene_entries"),
            "envs_with_second_scene": int(sum(
                1 for r in scored if len(r["scenes_visited"]) > 1)),
            "envs_scored": len(scored),
            "ci90_second_scene_rate": wilson_interval(
                sum(1 for r in scored if len(r["scenes_visited"]) > 1),
                len(scored)),
        },
        "locomotion": {
            "max_displacement": _agg("max_displacement"),
            "first_scene_displacement": _agg("first_scene_displacement"),
            "path_length": _agg("path_length"),
            "nodes": _agg("nodes"),
        },
        "deaths_total": int(sum(r["deaths"] for r in scored)),
        "protocol": {
            "seeds": [r["protocol"]["seed"] for r in reports],
            "ticks": reports[0]["protocol"]["ticks"] if reports else 0,
            "envs": sum(r["protocol"]["envs"] for r in reports),
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "checkpoint": (reports[0]["protocol"]["checkpoint"]
                           if reports else ""),
            "disclosure": DISCLOSURE,
        },
    }


def evaluate(cfg, agent, adapter, fleet, out: Path, ticks: int, seed: int,
             log=print, film: bool = False, checkpoint: str = "") -> dict:
    """Run the sealed protocol; write out/eval.json; return the report.

    The agent duck type (agent_loop.MindAgent matches it):
      agent.reset_env(env)             zero recurrent state
      agent.begin_episode(env, state)  new leg (called here at handover
                                       only, incl. after a restart)
      agent.act(env, frame_raw, sample, rng) -> FactoredAction
    """

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = int(fleet.size)
    ticks = int(ticks)
    seed = int(seed)
    n_counters = max(1, len(adapter.counter_names))
    n_channels = max(1, len(adapter.channel_names))

    scripts = []
    for i in range(n):
        script = adapter.new_reset_script(cfg)
        script.seed = seed * 131 + i
        script.reset()
        scripts.append(script)
    rngs = [np.random.default_rng(seed * 331 + i) for i in range(n)]

    states = [GameState.invalid(n_counters=n_counters, n_channels=n_channels)
              for _ in range(n)]
    last_frame: list = [None] * n
    last_sample = [Ring2Sample.missing() for _ in range(n)]
    playing = [False] * n
    reached = [False] * n
    played = [0] * n
    restarts = [0] * n
    series: list[list[dict]] = [[] for _ in range(n)]

    film_stride = max(1, int(getattr(cfg, "film_stride", 3)))
    film_counts = [0] * n
    frame_dirs = []
    for i in range(n):
        directory = out / "frames" / f"e{i:02d}"
        if film:
            directory.mkdir(parents=True, exist_ok=True)
        frame_dirs.append(directory)

    stopped = False
    # Reset scripts median ~492 decisions and give up at reset_max_ticks;
    # 3x that plus the play budget bounds the whole run even through a
    # console restart's second reset phase.
    budget = int(getattr(cfg, "reset_max_ticks", 4000)) * 3 + ticks + 200
    log(f"evaluate: {n} envs x {ticks} decisions, seed {seed} (sealed)")
    for _ in range(budget):
        if (out / "STOP").exists():
            stopped = True
            log("evaluate: STOP file honored")
            break
        decided = [False] * n
        actions = []
        for i in range(n):
            if not playing[i]:
                actions.append(scripts[i].act(states[i]))
            elif played[i] >= ticks or last_frame[i] is None:
                # done envs dwell; a frameless env is masked (L-42)
                actions.append(NEUTRAL)
            else:
                actions.append(agent.act(i, last_frame[i], last_sample[i],
                                         rngs[i]))
                decided[i] = True
        steps = fleet.step(actions)
        for i, step in enumerate(steps):
            if step.restarted:
                # fresh console: rerun the reset script, drop the leg,
                # zero recurrent state; the row notes the break
                restarts[i] += 1
                playing[i] = False
                scripts[i].reset()
                agent.reset_env(i)
                last_frame[i] = None
                last_sample[i] = Ring2Sample.missing()
                states[i] = GameState.invalid(n_counters=n_counters,
                                              n_channels=n_channels)
                if series[i]:
                    series[i].append({"t": played[i], "pos": None,
                                      "scene": None, "alive": False,
                                      "counter": None, "restart": True})
                log(f"evaluate: e{i} console restarted - rebooting")
                continue
            if step.sample.valid:
                states[i] = adapter.read(step.sample)
            if step.frame is not None:
                last_frame[i] = step.frame
                last_sample[i] = step.sample
            if not playing[i]:
                if scripts[i].done and not scripts[i].failed \
                        and last_frame[i] is not None and states[i].valid:
                    playing[i] = True
                    reached[i] = True
                    agent.reset_env(i)
                    agent.begin_episode(i, states[i])
                    log(f"evaluate: e{i} in world after "
                        f"{scripts[i].ticks} reset decisions")
                elif scripts[i].failed:
                    scripts[i].reset()
                continue
            if decided[i]:
                played[i] += 1
                state = states[i]
                series[i].append({
                    "t": played[i],
                    "pos": ([float(v) for v in state.position]
                            if state.valid else None),
                    "scene": ([int(v) for v in state.scene]
                              if state.valid else None),
                    "alive": bool(state.alive),
                    "counter": (int(state.counters[0])
                                if state.valid and state.counters else None),
                })
                if film and step.frame is not None \
                        and (played[i] - 1) % film_stride == 0:
                    film_counts[i] += 1
                    Image.fromarray(
                        np.asarray(step.frame, dtype=np.uint8)).save(
                        frame_dirs[i] / f"f{film_counts[i]:05d}.jpg",
                        quality=90)
        if all(p >= ticks for p in played):
            break

    cell = float(getattr(cfg, "memory_cell", 200.0))
    rows = [_env_metrics(i, series[i], played[i], reached[i], restarts[i],
                         cell) for i in range(n)]
    scored = [r for r in rows if r["reached_world"]]
    med_disp, iqr_disp = _median_iqr([r["max_displacement"] for r in scored])
    med_path, iqr_path = _median_iqr([r["path_length"] for r in scored])
    med_nodes, iqr_nodes = _median_iqr([r["nodes"] for r in scored])
    report = {
        "module": "mind.evaluate",
        "rows": rows,
        "aggregate": {
            "median_max_displacement": med_disp,
            "iqr_max_displacement": iqr_disp,
            "median_path_length": med_path,
            "iqr_path_length": iqr_path,
            "median_nodes": med_nodes,
            "iqr_nodes": iqr_nodes,
            "stars_total": int(sum(r["stars"] for r in scored)),
            "deaths_total": int(sum(r["deaths"] for r in scored)),
            "scene_entries_total": int(sum(r["scene_entries"]
                                           for r in scored)),
            "envs_with_second_scene": int(sum(
                1 for r in scored if len(r["scenes_visited"]) > 1)),
            "ci90_second_scene_rate": wilson_interval(
                sum(1 for r in scored if len(r["scenes_visited"]) > 1),
                len(scored)),
            "scenes_total": int(sum(len(r["scenes_visited"])
                                    for r in scored)),
            "ci90_median_max_displacement": _bootstrap_ci_median(
                [r["max_displacement"] for r in scored],
                np.random.default_rng(seed * 9973 + 7)),
        },
        "protocol": {
            "seed": seed,
            "ticks": ticks,
            "envs": n,
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "checkpoint": str(checkpoint),
            "stopped": bool(stopped),
            "disclosure": DISCLOSURE,
        },
    }
    (out / "eval.json").write_text(
        json.dumps(report, indent=1, sort_keys=True), encoding="ascii")
    log("evaluate: " + json.dumps(
        {k: v for k, v in report.items() if k != "rows"}, sort_keys=True))

    if film and shutil.which("ffmpeg"):
        for i in range(n):
            if film_counts[i] == 0:
                continue
            try:
                # TRUE-SPEED FILMS: frames are saved every film_stride
                # decisions of a 10 Hz world, so the assembly rate must
                # be 10/stride or the film plays stride-times fast (the
                # owner watched a 3x film and reasonably read running +
                # camera swoops as 'flying'; 2026-08-18).
                subprocess.run(
                    ["ffmpeg", "-y", "-framerate",
                     str(round(10.0 / film_stride, 3)),
                     "-i", str(frame_dirs[i] / "f%05d.jpg"),
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                     str(out / f"e{i:02d}.mp4")],
                    check=True, capture_output=True)
            except Exception:
                pass    # a film is a convenience; its absence never fails
    return report


__all__ = ["DISCLOSURE", "NEUTRAL", "evaluate", "pool_reports",
           "wilson_interval"]
