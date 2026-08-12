"""TRIPWIRES: the pre-registered kill conditions for an unattended run.

Written BEFORE the run they watch, which is the only thing that makes a
kill condition a kill condition rather than a retrospective excuse. Every
threshold below is chosen from a FAILURE THIS PROGRAM HAS ALREADY PAID
FOR, and each one names the measurement that put it there.

The two classes:
  WARN  reported, and the run continues. Something is worth looking at.
  KILL  reported, and with `--halt` the STOP file is written. The v3
        stack checks it every 200 vec-steps and shuts down cleanly, so a
        kill costs the run its remaining budget and nothing else.

Why a separate process rather than checks inside `practice.py`: an
instrument that lives inside the thing it measures goes blind exactly
when that thing breaks. portal-1 spent four hours reporting a flat line
because `best_approach` was only updated for the target an episode was
chasing, and the mechanism had been descheduled. This reads the run's own
durable metrics file and nothing else, so it keeps working when the run
does not -- including when the run has stopped writing at all, which is
itself one of the conditions.

  .venv/Scripts/python.exe scripts/core/rl/tripwire.py --run runs/v3/<name>
  .venv/Scripts/python.exe scripts/core/rl/tripwire.py --run runs/v3/<name> --halt

Prints ONE line per newly-fired condition and nothing at all when
everything is fine, so it is safe to poll in a loop.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl import REPO  # noqa: E402

STOP_FILE = REPO / "runs" / "v3" / "STOP"

# ---------------------------------------------------------------------
# The thresholds. Each cites the measurement it comes from.
# ---------------------------------------------------------------------
STALL_SECONDS = 900          # no progress row for 15 min = hung
RESTART_LIMIT = 8            # fleet health
ARRIVALS_PER_EPISODE = 3.0   # the 2026-08-12 arrival farm: 1409 arrivals
#                              in 1508 decisions, mean episode return 1691
UTURN_MIN_PROPOSALS = 6      # the goal U-turn needs a series to have a slope
UTURN_MIN_CANDIDATES = 4     # ...over non-degenerate refreshes only
UTURN_DEPTH_FRACTION = 0.6   # ...and must also be well off its own best
LAMBDA_CEILING = 99.0        # the QRL dual runaway: lambda pinned while
LAMBDA_ROWS = 3              #    the spread falls (58 -> 299 over 42k steps)
LIVENESS_MULTIPLE = 4        # x goal_refresh_ticks with no proposal landing
CELLS_FLAT_SECONDS = 1800    # 30 min with no new novelty cell
RETURN_FARM_RATIO = 2.0      # return doubles while coverage moves < 5%
RETURN_FARM_SECONDS = 10800  # ...measured over 3 h: portal-1's own
#                              climb was 2.9 -> 26.6 over five hours
CELLS_MOVED_FRACTION = 0.05
REGRESSION_PER_EPISODE = 0.5  # entries into an ALREADY-DISCOVERED shallower
#                               scene, per episode. Measured 2026-08-12: a
#                               random policy seeded inside a course leaves
#                               it through the pause menu in 52-398
#                               decisions, 43 exits in 53 episodes.


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _slope(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.polyfit(np.arange(len(values)),
                            np.asarray(values, dtype=np.float64), 1)[0])


def check(run_dir: Path) -> list[dict]:
    """Evaluate every condition against a run's durable metrics."""

    rows = _rows(run_dir / "metrics.jsonl")
    progress = [r for r in rows if r.get("kind") == "progress"]
    frontier = [r for r in rows if r.get("kind") == "frontier"]
    episodes = [r for r in rows if r.get("kind") == "episode"]
    fired: list[dict] = []

    def fire(key: str, level: str, message: str, **evidence) -> None:
        fired.append({"key": key, "level": level, "message": message,
                      "evidence": evidence})

    if not progress:
        return fired
    # A run that wrote its own end-of-run row is FINISHED, not hung, and
    # there is nothing left to kill. Without this, every completed arm
    # trips K1 fifteen minutes later and --halt writes the stop file that
    # the NEXT arm would have to start under.
    if any(r.get("kind") == "summary" for r in rows):
        return fired
    last = progress[-1]
    config = {}
    config_path = run_dir / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="ascii"))

    # K1 the run stopped writing --------------------------------------
    age = time.time() - (run_dir / "metrics.jsonl").stat().st_mtime
    if age > STALL_SECONDS:
        fire("K1_stalled", "KILL",
             f"no metrics row for {age / 60:.1f} min; the run is hung or dead",
             age_s=round(age), last_tick=last.get("tick"))

    # K2 fleet health ---------------------------------------------------
    restarts = int(last.get("restarts", 0))
    if restarts >= RESTART_LIMIT:
        fire("K2_restart_storm", "KILL",
             f"{restarts} native restarts; the fleet is unhealthy",
             restarts=restarts)

    # K3 THE GOAL U-TURN. The named failure signature: two reasoner arms
    # narrowed their own coverage and nothing in either summary said so.
    # WITHIN ONE SCENE, AND IGNORING DEGENERATE PROPOSALS. A depth in
    # decisions is measured from that scene's own anchor, so a series
    # that mixes scenes is not a series; and a refresh that found only a
    # handful of cells (a scene the agent has just entered) reports a
    # near-zero depth that is a cold start, not a U-turn. The first long
    # arm's own log opens with a 1-candidate proposal at depth 0.0.
    #
    # AND IN A UNIT THAT DOES NOT DRIFT. `depth_mean` is in the learned
    # metric's units, and the metric is trained ONLINE, so those units
    # move under the number. Measured on the first long arm: over 30
    # minutes `reach_local` -- the metric's own mean distance across ONE
    # real decision, which is 1.0 by definition of what it is trying to
    # learn -- went 1.21 -> 3.11 while raw depth went 495 -> 889. Half of
    # that headline was the ruler. Dividing by `reach_local` restores the
    # intended semantic (depth in DECISIONS) and, more importantly here,
    # stops an inflating ruler from hiding a real U-turn.
    locals_by_tick = [(int(r.get("tick", 0)), float(r["reach_local"]))
                      for r in progress if r.get("reach_local")]

    def _scale(tick: int) -> float:
        scale = 1.0
        for at, value in locals_by_tick:
            if at <= tick and value > 0:
                scale = value
            elif at > tick:
                break
        return scale

    by_scene: dict[str, list[float]] = {}
    for row in frontier:
        if row.get("depth_mean") is None:
            continue
        if int(row.get("candidates") or 0) < UTURN_MIN_CANDIDATES:
            continue
        by_scene.setdefault(str(row.get("scene")), []).append(
            float(row["depth_mean"]) / _scale(int(row.get("tick", 0))))
    depths = max(by_scene.values(), key=len) if by_scene else []
    if len(depths) >= UTURN_MIN_PROPOSALS:
        slope = _slope(depths)
        best = max(depths)
        if slope < 0 and best > 0 and depths[-1] < UTURN_DEPTH_FRACTION * best:
            fire("K3_goal_uturn", "KILL",
                 f"the goal supply is turning round: scale-corrected depth "
                 f"slope {slope:.3f} "
                 f"over {len(depths)} proposals, now {depths[-1]:.1f} "
                 f"against a best of {best:.1f}",
                 slope=round(slope, 4), last=depths[-1], best=best,
                 n=len(depths))

    # K4 THE ARRIVAL FARM ----------------------------------------------
    reached = int(last.get("goals_reached", 0))
    played_episodes = max(1, int(last.get("episodes", 0)))
    if played_episodes >= 20 and reached / played_episodes > ARRIVALS_PER_EPISODE:
        fire("K4_arrival_farm", "KILL",
             f"{reached} goal arrivals over {played_episodes} episodes "
             f"({reached / played_episodes:.1f} each); a goal must be "
             "something still to DO",
             reached=reached, episodes=played_episodes)

    # K5 THE QRL DUAL RUNAWAY -------------------------------------------
    tail = [r for r in progress[-LAMBDA_ROWS:] if "reach_lambda" in r]
    if len(tail) == LAMBDA_ROWS:
        pinned = all(float(r["reach_lambda"]) >= LAMBDA_CEILING for r in tail)
        spreads = [float(r.get("reach_spread", 0.0)) for r in tail]
        if pinned and _slope(spreads) < 0:
            fire("K5_reach_runaway", "KILL",
                 "the reachability dual is pinned at its ceiling while the "
                 "spread falls; the metric is shrinking, not learning",
                 lambdas=[float(r["reach_lambda"]) for r in tail],
                 spreads=spreads)

    # W1 OBJECTIVE LIVENESS ---------------------------------------------
    refresh = int(config.get("goal_refresh_ticks", 2000) or 2000)
    tick = int(last.get("tick", 0))
    if frontier:
        since = tick - int(frontier[-1].get("tick", 0))
        if since > LIVENESS_MULTIPLE * refresh:
            fire("W1_no_objectives", "WARN",
                 f"no goal proposal has landed for {since} vec-steps "
                 f"({since / max(1, refresh):.1f} refresh intervals)",
                 since=since, refresh=refresh)
    elif tick > LIVENESS_MULTIPLE * refresh:
        fire("W1_no_objectives", "WARN",
             f"no goal proposal has EVER landed in {tick} vec-steps",
             tick=tick)

    # W2 the goal loop is running but nothing is ever reached ------------
    goals_set = int(last.get("goals_set", 0))
    if goals_set >= 50 and reached == 0:
        fire("W2_no_arrivals", "WARN",
             f"{goals_set} goals set and none ever reached; the goals may "
             "be unreachable rather than merely hard",
             goals_set=goals_set)

    # W3 coverage has stopped moving ------------------------------------
    window = [r for r in progress
              if float(last.get("wall_s", 0)) - float(r.get("wall_s", 0))
              <= CELLS_FLAT_SECONDS]
    if len(window) >= 3 and float(last.get("wall_s", 0)) > CELLS_FLAT_SECONDS:
        cells = [int(r.get("novelty_cells", 0)) for r in window]
        if cells[-1] == cells[0]:
            fire("W3_coverage_flat", "WARN",
                 f"no new novelty cell in {CELLS_FLAT_SECONDS / 60:.0f} min "
                 f"({cells[-1]} cells)", cells=cells[-1])

    # W5 THE RETURN FARM. Mean return climbing while coverage does not is
    # the shape of every dense signal this program has had satisfied by
    # the cheapest available means -- portal-1 went 2.9 -> 26.6 over FIVE
    # HOURS while its distance to the objective did not move at all. It
    # therefore needs a far longer look-back than the coverage check
    # above: a 30-minute window cannot see a climb that slow.
    farm_window = [r for r in progress
                   if float(last.get("wall_s", 0)) - float(r.get("wall_s", 0))
                   <= RETURN_FARM_SECONDS]
    if len(farm_window) >= 4 and float(last.get("wall_s", 0)) \
            > RETURN_FARM_SECONDS:
        cells = [int(r.get("novelty_cells", 0)) for r in farm_window]
        returns = [r.get("mean_return") for r in farm_window
                   if r.get("mean_return") is not None]
        if len(returns) >= 4 and cells[0] > 0:
            grew = (cells[-1] - cells[0]) / max(1, cells[0])
            first, latest = float(returns[0]), float(returns[-1])
            if (latest > RETURN_FARM_RATIO * abs(first) and latest > 0
                    and grew < CELLS_MOVED_FRACTION):
                fire("W5_return_farm", "WARN",
                     f"mean return {first:.1f} -> {latest:.1f} while coverage "
                     f"moved {grew * 100:.1f}%; something cheap is being "
                     "farmed", first=first, latest=latest,
                     cells_growth=round(grew, 4))

    # W4 SCENE REGRESSION -----------------------------------------------
    counts = last.get("scene_counts") or {}
    if counts and played_episodes >= 20:
        # The scene the run's start states are IN is the one with the most
        # entries; every other already-known scene gaining entries fast is
        # the agent leaving. No game knowledge: it is read off the run's
        # own counters.
        ordered = sorted(counts.items(), key=lambda kv: -kv[1])
        home, _home_count = ordered[0]
        leaving = sum(count for scene, count in ordered[1:])
        rate = leaving / played_episodes
        # Episode STARTS in another scene are entries too: a run with a
        # seeded ring and `spawn_start_fraction` at the boot anchor
        # produces them by design, and on the first long arm that alone
        # was 32 entries over 76 episodes. Subtract what the schedule
        # explains before calling the rest a regression.
        expected = float(config.get("spawn_start_fraction", 0.0) or 0.0)
        if rate - expected > REGRESSION_PER_EPISODE:
            fire("W4_scene_regression", "WARN",
                 f"{leaving} entries into scenes other than {home} over "
                 f"{played_episodes} episodes ({rate:.2f} each, "
                 f"{expected:.2f} explained by episode starts); the agent "
                 "is leaving the scene it is being practised in",
                 home=home, leaving=leaving, rate=round(rate, 3),
                 expected=expected, counts=counts)

    return fired


def main(argv: list[str]) -> int:
    if "--run" not in argv:
        print(__doc__)
        return 2
    run_dir = Path(argv[argv.index("--run") + 1])
    halt = "--halt" in argv
    state_path = run_dir / "tripwires.json"
    state = (json.loads(state_path.read_text(encoding="ascii"))
             if state_path.exists() else {"fired": []})
    seen = set(state.get("fired", []))
    fired = check(run_dir)
    fresh = [row for row in fired if row["key"] not in seen]
    for row in fresh:
        print(f"[{row['level']}] {row['key']}: {row['message']}", flush=True)
        seen.add(row["key"])
    if fresh:
        state["fired"] = sorted(seen)
        state.setdefault("rows", []).extend(
            {**row, "at": time.strftime("%Y-%m-%dT%H:%M:%S")} for row in fresh)
        state_path.write_text(json.dumps(state, indent=1), encoding="ascii")
    if halt and any(row["level"] == "KILL" for row in fresh):
        STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
        STOP_FILE.write_text(
            "halted by rl/tripwire.py: "
            + "; ".join(row["key"] for row in fresh if row["level"] == "KILL")
            + "\n", encoding="ascii")
        print(f"[HALT] wrote {STOP_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
