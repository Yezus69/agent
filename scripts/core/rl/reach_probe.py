"""The OFFLINE KILL-PROBE for the learned reachability metric (rl.reach).

  .venv/Scripts/python.exe scripts/core/rl/reach_probe.py \
      --corpus runs/phase2/campaign --corpus runs/core/c1 \
      --goal-portals runs/v3/portals/portals.json --goal-scene 16,1 \
      --out runs/v3/reach/probe

WHY THIS RUNS BEFORE ANY LIVE SPEND. The metric is the load-bearing part
of the goal-conditioned design: it is the dense progress signal toward
ANY goal, and if it is Euclidean distance in disguise it buys nothing
over the portal potential that is already built and already ceilinged.
Every criterion below was written down BEFORE the numbers came back, and
each says what result would KILL the mechanism. Offline metrics do not
predict live behaviour (measured six times in this program), so passing
here is not a promotion -- it is only permission to spend a night.

THE CRITERIA, pre-registered:

  C1 SANITY. d(s,s) = 0 exactly (architectural), the mean distance over
     real one-decision transitions lands near 1, the metric is not
     collapsed to a constant, and its asymmetry is non-trivial.
     KILL: mean local distance outside [0.3, 3.0], or spread/local < 3.

  C2 TRANSIT TIME (PRIMARY). On HELD-OUT trajectories, for every decision
     before a trajectory first arrives within `--arrive-radius` of the
     goal, the truth is "decisions remaining until arrival". Spearman
     correlation of the predicted distance against that.
     PASS >= 0.50.  KILL < 0.30.

  C3 IT MUST BEAT EUCLIDEAN on C2 -- Euclidean distance to the same goal
     IS the portal potential, so anything at or below it is a rebuild of
     what already exists.
     PASS: learned >= euclid + 0.05.  KILL: learned <= euclid.

  C4 THE MOAT TEST, EUCLIDEAN-MATCHED. States below the goal plane (the
     water) versus states level with it (the ground and steps), sampled
     to have the SAME distribution of Euclidean distance to the goal.
     The learned metric must call the water substantially farther.
     PASS: ratio >= 1.5 with permutation p < 0.01.  KILL: ratio <= 1.1.
     This is the criterion Euclidean distance cannot pass by
     construction: after matching, its own ratio is 1.0.

  C5 MONOTONICITY along held-out approaches: the fraction of moving
     decisions that reduce the predicted distance, against the same
     fraction for Euclidean (0.599 on this corpus, findings.md).
     PASS: learned >= euclid.

  C6 COLD START. Retrain on a small random share of the data and report
     C2/C3/C4 again. On a fresh game there is no corpus, so a metric that
     only works at 4 million rows is a metric that cannot start.
     PASS: C3 and C4 still hold in SIGN at the small share.

Nothing in rl/reach.py knows what a game is. The two places game
knowledge enters THIS FILE are both command-line arguments: which corpus
directories to read, and which state channel separates "below the goal"
from "level with it" for C4. Neither is code.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.adapter import load_adapter  # noqa: E402
from rl.reach import (  # noqa: E402
    ReachMetric, ReachSpec, TransitionStore, euclidean_baseline)
from rl.reward import distance  # noqa: E402
from rl.seed_portals import jsonl_streams, npz_states  # noqa: E402


def log(message: str) -> None:
    print(f"[reach-probe {time.strftime('%H:%M:%S')}] {message}", flush=True)


def spearman(a, b) -> float:
    """Rank correlation without a scipy dependency."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else 0.0


# --------------------------------------------------------------------------
# corpus -> contiguous trajectories
# --------------------------------------------------------------------------
class Trajectory:
    """One contiguous run of in-world decisions from one logged stream."""

    __slots__ = ("position", "scene", "source")

    def __init__(self, position, scene, source: str) -> None:
        self.position = np.asarray(position, dtype=np.float32)
        self.scene = list(scene)
        self.source = source

    def __len__(self) -> int:
        return int(self.position.shape[0])


def segment_stream(states, source: str, max_step: float) -> tuple:
    """Split one stream of GameStates into contiguous runs + scene edges.

    Returns (trajectories, edges) where an edge is a
    (trajectory_index, row, trajectory_index, row) quadruple naming two
    states that really are one decision apart despite sitting in
    different runs. A scene change is exactly that: the game reports a
    reset position on the decision the old scene tears down, so the
    honest edge runs from the last continuous sample before the change
    to the first sample after it.
    """

    trajectories: list[Trajectory] = []
    edges: list[tuple] = []
    current_positions: list = []
    current_scene: tuple | None = None
    previous_position: np.ndarray | None = None

    def flush() -> int | None:
        nonlocal current_positions, current_scene
        index = None
        if len(current_positions) >= 2 and current_scene is not None:
            trajectories.append(Trajectory(
                np.array(current_positions, dtype=np.float32),
                current_scene, source))
            index = len(trajectories) - 1
        current_positions = []
        return index

    for state in states:
        if not (state.valid and state.in_world):
            previous_position = None
            flush()
            current_scene = None
            continue
        position = np.array(state.position, dtype=np.float32)
        scene = tuple(int(v) for v in state.scene)
        if current_scene is None:
            current_scene = scene
            current_positions = [position]
            previous_position = position
            continue
        if scene != current_scene:
            # A REAL transition across a scene boundary. Close the run,
            # remember where it ended, and open a new one; the edge is
            # added once both runs exist.
            tail_index = flush()
            tail_row = None if tail_index is None \
                else len(trajectories[tail_index]) - 1
            current_scene = scene
            current_positions = [position]
            previous_position = position
            if tail_index is not None:
                edges.append((tail_index, tail_row, None, 0))
            continue
        if previous_position is not None and float(np.linalg.norm(
                position - previous_position)) > max_step:
            # A discontinuity inside one scene: a warp, a load, a gap in
            # the log. Not a step a body could take, so not an edge.
            flush()
            current_positions = [position]
            previous_position = position
            continue
        current_positions.append(position)
        previous_position = position
    flush()

    # Resolve the deferred "next run" endpoint of each scene edge.
    resolved = []
    for tail_index, tail_row, _pending, head_row in edges:
        head_index = tail_index + 1
        if head_index < len(trajectories):
            resolved.append((tail_index, tail_row, head_index, head_row))
    return trajectories, resolved


def read_corpus(paths, adapter, max_step: float, limit: int = 0) -> tuple:
    """Every log under `paths` -> trajectories + scene edges."""

    files: list[Path] = []
    for entry in paths:
        root = Path(entry)
        if root.is_file():
            files.append(root)
            continue
        for pattern in ("*.npz", "*.jsonl"):
            files.extend(sorted(root.glob(pattern)))
    if limit:
        files = files[:limit]
    trajectories: list[Trajectory] = []
    edges: list[tuple] = []
    for path in files:
        try:
            if path.suffix == ".jsonl":
                streams = jsonl_streams(path, adapter)
            else:
                streams = [(0, npz_states(path, adapter))]
        except Exception as error:                          # noqa: BLE001
            log(f"  skipped {path.name}: {type(error).__name__}: {error}")
            continue
        for slot, states in streams:
            if not states:
                continue
            base = len(trajectories)
            runs, run_edges = segment_stream(
                states, f"{path.parent.name}/{path.name}#s{slot}", max_step)
            trajectories.extend(runs)
            edges.extend([(base + a, ar, base + b, br)
                          for a, ar, b, br in run_edges])
    return trajectories, edges, files


def build_store(trajectories, edges, metric: ReachMetric) -> TransitionStore:
    """Load trajectories into a store, registering scenes as they appear."""

    for trajectory in trajectories:
        metric.scenes.add(trajectory.scene)
    store = TransitionStore(channels=int(metric.spec.channels))
    bases = []
    for trajectory in trajectories:
        scene_id = metric.scenes.lookup(trajectory.scene)
        bases.append(store.add_segment(
            trajectory.position,
            np.full(len(trajectory), scene_id, dtype=np.int64)))
    for tail, tail_row, head, head_row in edges:
        if tail < len(bases) and head < len(bases):
            store.add_edge(bases[tail] + tail_row, bases[head] + head_row)
    return store


# --------------------------------------------------------------------------
# the criteria
# --------------------------------------------------------------------------
def arrival_truth(trajectories, goal_position, goal_scene, radius: float,
                  max_lead: int) -> dict:
    """EVERY held-out state in the goal's scene, with what happened next.

    `remaining[i]` is the decisions from that state until its trajectory
    first came within `radius` of the goal, or NaN if it never did inside
    `max_lead`. Keeping the NEVER-ARRIVED states is the point: "how often
    does a state like this lead to the goal at all" is a ground truth
    that needs no successful transit, and the water is exactly where
    transits are scarce.
    """

    positions, remaining, run_id = [], [], []
    for index, trajectory in enumerate(trajectories):
        if tuple(trajectory.scene) != tuple(goal_scene):
            continue
        gaps = np.linalg.norm(trajectory.position - goal_position, axis=1)
        inside = gaps <= radius
        # Walking backwards, the next arrival index at or after each step.
        next_arrival = np.full(len(trajectory), -1, dtype=np.int64)
        seen = -1
        for step in range(len(trajectory) - 1, -1, -1):
            if inside[step]:
                seen = step
            next_arrival[step] = seen
        for step in range(len(trajectory)):
            if inside[step]:
                continue
            target = int(next_arrival[step])
            gap = (target - step) if target >= 0 else -1
            positions.append(trajectory.position[step])
            remaining.append(float(gap) if 0 < gap <= max_lead else np.nan)
            run_id.append(index)
    if not positions:
        return {"n": 0, "positions": np.zeros((0, 3)),
                "remaining": np.zeros(0), "run": np.zeros(0, dtype=np.int64)}
    return {"n": len(positions),
            "positions": np.array(positions, dtype=np.float64),
            "remaining": np.array(remaining, dtype=np.float64),
            "run": np.array(run_id, dtype=np.int64)}


def nearest_matched(below_gaps, level_gaps, rng, tolerance: float = 150.0,
                    cap: int = 6000) -> tuple:
    """Pair each `below` state with a `level` state at the same gap.

    Histogram matching silently returns nothing when the two groups'
    ranges barely overlap; this pairs greedily within a tolerance instead,
    so a failure to match is a real absence of comparable states rather
    than a binning artefact.
    """

    if below_gaps.size == 0 or level_gaps.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    order = np.argsort(level_gaps)
    sorted_level = level_gaps[order]
    pick_below = (rng.permutation(below_gaps.size)[:cap]
                  if below_gaps.size > cap else rng.permutation(
                      below_gaps.size))
    keep_below, keep_level = [], []
    for index in pick_below:
        slot = int(np.searchsorted(sorted_level, below_gaps[index]))
        for candidate in (slot, slot - 1):
            if 0 <= candidate < sorted_level.size and abs(
                    sorted_level[candidate] - below_gaps[index]) <= tolerance:
                keep_below.append(int(index))
                keep_level.append(int(order[candidate]))
                break
    return np.array(keep_below, dtype=int), np.array(keep_level, dtype=int)


def arrival_pairs(trajectories, goal_position, goal_scene, radius: float,
                  max_lead: int, rng, cap: int = 40_000) -> dict:
    """Decisions before a trajectory first arrives near the goal.

    This is what the reward actually needs to be right about: not "how
    long did this wander take" but "how many decisions until I get
    there". Trajectories that never arrive contribute nothing, which is
    the honest thing -- their true remaining distance is unknown.
    """

    positions, remaining = [], []
    arrivals = 0
    for trajectory in trajectories:
        if tuple(trajectory.scene) != tuple(goal_scene):
            continue
        gaps = np.linalg.norm(trajectory.position - goal_position, axis=1)
        near = np.flatnonzero(gaps <= radius)
        if near.size == 0:
            continue
        arrivals += 1
        first = int(near[0])
        low = max(0, first - int(max_lead))
        for index in range(low, first):
            positions.append(trajectory.position[index])
            remaining.append(first - index)
    if not positions:
        return {"n": 0, "arrivals": 0}
    positions = np.array(positions, dtype=np.float64)
    remaining = np.array(remaining, dtype=np.float64)
    if positions.shape[0] > cap:
        pick = rng.choice(positions.shape[0], size=cap, replace=False)
        positions, remaining = positions[pick], remaining[pick]
    return {"n": int(positions.shape[0]), "arrivals": arrivals,
            "positions": positions, "remaining": remaining}


def matched_sample(below_gaps, level_gaps, rng, bins: int = 20) -> tuple:
    """Indices that give the two groups the SAME Euclidean-gap histogram.

    Without this the moat test is trivially confounded: if the water
    states happen to sit farther out, ANY distance-like function calls
    them farther. After matching, Euclidean distance's own ratio is 1.0
    by construction, so the criterion can only be passed by a metric that
    knows something Euclidean does not.
    """

    if below_gaps.size == 0 or level_gaps.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    low = float(max(below_gaps.min(), level_gaps.min()))
    high = float(min(below_gaps.max(), level_gaps.max()))
    if not (high > low):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    edges = np.linspace(low, high, bins + 1)
    below_bin = np.digitize(below_gaps, edges)
    level_bin = np.digitize(level_gaps, edges)
    keep_below, keep_level = [], []
    for b in range(1, bins + 1):
        a = np.flatnonzero(below_bin == b)
        c = np.flatnonzero(level_bin == b)
        take = min(a.size, c.size)
        if take == 0:
            continue
        keep_below.append(rng.choice(a, size=take, replace=False))
        keep_level.append(rng.choice(c, size=take, replace=False))
    if not keep_below:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return np.concatenate(keep_below), np.concatenate(keep_level)


def permutation_p(a, b, rng, rounds: int = 2000) -> float:
    """Two-sided permutation test on the difference of means."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    observed = abs(float(a.mean() - b.mean()))
    pooled = np.concatenate([a, b])
    hits = 0
    for _ in range(rounds):
        rng.shuffle(pooled)
        split = abs(float(pooled[:a.size].mean() - pooled[a.size:].mean()))
        hits += int(split >= observed)
    return (hits + 1) / (rounds + 1)


def evaluate(metric: ReachMetric, trajectories, goal_position, goal_scene,
             args, rng) -> dict:
    goal_id = metric.scenes.lookup(goal_scene)
    goal_position = np.asarray(goal_position, dtype=np.float64)
    report: dict = {}

    def learned(points):
        return metric.distance(points, np.full(len(points), goal_id),
                               [goal_position], [goal_id])

    # -- C1 sanity ------------------------------------------------------
    sample = np.concatenate([t.position for t in trajectories[:200]], axis=0)
    if sample.shape[0] > 4000:
        sample = sample[rng.choice(sample.shape[0], 4000, replace=False)]
    scene_ids = np.full(sample.shape[0], goal_id)
    self_distance = metric.distance(sample, scene_ids, sample, scene_ids)
    forward = metric.distance(sample[:-1], scene_ids[:-1],
                              sample[1:], scene_ids[1:])
    backward = metric.distance(sample[1:], scene_ids[1:],
                               sample[:-1], scene_ids[:-1])
    local_pairs = []
    for trajectory in trajectories[:400]:
        if len(trajectory) < 2:
            continue
        ids = np.full(len(trajectory) - 1,
                      metric.scenes.lookup(trajectory.scene))
        local_pairs.append(metric.distance(
            trajectory.position[:-1], ids, trajectory.position[1:], ids))
    local = np.concatenate(local_pairs) if local_pairs else np.zeros(1)
    spread = learned(sample)
    report["c1_sanity"] = {
        "self_distance_max": float(np.abs(self_distance).max()),
        "local_mean": float(local.mean()),
        "local_p90": float(np.quantile(local, 0.9)),
        "random_pair_mean": float(spread.mean()),
        "spread_over_local": float(spread.mean() / max(local.mean(), 1e-6)),
        "asymmetry_mean_abs": float(np.abs(forward - backward).mean()),
        "constant_collapse_sd": float(spread.std()),
    }

    # -- C2 / C3 transit time -------------------------------------------
    truth = arrival_pairs(trajectories, goal_position, goal_scene,
                          float(args.arrive_radius), int(args.max_lead), rng)
    if truth["n"] >= 100:
        predicted = learned(truth["positions"])
        euclid = euclidean_baseline(truth["positions"], [goal_position])
        report["c2_transit"] = {
            "n": truth["n"], "arriving_trajectories": truth["arrivals"],
            "spearman_learned": spearman(predicted, truth["remaining"]),
            "spearman_euclid": spearman(euclid, truth["remaining"]),
            "mean_remaining": float(truth["remaining"].mean()),
            "mean_predicted": float(predicted.mean()),
            "calibration_slope": float(
                np.polyfit(truth["remaining"], predicted, 1)[0]),
        }
        report["c3_beats_euclid"] = {
            "learned": report["c2_transit"]["spearman_learned"],
            "euclid": report["c2_transit"]["spearman_euclid"],
            "margin": (report["c2_transit"]["spearman_learned"]
                       - report["c2_transit"]["spearman_euclid"]),
        }
    else:
        report["c2_transit"] = {"n": truth["n"], "note": "too few arrivals"}
        report["c3_beats_euclid"] = {"note": "not evaluable"}

    # -- C4 the moat test -------------------------------------------------
    channel = int(args.split_channel)
    below_cut = float(args.split_below)
    level_band = float(args.split_level_band)
    points = np.concatenate(
        [t.position for t in trajectories
         if tuple(t.scene) == tuple(goal_scene)], axis=0) \
        if any(tuple(t.scene) == tuple(goal_scene) for t in trajectories) \
        else np.zeros((0, len(goal_position)))
    if points.shape[0] > 0:
        offset = points[:, channel] - goal_position[channel]
        gaps = np.linalg.norm(points - goal_position, axis=1)
        inside = gaps <= float(args.moat_max_gap)
        below = np.flatnonzero(inside & (offset <= below_cut))
        level = np.flatnonzero(inside & (np.abs(offset) <= level_band))
        keep_below, keep_level = matched_sample(gaps[below], gaps[level], rng)
        if keep_below.size >= 50:
            below_points = points[below][keep_below]
            level_points = points[level][keep_level]
            below_d = learned(below_points)
            level_d = learned(level_points)
            report["c4_moat"] = {
                "n_below": int(below_points.shape[0]),
                "n_level": int(level_points.shape[0]),
                "euclid_below_mean": float(
                    euclidean_baseline(below_points, [goal_position]).mean()),
                "euclid_level_mean": float(
                    euclidean_baseline(level_points, [goal_position]).mean()),
                "learned_below_mean": float(below_d.mean()),
                "learned_level_mean": float(level_d.mean()),
                "ratio": float(below_d.mean() / max(level_d.mean(), 1e-6)),
                "permutation_p": permutation_p(below_d, level_d, rng),
                "below_median_offset": float(
                    np.median(points[below][keep_below][:, channel]
                              - goal_position[channel])),
            }
        else:
            report["c4_moat"] = {
                "note": "not enough matched states",
                "n_below_raw": int(below.size), "n_level_raw": int(level.size)}
    else:
        report["c4_moat"] = {"note": "no held-out states in the goal scene"}

    # -- C5 monotonicity ---------------------------------------------------
    learned_down, euclid_down, moved = 0, 0, 0
    for trajectory in trajectories:
        if tuple(trajectory.scene) != tuple(goal_scene) or len(trajectory) < 3:
            continue
        gaps = np.linalg.norm(trajectory.position - goal_position, axis=1)
        if gaps.min() > float(args.arrive_radius):
            continue
        first = int(np.argmax(gaps <= float(args.arrive_radius)))
        if first < 2:
            continue
        walk = trajectory.position[:first + 1]
        ids = np.full(walk.shape[0], goal_id)
        predicted = metric.distance(walk, ids, [goal_position], [goal_id])
        euclid = np.linalg.norm(walk - goal_position, axis=1)
        step = np.linalg.norm(np.diff(walk, axis=0), axis=1)
        active = step > 1.0
        moved += int(active.sum())
        learned_down += int((np.diff(predicted)[active] < 0).sum())
        euclid_down += int((np.diff(euclid)[active] < 0).sum())
    report["c5_monotone"] = {
        "moving_decisions": moved,
        "learned_fraction": (learned_down / moved) if moved else None,
        "euclid_fraction": (euclid_down / moved) if moved else None,
    }

    # -- C6 THE MOAT, AGAINST GROUND TRUTH ---------------------------------
    # C4 only shows that the metric DISAGREES with Euclidean distance. This
    # asks the data who is right: among held-out states whose true
    # decisions-to-arrival are known, matched again on Euclidean distance,
    # how long did the water states ACTUALLY take?
    truth = arrival_truth(trajectories, goal_position, goal_scene,
                          float(args.arrive_radius), int(args.max_lead))
    if truth["n"] >= 200:
        offset = truth["positions"][:, channel] - goal_position[channel]
        gaps = np.linalg.norm(truth["positions"] - goal_position, axis=1)
        # NEAR THE GOAL ONLY, exactly as C4 does. Far out, "below the goal
        # plane" just means "on the ordinary ground the agent spawns on",
        # and the comparison stops being about the water at all: a first
        # pass without this restriction matched states 7700 units away
        # whose median height was the spawn's, and measured the wrong
        # thing entirely.
        inside = gaps <= float(args.moat_max_gap)
        below = np.flatnonzero(inside & (offset <= below_cut))
        level = np.flatnonzero(inside & (np.abs(offset) <= level_band))
        keep_below, keep_level = nearest_matched(gaps[below], gaps[level], rng)
        row = {"n_below_raw": int(below.size), "n_level_raw": int(level.size),
               "n_matched": int(keep_below.size)}
        if keep_below.size >= 30:
            below_index = below[keep_below]
            level_index = level[keep_level]
            below_points = truth["positions"][below_index]
            level_points = truth["positions"][level_index]
            below_true = truth["remaining"][below_index]
            level_true = truth["remaining"][level_index]
            below_arrives = np.isfinite(below_true)
            level_arrives = np.isfinite(level_true)
            row.update({
                "euclid_below_mean": float(euclidean_baseline(
                    below_points, [goal_position]).mean()),
                "euclid_level_mean": float(euclidean_baseline(
                    level_points, [goal_position]).mean()),
                "median_offset_below": float(np.median(
                    below_points[:, channel] - goal_position[channel])),
                "median_offset_level": float(np.median(
                    level_points[:, channel] - goal_position[channel])),
                # GROUND TRUTH 1: does a state like this reach the goal AT
                # ALL? No successful transit is needed to answer it, which
                # matters because the water is where transits are scarce.
                "TRUE_arrival_rate_below": float(below_arrives.mean()),
                "TRUE_arrival_rate_level": float(level_arrives.mean()),
                "TRUE_arrival_odds_ratio": float(
                    (level_arrives.mean() + 1e-6)
                    / (below_arrives.mean() + 1e-6)),
                "runs_below": int(len(set(
                    truth["run"][below_index].tolist()))),
                "runs_level": int(len(set(
                    truth["run"][level_index].tolist()))),
                # GROUND TRUTH 2: when they do arrive, how long did it take?
                "TRUE_below_decisions": (
                    float(below_true[below_arrives].mean())
                    if below_arrives.any() else None),
                "TRUE_level_decisions": (
                    float(level_true[level_arrives].mean())
                    if level_arrives.any() else None),
                "learned_below_mean": float(learned(below_points).mean()),
                "learned_level_mean": float(learned(level_points).mean()),
                "learned_ratio": float(learned(below_points).mean()
                                       / max(learned(level_points).mean(),
                                             1e-6)),
                "permutation_p_arrival": permutation_p(
                    below_arrives.astype(float), level_arrives.astype(float),
                    rng),
            })
            if below_arrives.any() and level_arrives.any():
                row["TRUE_ratio"] = float(
                    below_true[below_arrives].mean()
                    / max(level_true[level_arrives].mean(), 1e-6))
        report["c6_moat_ground_truth"] = row
    else:
        report["c6_moat_ground_truth"] = {"note": "too few states"}

    # -- C7 TRANSIT TIME WHERE EUCLIDEAN IS WRONG ---------------------------
    # C3 compares the two over ALL states before an arrival, and nearly all
    # of those sit on the open lawn where the straight line to the door is
    # walkable (measured: the nearest ever-occupied position to that line is
    # 167 units away on average). Euclidean distance is very nearly the
    # truth there, so C3 is a comparison on the population where the thing
    # being tested cannot show up. This restricts it to states below the
    # goal plane, and reports how many distinct RUNS the comparison rests
    # on -- inside one trajectory both distances fall monotonically with
    # time, so a subgroup drawn from few runs gives identical rankings and
    # says nothing at all.
    if truth["n"] >= 200:
        offset = truth["positions"][:, channel] - goal_position[channel]
        gaps = np.linalg.norm(truth["positions"] - goal_position, axis=1)
        finite = np.isfinite(truth["remaining"]) & (
            gaps <= float(args.moat_max_gap))
        hard = np.flatnonzero((offset <= below_cut) & finite)
        easy = np.flatnonzero((np.abs(offset) <= level_band) & finite)
        row = {"n_hard": int(hard.size), "n_easy": int(easy.size)}
        for name, index in (("hard_below_plane", hard), ("easy_level", easy)):
            if index.size < 50:
                continue
            points = truth["positions"][index]
            actual = truth["remaining"][index]
            row[name] = {
                "n": int(index.size),
                "runs": int(len(set(truth["run"][index].tolist()))),
                "spearman_learned": spearman(learned(points), actual),
                "spearman_euclid": spearman(
                    euclidean_baseline(points, [goal_position]), actual),
                "mean_true_decisions": float(actual.mean()),
            }
            row[name]["margin"] = (row[name]["spearman_learned"]
                                   - row[name]["spearman_euclid"])
        report["c7_transit_where_euclid_is_wrong"] = row
    else:
        report["c7_transit_where_euclid_is_wrong"] = {"note": "too few"}
    return report


def verdict(report: dict) -> dict:
    """Apply the pre-registered thresholds. No number is chosen here."""

    out = {}
    sanity = report.get("c1_sanity", {})
    local = sanity.get("local_mean")
    out["C1"] = ("PASS" if (local is not None and 0.3 <= local <= 3.0
                            and sanity.get("spread_over_local", 0) >= 3.0)
                 else "KILL")
    transit = report.get("c2_transit", {})
    learned = transit.get("spearman_learned")
    if learned is None:
        out["C2"] = "NOT EVALUABLE"
    elif learned >= 0.50:
        out["C2"] = "PASS"
    elif learned >= 0.30:
        out["C2"] = "WEAK"
    else:
        out["C2"] = "KILL"
    beats = report.get("c3_beats_euclid", {})
    margin = beats.get("margin")
    if margin is None:
        out["C3"] = "NOT EVALUABLE"
    elif margin >= 0.05:
        out["C3"] = "PASS"
    elif margin > 0.0:
        out["C3"] = "WEAK"
    else:
        out["C3"] = "KILL"
    moat = report.get("c4_moat", {})
    ratio = moat.get("ratio")
    if ratio is None:
        out["C4"] = "NOT EVALUABLE"
    elif ratio >= 1.5 and moat.get("permutation_p", 1.0) < 0.01:
        out["C4"] = "PASS"
    elif ratio > 1.1:
        out["C4"] = "WEAK"
    else:
        out["C4"] = "KILL"
    monotone = report.get("c5_monotone", {})
    if monotone.get("learned_fraction") is None:
        out["C5"] = "NOT EVALUABLE"
    else:
        out["C5"] = ("PASS" if monotone["learned_fraction"]
                     >= monotone["euclid_fraction"] else "FAIL")
    ground = report.get("c6_moat_ground_truth", {})
    odds = ground.get("TRUE_arrival_odds_ratio")
    learned_ratio = ground.get("learned_ratio")
    if odds is None:
        out["C6"] = "NOT EVALUABLE"
    elif odds > 1.5 and (learned_ratio or 0.0) > 1.1 \
            and ground.get("permutation_p_arrival", 1.0) < 0.01:
        out["C6"] = "PASS"
    elif odds <= 1.1:
        # The data says a state below the goal plane is NOT actually worse
        # off at matched Euclidean distance. Then C4 was the metric
        # inventing a difference, and the mechanism is in trouble.
        out["C6"] = "KILL"
    else:
        out["C6"] = "FAIL"
    hard = report.get("c7_transit_where_euclid_is_wrong", {}) \
        .get("hard_below_plane", {})
    if not hard:
        out["C7"] = "NOT EVALUABLE"
    elif hard.get("margin", -1.0) >= 0.05:
        out["C7"] = "PASS"
    elif hard.get("margin", -1.0) > 0.0:
        out["C7"] = "WEAK"
    else:
        out["C7"] = "FAIL"
    return out


# --------------------------------------------------------------------------
def train(metric: ReachMetric, store: TransitionStore, steps: int,
          batch: int, rng, tag: str = "") -> list:
    history = []
    started = time.time()
    for step in range(int(steps)):
        row = metric.train_step(store, int(batch), rng)
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            history.append({"step": step, **row})
            log(f"  {tag}step {step:6d} spread={row['reach_spread']:8.2f} "
                f"local={row['reach_local']:.3f} "
                f"viol={row['reach_violation']:.4f} "
                f"lambda={row['reach_lambda']:.1f}")
    log(f"  {tag}trained {steps} steps in {time.time() - started:.1f}s")
    return history


def goal_from_portals(path: Path, scene) -> tuple:
    """The reference state, read out of the MINED portal memory.

    Not a typed coordinate (rule 3): the portal file is the record of
    where this game's own scene channel was observed to change, mined by
    generic code from logs. The probe needs one well-attested state to
    measure toward, and the most-observed portal out of the scene the
    agent starts in is the honest choice.
    """

    blob = json.loads(Path(path).read_text(encoding="ascii"))
    rows = blob.get("portals", blob if isinstance(blob, list) else [])
    best = None
    for row in rows:
        if tuple(int(v) for v in row["scene"]) != tuple(scene):
            continue
        if best is None or int(row.get("observations", 0)) > \
                int(best.get("observations", 0)):
            best = row
    if best is None:
        raise SystemExit(f"no portal out of scene {scene} in {path}")
    return (tuple(float(v) for v in best["position"]), best)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", action="append", default=[])
    parser.add_argument("--game", default="sm64")
    parser.add_argument("--goal-portals", default="")
    parser.add_argument("--goal-scene", default="16,1")
    parser.add_argument("--out", default="")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--max-step", type=float, default=400.0)
    parser.add_argument("--horizon", type=float, default=1500.0)
    parser.add_argument("--arrive-radius", type=float, default=300.0)
    parser.add_argument("--max-lead", type=int, default=1200)
    parser.add_argument("--moat-max-gap", type=float, default=4000.0)
    parser.add_argument("--split-channel", type=int, default=1)
    parser.add_argument("--split-below", type=float, default=-400.0)
    parser.add_argument("--split-level-band", type=float, default=200.0)
    parser.add_argument("--cold-fraction", type=float, default=0.05)
    parser.add_argument("--cold-steps", type=int, default=6_000)
    parser.add_argument("--file-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260812)
    # Re-score a metric this tool already trained. The corpus split is a
    # pure function of --seed, so the held-out set is the same one.
    parser.add_argument("--load-metric", default="")
    parser.add_argument("--skip-cold", action="store_true")
    args = parser.parse_args(argv)
    if not args.corpus:
        parser.error("at least one --corpus is required")

    rng = np.random.default_rng(args.seed)
    adapter = load_adapter(args.game)
    goal_scene = tuple(int(v) for v in args.goal_scene.split(","))

    log(f"reading corpora: {args.corpus}")
    trajectories, edges, files = read_corpus(
        args.corpus, adapter, float(args.max_step), int(args.file_limit))
    rows = sum(len(t) for t in trajectories)
    log(f"{len(files)} files -> {len(trajectories)} contiguous runs, "
        f"{rows} in-world decisions, {len(edges)} scene edges")
    if not trajectories:
        log("no usable trajectories; nothing to probe")
        return 1

    # HELD-OUT BY RUN, not by row: neighbouring rows of one trajectory are
    # nearly the same state, so a row-wise split would leak the answer.
    order = rng.permutation(len(trajectories))
    cut = int(len(trajectories) * (1.0 - float(args.holdout)))
    train_index = set(int(i) for i in order[:cut])
    train_runs = [t for i, t in enumerate(trajectories) if i in train_index]
    test_runs = [t for i, t in enumerate(trajectories) if i not in train_index]
    train_edges = [e for e in edges
                   if e[0] in train_index and e[2] in train_index]
    log(f"split: {len(train_runs)} train runs "
        f"({sum(len(t) for t in train_runs)} rows), "
        f"{len(test_runs)} held-out runs "
        f"({sum(len(t) for t in test_runs)} rows)")

    if args.goal_portals:
        goal_position, portal_row = goal_from_portals(
            Path(args.goal_portals), goal_scene)
        log(f"goal from portal memory: {portal_row.get('label')} at "
            f"{[round(v, 1) for v in goal_position]} "
            f"(n={portal_row.get('observations')})")
    else:
        parser.error("--goal-portals is required (rule 3: no typed coordinate)")

    channels = len(goal_position)
    spec = ReachSpec(channels=channels, horizon=float(args.horizon),
                     seed=int(args.seed))
    if args.load_metric:
        metric = ReachMetric.load(Path(args.load_metric), device=args.device)
        spec = metric.spec
        log(f"loaded metric from {args.load_metric} "
            f"({metric.train_steps} train steps)")
    else:
        metric = ReachMetric(spec, device=args.device)
    # Register the goal's scene even if no training run visited it.
    metric.scenes.add(goal_scene)
    store = build_store(train_runs, [], metric)
    # Scene edges are indexed against the FULL trajectory list; rebuild
    # them against the training subset.
    position_of = {}
    base = 0
    for original, trajectory in enumerate(trajectories):
        if original in train_index:
            position_of[original] = base
            base += len(trajectory)
    for tail, tail_row, head, head_row in train_edges:
        try:
            store.add_edge(position_of[tail] + tail_row,
                           position_of[head] + head_row)
        except (KeyError, IndexError):
            continue
    metric.fit_inputs(store)
    log(f"store: {len(store)} states, {store.segments} runs, "
        f"{store.edges()[0].size} one-decision edges "
        f"({store.extra_edges} of them scene crossings); "
        f"scenes={[list(s) for s in metric.scenes.order]}")

    history = train(metric, store, int(args.steps), int(args.batch), rng) \
        if int(args.steps) > 0 else []
    report = evaluate(metric, test_runs, goal_position, goal_scene, args, rng)
    marks = verdict(report)

    # -- cold start (criterion C-COLD) --------------------------------------
    cold_report: dict = {}
    cold_marks: dict = {}
    cold_count, cold_runs = 0, []
    if not args.skip_cold:
        log(f"cold start: retraining on {args.cold_fraction:.0%} of the runs")
        cold_count = max(1, int(len(train_runs) * float(args.cold_fraction)))
        cold_pick = rng.choice(len(train_runs), size=cold_count, replace=False)
        cold_runs = [train_runs[int(i)] for i in cold_pick]
        cold_metric = ReachMetric(
            ReachSpec(channels=channels, horizon=float(args.horizon),
                      seed=int(args.seed) + 1), device=args.device)
        cold_metric.scenes.add(goal_scene)
        cold_store = build_store(cold_runs, [], cold_metric)
        cold_metric.fit_inputs(cold_store)
        train(cold_metric, cold_store, int(args.cold_steps), int(args.batch),
              rng, tag="cold ")
        cold_report = evaluate(cold_metric, test_runs, goal_position,
                               goal_scene, args, rng)
        cold_marks = verdict(cold_report)

    summary = {
        "module": "reach_probe",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "game": args.game,
        "corpora": list(args.corpus),
        "files": len(files),
        "trajectories": len(trajectories),
        "rows": rows,
        "scene_edges": len(edges),
        "train_runs": len(train_runs),
        "train_rows": sum(len(t) for t in train_runs),
        "test_runs": len(test_runs),
        "test_rows": sum(len(t) for t in test_runs),
        "goal_position": [float(v) for v in goal_position],
        "goal_scene": [int(v) for v in goal_scene],
        "goal_provenance": portal_row,
        "spec": spec.to_dict(),
        "train_steps": int(args.steps),
        "batch": int(args.batch),
        "metric": metric.report(),
        "history": history,
        "report": report,
        "verdict": marks,
        "cold_start": {
            "fraction": float(args.cold_fraction),
            "runs": cold_count,
            "rows": sum(len(t) for t in cold_runs),
            "steps": int(args.cold_steps),
            "report": cold_report,
            "verdict": cold_marks,
        },
        "thresholds": {
            "C1": "local mean in [0.3, 3.0] and spread/local >= 3",
            "C2": "spearman(d, decisions-to-arrival) >= 0.50; KILL < 0.30",
            "C3": "learned >= euclid + 0.05; KILL if <= euclid",
            "C4": "matched moat/level ratio >= 1.5, p < 0.01; KILL <= 1.1",
            "C5": "learned monotone fraction >= euclid's",
            "C6": "C3 and C4 hold in sign at the small share",
        },
    }

    print(json.dumps({"verdict": marks, "cold_verdict": cold_marks,
                      "report": report, "cold_report": cold_report},
                     indent=1, default=float))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(
            json.dumps(summary, indent=1, default=float), encoding="ascii")
        metric.save(out.with_suffix(".pt"))
        log(f"wrote report -> {out.with_suffix('.json')}")
        log(f"wrote metric -> {out.with_suffix('.pt')}")
    log(f"VERDICT {marks}  COLD {cold_marks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
