"""The PIXELS-SIDE kill-probe for the learned reachability metric (rl.reach).

  .venv/Scripts/python.exe scripts/core/rl/reach_probe_visual.py \
      --corpus runs/phase2/campaign \
      --goal-portals runs/v3/portals/portals.json --goal-scene 16,1 \
      --out runs/v3/reach/visual-probe --device cuda:2

WHY THIS EXISTS, AND WHY IT IS NOT THE SAME PROBE AS reach_probe.py.
The telemetry version of this metric is built and it PASSED its moat
test: held-out states matched to 0.03% on Euclidean distance to the
castle door read 451 decisions in the water against 156 on the steps
(ratio 2.90, p = 0.0005), and the ground truth agreed -- zero of the
3000 water states were ever on a trajectory that reached the door.
That metric eats (x, y, z, scene). Ring 2 permits exactly that FOR
REWARD, in savestate practice, where telemetry exists.

A RING-1 CLAIM RUN HAS NO TELEMETRY ANYWHERE. A goal may be handed to
the policy as an IMAGE -- pixels-derived data is legal -- but the
question "how far am I from this goal" must then be answerable FROM
PIXELS, or the claim-time story is a fixed decision budget per goal and
nothing more. So: does the SAME construction work over frozen visual
features? That is the only question this file answers.

WHAT IS DELIBERATELY WITHHELD FROM THE METRIC HERE. The scene id is
telemetry, so the visual metric NEVER receives it: every state it sees
carries the same scene index (SceneTable.UNKNOWN), and the scene
embedding is therefore a constant vector. If the corpus's scenes are
distinguishable at all, they must be distinguishable in the pixels.
World position is used for THREE things and nothing else -- splitting
the moat groups, MATCHING them, and ground truth -- and never as an
input. Read `visual_inputs_only` in the report: it is the assertion
that the metric's channel count equals the reduced feature width.

THE MOST LIKELY WAY THIS FAILS is written down in findings.md already:
RAW FROZEN-FEATURE DISTANCE IS POSE-DOMINATED, and is never a valid
reward or place signal. Two frames from one spot with the camera swung
round are different vectors. This probe is not raw distance -- a
LEARNED quasimetric on top of features is a different object, and the
local constraint (consecutive decisions are one apart) explicitly tells
it that a camera swing is cheap -- but V5 exists to measure whether it
escaped pose domination or merely inherited it.

THE CRITERIA, pre-registered, thresholds fixed before any number came
back:

  V1 SANITY. d(s,s) = 0 (architectural), mean distance over real
     one-decision HELD-OUT transitions in [0.3, 3.0], and the metric is
     not collapsed (random-pair mean / local mean >= 3).
     KILL outside those.

  V2 THE MOAT, EUCLIDEAN-MATCHED IN WORLD SPACE. Held-out frames near
     the castle (world gap to the door portal <= 4000) split into
     "below the door plane by >= 400 units" (the water) and "within 200
     units of it" (ground and steps), matched so the two groups have
     the SAME world-Euclidean-gap histogram, then scored by the VISUAL
     metric against goal FRAMES (the held-out frames closest to the
     portal).
     PASS: ratio >= 1.5 and permutation p < 0.01.  WEAK: ratio > 1.1.
     KILL otherwise. Euclidean's own ratio after matching is 1.0 by
     construction, so this can only be passed by knowing something
     Euclidean does not.

  V3 GROUND TRUTH on the same matched pairs: the fraction of frames
     whose trajectory LATER came within 300 units of the door. This is
     the number that says whether V2 is RIGHT rather than merely
     different. PASS: level/below odds ratio > 1.5 with p < 0.01 AND
     the learned ratio pointing the same way. KILL if the odds ratio is
     <= 1.1, because then the water is not actually worse off and V2
     invented its difference.

  V4 TRANSIT TIME. Spearman of the predicted VISUAL distance against
     true decisions-to-arrival on held-out trajectories that do arrive,
     against TWO baselines: world Euclidean distance (which the policy
     cannot see at claim time, so it is the ceiling to aim at, not a
     competitor) and RAW DINO cosine / L2 distance to the same goal
     frames -- the refuted thing, which is the real competitor because
     it costs nothing to compute.
     PASS: learned >= 0.50 and >= raw-feature best + 0.05.
     WEAK: >= 0.30.  KILL: < 0.30, or at or below the raw baseline.

  V5 POSE CONTROL. Clusters of held-out frames standing within 100
     units of each other, drawn from different runs or >= 100 decisions
     apart, so the camera really differs. within/across = (mean
     per-cluster SD of the predicted distance) / (SD of the per-cluster
     means). PASS <= 0.5, WEAK <= 1.0, KILL > 1.0: at ratio 1 the
     metric varies as much between two frames of ONE SPOT as it does
     between genuinely different places, which is the definition of
     measuring the camera.

  V6 COLD START. Refit the reduction AND retrain on ~5% of the boots --
     a fresh game has no corpus, and a probe that only works at three
     quarters of a million frames is not a mechanism the agent can
     start with. PASS: V2 ratio >= 1.2 with p < 0.05.

Offline numbers do not predict live behaviour (measured six times in
this program). Passing here is permission to build the claim-time path,
not evidence that it works live.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# torch's DEFAULT device order is FASTEST_FIRST, under which `cuda:2` on
# this box is the 2080 Ti that drives the monitor -- the exact device the
# operator's instruction says never to touch. nvidia-smi numbers by PCI
# bus. Pinning the order makes `--device cuda:N` mean the same GPU the
# operator saw in nvidia-smi. Set before torch is imported or ignored.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.adapter import load_adapter  # noqa: E402
from rl.reach import (  # noqa: E402
    ReachMetric, ReachSpec, TransitionStore, euclidean_baseline)
from rl.reach_probe import (  # noqa: E402
    goal_from_portals, matched_sample, permutation_p, spearman)
from rl.seed_portals import npz_states  # noqa: E402

# The corpus-format fact this file needs and the adapter does not
# declare: which array in a pre-v3 episode log holds the frozen visual
# embedding of that decision's frame. It is a command-line argument, not
# code, for the same reason the corpus directory is one.
DEFAULT_FEATURE_KEY = "feat"


def log(message: str) -> None:
    print(f"[reach-visual {time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------
# corpus -> contiguous runs carrying BOTH the frame feature and the position
# --------------------------------------------------------------------------
class VisualRun:
    """One contiguous run of in-world decisions, with its frames.

    `feature` is the metric's INPUT. `position` is never an input; it is
    here only so the probe can split, match and ground-truth the frames
    the way the telemetry probe does.
    """

    __slots__ = ("position", "feature", "raw", "scene", "source", "boot")

    def __init__(self, position, feature, raw, scene, source, boot) -> None:
        self.position = np.asarray(position, dtype=np.float32)
        self.feature = feature          # [n, D] reduced, filled in later
        self.raw = raw                  # [n, 384] float16 as logged
        self.scene = tuple(int(v) for v in scene)
        self.source = str(source)
        self.boot = int(boot)

    def __len__(self) -> int:
        return int(self.position.shape[0])


def segment_rows(states, max_step: float) -> tuple:
    """Split a stream of GameStates into runs of ROW INDICES + scene edges.

    This mirrors `rl.reach_probe.segment_stream` decision for decision --
    break on not-in-world, break on a position discontinuity greater than
    `max_step`, and break on a scene change WITH the crossing added back
    as an explicit one-decision edge -- and differs from it in one way
    only: it returns row indices, because this probe has to carry a
    second per-row array (the frame feature) through the same split.
    """

    runs: list[list[int]] = []
    edges: list[tuple] = []
    current: list[int] = []
    current_scene: tuple | None = None
    previous_position: np.ndarray | None = None

    def flush() -> int | None:
        nonlocal current
        index = None
        if len(current) >= 2 and current_scene is not None:
            runs.append(list(current))
            index = len(runs) - 1
        current = []
        return index

    for row, state in enumerate(states):
        if not (state.valid and state.in_world):
            previous_position = None
            flush()
            current_scene = None
            continue
        position = np.asarray(state.position, dtype=np.float32)
        scene = tuple(int(v) for v in state.scene)
        if current_scene is None:
            current_scene = scene
            current = [row]
            previous_position = position
            continue
        if scene != current_scene:
            tail_index = flush()
            tail_row = None if tail_index is None else len(runs[tail_index]) - 1
            current_scene = scene
            current = [row]
            previous_position = position
            if tail_index is not None:
                edges.append((tail_index, tail_row, None, 0))
            continue
        if previous_position is not None and float(np.linalg.norm(
                position - previous_position)) > max_step:
            flush()
            current = [row]
            previous_position = position
            continue
        current.append(row)
        previous_position = position
    flush()

    resolved = []
    for tail_index, tail_row, _pending, head_row in edges:
        head_index = tail_index + 1
        if head_index < len(runs):
            resolved.append((tail_index, tail_row, head_index, head_row))
    return [np.asarray(r, dtype=np.int64) for r in runs], resolved


def read_corpus(paths, adapter, feature_key: str, max_step: float,
                limit: int = 0) -> tuple:
    """Every feature-bearing episode log under `paths` -> VisualRuns."""

    files: list[Path] = []
    for entry in paths:
        root = Path(entry)
        if root.is_file():
            files.append(root)
        else:
            files.extend(sorted(root.glob("*.npz")))
    if limit:
        files = files[:limit]
    runs: list[VisualRun] = []
    edges: list[tuple] = []
    kept_files: list[Path] = []
    position_field = adapter.history_fields["position"]
    for path in files:
        try:
            blob = np.load(path, allow_pickle=True)
            if feature_key not in blob.files:
                log(f"  skipped {path.name}: no '{feature_key}' array")
                continue
            feature = blob[feature_key]
            position = blob[position_field]
            states = npz_states(path, adapter)
        except Exception as error:                              # noqa: BLE001
            log(f"  skipped {path.name}: {type(error).__name__}: {error}")
            continue
        if not states or feature.shape[0] != len(states):
            log(f"  skipped {path.name}: feature rows != telemetry rows")
            continue
        boot = len(kept_files)
        kept_files.append(path)
        base = len(runs)
        row_runs, run_edges = segment_rows(states, max_step)
        for rows in row_runs:
            runs.append(VisualRun(
                position[rows], None, np.asarray(feature[rows]),
                states[int(rows[0])].scene,
                f"{path.parent.name}/{path.name}", boot))
        edges.extend([(base + a, ar, base + b, br)
                      for a, ar, b, br in run_edges])
    return runs, edges, kept_files


# --------------------------------------------------------------------------
# 384 frozen dims -> something a quasimetric can be fitted on
# --------------------------------------------------------------------------
class Projector:
    """A linear map fitted on TRAIN boots only. Two kinds, both seeded.

    PCA is the PRIMARY, chosen before any training as the variance-
    maximising linear map into a fixed width. The seeded random
    projection is the control: if the two agree, the result is a
    property of the features, and if only PCA works, the result depends
    on a basis that a cold-start agent would have to fit first.
    """

    __slots__ = ("kind", "dim", "mean", "matrix", "explained")

    def __init__(self, kind: str, dim: int) -> None:
        self.kind = str(kind)
        self.dim = int(dim)
        self.mean = None
        self.matrix = None
        self.explained = None

    def fit(self, features: np.ndarray, seed: int) -> "Projector":
        features = np.asarray(features, dtype=np.float32)
        width = int(features.shape[1])
        if self.kind == "none" or self.dim >= width:
            self.dim = width
            self.mean = np.zeros(width, dtype=np.float32)
            self.matrix = np.eye(width, dtype=np.float32)
            self.explained = 1.0
            return self
        self.mean = features.mean(axis=0).astype(np.float32)
        if self.kind == "random":
            generator = np.random.default_rng(seed)
            self.matrix = (generator.standard_normal((width, self.dim))
                           / np.sqrt(width)).astype(np.float32)
            self.explained = None
            return self
        centred = features - self.mean
        covariance = (centred.T @ centred) / max(1, centred.shape[0] - 1)
        values, vectors = np.linalg.eigh(covariance.astype(np.float64))
        order = np.argsort(values)[::-1][:self.dim]
        self.matrix = vectors[:, order].astype(np.float32)
        total = float(values.sum())
        self.explained = float(values[order].sum() / total) if total > 0 else 0.0
        return self

    def apply(self, features) -> np.ndarray:
        return ((np.asarray(features, dtype=np.float32) - self.mean)
                @ self.matrix).astype(np.float32)

    def report(self) -> dict:
        return {"kind": self.kind, "dim": int(self.dim),
                "explained_variance": self.explained}


def fourier_scales_for(dim: int, base=(0.5, 1.0, 2.0, 4.0, 8.0),
                       reference: int = 3) -> tuple:
    """rl.reach's Fourier bandwidths, rescaled for a wider input.

    A random Fourier feature's frequency is `scale * sqrt(channels)` in
    units of the normalised input, so the defaults -- tuned for THREE
    coordinates -- become pure noise hashes at 64 channels, and a network
    fed noise memorises its training rows. This keeps the effective
    bandwidth of each scale where rl.reach put it. It is a config choice,
    not a code change: rl/reach.py is untouched.
    """

    factor = float(np.sqrt(reference / max(1, dim)))
    return tuple(round(float(s) * factor, 6) for s in base)


def build_store(runs, edges, channels: int) -> TransitionStore:
    """Load runs into a TransitionStore with ONE concatenation.

    `TransitionStore.add_segment` concatenates on every call, which is
    fine for three float32 channels and quadratic pain for sixty-four:
    900 segments over 600k rows would copy hundreds of gigabytes. This
    fills the same fields in one pass and keeps the class's invariants --
    consecutive segment ids, row-aligned scene ids, invalidated edge
    cache -- so `edges()`, `sample_transitions` and `add_edge` behave
    exactly as they do after repeated `add_segment` calls.

    Every scene id is SceneTable.UNKNOWN on purpose: the scene channel is
    telemetry and this metric is not allowed to have it.
    """

    store = TransitionStore(channels=int(channels))
    features, segments, bases = [], [], []
    cursor, segment_id = 0, 0
    for run in runs:
        if len(run) < 1:
            bases.append(cursor)
            continue
        features.append(np.asarray(run.feature, dtype=np.float32))
        segments.append(np.full(len(run), segment_id, dtype=np.int64))
        bases.append(cursor)
        cursor += len(run)
        segment_id += 1
    if features:
        store.position = np.concatenate(features, axis=0)
        store.segment = np.concatenate(segments, axis=0)
        store.scene = np.zeros(cursor, dtype=np.int64)
    for tail, tail_row, head, head_row in edges:
        try:
            store.add_edge(bases[tail] + tail_row, bases[head] + head_row)
        except (IndexError, KeyError):
            continue
    return store


# --------------------------------------------------------------------------
# the held-out pool: every frame in the goal's scene, with what happened next
# --------------------------------------------------------------------------
def build_pool(runs, goal_position, goal_scene, arrive_radius: float,
               max_lead: int) -> dict:
    """Held-out frames in the goal's scene + their future, from telemetry.

    `later` is ground truth and never an input: did this frame's own
    trajectory come within `arrive_radius` of the goal at any later
    decision. `remaining` is the decisions until that arrival, NaN past
    `max_lead` or if it never happened.
    """

    feature, raw, position, run_id, row_id = [], [], [], [], []
    later, remaining, before_first = [], [], []
    for index, run in enumerate(runs):
        if tuple(run.scene) != tuple(goal_scene):
            continue
        gaps = np.linalg.norm(run.position - goal_position, axis=1)
        inside = gaps <= float(arrive_radius)
        next_arrival = np.full(len(run), -1, dtype=np.int64)
        seen = -1
        for step in range(len(run) - 1, -1, -1):
            if inside[step]:
                seen = step
            next_arrival[step] = seen
        first = int(np.argmax(inside)) if inside.any() else -1
        keep = np.flatnonzero(~inside)
        if keep.size == 0:
            continue
        gap_to = next_arrival[keep] - keep
        feature.append(run.feature[keep])
        raw.append(run.raw[keep])
        position.append(run.position[keep])
        run_id.append(np.full(keep.size, index, dtype=np.int64))
        row_id.append(keep.astype(np.int64))
        later.append(next_arrival[keep] >= 0)
        remaining.append(np.where((gap_to > 0) & (gap_to <= int(max_lead)),
                                 gap_to.astype(np.float64), np.nan))
        before_first.append((keep < first) if first >= 0
                            else np.zeros(keep.size, dtype=bool))
    if not feature:
        return {"n": 0}
    pool = {
        "feature": np.concatenate(feature, axis=0),
        "raw": np.concatenate(raw, axis=0).astype(np.float32),
        "position": np.concatenate(position, axis=0).astype(np.float64),
        "run": np.concatenate(run_id),
        "row": np.concatenate(row_id),
        "later": np.concatenate(later),
        "remaining": np.concatenate(remaining),
        "before_first": np.concatenate(before_first),
    }
    pool["n"] = int(pool["feature"].shape[0])
    pool["gap"] = np.linalg.norm(pool["position"] - goal_position, axis=1)
    return pool


def choose_goal_frames(runs, goal_position, goal_scene, count: int,
                       per_run: int = 2) -> dict:
    """The held-out frames that STOOD closest to the portal.

    A goal is an image at claim time, so the reference the metric is
    scored against must be a frame, not a coordinate. Several of them,
    from several runs, because one frame is one camera angle and the
    whole question here is whether the camera dominates.
    """

    rows = []
    for index, run in enumerate(runs):
        if tuple(run.scene) != tuple(goal_scene):
            continue
        gaps = np.linalg.norm(run.position - goal_position, axis=1)
        order = np.argsort(gaps)[:per_run]
        for step in order:
            rows.append((float(gaps[step]), index, int(step)))
    rows.sort()
    rows = rows[:int(count)]
    if not rows:
        return {"n": 0}
    feature = np.stack([runs[i].feature[s] for _g, i, s in rows])
    raw = np.stack([runs[i].raw[s] for _g, i, s in rows]).astype(np.float32)
    return {"n": len(rows), "feature": feature, "raw": raw,
            "gaps": [round(g, 1) for g, _i, _s in rows],
            "runs": len(set(i for _g, i, _s in rows)),
            "mean_gap": float(np.mean([g for g, _i, _s in rows]))}


# --------------------------------------------------------------------------
# distances
# --------------------------------------------------------------------------
def learned_to_goals(metric: ReachMetric, features, goal_features,
                     chunk: int = 20_000) -> np.ndarray:
    """Mean predicted decisions from each frame to the goal FRAMES."""

    features = np.asarray(features, dtype=np.float32)
    total = np.zeros(features.shape[0], dtype=np.float64)
    for goal in np.asarray(goal_features, dtype=np.float32):
        values = []
        for start in range(0, features.shape[0], chunk):
            block = features[start:start + chunk]
            values.append(metric.distance(
                block, np.zeros(block.shape[0], dtype=np.int64),
                goal[None, :], np.zeros(1, dtype=np.int64)))
        total += np.concatenate(values).astype(np.float64)
    return total / max(1, len(goal_features))


def raw_feature_distance(features, goal_features, kind: str) -> np.ndarray:
    """THE REFUTED THING, as a baseline: raw frozen-feature distance.

    findings.md: raw feature distance is pose-dominated and is never a
    reward, progress measure or place signal. It is here because it is
    what a claim-time implementation would reach for first if the
    learned metric bought nothing, so the learned metric has to beat it.
    """

    features = np.asarray(features, dtype=np.float32)
    goals = np.asarray(goal_features, dtype=np.float32)
    if kind == "cosine":
        a = features / np.maximum(np.linalg.norm(features, axis=1,
                                                 keepdims=True), 1e-6)
        b = goals / np.maximum(np.linalg.norm(goals, axis=1, keepdims=True),
                               1e-6)
        return 1.0 - (a @ b.T).mean(axis=1).astype(np.float64)
    return np.stack([np.linalg.norm(features - g, axis=1) for g in goals],
                    axis=1).mean(axis=1).astype(np.float64)


# --------------------------------------------------------------------------
# the criteria
# --------------------------------------------------------------------------
def evaluate(metric: ReachMetric, runs, pool: dict, goal_frames: dict,
             goal_position, goal_scene, args, seed: int) -> dict:
    """V1..V5 on held-out data. The rng is re-seeded so every variant and
    the cold-start run are scored on the SAME matched pairs."""

    rng = np.random.default_rng(int(seed))
    goal_position = np.asarray(goal_position, dtype=np.float64)
    report: dict = {"visual_inputs_only": {
        "metric_channels": int(metric.spec.channels),
        "scene_ids_supplied": "constant UNKNOWN (telemetry withheld)",
        "position_used_for": ["group split", "euclidean matching",
                              "ground truth"],
    }}

    def learned(features):
        return learned_to_goals(metric, features, goal_frames["feature"])

    # -- V1 sanity --------------------------------------------------------
    held = [r for r in runs if len(r) >= 2]
    sample_runs = held[:400]
    local_parts, self_parts = [], []
    for run in sample_runs:
        block = np.asarray(run.feature, dtype=np.float32)
        if block.shape[0] > 600:
            block = block[:600]
        ids = np.zeros(block.shape[0] - 1, dtype=np.int64)
        local_parts.append(metric.distance(block[:-1], ids, block[1:], ids))
        self_parts.append(metric.distance(
            block[:8], np.zeros(min(8, block.shape[0]), dtype=np.int64),
            block[:8], np.zeros(min(8, block.shape[0]), dtype=np.int64)))
    local = np.concatenate(local_parts) if local_parts else np.zeros(1)
    self_distance = np.concatenate(self_parts) if self_parts else np.zeros(1)
    pick = rng.choice(pool["n"], size=min(4000, pool["n"]), replace=False)
    spread_a = pool["feature"][pick]
    spread_b = pool["feature"][rng.permutation(pick)]
    random_pairs = metric.distance(
        spread_a, np.zeros(spread_a.shape[0], dtype=np.int64),
        spread_b, np.zeros(spread_b.shape[0], dtype=np.int64))
    forward = random_pairs
    backward = metric.distance(
        spread_b, np.zeros(spread_b.shape[0], dtype=np.int64),
        spread_a, np.zeros(spread_a.shape[0], dtype=np.int64))
    report["v1_sanity"] = {
        "self_distance_max": float(np.abs(self_distance).max()),
        "local_mean": float(local.mean()),
        "local_p90": float(np.quantile(local, 0.9)),
        "local_n": int(local.size),
        "random_pair_mean": float(random_pairs.mean()),
        "spread_over_local": float(random_pairs.mean()
                                   / max(local.mean(), 1e-6)),
        "asymmetry_mean_abs": float(np.abs(forward - backward).mean()),
        "constant_collapse_sd": float(random_pairs.std()),
    }

    # -- V2 the moat, matched in WORLD space -------------------------------
    channel = int(args.split_channel)
    offset = pool["position"][:, channel] - goal_position[channel]
    gap = pool["gap"]
    near = (gap <= float(args.moat_max_gap)) & (gap >= float(args.goal_exclude))
    below = np.flatnonzero(near & (offset <= float(args.split_below)))
    level = np.flatnonzero(near & (np.abs(offset) <= float(args.split_level_band)))
    keep_below, keep_level = matched_sample(gap[below], gap[level], rng)
    moat: dict = {"n_below_raw": int(below.size), "n_level_raw": int(level.size),
                  "n_matched": int(keep_below.size)}
    below_index = below[keep_below] if keep_below.size else np.zeros(0, int)
    level_index = level[keep_level] if keep_level.size else np.zeros(0, int)
    if keep_below.size >= 50:
        below_d = learned(pool["feature"][below_index])
        level_d = learned(pool["feature"][level_index])
        moat.update({
            "n_below": int(below_index.size), "n_level": int(level_index.size),
            "runs_below": int(len(set(pool["run"][below_index].tolist()))),
            "runs_level": int(len(set(pool["run"][level_index].tolist()))),
            "euclid_below_mean": float(euclidean_baseline(
                pool["position"][below_index], [goal_position]).mean()),
            "euclid_level_mean": float(euclidean_baseline(
                pool["position"][level_index], [goal_position]).mean()),
            "median_offset_below": float(np.median(offset[below_index])),
            "median_offset_level": float(np.median(offset[level_index])),
            "learned_below_mean": float(below_d.mean()),
            "learned_level_mean": float(level_d.mean()),
            "ratio": float(below_d.mean() / max(level_d.mean(), 1e-6)),
            "permutation_p": permutation_p(below_d, level_d, rng),
        })
        for name, kind in (("raw_cosine", "cosine"), ("raw_l2", "l2")):
            raw_below = raw_feature_distance(
                pool["raw"][below_index], goal_frames["raw"], kind)
            raw_level = raw_feature_distance(
                pool["raw"][level_index], goal_frames["raw"], kind)
            moat[f"{name}_ratio"] = float(raw_below.mean()
                                          / max(raw_level.mean(), 1e-6))
    report["v2_moat"] = moat

    # -- V3 ground truth on the SAME matched pairs -------------------------
    ground: dict = {"n_matched": int(keep_below.size)}
    if keep_below.size >= 50:
        below_true = pool["later"][below_index].astype(np.float64)
        level_true = pool["later"][level_index].astype(np.float64)
        ground.update({
            "TRUE_arrival_rate_below": float(below_true.mean()),
            "TRUE_arrival_rate_level": float(level_true.mean()),
            "TRUE_arrival_odds_ratio": float((level_true.mean() + 1e-6)
                                             / (below_true.mean() + 1e-6)),
            "permutation_p_arrival": permutation_p(below_true, level_true, rng),
            "learned_ratio": moat.get("ratio"),
        })
        below_remaining = pool["remaining"][below_index]
        level_remaining = pool["remaining"][level_index]
        if np.isfinite(below_remaining).any():
            ground["TRUE_below_decisions"] = float(
                np.nanmean(below_remaining))
        if np.isfinite(level_remaining).any():
            ground["TRUE_level_decisions"] = float(np.nanmean(level_remaining))
    report["v3_ground_truth"] = ground

    # -- V4 transit time ----------------------------------------------------
    usable = np.flatnonzero(np.isfinite(pool["remaining"])
                            & pool["before_first"])
    transit: dict = {"n": int(usable.size)}
    if usable.size >= 100:
        if usable.size > int(args.transit_cap):
            usable = rng.choice(usable, size=int(args.transit_cap),
                                replace=False)
        truth = pool["remaining"][usable]
        predicted = learned(pool["feature"][usable])
        transit.update({
            "n_scored": int(usable.size),
            "runs": int(len(set(pool["run"][usable].tolist()))),
            "mean_true_decisions": float(truth.mean()),
            "mean_predicted": float(predicted.mean()),
            "spearman_learned": spearman(predicted, truth),
            "spearman_world_euclid": spearman(euclidean_baseline(
                pool["position"][usable], [goal_position]), truth),
            "spearman_raw_cosine": spearman(raw_feature_distance(
                pool["raw"][usable], goal_frames["raw"], "cosine"), truth),
            "spearman_raw_l2": spearman(raw_feature_distance(
                pool["raw"][usable], goal_frames["raw"], "l2"), truth),
        })
        transit["raw_best"] = max(transit["spearman_raw_cosine"],
                                  transit["spearman_raw_l2"])
        transit["margin_over_raw"] = (transit["spearman_learned"]
                                      - transit["raw_best"])
        transit["margin_over_world_euclid"] = (
            transit["spearman_learned"] - transit["spearman_world_euclid"])
        hard = usable[(pool["position"][usable, channel]
                       - goal_position[channel]) <= float(args.split_below)]
        if hard.size >= 50:
            hard_truth = pool["remaining"][hard]
            transit["below_plane_only"] = {
                "n": int(hard.size),
                "runs": int(len(set(pool["run"][hard].tolist()))),
                "spearman_learned": spearman(
                    learned(pool["feature"][hard]), hard_truth),
                "spearman_world_euclid": spearman(euclidean_baseline(
                    pool["position"][hard], [goal_position]), hard_truth),
                "spearman_raw_cosine": spearman(raw_feature_distance(
                    pool["raw"][hard], goal_frames["raw"], "cosine"),
                    hard_truth),
            }
    report["v4_transit"] = transit

    # -- V5 pose control ----------------------------------------------------
    report["v5_pose"] = pose_control(metric, pool, goal_frames, goal_position,
                                     args, rng)
    return report


def pose_control(metric: ReachMetric, pool: dict, goal_frames: dict,
                 goal_position, args, rng) -> dict:
    """Does the predicted distance move when only the CAMERA moves?

    A cluster is a set of frames whose bodies stood within
    `--pose-radius` of each other but which cannot be the same moment --
    different runs, or at least `--pose-row-gap` decisions apart in one
    run. Within-cluster variation is variation the camera produced;
    across-cluster variation is variation PLACE produced. Their ratio is
    the whole answer, and it is reported for the learned metric, for raw
    feature distance (which findings.md says is pose-dominated, so it is
    the calibration of what failure looks like) and for world Euclidean
    distance (which cannot vary by construction, so it is the floor).
    """

    limit = min(int(args.pose_pool), pool["n"])
    subset = rng.choice(pool["n"], size=limit, replace=False)
    position = pool["position"][subset]
    run = pool["run"][subset]
    row = pool["row"][subset]
    clusters: list[np.ndarray] = []
    anchors = rng.choice(limit, size=min(int(args.pose_anchors), limit),
                         replace=False)
    used = np.zeros(limit, dtype=bool)
    for anchor in anchors:
        if used[anchor]:
            continue
        gaps = np.linalg.norm(position - position[anchor], axis=1)
        candidate = np.flatnonzero(
            (gaps <= float(args.pose_radius))
            & ((run != run[anchor])
               | (np.abs(row - row[anchor]) >= int(args.pose_row_gap))))
        members = np.concatenate([[anchor], candidate])
        if members.size < 4 or len(set(run[members].tolist())) < 2:
            continue
        used[members] = True
        clusters.append(members)
    out = {"clusters": len(clusters),
           "radius": float(args.pose_radius),
           "row_gap": int(args.pose_row_gap)}
    if len(clusters) < 5:
        out["note"] = "too few same-place clusters"
        return out
    out["cluster_size_median"] = float(np.median([c.size for c in clusters]))
    scores = {
        "learned": learned_to_goals(metric, pool["feature"][subset],
                                    goal_frames["feature"]),
        "raw_cosine": raw_feature_distance(pool["raw"][subset],
                                           goal_frames["raw"], "cosine"),
        "world_euclid": euclidean_baseline(position, [goal_position]),
    }
    for name, value in scores.items():
        within = float(np.mean([value[c].std() for c in clusters]))
        across = float(np.std([value[c].mean() for c in clusters]))
        out[name] = {
            "within_place_sd": within,
            "across_place_sd": across,
            "within_over_across": float(within / max(across, 1e-9)),
        }
    # The blunt version of the same question: what does the metric say the
    # distance between two frames of ONE SPOT is? It should be small, in
    # decisions, because a camera swing costs a decision or two.
    pairs_a, pairs_b = [], []
    for members in clusters:
        order = rng.permutation(members)
        pairs_a.extend(order[:-1].tolist())
        pairs_b.extend(order[1:].tolist())
    if pairs_a:
        block_a = pool["feature"][subset][np.asarray(pairs_a)]
        block_b = pool["feature"][subset][np.asarray(pairs_b)]
        ids = np.zeros(block_a.shape[0], dtype=np.int64)
        same_place = metric.distance(block_a, ids, block_b, ids)
        out["same_place_pair_decisions_mean"] = float(same_place.mean())
        out["same_place_pair_decisions_p90"] = float(
            np.quantile(same_place, 0.9))
    return out


def verdict(report: dict) -> dict:
    """The pre-registered thresholds, applied. No number is chosen here."""

    out: dict = {}
    sanity = report.get("v1_sanity", {})
    local = sanity.get("local_mean")
    out["V1"] = ("PASS" if (local is not None and 0.3 <= local <= 3.0
                            and sanity.get("spread_over_local", 0.0) >= 3.0
                            and sanity.get("self_distance_max", 1.0) == 0.0)
                 else "KILL")
    moat = report.get("v2_moat", {})
    ratio = moat.get("ratio")
    if ratio is None:
        out["V2"] = "NOT EVALUABLE"
    elif ratio >= 1.5 and moat.get("permutation_p", 1.0) < 0.01:
        out["V2"] = "PASS"
    elif ratio > 1.1:
        out["V2"] = "WEAK"
    else:
        out["V2"] = "KILL"
    ground = report.get("v3_ground_truth", {})
    odds = ground.get("TRUE_arrival_odds_ratio")
    if odds is None:
        out["V3"] = "NOT EVALUABLE"
    elif odds <= 1.1:
        out["V3"] = "KILL"
    elif (odds > 1.5 and ground.get("permutation_p_arrival", 1.0) < 0.01
          and (ground.get("learned_ratio") or 0.0) > 1.1):
        out["V3"] = "PASS"
    else:
        out["V3"] = "FAIL"
    transit = report.get("v4_transit", {})
    learned = transit.get("spearman_learned")
    if learned is None:
        out["V4"] = "NOT EVALUABLE"
    elif learned < 0.30 or transit.get("margin_over_raw", -1.0) <= 0.0:
        out["V4"] = "KILL"
    elif learned >= 0.50 and transit.get("margin_over_raw", 0.0) >= 0.05:
        out["V4"] = "PASS"
    else:
        out["V4"] = "WEAK"
    pose = report.get("v5_pose", {}).get("learned", {})
    pose_ratio = pose.get("within_over_across")
    if pose_ratio is None:
        out["V5"] = "NOT EVALUABLE"
    elif pose_ratio <= 0.5:
        out["V5"] = "PASS"
    elif pose_ratio <= 1.0:
        out["V5"] = "WEAK"
    else:
        out["V5"] = "KILL"
    return out


def cold_verdict(report: dict) -> str:
    moat = report.get("v2_moat", {})
    ratio = moat.get("ratio")
    if ratio is None:
        return "NOT EVALUABLE"
    if ratio >= 1.2 and moat.get("permutation_p", 1.0) < 0.05:
        return "PASS"
    return "FAIL"


# --------------------------------------------------------------------------
def train(metric: ReachMetric, store: TransitionStore, steps: int, batch: int,
          rng, tag: str = "") -> list:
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


def fit_variant(kind: str, dim: int, train_runs, test_runs, train_edges,
                goal_scene, goal_position, args, seed: int) -> tuple:
    """Fit a projection, train a metric on it, and score the criteria."""

    log(f"variant {kind}-{dim}: fitting the projection on train boots only")
    sample_rng = np.random.default_rng(seed + 11)
    stack = []
    budget = int(args.projection_rows)
    per_run = max(1, budget // max(1, len(train_runs)))
    for run in train_runs:
        rows = run.raw
        if rows.shape[0] > per_run:
            rows = rows[sample_rng.choice(rows.shape[0], per_run,
                                          replace=False)]
        stack.append(np.asarray(rows, dtype=np.float32))
    fitted = np.concatenate(stack, axis=0)
    projector = Projector(kind, dim).fit(fitted, seed)
    log(f"  fitted on {fitted.shape[0]} frames; "
        f"explained={projector.report()['explained_variance']}")
    del stack, fitted
    for run in train_runs + test_runs:
        run.feature = projector.apply(run.raw)

    scales = fourier_scales_for(projector.dim) if args.rescale_fourier \
        else ReachSpec().fourier_scales
    spec = ReachSpec(channels=int(projector.dim), horizon=float(args.horizon),
                     fourier_scales=tuple(scales), seed=int(seed))
    metric = ReachMetric(spec, device=args.device)
    store = build_store(train_runs, train_edges, projector.dim)
    metric.fit_inputs(store)
    log(f"  store: {len(store)} states, {store.segments} runs, "
        f"{store.edges()[0].size} one-decision edges "
        f"({store.extra_edges} of them scene crossings); "
        f"fourier scales={list(scales)}")
    rng = np.random.default_rng(seed + 23)
    history = train(metric, store, int(args.steps), int(args.batch), rng,
                    tag=f"{kind} ")
    del store

    pool = build_pool(test_runs, goal_position, goal_scene,
                      float(args.arrive_radius), int(args.max_lead))
    goal_frames = choose_goal_frames(test_runs, goal_position, goal_scene,
                                     int(args.goal_frames))
    if pool.get("n", 0) == 0 or goal_frames.get("n", 0) == 0:
        return metric, projector, {"note": "no held-out frames in goal scene"}, \
            {}, history, pool, goal_frames
    report = evaluate(metric, test_runs, pool, goal_frames, goal_position,
                      goal_scene, args, int(args.seed) + 101)
    return (metric, projector, report, verdict(report), history, pool,
            goal_frames)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", action="append", default=[])
    parser.add_argument("--game", default="sm64")
    parser.add_argument("--feature-key", default=DEFAULT_FEATURE_KEY)
    parser.add_argument("--goal-portals", default="")
    parser.add_argument("--goal-scene", default="16,1")
    parser.add_argument("--out", default="")
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--reduce", default="pca,random",
                        help="comma list of pca|random|none; the FIRST is "
                             "the pre-registered primary")
    parser.add_argument("--reduce-dim", type=int, default=64)
    parser.add_argument("--projection-rows", type=int, default=150_000)
    parser.add_argument("--rescale-fourier", type=int, default=1)
    parser.add_argument("--max-step", type=float, default=400.0)
    parser.add_argument("--horizon", type=float, default=1500.0)
    parser.add_argument("--arrive-radius", type=float, default=300.0)
    parser.add_argument("--max-lead", type=int, default=1200)
    parser.add_argument("--moat-max-gap", type=float, default=4000.0)
    parser.add_argument("--goal-exclude", type=float, default=200.0)
    parser.add_argument("--goal-frames", type=int, default=16)
    parser.add_argument("--split-channel", type=int, default=1)
    parser.add_argument("--split-below", type=float, default=-400.0)
    parser.add_argument("--split-level-band", type=float, default=200.0)
    parser.add_argument("--transit-cap", type=int, default=40_000)
    parser.add_argument("--pose-pool", type=int, default=40_000)
    parser.add_argument("--pose-anchors", type=int, default=600)
    parser.add_argument("--pose-radius", type=float, default=100.0)
    parser.add_argument("--pose-row-gap", type=int, default=100)
    parser.add_argument("--cold-fraction", type=float, default=0.05)
    parser.add_argument("--cold-steps", type=int, default=6_000)
    parser.add_argument("--file-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--skip-cold", action="store_true")
    args = parser.parse_args(argv)
    if not args.corpus:
        parser.error("at least one --corpus is required")
    if not args.goal_portals:
        parser.error("--goal-portals is required (rule 3: no typed coordinate)")

    if args.device.startswith("cuda") and torch.cuda.is_available():
        log(f"device {args.device} = "
            f"{torch.cuda.get_device_name(int(args.device.split(':')[-1]))} "
            f"(CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')})")
    rng = np.random.default_rng(int(args.seed))
    adapter = load_adapter(args.game)
    goal_scene = tuple(int(v) for v in args.goal_scene.split(","))

    log(f"reading corpora: {args.corpus} (feature array '{args.feature_key}')")
    runs, edges, files = read_corpus(args.corpus, adapter, args.feature_key,
                                     float(args.max_step), int(args.file_limit))
    rows = sum(len(r) for r in runs)
    boots = len(files)
    log(f"{boots} boots -> {len(runs)} contiguous runs, {rows} in-world "
        f"decisions with frames, {len(edges)} scene edges")
    if not runs:
        log("no usable runs; nothing to probe")
        return 1

    # HELD OUT BY BOOT FILE. Neighbouring rows are nearly the same frame and
    # a run-wise split still puts two runs of one boot -- same session, same
    # emulator state, minutes apart -- on both sides. A boot is the coarsest
    # unit the corpus has and the only honest one for a FRESH-BOOT claim.
    order = rng.permutation(boots)
    cut = int(boots * (1.0 - float(args.holdout)))
    train_boots = set(int(b) for b in order[:cut])
    train_index = {i for i, r in enumerate(runs) if r.boot in train_boots}
    train_runs = [r for i, r in enumerate(runs) if i in train_index]
    test_runs = [r for i, r in enumerate(runs) if i not in train_index]
    # Edges are indexed against the FULL run list; keep the ones internal to
    # the training side and renumber them against it.
    position_of, cursor = {}, 0
    for i, run in enumerate(runs):
        if i in train_index:
            position_of[i] = cursor
            cursor += len(run)
    train_edges = [(a, ar, b, br) for a, ar, b, br in edges
                   if a in train_index and b in train_index]
    log(f"split: {len(train_boots)} train boots / {len(train_runs)} runs "
        f"({sum(len(r) for r in train_runs)} rows), "
        f"{boots - len(train_boots)} held-out boots / {len(test_runs)} runs "
        f"({sum(len(r) for r in test_runs)} rows)")

    goal_position, portal_row = goal_from_portals(Path(args.goal_portals),
                                                  goal_scene)
    log(f"goal from portal memory: {[round(v, 1) for v in goal_position]} "
        f"(n={portal_row.get('observations')})")
    goal_position = np.asarray(goal_position, dtype=np.float64)

    # Edge indices name runs in the FULL list; renumber them against the
    # training subset once and reuse them for every variant.
    order_of = {original: k for k, original in enumerate(sorted(train_index))}
    train_edges_local = [(order_of[a], ar, order_of[b], br)
                         for a, ar, b, br in train_edges]

    variants: dict = {}
    primary_name = None
    primary = None
    for kind in [k.strip() for k in args.reduce.split(",") if k.strip()]:
        name = f"{kind}{args.reduce_dim}"
        metric, projector, report, marks, history, pool, goal_frames = \
            fit_variant(kind, int(args.reduce_dim), train_runs, test_runs,
                        train_edges_local, goal_scene, goal_position,
                        args, int(args.seed))
        variants[name] = {
            "reduction": projector.report(),
            "spec": metric.spec.to_dict(),
            "train_steps": int(args.steps),
            "history": history,
            "report": report,
            "verdict": marks,
        }
        log(f"variant {name} VERDICT {marks}")
        if primary_name is None:
            primary_name, primary = name, (metric, projector, pool,
                                           goal_frames)

    metric, projector, pool, goal_frames = primary
    variants[primary_name]["goal_frames"] = {
        "n": goal_frames.get("n"), "runs": goal_frames.get("runs"),
        "mean_world_gap": goal_frames.get("mean_gap"),
        "gaps": goal_frames.get("gaps"),
    }

    # -- V6 cold start ------------------------------------------------------
    cold: dict = {}
    if not args.skip_cold:
        cold_boots = max(1, int(round(len(train_boots)
                                      * float(args.cold_fraction))))
        pick = set(int(b) for b in rng.choice(sorted(train_boots),
                                              size=cold_boots, replace=False))
        cold_runs = [r for r in train_runs if r.boot in pick]
        log(f"cold start: {cold_boots} boots, {len(cold_runs)} runs, "
            f"{sum(len(r) for r in cold_runs)} rows")
        kind = primary_name.rstrip("0123456789")
        cold_metric, cold_projector, cold_report, cold_marks, _hist, _p, _g = \
            fit_variant(kind, int(args.reduce_dim), cold_runs, test_runs, [],
                        goal_scene, goal_position,
                        argparse.Namespace(**{**vars(args),
                                              "steps": int(args.cold_steps)}),
                        int(args.seed) + 1)
        cold = {
            "fraction": float(args.cold_fraction),
            "boots": cold_boots,
            "runs": len(cold_runs),
            "rows": sum(len(r) for r in cold_runs),
            "steps": int(args.cold_steps),
            "reduction": cold_projector.report(),
            "report": cold_report,
            "verdict": cold_marks,
            "V6": cold_verdict(cold_report),
        }
        log(f"cold VERDICT {cold_marks} V6={cold['V6']}")
        del cold_metric, cold_projector

    marks = dict(variants[primary_name]["verdict"])
    marks["V6"] = cold.get("V6", "NOT RUN")
    summary = {
        "module": "reach_probe_visual",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "question": "does the learned reachability metric survive on "
                    "PIXELS-DERIVED features, so a claim run with no "
                    "telemetry can judge distance to an image goal",
        "game": args.game,
        "corpora": list(args.corpus),
        "feature_key": args.feature_key,
        "boots": boots,
        "runs": len(runs),
        "rows": rows,
        "scene_edges": len(edges),
        "train_boots": len(train_boots),
        "train_runs": len(train_runs),
        "train_rows": sum(len(r) for r in train_runs),
        "test_boots": boots - len(train_boots),
        "test_runs": len(test_runs),
        "test_rows": sum(len(r) for r in test_runs),
        "held_out_by": "boot file",
        "goal_position": [float(v) for v in goal_position],
        "goal_scene": [int(v) for v in goal_scene],
        "goal_provenance": portal_row,
        "primary_variant": primary_name,
        "variants": variants,
        "cold_start": cold,
        "metric": metric.report(),
        "verdict": marks,
        "thresholds": {
            "V1": "d(s,s)=0, local mean in [0.3,3.0], spread/local >= 3",
            "V2": "matched moat ratio >= 1.5 and p < 0.01; KILL <= 1.1",
            "V3": "level/below arrival odds > 1.5, p < 0.01, learned ratio "
                  "> 1.1; KILL if odds <= 1.1",
            "V4": "spearman >= 0.50 and >= raw-feature best + 0.05; "
                  "KILL < 0.30 or at/below raw",
            "V5": "within-place SD / across-place SD <= 0.5; KILL > 1.0",
            "V6": "cold V2 ratio >= 1.2 with p < 0.05",
        },
    }

    print(json.dumps({"verdict": marks,
                      "primary": primary_name,
                      "variants": {k: v["verdict"]
                                   for k, v in variants.items()},
                      "report": variants[primary_name]["report"],
                      "cold": cold.get("report", {})},
                     indent=1, default=float))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(
            json.dumps(summary, indent=1, default=float), encoding="ascii")
        metric.save(out.with_suffix(".pt"))
        np.savez(out.with_suffix(".projection.npz"),
                 mean=projector.mean, matrix=projector.matrix,
                 kind=np.array(projector.kind))
        log(f"wrote report -> {out.with_suffix('.json')}")
        log(f"wrote metric -> {out.with_suffix('.pt')}")
        log(f"wrote projection -> {out.with_suffix('.projection.npz')}")
    log(f"VERDICT {marks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
