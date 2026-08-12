"""Score a with/without comparison between two practice runs.

Metrics are fixed here, in the repository, BEFORE the arms run, so the
comparison cannot be chosen after looking at it.

  PRIMARY   scene advances -- how often the agent climbed into a scene
            it had hardly been in, and the tick of the first one. This
            is arm-independent: neither arm is rewarded for it
            differently, both get the same generic decaying bonus.
  SECONDARY the fraction of remembered frames on which the distilled
            potential reads high. This IS the treatment's own construct
            ("the agent went where the reasoner pointed"), applied as
            one yardstick to both arms' frames, and it is reported as
            such rather than as independent evidence.
  NEUTRAL   novelty cells, episodes, mean return, displacement. If the
            treated arm merely moves about more, it shows up here and
            the secondary metric means less.

  .venv/Scripts/python.exe scripts/core/rl/compare.py \
      --a runs/v3/bridge-a --b runs/v3/bridge-b \
      --potential runs/v3/bridge-corpus/potential.pt

THE GOAL A/B (2026-08-12). When both runs carry a `goal_selector`, this
also scores the comparison the program has owed itself from the start:
does the reasoner's intelligence matter? Arm A picks goals from the
agent's own least-visited experience; arm B asks Gemma to name
objectives, grounds them on the agent's own frames and emits the frames
that bound. ONE config field differs.

  PRIMARY (goal A/B)  CLOSEST APPROACH TO AN EXTERNAL REFERENCE -- a
            portal mined from pre-existing logs, which NEITHER ARM
            PRODUCED and neither arm is rewarded for. Measured over each
            arm's own remembered frames, same definition both sides. The
            arms' OWN goals are not comparable across arms: a treatment
            that proposes easier goals would win a race scored on its own
            goals, which is the whole trap.
  SECONDARY (goal A/B)  goals set, reached, and REFUSED-as-already-
            satisfied; and the reasoner's own construct (objectives
            elicited, fraction that ground, goals emitted). Arm B's
            construct is reported as its own construct, never as
            independent evidence -- the same rule the prominence
            comparison was scored under.

  .venv/Scripts/python.exe scripts/core/rl/compare.py \
      --a runs/v3/ab-novelty --b runs/v3/ab-reasoner \
      --reference runs/v3/portals/portals.json --reference-scene 16,1
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.experience import ExperienceDeck  # noqa: E402
from rl.field import ProminencePotential  # noqa: E402
from rl.vecenv import downscale  # noqa: E402

HIGH = 0.35          # "the referent is prominent in view"


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def binomial_p(a: int, b: int) -> float:
    """P(a count this lopsided | both arms share one rate).

    Conditional on the total, each advance is a fair coin under the
    null, so this is a two-sided binomial tail -- the right test for
    two counts over equal budgets, and it does not pretend to more
    power than two runs have.
    """

    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def frame_scores(run: Path, potential) -> dict:
    deck = ExperienceDeck.load(run / "experience")
    if not len(deck) or potential is None:
        return {"frames": len(deck)}
    from PIL import Image

    rows = deck.rows
    values = []
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        images = [downscale(np.asarray(Image.open(r.frame).convert("RGB")),
                            potential.size) for r in chunk]
        values.append(potential(images))
    values = np.concatenate(values) if values else np.zeros(0)
    return {
        "frames": len(rows),
        "potential_mean": round(float(values.mean()), 4),
        "potential_p90": round(float(np.percentile(values, 90)), 4),
        "high_fraction": round(float((values >= HIGH).mean()), 4),
    }


def displacement(run: Path) -> dict:
    deck = ExperienceDeck.load(run / "experience")
    if not len(deck):
        return {}
    points = np.array([row.position for row in deck.rows])
    centre = points.mean(axis=0)
    out = {"span": round(float(np.linalg.norm(points.max(0) - points.min(0))), 1),
           "median_radius": round(float(np.median(
               np.linalg.norm(points - centre, axis=1))), 1)}
    # Per-channel percentiles: a neutral description of WHERE each arm
    # spent its time, in the adapter's own channels, with no coordinate
    # named by anyone. Read against the potential's own high cells.
    for channel in range(points.shape[1]):
        low, mid, high = np.percentile(points[:, channel], [10, 50, 90])
        out[f"ch{channel}_p10_p50_p90"] = [round(float(low)), round(float(mid)),
                                           round(float(high))]
    return out


def reference_state(path: Path, scene) -> tuple:
    """The external yardstick, read out of a MINED portal memory.

    Not a typed coordinate (rule 3), and deliberately not produced by
    either arm: the point of an arm-independent primary is that neither
    side had a hand in choosing it.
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
    return tuple(float(v) for v in best["position"]), best


def approach(run: Path, position, scene) -> dict:
    """How close this arm's remembered frames ever came to the reference.

    Subsampled identically in both arms (the experience log's own
    cadence), so the comparison is like for like even though neither
    number is the true minimum of the trajectory.
    """

    deck = ExperienceDeck.load(run / "experience")
    rows = [r for r in deck.rows if tuple(r.scene) == tuple(scene)]
    if not rows:
        return {"reference_frames": 0}
    gaps = np.linalg.norm(
        np.array([r.position for r in rows], dtype=np.float64)
        - np.asarray(position, dtype=np.float64), axis=1)
    return {
        "reference_frames": len(rows),
        "closest": round(float(gaps.min()), 1),
        "closest_p10": round(float(np.percentile(gaps, 10)), 1),
        "closest_median": round(float(np.median(gaps)), 1),
    }


def goal_row(summary: dict) -> dict:
    """The goal side of a run's summary, flattened. Empty for old runs."""

    if "goal_selector" not in summary:
        return {}
    proposed = summary.get("goals_proposed") or {}
    minted = summary.get("goals_minted") or {}
    hindsight = summary.get("hindsight") or {}
    reach = summary.get("reach") or {}
    reports = proposed.get("reports") or []
    grounded = emitted = objectives = 0
    for report in reports:
        rows = report.get("grounded") or []
        objectives += len(rows)
        grounded += sum(1 for r in rows if int(r.get("bound", 0)) > 0)
        emitted += int(report.get("proposed", 0))
    return {
        "goal_selector": summary["goal_selector"],
        "goals": summary.get("goals", 0),
        "goals_minted": minted.get("minted", 0),
        "goals_proposed": proposed.get("proposed", 0),
        "goals_set": summary.get("goals_set", 0),
        "goals_reached": summary.get("goals_reached", 0),
        "goals_refused_satisfied": summary.get("goals_refused_satisfied", 0),
        "relabels": hindsight.get("relabels", 0),
        "reach_ready": reach.get("ready"),
        # Arm B's own construct, reported as such.
        "objectives_elicited": objectives,
        "objectives_grounded": grounded,
        "setter_emitted": emitted,
        "setter_calls": sum(int(r.get("calls", 0)) for r in reports),
    }


def read(run: Path, potential) -> dict:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    row = {
        "run": summary["run"],
        "minutes": summary["minutes"],
        "env_steps": summary["env_steps"],
        "train_steps": summary["train_steps"],
        "episodes": summary["episodes"],
        "successes": summary["successes"],
        "scene_advances": summary.get("scene_advances", 0),
        "first_advance_tick": summary.get("first_advance_tick", {}),
        "scenes": len(summary.get("scenes_visited", {}).get("counts", [])),
        "novelty_cells": summary["novelty_cells"],
        "mean_return": summary["mean_return"],
        "ring": summary["ring"],
        "restarts": summary["restarts"],
        "field_weight": (0.0 if summary.get("potential") is None
                         else summary["potential"]["weight"]),
        "referent": (None if summary.get("potential") is None
                     else summary["potential"]["statement"]),
    }
    row.update(displacement(run))
    row.update(frame_scores(run, potential))
    row.update(goal_row(summary))
    return row


def main(argv: list[str]) -> int:
    run_a = Path(arg(argv, "--a"))
    run_b = Path(arg(argv, "--b"))
    potential_path = arg(argv, "--potential")
    out = Path(arg(argv, "--out", "runs/v3/bridge/comparison.json"))
    potential = (ProminencePotential.load(Path(potential_path))
                 if potential_path else None)

    a, b = read(run_a, potential), read(run_b, potential)
    primary = {
        "scene_advances_a": a["scene_advances"],
        "scene_advances_b": b["scene_advances"],
        "binomial_p": round(binomial_p(a["scene_advances"],
                                       b["scene_advances"]), 4),
        "first_advance_a": a["first_advance_tick"],
        "first_advance_b": b["first_advance_tick"],
    }
    reference = arg(argv, "--reference")
    if reference:
        scene = tuple(int(v) for v in
                      arg(argv, "--reference-scene", "16,1").split(","))
        position, provenance = reference_state(Path(reference), scene)
        a.update(approach(run_a, position, scene))
        b.update(approach(run_b, position, scene))
        primary["reference"] = {
            "position": [round(float(v), 1) for v in position],
            "scene": [int(v) for v in scene],
            "observations": provenance.get("observations"),
            "source": provenance.get("source"),
            "closest_a": a.get("closest"),
            "closest_b": b.get("closest"),
            "note": ("an external reference mined from pre-existing logs; "
                     "neither arm produced it and neither is rewarded for "
                     "approaching it"),
        }
    report = {"module": "compare", "primary": primary, "arms": [a, b],
              "high_threshold": HIGH,
              "potential": potential_path,
              "note": ("secondary metric is the treatment's own construct; "
                       "neutral metrics say whether the treated arm merely "
                       "moved about more")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")

    keys = ["run", "goal_selector", "field_weight", "minutes", "env_steps",
            "train_steps", "episodes", "successes", "scene_advances",
            "scenes", "novelty_cells", "mean_return", "span",
            "median_radius", "ch0_p10_p50_p90", "ch1_p10_p50_p90",
            "ch2_p10_p50_p90", "frames", "closest", "closest_p10",
            "closest_median", "goals", "goals_minted", "goals_proposed",
            "goals_set", "goals_reached", "goals_refused_satisfied",
            "relabels", "reach_ready", "objectives_elicited",
            "objectives_grounded", "setter_emitted", "setter_calls",
            "potential_mean", "potential_p90", "high_fraction", "restarts"]
    keys = [k for k in keys if k in a or k in b]
    width = max(len(k) for k in keys)
    print(f"{'metric':<{width}}  {'A (control)':>16}  {'B (treated)':>16}")
    for key in keys:
        print(f"{key:<{width}}  {str(a.get(key)):>16}  {str(b.get(key)):>16}")
    print(f"\nPRIMARY scene advances  A={a['scene_advances']}  "
          f"B={b['scene_advances']}  two-sided binomial p="
          f"{primary['binomial_p']}")
    print(f"first advance A={a['first_advance_tick']} "
          f"B={b['first_advance_tick']}")
    if "reference" in primary:
        print(f"PRIMARY (goal A/B) closest to the external reference "
              f"{primary['reference']['position']}: "
              f"A={primary['reference']['closest_a']}  "
              f"B={primary['reference']['closest_b']}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
