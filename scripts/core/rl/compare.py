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
    report = {"module": "compare", "primary": primary, "arms": [a, b],
              "high_threshold": HIGH,
              "potential": potential_path,
              "note": ("secondary metric is the treatment's own construct; "
                       "neutral metrics say whether the treated arm merely "
                       "moved about more")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")

    keys = ["run", "field_weight", "minutes", "env_steps", "train_steps",
            "episodes", "successes", "scene_advances", "scenes",
            "novelty_cells", "mean_return", "span", "median_radius",
            "ch0_p10_p50_p90", "ch1_p10_p50_p90", "ch2_p10_p50_p90",
            "frames", "potential_mean", "potential_p90", "high_fraction",
            "restarts"]
    width = max(len(k) for k in keys)
    print(f"{'metric':<{width}}  {'A (no reasoner)':>16}  {'B (bridge)':>16}")
    for key in keys:
        print(f"{key:<{width}}  {str(a.get(key)):>16}  {str(b.get(key)):>16}")
    print(f"\nPRIMARY scene advances  A={a['scene_advances']}  "
          f"B={b['scene_advances']}  two-sided binomial p="
          f"{primary['binomial_p']}")
    print(f"first advance A={a['first_advance_tick']} "
          f"B={b['first_advance_tick']}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
