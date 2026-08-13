"""THE VERDICT: what the judged pairs actually say, in one command.

Read this before quoting any number out of it.

THREE TESTS, IN ORDER OF HOW MUCH THEY ASSUME.

  1. THE KILL CONDITION, as pre-registered. Binary accuracy of the
     symmetrised judgement against the telemetry-derived right answer, by
     family and by horizon, with 95% intervals. `rl.calibrate` owns the
     rule; this only prints it.
  2. THE CONTINUOUS TEST, which exists because the binary one throws
     information away. Every calibration pair has a MARGIN -- how much
     closer to the reference one branch ended than the other -- and the
     judgement has a MAGNITUDE. If the reasoner is reading consequences
     at all, m should grow with the margin. Spearman over all pairs with
     a margin has more power at small n than accuracy over the same
     pairs, and a permutation null is used rather than a t-distribution
     because n is small and m is not normal.
  3. THE BIAS ACCOUNTING. `bias` is the half the symmetrisation
     discards. Reporting mean |bias| against mean |m| says how much of
     each call was presentation order, and reporting the fraction of
     sign-agreeing pairs says how much the literal
     "sign-unstable => discard" rule would have thrown away.

WHAT THIS CANNOT DO. It cannot rescue a family the substrate does not
supply. If `strong` is empty the verdict is `insufficient_strong`, and
the directional families that remain rest on the assumption that the
mined reference is on the route -- weaker evidence, reported as such.

  .venv/Scripts/python.exe scripts/core/rl/csad_report.py \\
      --labels runs/v3/labels/<name> --forks runs/v3/forks/<name>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl import REPO  # noqa: E402
from rl.calibrate import kill_check, score  # noqa: E402


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(x):
        order = np.argsort(x)
        out = np.empty_like(order, dtype=np.float64)
        out[order] = np.arange(len(x), dtype=np.float64)
        return out

    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = float(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else 0.0


def continuous_test(rows: list[dict], seed: int = 0,
                    permutations: int = 2000) -> dict:
    """Does |m| track HOW MUCH better the truth says one branch was?

    The signed margin is `truth * margin`: positive when branch i is the
    better one by that much. A reasoner reading consequences should
    produce m that correlates with it. Permutation null, because n is
    small and m is not normal.
    """

    usable = [r for r in rows
              if r.get("usable") and float(r.get("truth", 0.0)) != 0.0
              and r.get("margin") is not None]
    if len(usable) < 8:
        return {"n": len(usable), "verdict": "insufficient"}
    m = np.array([float(r["m"]) for r in usable], dtype=np.float64)
    signed = np.array([float(r["truth"]) * float(r["margin"])
                       for r in usable], dtype=np.float64)
    observed = _spearman(m, signed)
    rng = np.random.default_rng(seed)
    null = np.array([_spearman(rng.permutation(m), signed)
                     for _ in range(int(permutations))])
    # Two-sided, +1 for the observed value itself.
    p = float((np.abs(null) >= abs(observed)).sum() + 1) / (permutations + 1)
    return {"n": len(usable), "spearman": round(observed, 4),
            "permutation_p": round(p, 4),
            "null_sd": round(float(null.std()), 4),
            "beats_null": bool(p < 0.05)}


def bias_accounting(rows: list[dict]) -> dict:
    """How much of each call was presentation order rather than content."""

    usable = [r for r in rows if r.get("usable")]
    if not usable:
        return {"n": 0}
    bias = np.array([abs(float(r.get("bias", 0.0))) for r in usable])
    content = np.array([abs(float(r.get("m", 0.0))) for r in usable])
    agreeing = sum(1 for r in rows if r.get("unstable"))
    return {
        "n": len(usable),
        "mean_abs_bias": round(float(bias.mean()), 3),
        "mean_abs_m": round(float(content.mean()), 3),
        "bias_over_content": round(float(bias.mean()
                                         / max(content.mean(), 1e-9)), 2),
        "sign_agreeing_pairs": agreeing,
        "sign_agreeing_fraction": round(agreeing / max(len(rows), 1), 3),
        "note": (
            "sign_agreeing_fraction is exactly what the literal "
            "'sign-unstable => discard' rule would have thrown away; it is "
            "high whenever the order bias exceeds the content, which is a "
            "fact about the model and not about the pair"),
    }


def report(labels: Path, forks: Path | None = None, seed: int = 0) -> dict:
    path = Path(labels) / "labels.jsonl"
    if not path.exists():
        raise SystemExit(f"no labels at {path}")
    rows = [json.loads(line) for line in
            path.read_text(encoding="ascii").splitlines() if line.strip()]
    calibration = score(rows)
    out = {
        "module": "csad-report",
        "labels": str(labels),
        "forks": str(forks) if forks else None,
        "rows": len(rows),
        "usable": sum(1 for r in rows if r.get("usable")),
        "refused": {
            "truncated": sum(1 for r in rows if r.get("reason") == "truncated"),
            "tie": sum(1 for r in rows if r.get("reason") == "tie"),
            "other": sum(1 for r in rows if not r.get("usable")
                         and r.get("reason") not in ("truncated", "tie")),
        },
        "calibration": calibration,
        "kill": kill_check(calibration),
        "continuous": continuous_test(rows, seed=seed),
        "bias": bias_accounting(rows),
        "judge_seconds_per_pair": round(float(np.mean(
            [float(r.get("seconds", 0.0)) for r in rows] or [0.0])), 1),
    }
    return out


def main(argv: list[str]) -> int:
    def arg(name: str, default):
        if name in argv:
            return type(default)(argv[argv.index(name) + 1])
        return default

    labels = Path(arg("--labels", str(REPO / "runs/v3/labels/dev")))
    forks_arg = arg("--forks", "")
    out = report(labels, Path(forks_arg) if forks_arg else None,
                 seed=arg("--seed", 0))
    destination = Path(arg("--out", str(labels / "report.json")))
    destination.write_text(json.dumps(out, indent=1), encoding="ascii")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = ["bias_accounting", "continuous_test", "report"]
