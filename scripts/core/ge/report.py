"""Curves and session report for an archive run.

Reads metrics.jsonl (+ any eval/*/eval.json) and renders the
improvement-with-compute evidence: archive depth and coverage over
wall-clock, scene arrivals, altitude-by-scene (evaluator-side), and the
fresh-boot policy comparison across checkpoints.

Usage: python scripts/core/ge/report.py --run runs/ge/main
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    run = Path(arg("--run"))
    out = run / "report"
    out.mkdir(exist_ok=True)

    rows = []
    for line in open(run / "metrics.jsonl", encoding="ascii"):
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    if not rows:
        print("no metrics")
        return 1

    t = [r["wall_s"] / 60 for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0][0].plot(t, [r["max_depth"] for r in rows], lw=2)
    axes[0][0].set_title("deepest lineage (decisions from power-on root)")
    axes[0][1].plot(t, [r["cells"] for r in rows], lw=2, label="cells")
    axes[0][1].plot(t, [r["anchors"] for r in rows], lw=2, label="anchors")
    axes[0][1].legend()
    axes[0][1].set_title("archive size")
    scene_keys = sorted({k for r in rows
                         for k in r.get("anchors_by_scene_eval", {})})
    for key in scene_keys:
        axes[1][0].plot(
            t, [r.get("anchors_by_scene_eval", {}).get(key, 0) for r in rows],
            lw=2, label=f"scene {key}")
    axes[1][0].legend(fontsize=7)
    axes[1][0].set_title("anchors per scene (evaluator-side)")
    for key in scene_keys:
        axes[1][1].plot(
            t, [r.get("peak_y_by_scene_eval", {}).get(key) for r in rows],
            lw=2, label=f"scene {key}")
    axes[1][1].legend(fontsize=7)
    axes[1][1].set_title("peak altitude per scene (evaluator-side)")
    for row in axes:
        for ax in row:
            ax.set_xlabel("minutes")
            ax.grid(alpha=0.3)
    fig.suptitle(f"archive run: {run.name}")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)

    evals = []
    for path in sorted(run.glob("eval/*/eval.json")):
        try:
            e = json.loads(path.read_text(encoding="ascii"))
            evals.append({"tag": path.parent.name, "arm": e.get("arm"),
                          "checkpoint": e.get("checkpoint"),
                          "median_max_displacement":
                              e.get("median_max_displacement"),
                          "scenes": sorted({s for r in e.get("rows", [])
                                            for s in
                                            r.get("scenes_visited", [])}),
                          "date": e.get("date")})
        except Exception:
            continue
    if evals:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        tags = [e["tag"] for e in evals]
        vals = [e["median_max_displacement"] or 0 for e in evals]
        colors = ["#999999" if e["arm"] == "babble" else "#2b6cb0"
                  for e in evals]
        ax.bar(range(len(tags)), vals, color=colors)
        ax.set_xticks(range(len(tags)), tags, rotation=20, fontsize=8)
        ax.set_title("fresh-boot evaluation: median max displacement "
                     "(gray = babble control)")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(out / "evals.png", dpi=110)

    summary = {"metrics_rows": len(rows), "final": rows[-1], "evals": evals}
    (out / "summary.json").write_text(json.dumps(summary, indent=1),
                                      encoding="ascii")
    print(json.dumps({"final": rows[-1], "evals": evals}, indent=1)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
