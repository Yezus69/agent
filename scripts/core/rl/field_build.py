"""Score a run's frames for a named thing and fit the prominence field.

This is the async half of the bridge, run as a batch: the reasoner
never sees a control loop, only a directory of frames the agent already
produced. Reports the per-frame fit and the cell-averaged fit side by
side, because the difference between them IS the claim -- per-frame is
pose-dominated noise, cell-averaged marginalises the pose out.

  .venv/Scripts/python.exe scripts/core/rl/field_build.py --run smoke
  .venv/Scripts/python.exe scripts/core/rl/field_build.py --run smoke \
      --cell 600 --votes 1 --max-frames 800
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.config import Config, parse_set_args  # noqa: E402
from rl.experience import ExperienceDeck  # noqa: E402
from rl.field import (  # noqa: E402
    PROMINENCE_TEMPLATE, affine_r2, build_field, parse_prominence,
    permutation_p)


def log(message: str) -> None:
    print(f"[field {time.strftime('%H:%M:%S')}] {message}", flush=True)


def arg(argv, name, default=None, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


def main(argv: list[str]) -> int:
    from vlm import LlamaVLM

    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    config = Config.from_overrides(overrides)
    cell = arg(argv, "--cell", 600.0, float)
    votes = arg(argv, "--votes", 1, int)
    max_frames = arg(argv, "--max-frames", 1200, int)
    per_cell = arg(argv, "--per-cell", 3, int)
    statement = arg(argv, "--statement")

    deck = ExperienceDeck.load(config.run_dir / "experience")
    if not len(deck):
        raise SystemExit(f"no experience under {config.run_dir}")
    scene = deck.discovery_order()[-1]
    if "--scene" in argv:
        scene = tuple(int(v) for v in arg(argv, "--scene").split(","))
    in_scene = deck.in_scene(scene)
    rows = in_scene.spread(max_frames, seed=int(config.seed))
    log(f"{len(deck)} frames; scoring {len(rows)} in scene {scene}")

    if statement is None:
        path = config.run_dir / "nomination-gemma.json"
        statement = json.loads(path.read_text(encoding="utf-8"))["ground"][
            "statement"]
    log(f"statement: {statement!r}  (cell {cell:.0f}, {votes} vote/frame)")

    vlm = LlamaVLM(thinking=False)
    prompt = PROMINENCE_TEMPLATE.format(statement=statement)
    started = time.perf_counter()
    scores = []
    for index, row in enumerate(rows):
        total = 0.0
        for vote in range(votes):
            total += parse_prominence(
                vlm._generate([row.frame], prompt, 8,
                              salt=f"prom-{index}-{vote}"))
        scores.append(total / votes)
        if index and index % 100 == 0:
            rate = (time.perf_counter() - started) / index
            log(f"  {index}/{len(rows)}  {rate * 1000:.0f} ms/frame  "
                f"eta {rate * (len(rows) - index):.0f}s")
    scores = np.array(scores)
    elapsed = time.perf_counter() - started

    positions = np.array([row.position for row in rows])
    raw_r2, _ = affine_r2(positions, scores)
    raw_p = permutation_p(positions, scores, seed=int(config.seed))
    log(f"PER-FRAME  R2={raw_r2:.4f} p={raw_p:.4f}  "
        f"(pose-dominated; this is the thing binning has to beat)")

    report = {"module": "field_build", "run": config.run_name,
              "statement": statement, "scene": list(scene), "cell": cell,
              "votes": votes, "n_frames": len(rows),
              "wall_s": round(elapsed, 1),
              "ms_per_frame": round(1000 * elapsed / max(1, len(rows)), 1),
              "per_frame": {"r2": round(raw_r2, 4), "p": round(raw_p, 4),
                            "mean": round(float(scores.mean()), 4),
                            "nonzero": int((scores > 0).sum())},
              "binned": {}}

    best = None
    for candidate in sorted({cell, 300.0, 450.0, 600.0, 900.0, 1200.0}):
        field = build_field(rows, scores, statement, scene, candidate,
                            min_frames_per_cell=per_cell,
                            seed=int(config.seed),
                            source=f"field:{config.run_name}:{len(rows)}f")
        if field is None:
            log(f"  cell {candidate:5.0f}: too few populated cells")
            continue
        stats = field.stats
        log(f"  cell {candidate:5.0f}: R2={stats.r2:.4f} "
            f"p={stats.p_permutation:.4f} cells={stats.cells} "
            f"frames={stats.frames} span={stats.span:.3f}")
        report["binned"][str(int(candidate))] = stats.meta()
        if best is None or (stats.p_permutation, -stats.r2) < \
                (best.stats.p_permutation, -best.stats.r2):
            best = field

    if best is not None:
        report["chosen"] = best.stats.meta() | {"cell": best.cell}
        best.save(config.run_dir / "field.json")
        log(f"CHOSEN cell {best.cell:.0f}: R2={best.stats.r2:.4f} "
            f"p={best.stats.p_permutation:.4f}; wrote field.json")
        # where the field says to go, in the agent's own state space
        top = np.argsort(-best.values)[:3]
        for i in top:
            log(f"  high cell {np.round(best.centres[i]).astype(int)} "
                f"= {best.values[i]:.3f}")
        low = np.argsort(best.values)[:2]
        for i in low:
            log(f"   low cell {np.round(best.centres[i]).astype(int)} "
                f"= {best.values[i]:.3f}")

    out = config.run_dir / "field-build.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"wrote {out} ({elapsed:.0f}s, "
        f"{report['ms_per_frame']:.0f} ms/frame)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
