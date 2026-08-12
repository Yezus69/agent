"""Offline: turn a run's experience into a dense pixel potential.

The whole asynchronous half of the bridge, as one batch job. The
reasoner is nowhere near a control loop; it reads a directory of frames
the agent already produced.

  ELICIT   generic templates over the agent's own frames -> candidate
           referents, in the reasoner's own words.
  SELECT   label a sample of frames for each candidate and keep the one
           whose labels actually SPREAD. This is the whole selection
           rule and it needs no game knowledge: a referent everything
           scores 0 on cannot steer anything, however right the words
           are. Measured: the reasoner's own first choice was a door --
           correct, and useless, at 0.042 mean with every frame 0 or 1
           out of 10.
  LABEL    score the full corpus for the winner.
  DISTIL   fit pixels -> score and report HELD-OUT skill against the
           predict-the-mean null.

  .venv/Scripts/python.exe scripts/core/rl/distil.py --run explore
  .venv/Scripts/python.exe scripts/core/rl/distil.py --run explore \
      --out runs/v3/potential.pt --max-frames 3000
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from rl.config import Config, parse_set_args  # noqa: E402
from rl.experience import ExperienceDeck  # noqa: E402
from rl.field import (  # noqa: E402
    PROMINENCE_TEMPLATE, REFERENT_TEMPLATE, label_stats, parse_prominence,
    train_potential)
from rl.vecenv import downscale  # noqa: E402

SELECT_SAMPLE = 96          # frames per candidate in the selection pass


def log(message: str) -> None:
    print(f"[distil {time.strftime('%H:%M:%S')}] {message}", flush=True)


def arg(argv, name, default=None, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


def elicit(vlm, deck, rounds: int, deck_size: int, seed: int) -> dict:
    """Candidate referents, in the reasoner's own words. Generic prompts."""

    pool = deck.spread(rounds * deck_size, seed=seed)
    landmarks: dict[str, int] = {}
    targets: dict[str, int] = {}
    games: list[str] = []
    replies = []
    for index in range(rounds):
        frames = [row.frame for row in pool[index::rounds]][:deck_size]
        if not frames:
            continue
        reply = vlm._generate(frames, REFERENT_TEMPLATE.format(n=len(frames)),
                              192, salt=f"referent-{seed}-{index}")
        replies.append(reply)
        for line in reply.splitlines():
            key, _, value = line.partition(":")
            value = value.strip().rstrip(".")
            if not value or len(value) > 110:
                continue
            bucket = {"GAME": games, "LANDMARK": landmarks,
                      "TARGET": targets}.get(key.strip().upper())
            if bucket is None:
                continue
            if isinstance(bucket, list):
                bucket.append(value)
            else:
                bucket[value] = bucket.get(value, 0) + 1
    return {"games": games, "landmarks": landmarks, "targets": targets,
            "replies": replies}


def score_frames(vlm, rows, statement: str, tag: str, votes: int = 1,
                 progress: int = 250) -> np.ndarray:
    prompt = PROMINENCE_TEMPLATE.format(statement=statement)
    started = time.perf_counter()
    scores = []
    for index, row in enumerate(rows):
        total = 0.0
        for vote in range(votes):
            total += parse_prominence(
                vlm._generate([row.frame], prompt, 8,
                              salt=f"{tag}-{index}-{vote}"))
        scores.append(total / votes)
        if progress and index and index % progress == 0:
            rate = (time.perf_counter() - started) / index
            log(f"    {index}/{len(rows)}  eta "
                f"{rate * (len(rows) - index):.0f}s")
    return np.array(scores, dtype=np.float32)


def main(argv: list[str]) -> int:
    from PIL import Image

    from vlm import LlamaVLM

    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    config = Config.from_overrides(overrides)
    max_frames = arg(argv, "--max-frames", 3000, int)
    votes = arg(argv, "--votes", 1, int)
    steps = arg(argv, "--steps", 800, int)
    out = Path(arg(argv, "--out", str(config.run_dir / "potential.pt")))
    device = arg(argv, "--device", "cpu")

    deck = ExperienceDeck.load(config.run_dir / "experience")
    if not len(deck):
        raise SystemExit(f"no experience under {config.run_dir}")
    scene = deck.discovery_order()[-1]
    if "--scene" in argv:
        scene = tuple(int(v) for v in arg(argv, "--scene").split(","))
    in_scene = deck.in_scene(scene)
    log(f"{len(deck)} frames, scene {scene} has {len(in_scene)}")

    vlm = LlamaVLM(thinking=False)
    report: dict = {"module": "distil", "run": config.run_name,
                    "scene": list(scene), "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
    started = time.perf_counter()

    # -- ELICIT -------------------------------------------------------
    elicited = elicit(vlm, in_scene, int(config.bridge_plan_rounds), 8,
                      int(config.seed))
    report["elicited"] = elicited
    log(f"game: {elicited['games'][:2]}")
    log(f"landmarks: {elicited['landmarks']}")
    log(f"targets: {elicited['targets']}")

    candidates = [text for text, _n in sorted(elicited["landmarks"].items(),
                                              key=lambda kv: -kv[1])][:3]
    candidates += [text for text, _n in sorted(elicited["targets"].items(),
                                               key=lambda kv: -kv[1])][:2]
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        raise SystemExit("the reasoner named no referent")

    # -- SELECT -------------------------------------------------------
    sample = in_scene.spread(SELECT_SAMPLE, seed=int(config.seed) + 1)
    selection = []
    for index, text in enumerate(candidates):
        scores = score_frames(vlm, sample, text, f"sel{index}", votes=1,
                              progress=0)
        stats = label_stats(scores)
        selection.append({"statement": text, **stats.meta()})
        log(f"  candidate {text!r:46s} mean={stats.mean:.3f} "
            f"sd={stats.std:.3f} nonzero={stats.nonzero:.2f} "
            f"usable={stats.usable}")
    report["selection"] = selection
    usable = [row for row in selection if row["usable"]]
    if not usable:
        report["chosen"] = None
        (config.run_dir / "distil.json").write_text(
            json.dumps(report, indent=1), encoding="utf-8")
        log("NO USABLE REFERENT: every candidate's labels were flat. "
            "The bridge has nothing to distil and says so.")
        return 2
    # Widest spread wins: that is the gradient the policy will chase.
    chosen = max(usable, key=lambda row: row["std"])
    statement = chosen["statement"]
    report["chosen"] = chosen
    log(f"CHOSEN referent {statement!r} (sd {chosen['std']:.3f})")

    # -- LABEL --------------------------------------------------------
    rows = in_scene.spread(max_frames, seed=int(config.seed))
    log(f"labelling {len(rows)} frames ({votes} vote each)")
    scores = score_frames(vlm, rows, statement, "label", votes=votes)
    stats = label_stats(scores)
    report["labels"] = stats.meta()
    report["label_wall_s"] = round(time.perf_counter() - started, 1)
    log(f"labels: mean={stats.mean:.3f} sd={stats.std:.3f} "
        f"nonzero={stats.nonzero:.2f} in {report['label_wall_s']:.0f}s")

    # -- DISTIL -------------------------------------------------------
    size = int(config.obs_size)
    images = np.stack([
        downscale(np.asarray(Image.open(row.frame).convert("RGB")), size)
        for row in rows])
    log(f"training the potential on {images.shape} at {size}px, "
        f"device={device}")
    potential, fit = train_potential(
        images, scores, size, device=device, steps=steps,
        seed=int(config.seed), statement=statement, log=log)
    report["fit"] = fit
    log(f"held-out: mse {fit['test_mse']:.5f} vs mean-null "
        f"{fit['baseline_mse']:.5f} -> skill {fit['skill']:.3f}, "
        f"pearson {fit['test_pearson']:.3f}")

    potential.save(out)
    report["potential"] = str(out)
    report["wall_s"] = round(time.perf_counter() - started, 1)
    (config.run_dir / "distil.json").write_text(json.dumps(report, indent=1),
                                                encoding="utf-8")
    log(f"wrote {out} and distil.json in {report['wall_s']:.0f}s")

    if fit["skill"] < 0.15 or fit["test_pearson"] < 0.4:
        log("WEAK POTENTIAL: the regressor barely beats predicting the "
            "mean. Shaping with it would be shaping with noise.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
