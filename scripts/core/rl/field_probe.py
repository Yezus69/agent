"""Which question turns a named thing into a DIRECTION?

The nomination pilot exposed the real problem. Asked to name what to
head for, the reasoner said "the castle entrance" and bound it to the
right frames -- but a frame's telemetry position is where the AGENT
stood while looking at the thing, not where the thing is. Every frame
in that run shows the castle from far away, because the agent has never
been near it. Binding alone therefore nominates a target the agent has
already reached: useless.

A point is the wrong representation. A FIELD is the right one. If the
reasoner's per-frame score varies with how near the agent is to the
named thing, then regressing that score onto the adapter's abstract
position gives a scalar field whose GRADIENT points at the thing --
dense everywhere the agent has been, evaluable in microseconds, and
still pointing the right way at the edge of the visited region, which
is exactly where a target drawn from experience cannot help.

So: does such a field exist? This measures three question forms over
one run's frames and reports, for each, whether the scores have real
spatial structure (R^2 of an affine fit, and a permutation null) or
are noise. No ground truth is needed for that comparison, and none is
available: nobody may type where the door is.

  .venv/Scripts/python.exe scripts/core/rl/field_probe.py --run smoke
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

# Three ways to ask about one named thing. The first is what the bridge
# does today (visibility); the other two are candidates for a signal
# that varies with distance rather than merely with line of sight.
FORMS = {
    "visible": ("Does this image clearly show {statement}? Answer with "
                "exactly YES or NO.", "yesno"),
    "near": ("In this image, is the player standing CLOSE to {statement} "
             "-- near enough to touch it within a few steps? Answer with "
             "exactly YES or NO.", "yesno"),
    "size": ("How much of this image is taken up by {statement}? Answer "
             "with a single number from 0 (not visible at all) to 10 "
             "(fills the view). Answer with only the number.", "number"),
}

_YES = re.compile(r"\s*YES", re.IGNORECASE)
_NUM = re.compile(r"\b(10|\d)\b")


def parse(reply: str, kind: str) -> float:
    if kind == "yesno":
        return float(bool(_YES.match(reply.strip())))
    match = _NUM.search(reply)
    return float(match.group(1)) / 10.0 if match else 0.0


def affine_r2(positions: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray]:
    """Least-squares affine fit of score onto position. R^2 and gradient."""

    design = np.hstack([positions, np.ones((len(positions), 1))])
    coefficients, *_ = np.linalg.lstsq(design, scores, rcond=None)
    predicted = design @ coefficients
    residual = float(((scores - predicted) ** 2).sum())
    total = float(((scores - scores.mean()) ** 2).sum())
    r2 = 0.0 if total <= 1e-12 else 1.0 - residual / total
    return r2, coefficients[:-1]


def permutation_null(positions: np.ndarray, scores: np.ndarray,
                     draws: int = 400, seed: int = 0) -> float:
    """P(R^2 this high | scores unrelated to where they were taken)."""

    rng = np.random.default_rng(seed)
    observed, _ = affine_r2(positions, scores)
    hits = 0
    for _ in range(draws):
        shuffled = rng.permutation(scores)
        null, _ = affine_r2(positions, shuffled)
        hits += int(null >= observed)
    return (hits + 1) / float(draws + 1)


def main(argv: list[str]) -> int:
    from vlm import LlamaVLM

    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    config = Config.from_overrides(overrides)
    n_frames = int(argv[argv.index("--frames") + 1]) if "--frames" in argv \
        else 40
    votes = int(argv[argv.index("--votes") + 1]) if "--votes" in argv else 5
    statement = argv[argv.index("--statement") + 1] if "--statement" in argv \
        else None

    deck = ExperienceDeck.load(config.run_dir / "experience")
    scene = deck.discovery_order()[-1]
    in_scene = deck.in_scene(scene)
    rows = in_scene.spread(n_frames, seed=int(config.seed))
    print(f"{len(deck)} frames; probing {len(rows)} in scene {scene}",
          flush=True)

    vlm = LlamaVLM(thinking=False)
    if statement is None:
        # Take the statement the bridge itself nominated, so this
        # measures the bridge's own words, not mine.
        path = config.run_dir / "nomination-gemma.json"
        statement = json.loads(path.read_text(encoding="utf-8"))["ground"][
            "statement"]
    print(f"statement: {statement!r}", flush=True)

    positions = np.array([row.position for row in rows], dtype=np.float64)
    report: dict = {"module": "field_probe", "run": config.run_name,
                    "statement": statement, "scene": list(scene),
                    "n_frames": len(rows), "votes": votes, "forms": {}}
    started = time.perf_counter()

    for form, (template, kind) in FORMS.items():
        prompt = template.format(statement=statement)
        scores = []
        for index, row in enumerate(rows):
            total = 0.0
            for vote in range(votes):
                total += parse(vlm._generate([row.frame], prompt, 8,
                                             salt=f"{form}-{index}-{vote}"),
                               kind)
            scores.append(total / votes)
        scores = np.array(scores)
        r2, gradient = affine_r2(positions, scores)
        p_value = permutation_null(positions, scores, seed=int(config.seed))
        unit = gradient / (np.linalg.norm(gradient) + 1e-12)
        order = np.argsort(-scores)
        report["forms"][form] = {
            "r2": round(r2, 4), "p_permutation": round(p_value, 4),
            "gradient_unit": [round(float(v), 3) for v in unit],
            "mean": round(float(scores.mean()), 3),
            "std": round(float(scores.std()), 3),
            "n_nonzero": int((scores > 0).sum()),
            "top": [{"frame": rows[i].frame.name, "score": round(float(scores[i]), 2),
                     "position": [round(float(v)) for v in rows[i].position]}
                    for i in order[:5]],
            "bottom": [{"frame": rows[i].frame.name,
                        "score": round(float(scores[i]), 2),
                        "position": [round(float(v)) for v in rows[i].position]}
                       for i in order[-5:]],
            "scores": [round(float(s), 3) for s in scores],
        }
        print(f"[{form:8s}] R2={r2:.3f} p={p_value:.4f} "
              f"mean={scores.mean():.2f} sd={scores.std():.2f} "
              f"grad={np.round(unit, 2)} "
              f"({time.perf_counter() - started:.0f}s)", flush=True)

        try:
            from PIL import Image, ImageDraw
            picks = list(order[:4]) + list(order[-4:])
            tiles = [Image.open(rows[i].frame).convert("RGB") for i in picks]
            w, h = tiles[0].size
            sheet = Image.new("RGB", (w * 4, (h + 18) * 2), (16, 16, 16))
            draw = ImageDraw.Draw(sheet)
            for slot, (tile, i) in enumerate(zip(tiles, picks)):
                x, y = (slot % 4) * w, (slot // 4) * (h + 18)
                sheet.paste(tile, (x, y + 18))
                draw.text((x + 4, y + 4),
                          f"{scores[i]:.2f} @ "
                          f"{tuple(int(v) for v in rows[i].position)}",
                          fill=(235, 235, 235))
            sheet.save(config.run_dir / f"field-{form}.png")
        except Exception as error:
            print(f"  sheet skipped: {error}", flush=True)

    report["wall_s"] = round(time.perf_counter() - started, 1)
    out = config.run_dir / "field-probe.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out} in {report['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
