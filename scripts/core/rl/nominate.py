"""Run a nominator over a run's remembered experience, offline.

The same call practice.py makes on a background thread, driven by hand
so a nomination can be inspected before a fleet is spent on it. Writes
the rung, the full evidence, and a contact sheet of the finalists --
because the one thing a reasoner's own score cannot tell you is whether
it bound its words to the right picture.

  .venv/Scripts/python.exe scripts/core/rl/nominate.py --run smoke
  .venv/Scripts/python.exe scripts/core/rl/nominate.py --run smoke \
      --nominator frontier
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.bridge import NominatorSettings, load_nominator  # noqa: E402
from rl.config import Config, parse_set_args  # noqa: E402
from rl.experience import ExperienceDeck  # noqa: E402


def log(message: str) -> None:
    print(f"[nominate {time.strftime('%H:%M:%S')}] {message}", flush=True)


def contact_sheet(report: dict, deck: ExperienceDeck, path: Path) -> None:
    from PIL import Image, ImageDraw

    names = [row["frame"] for row in report.get("finalists", [])]
    by_name = {row.frame.name: row for row in deck.rows}
    tiles = [by_name[name] for name in names if name in by_name]
    if not tiles:
        return
    images = [Image.open(row.frame).convert("RGB") for row in tiles]
    w, h = images[0].size
    sheet = Image.new("RGB", (w * len(images), h + 22), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, (image, row) in enumerate(zip(images, tiles)):
        sheet.paste(image, (i * w, 22))
        evidence = report["finalists"][i]
        draw.text((i * w + 4, 6),
                  f"{i+1}: p={evidence['p']:.2f} inv={evidence['inverse_pass']:.2f}"
                  f" rel={evidence['relevance']:.2f}", fill=(230, 230, 230))
    sheet.save(path)


def main(argv: list[str]) -> int:
    overrides = parse_set_args(argv)
    if "--run" in argv:
        overrides["run_name"] = argv[argv.index("--run") + 1]
    if "--nominator" in argv:
        overrides["nominator"] = argv[argv.index("--nominator") + 1]
    config = Config.from_overrides(overrides)

    deck = ExperienceDeck.load(config.run_dir / "experience")
    if not len(deck):
        raise SystemExit(f"no experience under {config.run_dir / 'experience'}")
    counts = deck.scenes()
    order = deck.discovery_order()
    log(f"{len(deck)} frames; scenes (discovery order): "
        + ", ".join(f"{s}x{counts[s]}" for s in order))

    scene = order[-1]
    if "--scene" in argv:
        scene = tuple(int(v) for v in argv[argv.index("--scene") + 1].split(","))
    log(f"nominating for scene {scene} ({counts.get(scene, 0)} frames), "
        f"nominator={config.nominator}")

    nominator = load_nominator(
        config.nominator, log=log,
        settings=NominatorSettings(
            plan_rounds=int(config.bridge_plan_rounds),
            candidates=int(config.bridge_candidates),
            coarse_votes=int(config.bridge_coarse_votes),
            fine_votes=int(config.bridge_fine_votes),
            admit_p=float(config.bridge_admit_p)))
    origin = deck.in_scene(scene).rows[0].position
    started = time.perf_counter()
    rung = nominator.nominate(deck, scene, origin, seed=int(config.seed))
    elapsed = time.perf_counter() - started

    report = dict(getattr(nominator, "last_report", {}))
    report["wall_s"] = round(elapsed, 1)
    report["rung"] = None if rung is None else rung.meta()
    out = config.run_dir / f"nomination-{config.nominator}.json"
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    if report.get("finalists"):
        try:
            contact_sheet(report, deck,
                          config.run_dir / f"nomination-{config.nominator}.png")
        except Exception as error:
            log(f"contact sheet skipped: {error}")

    if rung is None:
        log(f"NO RUNG after {elapsed:.0f}s -- {report.get('reason')}")
    else:
        log(f"RUNG '{rung.label}' at {tuple(round(v) for v in rung.position)} "
            f"scene={rung.scene} in {elapsed:.0f}s")
        log(f"  {rung.source}")
        log(f"  evidence {json.dumps(rung.evidence)}")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
