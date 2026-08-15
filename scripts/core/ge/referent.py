"""System 2's lane: NAME what is worth approaching, BOX where it is.

The measured record this stands on: the VLM's naming and binding run at
~0.9 precision and its boxes distilled to a 0.992 detector; its ranking
is at chance and is not asked for. This module asks only the two good
questions, per frame:

  1. NAME: "what could a player walk toward here" -- open naming, the
     game knowledge entering the loop as words.
  2. BOX:  goalsetter's resolution-free box call, median of votes.

A (name, box) pair is a REFERENT: the mid-level intent a low-level
approach skill can consume as plain geometry. Per-game knowledge stays
in prompts; this module is game-blind.

Probe (scores boxes on the agent's own frames -- never done before):
  python scripts/core/ge/referent.py --frames <jpg> [<jpg> ...] \
      --out runs/ge/referent-probe
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image, ImageDraw

from rl.goalsetter import BOX_TEMPLATE, consensus_box, parse_box

NAME_TEMPLATE = (
    "This is a screenshot from a video game. Name up to three distinct "
    "visible things a player could walk toward -- landmarks, doors, "
    "openings, objects, paths. Short names only, one per line, most "
    "important first. If nothing is walkable-toward, reply NONE."
)


def log(message: str) -> None:
    print(f"[referent {time.strftime('%H:%M:%S')}] {message}", flush=True)


def name_referents(vlm, frame, max_names: int = 3,
                   salt: str = "") -> list[str]:
    reply = vlm._generate([frame], NAME_TEMPLATE, 64, salt=f"name-{salt}")
    names = []
    for line in (reply or "").splitlines():
        line = re.sub(r"^[\s\d\.\-\*\)]+", "", line).strip()
        if line and line.upper() != "NONE" and len(line) < 60:
            names.append(line)
    return names[:max_names]


def box_referent(vlm, frame, name: str, votes: int = 3,
                 salt: str = "") -> tuple | None:
    prompt = BOX_TEMPLATE.format(statement=name)
    boxes = []
    for v in range(votes):
        reply = vlm._generate([frame], prompt, 24, salt=f"box-{salt}-{v}")
        boxes.append(parse_box(reply))
    return consensus_box(boxes)


def annotate(frame_path: Path, referents: list[dict], out_path: Path) -> None:
    image = Image.open(frame_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    colors = ["#ff3333", "#33ff66", "#3399ff"]
    for i, r in enumerate(referents):
        if not r.get("box"):
            continue
        x0, y0, x1, y1 = r["box"]
        w, h = image.size
        draw.rectangle([x0 * w, y0 * h, x1 * w, y1 * h],
                       outline=colors[i % 3], width=3)
        draw.text((x0 * w + 3, max(0, y0 * h - 12)), r["name"][:28],
                  fill=colors[i % 3])
    image.save(out_path, quality=92)


def main(argv: list[str]) -> int:
    frames = []
    if "--frames" in argv:
        i = argv.index("--frames") + 1
        while i < len(argv) and not argv[i].startswith("--"):
            frames.append(Path(argv[i]))
            i += 1
    out = Path(argv[argv.index("--out") + 1] if "--out" in argv
               else "runs/ge/referent-probe")
    out.mkdir(parents=True, exist_ok=True)

    from vlm import LlamaVLM
    vlm = LlamaVLM(thinking=False)
    report = []
    for fi, frame in enumerate(frames):
        names = name_referents(vlm, str(frame), salt=f"{fi}")
        row = {"frame": str(frame), "referents": []}
        for ni, name in enumerate(names):
            box = box_referent(vlm, str(frame), name, salt=f"{fi}-{ni}")
            row["referents"].append({"name": name,
                                     "box": list(box) if box else None})
        annotate(frame, row["referents"], out / f"probe-{fi:02d}.jpg")
        log(f"{frame.name}: " + "; ".join(
            f"{r['name']}{' [boxed]' if r['box'] else ' [no box]'}"
            for r in row["referents"]))
        report.append(row)
    (out / "probe.json").write_text(json.dumps(report, indent=1),
                                    encoding="utf-8")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
