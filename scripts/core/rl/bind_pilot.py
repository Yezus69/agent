"""Pilot: can the reasoner GROUND its own objective in the agent's frames?

The probe measured two things about this reasoner:
  * it recognises the game unprompted from the agent's own frames;
  * open-ended "which of these shows the way onward" is unstable --
    5 draws on one deck picked 6/4/4/1/8, i.e. chance over 8.

findings.md already separates those cases: RANKING is at chance,
BINDING a NAMED thing to a frame runs ~0.9. So the bridge cannot ask
"where should I go"; it must ask "the model names a thing, then which
frame shows THAT thing". This script measures whether the second
question survives the temperature-1.0 sampling the model requires.

Two stages, both generic (no game, no object, named by us):
  PLAN   deck of the agent's own frames -> the model's own ordered list
         of concrete things to head for.
  BIND   one statement, every candidate frame, V yes/no votes each ->
         a vote fraction per frame; admission needs an absolute score,
         a margin over the field, and an inverse check.

  .venv/Scripts/python.exe scripts/core/rl/bind_pilot.py --frames <dir>
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[3]

PLAN = (
    "The attached {n} images are places a player has actually stood in "
    "one video game, shown in no particular order. If you recognise the "
    "game, name it. Then, from your own knowledge of that game, list the "
    "concrete VISIBLE things or places the player should head for next, "
    "most immediate first, to make progress. Each item must be a "
    "physical thing in the 3D world that could be seen on screen -- "
    "never an interface element, never an abstract goal. Reply as:\n"
    "GAME: <name or unknown>\n"
    "1. <thing to head for>\n2. <thing>\n3. <thing>\n4. <thing>"
)

MERGE = (
    "Several observers watched a player explore one video game and each "
    "suggested what to head for next. Their suggestions:\n{items}\n\n"
    "Produce the single best ordered list of at most 4 concrete VISIBLE "
    "things to head for, most immediate first. Merge duplicates. Each "
    "line must name a physical thing in the 3D world. Reply with only "
    "the numbered lines."
)

BIND = "Does this image clearly show {statement}? Answer with exactly YES or NO."
INVERSE = (
    "Look at this image. Is it TRUE that there is no {statement} anywhere "
    "in view? Answer with exactly YES or NO."
)


def yes(reply: str) -> bool:
    return bool(re.match(r"\s*YES", reply.strip(), re.IGNORECASE))


def spread(paths: list[Path], count: int) -> list[Path]:
    stride = max(1, len(paths) // count)
    return paths[::stride][:count]


def vote(vlm, image, prompt: str, votes: int, tag: str) -> float:
    hits = 0
    for v in range(votes):
        reply = vlm._generate([image], prompt, 8, salt=f"{tag}-{v}")
        hits += int(yes(reply))
    return hits / float(votes)


def main(argv: list[str]) -> int:
    from vlm import LlamaVLM

    frames_dir = Path(argv[argv.index("--frames") + 1]) if "--frames" in argv \
        else REPO / "runs" / "phase1c" / "capture" / "cap-s0g0"
    out_dir = Path(argv[argv.index("--out") + 1]) if "--out" in argv \
        else REPO / "runs" / "v3" / "bridge"
    n_cand = int(argv[argv.index("--candidates") + 1]) \
        if "--candidates" in argv else 40
    coarse_votes = int(argv[argv.index("--coarse") + 1]) \
        if "--coarse" in argv else 3
    fine_votes = int(argv[argv.index("--fine") + 1]) if "--fine" in argv else 9
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in frames_dir.rglob("*.jpg")) \
        + sorted(p for p in frames_dir.rglob("*.png"))
    if not files:
        raise FileNotFoundError(f"no frames under {frames_dir}")
    print(f"{len(files)} frames under {frames_dir}", flush=True)

    vlm = LlamaVLM(thinking=False)
    started = time.perf_counter()
    report: dict = {"module": "bind_pilot", "frames_dir": str(frames_dir),
                    "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "n_frames": len(files)}

    # -- PLAN: the model's own objectives, from several decks -----------
    plans, items = [], []
    for round_index in range(6):
        deck = spread(files[round_index::6], 8)
        reply = vlm._generate(deck, PLAN.format(n=len(deck)), 256,
                              salt=f"plan{round_index}-{time.time()}")
        plans.append(reply)
        for line in reply.splitlines():
            m = re.match(r"\s*(\d)[.)]\s*(.+)", line)
            if m and len(m.group(2).strip()) > 3:
                items.append(f"{m.group(1)}. {m.group(2).strip()}")
    report["plans"] = plans
    print("\n=== PLAN replies ===")
    for p in plans:
        print("-" * 60 + "\n" + p.strip())

    merged = vlm._generate([], MERGE.format(items="\n".join(items)), 200,
                           salt=f"merge-{time.time()}")
    statements = [re.sub(r"^\s*\d[.)]\s*", "", ln).strip()
                  for ln in merged.splitlines()
                  if re.match(r"\s*\d[.)]", ln)]
    report["merged"] = merged
    report["statements"] = statements
    print("\n=== MERGED ===\n" + merged.strip(), flush=True)
    if not statements:
        print("no statements parsed; aborting", flush=True)
        return 1

    # -- BIND: statement 1 against a spread of candidate frames ---------
    statement = statements[0]
    candidates = spread(files, n_cand)
    print(f"\n=== BIND '{statement}' over {len(candidates)} frames "
          f"({coarse_votes} coarse votes each) ===", flush=True)
    coarse = []
    for index, path in enumerate(candidates):
        p = vote(vlm, path, BIND.format(statement=statement), coarse_votes,
                 f"c{index}")
        coarse.append((p, path))
        if index % 10 == 0:
            print(f"  {index}/{len(candidates)} "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)
    coarse.sort(key=lambda row: -row[0])
    report["coarse_top"] = [{"p": p, "frame": str(f)} for p, f in coarse[:10]]
    report["coarse_hist"] = dict(Counter(round(p, 2) for p, _ in coarse))
    print("coarse histogram:", report["coarse_hist"], flush=True)

    finalists = [path for p, path in coarse[:6] if p > 0.0] or \
        [path for _p, path in coarse[:6]]
    fine = []
    for index, path in enumerate(finalists):
        p = vote(vlm, path, BIND.format(statement=statement), fine_votes,
                 f"f{index}")
        inv = vote(vlm, path, INVERSE.format(statement=statement), fine_votes,
                   f"i{index}")
        fine.append({"p": p, "inverse_no": 1.0 - inv, "frame": str(path)})
        print(f"  {path.name}: p={p:.2f} inverse_pass={1.0 - inv:.2f}",
              flush=True)
    fine.sort(key=lambda row: -(row["p"] + row["inverse_no"]))
    report["fine"] = fine
    report["statement"] = statement
    report["wall_s"] = round(time.perf_counter() - started, 1)

    path = out_dir / "bind-pilot.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")

    # A contact sheet of the finalists, so a human can check the binding
    # without the model's word for it.
    try:
        from PIL import Image
        tiles = [Image.open(row["frame"]).convert("RGB") for row in fine]
        if tiles:
            w, h = tiles[0].size
            sheet = Image.new("RGB", (w * len(tiles), h))
            for i, tile in enumerate(tiles):
                sheet.paste(tile, (i * w, 0))
            sheet.save(out_dir / "bind-pilot-finalists.png")
    except Exception as error:  # pragma: no cover - diagnostic only
        print(f"contact sheet skipped: {error}", flush=True)

    print(f"\nwrote {path} in {report['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
