"""Throughput + capability probe for the async reasoner (design budget).

Answers three questions before any bridge is designed around Gemma:
  1. how long does one call cost, at 1 / 4 / 12 images?
  2. does the model recognise this game and area UNPROMPTED, from the
     agent's own frames alone (generic template, no game named)?
  3. can it PICK, among frames shown, the one that best shows the way
     onward -- the choice-among-shown pattern that is its measured
     strength, as opposed to the ranking pattern measured at chance?

Nothing here is part of the training stack. It is a measurement.

  .venv/Scripts/python.exe scripts/core/rl/gemma_probe.py --frames <dir>
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[3]


def pick_frames(directory: Path, count: int) -> list[Path]:
    files = sorted(p for p in directory.rglob("*.jpg"))
    files += sorted(p for p in directory.rglob("*.png"))
    if not files:
        raise FileNotFoundError(f"no frames under {directory}")
    stride = max(1, len(files) // count)
    return files[::stride][:count]


# Generic templates: they name NO game, NO object, NO objective. Every
# piece of game content in a reply is the model's own prior.
RECOGNISE = (
    "These are screenshots a player has actually visited in one video "
    "game. If you recognise the game and the specific area, name them. "
    "Then list, in order, the next few places or things a player should "
    "head for from here to make progress in this game. Be concrete and "
    "use at most 8 short lines."
)

PICK = (
    "The attached {n} images, numbered 1 to {n}, are places a player has "
    "actually stood in one video game. The player wants to make progress "
    "in this game. Pick the ONE image whose view best shows the way "
    "onward -- the direction or entrance the player should head for "
    "next. Reply with exactly three lines:\n"
    "PICK: <image number>\n"
    "TARGET: <short description of the visible thing to head for>\n"
    "WHY: <one sentence from your own knowledge of this game>"
)


def main(argv: list[str]) -> int:
    from vlm import LlamaVLM

    frames_dir = Path(argv[argv.index("--frames") + 1]) if "--frames" in argv \
        else REPO / "runs" / "phase1c" / "capture" / "cap-s0g0"
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv \
        else REPO / "runs" / "v3" / "bridge" / "gemma-probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    vlm = LlamaVLM(thinking=False)
    report: dict = {"module": "gemma_probe",
                    "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "frames_dir": str(frames_dir), "calls": []}

    def timed(name: str, images, prompt: str, max_tokens: int, salt: str):
        started = time.perf_counter()
        reply = vlm._generate(images, prompt, max_tokens, salt=salt)
        elapsed = time.perf_counter() - started
        row = {"probe": name, "n_images": len(images),
               "seconds": round(elapsed, 2), "reply_chars": len(reply),
               "reply": reply}
        report["calls"].append(row)
        print(f"[{name}] {len(images)} img  {elapsed:6.2f}s  "
              f"{len(reply)} chars", flush=True)
        return reply, elapsed

    # 1. latency vs image count (fresh salt each call so nothing is cached)
    for n in (1, 4, 8, 12):
        frames = pick_frames(frames_dir, n)
        prompt = PICK.format(n=n) if n > 1 else \
            "Describe what is visible in this game screenshot in one line."
        timed(f"latency-{n}", frames, prompt, 128, salt=f"lat{n}-{time.time()}")

    # 2. unprompted recognition from the agent's own frames
    deck = pick_frames(frames_dir, 6)
    reply, _ = timed("recognise", deck, RECOGNISE, 320,
                     salt=f"rec-{time.time()}")
    print("\n--- RECOGNISE ---\n" + reply + "\n", flush=True)

    # 3. choice-among-shown, repeated: is the pick stable?
    deck = pick_frames(frames_dir, 8)
    picks = []
    for trial in range(5):
        reply, _ = timed(f"pick-{trial}", deck, PICK.format(n=len(deck)), 128,
                         salt=f"pick{trial}-{time.time()}")
        line = next((ln for ln in reply.splitlines()
                     if ln.upper().startswith("PICK")), "")
        picks.append(line.strip())
        print(f"  -> {reply.strip()[:200]}", flush=True)
    report["picks"] = picks

    latencies = [c["seconds"] for c in report["calls"]]
    report["summary"] = {
        "n_calls": len(latencies),
        "median_s": round(statistics.median(latencies), 2),
        "min_s": round(min(latencies), 2), "max_s": round(max(latencies), 2),
        "by_n_images": {
            str(n): round(statistics.median(
                [c["seconds"] for c in report["calls"] if c["n_images"] == n]),
                2)
            for n in sorted({c["n_images"] for c in report["calls"]})},
    }
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\n" + json.dumps(report["summary"], indent=1), flush=True)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
