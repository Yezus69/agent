"""Live check of the cortex on a run's own material: label a few recorded event clips and rank frontier
thumbnails from the atlas, with the real local VLM. Prints what the model said and how long it took.

Usage: python scripts/cortex_check.py <run_dir> [--url http://127.0.0.1:8090] [--events 4]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--events", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import cv2
    import torch

    from agent.atlas import Atlas
    from agent.cortex import Cortex
    from agent.llm import LLM

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "cortex_check"
    llm = LLM(args.url, log=print, max_tokens=900)
    if not llm.health():
        print("llama-server not healthy at", args.url)
        return 2
    cx = Cortex(llm, out, log=print, min_interval_s=0.0, heads=("stick", "A", "B", "Z", "C"))
    # 1. events: clip strips are frames side by side (the last is the after-frame)
    clips = sorted(glob.glob(str(run / "clips" / "event_*.png")))[: args.events]
    for c in clips:
        strip = cv2.cvtColor(cv2.imread(c), cv2.COLOR_BGR2RGB)
        n = strip.shape[1] // 160
        frames = [strip[:, k * 160:(k + 1) * 160] for k in range(n)]
        key = Path(c).stem.replace("event_", "").rsplit("_", 1)[0]
        t0 = time.time()
        lab = cx.label_event(key + "_check", frames[:-1], frames[-1:], None, "a recorded event during play; what changed?")
        print(f"EVENT {key}: {json.dumps(lab)[:400]}  ({time.time() - t0:.1f}s)")
    # 2. frontiers from the atlas
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    at = Atlas(4608, dev, path=run / "atlas")
    src = int(np.argmax(at.visits[:at.n])) if at.n else -1
    cands = at.frontier(12, src if src >= 0 else None)
    items = [{"node": c, "thumb": at.thumbs[c], "hops": 0, "visits": int(at.visits[c]), "danger": float(at.danger[c]),
              "context": f"valence {at.valence[c]:+.1f}"} for c in cands if at.thumbs[c] is not None]
    t0 = time.time()
    res = cx.rank_frontiers(items, "places that lead onward or upward, doors, paths, objectives")
    print(f"FRONTIERS {[it['node'] for it in items]} -> {json.dumps(res, default=str)[:500]}  ({time.time() - t0:.1f}s)")
    if items:
        t0 = time.time()
        ex = cx.propose_experiment(items[0]["node"], items[0]["thumb"], "no positive events yet", "unknown game")
        print(f"EXPERIMENT -> {json.dumps(ex)[:300]}  ({time.time() - t0:.1f}s)")
    print(f"llm calls {llm.calls}, {llm.total_seconds:.0f}s, tokens {llm.prompt_tokens}+{llm.completion_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
