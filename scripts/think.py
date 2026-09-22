import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["PYTHONUTF8"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--game", default="sm64")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--every", type=float, default=600)
    parser.add_argument("--least", type=int, default=3)
    args = parser.parse_args()
    from couch.agent.guide import Guide
    from couch.agent.label import Labeler

    guide = Guide(args.run, args.game, Labeler())
    if args.once:
        print(json.dumps(guide.step(args.least)), flush=True)
    else:
        guide.loop(args.every, args.least)
