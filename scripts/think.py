import argparse
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ["PYTHONUTF8"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--game", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--from-now", action="store_true")
    args = parser.parse_args()

    try:
        from couch.agent.think import Think

        think = Think(args.run, args.game)
        events = Path(args.run) / "events.jsonl"
        if args.from_now and events.exists():
            think.offset = events.stat().st_size
        think.loop(once=args.once)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        raise SystemExit(f"think: {type(error).__name__}: {error}") from None
