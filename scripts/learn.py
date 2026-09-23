import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--last", type=int, default=2000)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta", type=float)
    a = p.parse_args()
    from couch.agent.learn import publish, refit

    out = Path(a.out)
    if out.resolve() != Path(a.body).resolve():
        if out.exists():
            raise SystemExit(f"{out} exists")
        shutil.copytree(a.body, out)
    state, stats = refit(a.runs, out, a.steps, shuffle=a.shuffle, seed=a.seed, last=a.last, beta=a.beta)
    version = publish(state, out)
    print(json.dumps({"out": str(out), "previous_saved_as": version} | stats))
