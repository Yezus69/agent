import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--last", type=int, default=2500)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta-from")
    p.add_argument("--every", type=float, default=0)
    p.add_argument("--refit-every", type=int, default=1)
    p.add_argument("--routes", action="store_true")
    p.add_argument("--routes-only", action="store_true")
    a = p.parse_args()
    import torch

    from couch.agent.learn import publish, publish_routes, refit, remember, routes

    beta = torch.load(a.beta_from, weights_only=False)["beta"] if a.beta_from else None

    out = Path(a.out)
    if out.resolve() != Path(a.body).resolve():
        if out.exists():
            raise SystemExit(f"{out} exists")
        shutil.copytree(a.body, out)
    stop = out.parent.parent / "STOP"
    n = 0
    while True:
        t0 = time.time()
        row = {"out": str(out), "wall": round(t0)}
        if not a.routes_only:
            if n % a.refit_every == 0:
                state, stats = refit(a.runs, out, a.steps, shuffle=a.shuffle, seed=a.seed, last=a.last, beta=beta)
            else:
                state, stats = remember(a.runs, out, last=a.last)
            row |= {"previous_saved_as": publish(state, out)} | stats
        if a.routes or a.routes_only:
            r, rs = routes(a.runs, out, last=a.last)
            if r is not None:
                publish_routes(r, out)
            row |= {"routes": rs}
        n += 1
        print(json.dumps(row | {"seconds": round(time.time() - t0)}), flush=True)
        if not a.every:
            break
        while time.time() - t0 < a.every * 60 and not stop.exists():
            time.sleep(10)
        if stop.exists():
            break
