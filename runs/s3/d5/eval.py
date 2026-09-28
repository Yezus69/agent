import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

from hindsight import planned_eval, same
from couch.agent.hindsight import Planned
from couch.agent.policy import Policy

if __name__ == "__main__":
    out, nets = sys.argv[1], dict(x.split("=") for x in sys.argv[2].split(","))
    held = {"b2_held": sorted(Path("runs/b2/cache").glob("p2_e2*.npz"))} | {f"{r}_held": sorted(Path("runs/s3/cache").glob(f"{r}_e2*.npz")) for r in ("b3", "b4", "b5", "b6", "b7")}
    held = {s: f for s, f in held.items() if len(sys.argv) < 4 or s in sys.argv[3].split(",")}
    parent = Policy.load("runs/s1/r5a/policy.pt", "cuda")
    res = {}
    for s, f in held.items():
        if not f:
            continue
        ep = Planned(f)
        res[s] = {"windows": len(ep.ends)}
        for name, p in nets.items():
            net = Policy.load(p, "cuda")
            res[s][name] = planned_eval(net, ep, np.random.default_rng(7), n=2048) | {"parent_diff": same(net, parent, ep, np.random.default_rng(9))}
        del ep
        print(json.dumps({s: res[s]}), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
