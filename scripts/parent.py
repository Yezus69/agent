import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import land
from couch.agent.climb import qhead
from couch.agent.hands import HEADS
from couch.agent.motor import Head


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gap(head, store, rows, seed):
    n = json.load(open(Path(store) / "meta.json"))["n"]
    R = (Path(store) / "tick.bin").stat().st_size // (8 * n)
    tok = np.memmap(Path(store) / "tok.bin", np.int8, "r", shape=(R, n, 15, 20, 64))
    lum = np.fromfile(Path(store) / "meter.bin", np.uint8)[:R * n].reshape(R, n) == 255
    rng = np.random.default_rng(seed)
    r, i = rng.integers(2, R, 4 * rows), rng.integers(0, n, 4 * rows)
    keep = [(a, b) for a, b in zip(r, i) if not lum[a - 2:a + 1, b].any()][:rows]
    x = torch.as_tensor(np.stack([tok[a - 2:a + 1, b] for a, b in keep]))
    with torch.no_grad():
        lp = torch.cat([head(x[s:s + 256])[0].log_softmax(1) for s in range(0, len(x), 256)])
    top = lp.topk(5, 1).values
    return float((top[:, 0] - top[:, 4]).median()), len(keep)


def main():
    ap = argparse.ArgumentParser(description="Q2: one checkpoint holding everything the parent loads (couch.agent.climb)")
    ap.add_argument("--dyn", default="/home/yezus/agent/runs/hands/f5/dyn.pt")
    ap.add_argument("--goals", required=True, help="'free' or a pointer head .pt (scripts/distil.py)")
    ap.add_argument("--store", default="", help="own store whose light states set beta (the median log-prior gap of the 1st and 5th goals over 0.5)")
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--c", type=float, default=0.1252)
    ap.add_argument("--cap", type=int, default=0, help="paid arrivals per life; 0 = no cap")
    ap.add_argument("--weight", type=float, default=200.0)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = [a.dyn, f"{HEADS}/foot/foot_head.pt", f"{HEADS}/flow/flow_head.pt"] + ([a.goals] if a.goals != "free" else [])
    sd = torch.load(a.dyn, map_location="cpu", weights_only=False)
    parent, beta, rows = None, 1.0, 0
    if a.goals != "free":
        head = Head().eval()
        hd = torch.load(a.goals, map_location="cpu", weights_only=False)
        head.load_state_dict(hd.get("state", hd))
        parent = head.state_dict()
        g, rows = gap(head, a.store, 4000, 0)
        beta = g / 0.5
    torch.manual_seed(0)
    out = {"dyn": sd.get("dyn", sd), "foot": torch.load(files[1], map_location="cpu"), "flow": torch.load(files[2], map_location="cpu"), "parent": parent, "q": qhead().state_dict(),
           "land": land.Head().state_dict(), "beta": beta, "tau": a.tau, "c": a.c, "cap": a.cap or None, "weight": a.weight, "eps": a.eps, "learner": "climb", "t": 0,
           "made_from": {str(f): sha(f) for f in files}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(json.dumps({"out": a.out, "sha256": sha(a.out), "beta": round(beta, 4), "beta_rows": rows, "tau": a.tau, "c": a.c, "cap": a.cap or None, "weight": a.weight, "eps": a.eps, "made_from": out["made_from"]}))


if __name__ == "__main__":
    main()
