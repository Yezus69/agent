import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one as drv
from couch.agent.one import NA, STILL, eff_of, policy, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ahead", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=31)
    a = ap.parse_args()
    dev, W, U = torch.device(a.device), 256, a.ahead
    rng = np.random.default_rng(a.seed)
    path = str(Path(a.replay) / "learner_replay.npz")
    z = np.load(path)
    x = drv.npz_memmap(path, "x")
    c, n = x.shape[:2]
    t = int(z["t"])
    lo = max(0, t - c)
    held, lit, mode, lid, act = (np.asarray(z[k]) for k in ("h", "lit", "mode", "lid", "a"))
    far = []
    while len(far) < a.n:
        r, b = int(rng.integers(lo + W + 2, t - U - 2)), int(rng.integers(n))
        if lit[r % c, b] and not held[(r + 1) % c, b] and mode[(r + 1) % c, b] == 2 and lid[(r + U) % c, b] == lid[r % c, b] and lit[(r + U) % c, b]:
            far.append((r, b))
    rows = np.array([[(r - W + 1 + j) % c for j in range(W)] for r, _ in far])
    bb = np.array([b for _, b in far])[:, None]
    bt = {k: torch.as_tensor(np.ascontiguousarray(np.asarray(z[k])[rows, bb] if k != "x" else x[rows, bb])).to(dev) for k in ("x", "a", "sc", "f")}
    bt["mem"] = torch.as_tensor(np.ascontiguousarray(np.asarray(z["mem"])[rows, bb])).to(dev) if "mem" in z.files else torch.zeros(*rows.shape, 256, device=dev)
    goal = torch.as_tensor(np.ascontiguousarray(x[np.array([(r + U) % c for r, _ in far]), bb[:, 0]])).to(dev)
    ex = act[np.array([(r + 1) % c for r, _ in far]), bb[:, 0]]
    out = {"replay": path, "states": len(far), "executed": {"still": round(float(np.mean(ex[:, 0] == STILL)), 4), "Z": round(float(np.mean(ex[:, 3] > 0)), 4)}, "nets": {}}
    for p in a.nets:
        net, _ = drv.load_net(p, dev)
        with torch.no_grad():
            h = torch.cat([state(net, {k: v[j:j + 32] for k, v in bt.items()}, W)[:, -1].float() for j in range(0, len(far), 32)])
            ps, pb = policy(net.act(h, eff_of(bt["a"])[:, -1]).float())
            gs, gb = policy(net.gout(h, net.gemb(goal))[..., :NA].float())
        out["nets"][p] = {"pi_still": round(float(ps[:, STILL].mean()), 4), "pi_Z": round(float(pb[:, 2].mean()), 4), "pi_stick_entropy": round(float(-(ps * ps.clamp(min=1e-9).log()).sum(-1).mean()), 4),
                          "goal_still": round(float(gs[:, STILL].mean()), 4), "goal_Z": round(float(gb[:, 2].mean()), 4)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
