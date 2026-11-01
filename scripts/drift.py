import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.squirrel import load, onehot, policy_kl
from landings import telemetry
from payrule import ZN, lives_of, zones


def feats(ag, dev, x, a, f, sc):
    with torch.no_grad(), ag.amp():
        h, z, _, _ = ag.observe_seq(torch.as_tensor(x, device=dev), onehot(torch.as_tensor(a, device=dev)), torch.as_tensor(f, device=dev),
                                    sc=torch.as_tensor(sc, device=dev, dtype=torch.float32) if ag.use_sc else None)
    return torch.cat([h, z], -1).float()


def main():
    ap = argparse.ArgumentParser(description="split the parent-to-child change of choices into the world model's state drift and the actor's own (evaluation-only zones)")
    ap.add_argument("--run", required=True, help="the child's arm directory (learner.pt, learner_replay.npz, telem, lives.jsonl, meta.json)")
    ap.add_argument("--parent", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--burn", type=int, default=16)
    a = ap.parse_args()
    dev, run = torch.device(a.device), Path(a.run)
    parent = load(a.parent, 32, dev, learn=False)
    child = load(a.ckpt or str(run / "learner.pt"), 32, dev, learn=False)
    D = telemetry(run)
    Z = zones(D, lives_of(run))
    T = Z.shape[0]
    z = np.load(run / "learner_replay.npz", mmap_mode="r")
    t_end, c, n = int(z["t"]), z["x"].shape[0], z["x"].shape[1]
    off = t_end - json.load(open(run / "meta.json"))["ticks"]
    rng, W, out = np.random.default_rng(0), 64, {}
    for zname in ("commute", "lower", "plateau", "hill"):
        picks, tries = [], 0
        while len(picks) < a.n and tries < 200000:
            tries += 1
            t0, i = int(rng.integers(W, T - 1)), int(rng.integers(0, n))
            if ZN[Z[t0, i]] == zname and t0 + off - W >= t_end - c:
                picks.append((t0, i))
        if len(picks) < 4:
            continue
        cols = {k: [] for k in ("x", "a", "f", "sc")}
        for t0, i in picks:
            k = (np.arange(t0 - W + 1, t0 + 1) + off) % c
            for key in cols:
                cols[key].append(np.asarray(z[key][k, i]))
        x, act, f, sc = (np.stack(cols[k]) for k in ("x", "a", "f", "sc"))
        fp, fc = feats(parent, dev, x, act, f, sc.astype(np.float32))[:, a.burn:], feats(child, dev, x, act, f, sc.astype(np.float32))[:, a.burn:]
        g0, m0 = torch.zeros_like(fp), torch.zeros(fp.shape[:-1], device=dev)
        with torch.no_grad(), parent.amp():
            pp, pc, cc = parent.actor(fp, g0, m0), parent.actor(fc, g0, m0), child.actor(fc, g0, m0)
        out[zname] = {"windows": len(picks), "total": round(float(policy_kl(pp, cc).mean()), 4), "state_only": round(float(policy_kl(pp, pc).mean()), 4),
                      "actor_only": round(float(policy_kl(pc, cc).mean()), 4)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
