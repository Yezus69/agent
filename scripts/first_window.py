import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import climb
from couch.agent.motor import Chunks, Dyn, Head
from couch.agent.policy import grow

F = [25] + [2] * 8


def goal_xy(head, tok3, k):
    with torch.no_grad():
        _, off = head(tok3[None])
    if k >= 300:
        return torch.tensor([[0.0, 120.0], [319.0, 120.0], [160.0, 0.0], [160.0, 239.0]])[k - 300]
    a, b = k // 20, k % 20
    return torch.stack([(b + off[0, 0, a, b]) * 16, (a + off[0, 1, a, b]) * 16])


def picks(run, sd, n_max, dev, seed=0):
    z = np.load(Path(run) / "climb" / "replay.npz")
    n = json.load(open(Path(run) / "store" / "meta.json"))["n"]
    R = (Path(run) / "store" / "tick.bin").stat().st_size // (8 * n)
    foot = np.memmap(Path(run) / "store" / "foot.bin", np.float16, "r", shape=(R, n, 5))
    pad = np.memmap(Path(run) / "store" / "pad.bin", np.int8, "r", shape=(R, n, len(F)))
    dyn = Dyn(F).to(dev).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), sd["dyn"]), strict=False)
    head = Head().to(dev).eval()
    head.load_state_dict(sd["parent"])
    greedy = (z["prop"] > 0.5) & (z["k0"] >= 0) & (z["t"] >= 3)
    changed = np.flatnonzero(greedy & (z["g"] != z["k0"]))
    rng, chunks = np.random.default_rng(seed), Chunks(1, F, seed)
    raw, out = open(Path(run) / "climb" / "tokens.bin", "rb"), []
    for j in rng.permutation(changed)[:n_max]:
        t, i = int(z["t"][j]), int(z["body"][j])
        if t >= R:
            continue
        raw.seek(int(j) * climb.REC)
        tok3 = torch.as_tensor(np.frombuffer(raw.read(climb.REC), np.int8).reshape(3, 15, 20, 64).copy(), device=dev)
        foot3 = torch.as_tensor(np.asarray(foot[t - 2:t + 1, i], np.float32), device=dev)[None]
        prev = torch.as_tensor(np.stack([pad[t - 1, i], pad[t, i]]).astype(np.int64), device=dev)[None]
        futs = chunks.gseq(1, 256, dev)
        with torch.no_grad():
            pred = dyn.rollout(tok3[None], prev, foot3, futs)
        ks = torch.tensor((4, 9, 19), device=dev)
        best = []
        for k in (int(z["k0"][j]), int(z["g"][j])):
            g = goal_xy(head, tok3, k).to(dev)
            d = ((pred[:, :, ks] - g).norm(dim=-1) + 3.0 * (ks + 1).float()).min(-1).values + (pred[:, :, -1] - g).norm(dim=-1)
            best.append(int(d.argmin()))
        out.append(best[0] != best[1])
    return {"greedy": int(greedy.sum()), "greedy_changed": int(len(changed)), "greedy_changed_share": round(float(len(changed) / max(greedy.sum(), 1)), 4),
            "all_changed_share": round(float(((z["g"] != z["k0"]) & (z["k0"] >= 0)).mean()), 4), "decisions": int(len(z["t"])),
            "tested": len(out), "pick_differs": int(sum(out)), "pick_differs_share": round(float(np.mean(out)), 4) if out else None}


def main():
    ap = argparse.ArgumentParser(description="Q2 C1 first window: goal changes against the parent and whether a changed goal changes the planner's pick from the same chunk pool")
    ap.add_argument("run")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    print(json.dumps(picks(a.run, sd, a.n, torch.device(a.device))))


if __name__ == "__main__":
    main()
