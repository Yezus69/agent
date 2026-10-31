import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.squirrel import load, onehot


def review_chunks(dirs):
    seen, out = set(), []
    for d in dirs:
        for p in sorted(Path(d).glob("c*.npz")):
            ino = p.stat().st_ino
            if ino in seen:
                continue
            seen.add(ino)
            out.append(p)
    return out


@torch.no_grad()
def feats(agent, x, a, f, bs=128):
    out = []
    for s in range(0, len(x), bs):
        ff = f[s:s + bs].copy()
        ff[:, 0] = True
        with agent.amp():
            h, _, post, _ = agent.observe_seq(torch.as_tensor(x[s:s + bs], device=agent.dev), onehot(torch.as_tensor(a[s:s + bs], device=agent.dev)), torch.as_tensor(ff, device=agent.dev))
        zm = F.one_hot(post[:, -1].float().argmax(-1), post.shape[-1]).flatten(1).float()
        out.append(torch.cat([h[:, -1].float(), zm], -1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description="a sense boot pool: the parent's newest review chunks plus the reviews whose top-rated anchors are newest to the parent's world model (the learner's own frontier score, Judged.frontier); inference only")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pools", required=True, help="comma-separated judged directories; the first is the parent's own (its newest chunks are kept)")
    ap.add_argument("--newest", type=int, default=200)
    ap.add_argument("--front", type=int, default=32)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    agent = load(a.ckpt, 1, dev, learn=False, replay=False)
    pools = a.pools.split(",")
    own = [p for p in review_chunks(pools[:1])]
    chunks = review_chunks(pools)
    allx, top, meta = [], [], []
    for p in chunks:
        with np.load(p) as z:
            if "xs" not in z.files or "rs" not in z.files:
                continue
            rs = z["rs"].astype(np.float64)
            allx.append(feats(agent, z["xs"], z["as"], z["fs"]))
            top.append(rs >= rs.max())
            meta.append({"path": str(p), "top": float(rs.max()), "n": int(len(rs))})
    A = torch.cat(allx)
    aown = torch.as_tensor(np.concatenate([[i] * len(x) for i, x in enumerate(allx)]), device=dev)
    mask = torch.as_tensor(np.concatenate(top), device=dev)
    X, owner = A[mask], aown[mask]
    nov = torch.zeros(len(X), device=dev)
    for s in range(0, len(X), 512):
        d = torch.cdist(X[s:s + 512], A)
        d[owner[s:s + 512, None] == aown[None]] = float("inf")
        nov[s:s + 512] = d.topk(a.k, largest=False).values.clamp(max=1e6).mean(1)
    nov, owner = nov.cpu().numpy(), owner.cpu().numpy()
    floor = float(np.median([m["top"] for m in meta]))
    score = {i: float(nov[owner == i].max()) for i in range(len(meta)) if meta[i]["top"] >= floor}
    front = sorted(score, key=lambda i: -score[i])[:a.front]
    own_set = {str(p) for p in own}
    own_ids = [i for i, m in enumerate(meta) if m["path"] in own_set]
    newest = own_ids[-a.newest:]
    keep = [i for i in front if i not in set(newest)] + newest
    for k, i in enumerate(keep):
        src = Path(meta[i]["path"])
        os.link(src, out / f"c{k:04d}.npz")
        side = src.with_name("r" + src.name[1:])
        if side.exists():
            os.link(side, out / f"r{k:04d}.npz")
    info = {"ckpt": a.ckpt, "pools": pools, "reviews_scored": len(meta), "eligible": len(score), "floor_top_rating": floor, "front": [[meta[i]["path"], round(score[i], 3), meta[i]["top"]] for i in front],
            "newest_from": [meta[newest[0]]["path"], meta[newest[-1]]["path"]] if newest else None, "kept": len(keep), "front_outside_newest": len([i for i in front if i not in set(newest)])}
    json.dump(info, open(out / "selection.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "front"}))
    print(json.dumps(info["front"][:12]))


if __name__ == "__main__":
    main()
