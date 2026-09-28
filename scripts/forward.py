import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.forward import K, Forward, programs, pads, samples


def one(args):
    f, stride, seed = args
    return samples(dict(np.load(f)), np.random.default_rng(seed), per=2, stride=stride)


def build(files, stride, workers=16):
    rows = []
    with Pool(workers) as p:
        for r in p.imap_unordered(one, [(str(f), stride, i) for i, f in enumerate(files)]):
            rows += r
    cols = list(zip(*rows))
    return {k: np.stack(v) for k, v in zip(("ctx", "q", "chunk", "y", "m", "q0"), cols)}


def train(tr, va, shuffle=False, epochs=30, bs=1024, lr=1e-3, seed=0, dev="cuda"):
    torch.manual_seed(seed)
    T = {k: torch.as_tensor(v, device=dev) for k, v in tr.items()}
    V = {k: torch.as_tensor(v, device=dev) for k, v in va.items()}
    net = Forward(T["ctx"].shape[1], T["q"].shape[1]).to(dev)
    x = torch.cat([T["ctx"], T["q"]], 1)
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0) + 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    n = len(T["ctx"])
    steps = epochs * (n // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for b in range(n // bs):
            i = perm[b * bs:(b + 1) * bs]
            a = T["chunk"][torch.randint(n, (bs,), device=dev)] if shuffle else T["chunk"][i]
            p = net(T["ctx"][i], T["q"][i], a, T["q0"][i])
            m = T["m"][i].float()
            loss = (F.smooth_l1_loss(p, T["y"][i], beta=4.0, reduction="none").sum(-1) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        err = evaluate(net, V, shuffle)
        if err[10] < best:
            best, state = err[10], {k: v.clone() for k, v in net.state_dict().items()}
        print(json.dumps({"epoch": ep, "shuffle": shuffle, "err": err}), flush=True)
    net.load_state_dict(state)
    return net.eval()


@torch.no_grad()
def evaluate(net, V, shuffle=False):
    net.eval()
    n = len(V["ctx"])
    g = torch.Generator(device=V["ctx"].device).manual_seed(1)
    a = V["chunk"][torch.randperm(n, generator=g, device=V["ctx"].device)] if shuffle else V["chunk"]
    p = torch.cat([net(V["ctx"][j:j + 8192], V["q"][j:j + 8192], a[j:j + 8192], V["q0"][j:j + 8192]) for j in range(0, n, 8192)])
    e = (p - V["y"]).norm(dim=-1)
    return {k: round(float(e[:, k - 1][V["m"][:, k - 1]].median()), 2) for k in (5, 10, 15, 20)}


@torch.no_grad()
def aim(net, V, n=4000, dev="cuda"):
    progs, kinds = programs()
    P = torch.as_tensor(np.stack([pads(p) for p in progs]), device=dev)
    ok = V["m"][:, 9]
    idx = torch.nonzero(ok).squeeze(1)[:n]
    ranks, dirs = [], []
    for j in idx.tolist():
        c, q, q0 = V["ctx"][j:j + 1], V["q"][j:j + 1], V["q0"][j:j + 1]
        cand = torch.cat([V["chunk"][j:j + 1], P])
        pr = net(c, q, cand, q0)[:, 9]
        y = V["y"][j, 9]
        err = (pr - y).norm(dim=-1)
        ranks.append(int((err < err[0]).sum()))
    r = np.array(ranks)
    return {"played_rank_top1": round(float((r == 0).mean()), 3), "top5": round(float((r < 5).mean()), 3), "chance_top1": round(1 / (1 + len(progs)), 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="runs/b1/cache")
    p.add_argument("--out", required=True)
    p.add_argument("--held", default="c2_e2")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    files = sorted(Path(a.cache).glob("*.npz"))
    tr = [f for f in files if a.held not in f.name]
    te = [f for f in files if a.held in f.name]
    t0 = time.time()
    data = Path(a.out).with_suffix(".data.npz")
    if data.exists():
        z = np.load(data)
        T = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
        V = {k[3:]: z[k] for k in z.files if k.startswith("va_")}
    else:
        T, V = build(tr, a.stride), build(te, a.stride)
        np.savez(data, **{f"tr_{k}": v for k, v in T.items()}, **{f"va_{k}": v for k, v in V.items()})
    print(json.dumps({"train": len(T["ctx"]), "test": len(V["ctx"]), "build_s": round(time.time() - t0)}), flush=True)
    net = train(T, V)
    shuf = train(T, V, shuffle=True, epochs=max(6, a.epochs // 3))
    Vd = {k: torch.as_tensor(v, device="cuda") for k, v in V.items()}
    res = {"real": evaluate(net, Vd), "shuffled_model": evaluate(shuf, Vd, True), "aim": aim(net, Vd), "aim_shuffled": aim(shuf, Vd)}
    print(json.dumps(res), flush=True)
    net.save(a.out, result=res)


if __name__ == "__main__":
    main()
