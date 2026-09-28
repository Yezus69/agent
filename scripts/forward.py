import argparse
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.forward import Forward, programs, pads, samples

KEYS = ("ctx", "chunk", "a", "q", "y", "m", "q0")


def one(args):
    f, k, near, far, stride, act = args
    return samples(dict(np.load(f)), np.random.default_rng(zlib.crc32(Path(f).name.encode())), k=k, near=near, far=far, stride=stride, act=act)


def build(files, k, near, far, stride, workers, act=0):
    ctx, chunk, rows = [], [], []
    with Pool(workers) as p:
        for c, ch, r in p.imap_unordered(one, [(str(f), k, near, far, stride, act) for f in files]):
            rows += [(x[0] + len(ctx),) + x[1:] for x in r]
            ctx += c
            chunk += ch
    a, q, y, m, q0 = map(np.stack, zip(*rows))
    return {"ctx": np.stack(ctx), "chunk": np.stack(chunk), "a": a, "q": q, "y": y, "m": m, "q0": q0}


def merge(A, B):
    return {k: np.concatenate([A[k], B[k] + len(A["ctx"])]) if k == "a" else np.concatenate([A[k], B[k]]) for k in KEYS}


def load(path):
    z = np.load(path)
    return {s: {k: z[f"{s}.{k}"] for k in KEYS} for s in sorted({f.split(".")[0] for f in z.files})}


def gpu(d, dev="cuda"):
    return {k: torch.as_tensor(v, device=dev) for k, v in d.items()}


@torch.no_grad()
def predict(net, V, shuffle=False):
    n, a = len(V["q"]), V["a"]
    if shuffle:
        a = a[torch.randperm(n, generator=torch.Generator(device=a.device).manual_seed(1), device=a.device)]
    return torch.cat([net(V["ctx"][V["a"][j:j + 8192]], V["q"][j:j + 8192], V["chunk"][a[j:j + 8192], :net.k], V["q0"][j:j + 8192]) for j in range(0, n, 8192)])


def errors(net, V, shuffle=False, sel=None):
    net.eval()
    e = (predict(net, V, shuffle) - V["y"][:, :net.k]).norm(dim=-1)
    m = V["m"][:, :net.k] & (sel[:, None] if sel is not None else True)
    return {f"{s // 10}s": round(float(e[:, s - 1][m[:, s - 1]].median()), 2) for s in (10, 20, 30, 40) if s <= net.k}


def train(T, V, k, shuffle=False, epochs=30, bs=1024, lr=1e-3, seed=0, g=256, dev="cuda"):
    torch.manual_seed(seed)
    net = Forward(T["ctx"].shape[1], T["q"].shape[1], k=k, g=g).to(dev)
    s = torch.randperm(len(T["q"]), device=dev)[:200000]
    x = torch.cat([T["ctx"][T["a"][s]], T["q"][s]], 1)
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0) + 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    n = len(T["q"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (n // bs), pct_start=0.05)
    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for b in range(n // bs):
            i = perm[b * bs:(b + 1) * bs]
            a = T["a"][i]
            ch = T["chunk"][torch.randint(len(T["chunk"]), (bs,), device=dev)] if shuffle else T["chunk"][a]
            p = net(T["ctx"][a], T["q"][i], ch, T["q0"][i])
            m = T["m"][i].float()
            loss = (F.smooth_l1_loss(p, T["y"][i], beta=4.0, reduction="none").sum(-1) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        err = errors(net, V, shuffle)
        if sum(err.values()) < best:
            best, state = sum(err.values()), {k_: v.clone() for k_, v in net.state_dict().items()}
        print(json.dumps({"epoch": ep, "shuffle": shuffle, "val": err, "t": round(time.time())}), flush=True)
    net.load_state_dict(state)
    return net.eval()


@torch.no_grad()
def aim(net, V, n=4000, dev="cuda"):
    P = torch.as_tensor(pads(programs(20)[0]), device=dev)
    out = {}
    for s in (10, 20):
        idx = torch.nonzero(V["m"][:, s - 1]).squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=torch.Generator(device=dev).manual_seed(2), device=dev)[:n]]
        ranks = []
        for j in range(0, len(idx), 128):
            b = idx[j:j + 128]
            cand = torch.cat([V["chunk"][V["a"][b], None, :20], P[None].expand(len(b), -1, -1, -1)], 1)
            pr = net(V["ctx"][V["a"][b]], V["q"][b], cand.reshape(-1, 20, P.shape[-1]), V["q0"][b]).view(len(b), -1, 20, 2)[:, :, s - 1]
            err = (pr - V["y"][b, None, s - 1]).norm(dim=-1)
            ranks.append((err < err[:, :1]).sum(1))
        r = torch.cat(ranks).cpu().numpy()
        out[f"{s // 10}s"] = {"top1": round(float((r == 0).mean()), 3), "top5": round(float((r < 5).mean()), 3)}
    out["chance_top1"] = round(1 / (1 + len(P)), 3)
    return out


def report(nets, V):
    d = V["q0"]
    r = d.norm(dim=-1)
    sels = {"all": None, "far100": r > 100, "near_box": (d[:, 0].abs() <= 110) & (d[:, 1] >= -45) & (d[:, 1] <= 25)}
    out = {"n": len(V["q"]), "n_far100": int((r > 100).sum())}
    for name, sel in sels.items():
        out[name] = {nm: errors(net, V, sh, sel) for nm, (net, sh) in nets.items()}
    out["aim"] = {nm: aim(net, V) for nm, (net, sh) in nets.items()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="runs/b1/cache,runs/b2/cache")
    p.add_argument("--out", required=True)
    p.add_argument("--held", default="c2_e2,p2_e20,p2_e21,p2_e22,p2_e23")
    p.add_argument("--val", default="_e11_")
    p.add_argument("--base", default="runs/b1/fm2/forward.pt")
    p.add_argument("--k", type=int, default=40)
    p.add_argument("--near", type=int, default=2)
    p.add_argument("--far", type=int, default=2)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--g", type=int, default=256)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--act", type=int, default=0, help="every tick within this many ticks of an active jump/pound goal is an anchor")
    p.add_argument("--reuse", default="", help="data files of earlier builds whose sets are merged with the samples built here")
    a = p.parse_args()
    held = a.held.split(",")
    sets = {"train": [], "val": []}
    for c in a.cache.split(","):
        files, name = (sorted(Path(c).glob("*.npz")), Path(c).parent.name) if Path(c).is_dir() else (sorted(Path(c).parent.glob(Path(c).name)), Path(c).name.split("_")[0])
        sets[f"held_{name}"] = [f for f in files if any(h in f.name for h in held)]
        rest = [f for f in files if not any(h in f.name for h in held)]
        sets["val"] += [f for f in rest if a.val in f.name]
        sets["train"] += [f for f in rest if a.val not in f.name]
    t0 = time.time()
    data = Path(a.out).with_suffix(".data.npz")
    if data.exists():
        z = np.load(data)
        D = {s: {k: z[f"{s}.{k}"] for k in KEYS} for s in sets if f"{s}.a" in z.files}
    else:
        D = {s: build(f, a.k, a.near, a.far, a.stride, a.workers, a.act) for s, f in sets.items() if f}
        np.savez(data, **{f"{s}.{k}": v for s, d in D.items() for k, v in d.items()})
    for r in [r for r in a.reuse.split(",") if r][::-1]:
        R = load(r)
        D = {s: merge(R[s], D[s]) if s in R and s in D else R.get(s, D.get(s)) for s in {**R, **D}}
    print(json.dumps({"files": {s: len(f) for s, f in sets.items()}, "anchors": {s: len(d["ctx"]) for s, d in D.items()}, "queries": {s: len(d["q"]) for s, d in D.items()}, "build_s": round(time.time() - t0)}), flush=True)
    T, V = gpu(D.pop("train")), gpu(D.pop("val"))
    net = train(T, V, a.k, epochs=a.epochs, g=a.g)
    shuf = train(T, V, a.k, shuffle=True, epochs=max(6, a.epochs // 3), g=a.g)
    del T
    nets = {"real": (net, False), "shuffled_model": (shuf, True), "base": (Forward.load(a.base), False)}
    res = {s: report(nets, gpu(d)) for s, d in D.items()}
    print(json.dumps(res), flush=True)
    net.save(a.out, result=res, args=vars(a))
    shuf.save(Path(a.out).with_name("shuffled.pt"), args=vars(a))


if __name__ == "__main__":
    main()
