import argparse
import json
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.forward import AIR, DEPTH, LAND, NB, START, ZL, Forward, ahead, context, events, pads, programs, query, samples

KEYS = ("ctx", "chunk", "a", "q", "y", "m", "q0")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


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


def gpu(d, dev=DEV):
    return {k: torch.as_tensor(v, device=dev) for k, v in d.items()}


def label(D):
    out = [events(D["y"][j:j + 262144], D["m"][j:j + 262144], D["chunk"][D["a"][j:j + 262144]], D["ctx"][D["a"][j:j + 262144], -(2 + NB):]) for j in range(0, len(D["q"]), 262144)]
    D["arrive"], D["touch"], D["miss"], D["good"] = (torch.cat(x) for x in zip(*out))
    return D


@torch.no_grad()
def predict(net, V, shuffle=False, ev=False):
    n, a = len(V["q"]), V["a"]
    if shuffle:
        a = a[torch.randperm(n, generator=torch.Generator(device=a.device).manual_seed(1), device=a.device)]
    out = [net(V["ctx"][V["a"][j:j + 8192]], V["q"][j:j + 8192], V["chunk"][a[j:j + 8192], :net.k], V["q0"][j:j + 8192], ev=ev) for j in range(0, n, 8192)]
    return (torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out], 1)) if ev else torch.cat(out)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    x = np.concatenate([pos, neg])
    r = x.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def errors(net, V, shuffle=False, sel=None):
    net.eval()
    e = (predict(net, V, shuffle) - V["y"][:, :net.k]).norm(dim=-1)
    m = V["m"][:, :net.k] & (sel[:, None] if sel is not None else True)
    return {f"{s // 10}s": round(float(e[:, s - 1][m[:, s - 1]].median()), 2) for s in (10, 20, 30, 40) if s <= net.k}


def event_auc(net, V, shuffle=False):
    net.eval()
    _, e = predict(net, V, shuffle, ev=True)
    s = e.mean(0).float().cpu().numpy()
    out = {}
    for i, k in ((0, "arrive"), (1, "touch")):
        y = V[k].cpu().numpy()
        out[k] = round(auc(s[y, i], s[~y, i]), 4)
    return out


def train(T, V, k, shuffle=False, epochs=30, bs=1024, lr=1e-3, seed=0, g=256, heads=0, dev=DEV):
    torch.manual_seed(seed)
    net = Forward(T["ctx"].shape[1], T["q"].shape[1], k=k, g=g, heads=heads).to(dev)
    s = torch.randperm(len(T["q"]), device=dev)[:200000]
    x = torch.cat([T["ctx"][T["a"][s]], T["q"][s]], 1)
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0) + 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.05)
    n = len(T["q"])
    boot = torch.rand(n, max(heads, 1), generator=torch.Generator(device=dev).manual_seed(seed + 7), device=dev) < 0.8
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (n // bs), pct_start=0.05)
    best, state = -1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for b in range(n // bs):
            i = perm[b * bs:(b + 1) * bs]
            a = T["a"][i]
            ch = T["chunk"][torch.randint(len(T["chunk"]), (bs,), device=dev)] if shuffle else T["chunk"][a]
            m = T["m"][i].float()
            if heads:
                p, e = net(T["ctx"][a], T["q"][i], ch, T["q0"][i], ev=True)
                w = boot[i].T.float()
                bce = lambda z, y: (F.binary_cross_entropy_with_logits(z, y.float().expand_as(z), reduction="none") * w).sum() / w.sum()
                gm = w * T["good"][i].float()
                miss = (F.smooth_l1_loss(e[..., 2:] * 10, T["miss"][i].expand_as(e[..., 2:]), beta=4.0, reduction="none").sum(-1) * gm).sum() / gm.sum().clamp(min=1)
                ev_loss = 40 * bce(e[..., 0], T["arrive"][i]) + 20 * bce(e[..., 1], T["touch"][i]) + 0.2 * miss
            else:
                p, ev_loss = net(T["ctx"][a], T["q"][i], ch, T["q0"][i]), 0
            loss = (F.smooth_l1_loss(p, T["y"][i], beta=4.0, reduction="none").sum(-1) * m).sum() / m.sum() + ev_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        err = errors(net, V, shuffle)
        score = -sum(err.values())
        rec = {"epoch": ep, "shuffle": shuffle, "val": err, "t": round(time.time())}
        if heads:
            rec["val_auc"] = event_auc(net, V, shuffle)
            score = rec["val_auc"]["arrive"]
        if score > best:
            best, state = score, {k_: v.clone() for k_, v in net.state_dict().items()}
        print(json.dumps(rec), flush=True)
    net.load_state_dict(state)
    return net.eval()


@torch.no_grad()
def aim(net, V, n=4000, dev=DEV):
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
    out["events"] = {nm: event_auc(net, V, sh) for nm, (net, sh) in nets.items() if net.cfg.get("heads")}
    return out


def fit(a):
    held = a.held.split(",")
    sets = {"train": [], "val": []}
    for c in [c for c in a.cache.split(",") if c]:
        files, name = (sorted(Path(c).glob("*.npz")), Path(c).parent.name) if Path(c).is_dir() else (sorted(Path(c).parent.glob(Path(c).name)), Path(c).name.split("_")[0])
        sets[f"held_{name}"] = [f for f in files if any(h in f.name for h in held)]
        rest = [f for f in files if not any(h in f.name for h in held)]
        sets["val"] += [f for f in rest if a.val in f.name]
        sets["train"] += [f for f in rest if a.val not in f.name]
    t0 = time.time()
    data = Path(a.out).with_suffix(".data.npz")
    if data.exists():
        D = load(data)
    elif any(sets.values()):
        D = {s: build(f, a.k, a.near, a.far, a.stride, a.workers, a.act) for s, f in sets.items() if f}
        np.savez(data, **{f"{s}.{k}": v for s, d in D.items() for k, v in d.items()})
    else:
        D = {}
    for r in [r for r in a.reuse.split(",") if r][::-1]:
        R = load(r)
        D = {s: merge(R[s], D[s]) if s in R and s in D else R.get(s, D.get(s)) for s in {**R, **D}}
    print(json.dumps({"anchors": {s: len(d["ctx"]) for s, d in D.items()}, "queries": {s: len(d["q"]) for s, d in D.items()}, "build_s": round(time.time() - t0)}), flush=True)
    T, V = label(gpu(D.pop("train"))), label(gpu(D.pop("val")))
    print(json.dumps({"arrive_rate": {"train": round(float(T["arrive"].float().mean()), 4), "val": round(float(V["arrive"].float().mean()), 4)}}), flush=True)
    net = train(T, V, a.k, epochs=a.epochs, g=a.g, heads=a.heads)
    net.save(a.out, args=vars(a))
    shuf = train(T, V, a.k, shuffle=True, epochs=a.epochs if a.heads else max(6, a.epochs // 3), g=a.g, heads=a.heads)
    shuf.save(Path(a.out).with_name("shuffled.pt"), args=vars(a))
    del T
    nets = {"real": (net, False), "shuffled_model": (shuf, True)} | ({"base": (Forward.load(a.base), False)} if a.base else {})
    res = {s: report(nets, label(gpu(d))) for s, d in D.items()}
    print(json.dumps(res), flush=True)
    net.save(a.out, result=res, args=vars(a))


def attempts(f, runs):
    e = dict(np.load(f))
    n, g, feet = len(e["pad"]), e["goal"], e["feet"]
    if g.shape[1] < 5:
        return []
    A = (e["pad"][:, 1] > 0) & ~np.concatenate([[False], e["pad"][:-1, 1] > 0])
    Z = (e["pad"][:, 3] > 0) & ~np.concatenate([[False], e["pad"][:-1, 3] > 0])
    lastA = np.maximum.accumulate(np.where(A, np.arange(n), -999))
    lastZ = np.maximum.accumulate(np.where(Z, np.arange(n), -999))
    seen = feet[:, 2] >= 0.5
    run, stem = f.name.split("_")[0], f.stem.split("_", 1)[1]
    env, ep = int(stem.split("_")[0][1:]), int(stem.split("_")[1])
    src = Path(runs[run])
    tick = np.load(src / "episodes" / f"{stem}.npz")["film_tick"]
    sight = [(r["tick"], r["tick"] + r["ticks"]) for r in map(json.loads, open(src / "drill.jsonl")) if r["src"] == "sight" and r["env"] == env and r["ep"] == ep] if (src / "drill.jsonl").exists() else []
    rows = []
    for t in np.flatnonzero(A & (g[:, 0] >= 0) & (g[:, 2] >= 1)):
        if t < 4 or t + 41 >= n or not seen[t - 3:t + 1].all() or not (e["dark"][t:t + 41] >= 20).all():
            continue
        c = context(e, t)
        if not np.isfinite(c).all():
            continue
        q = g[t, :2].astype(np.float64)
        tr = ahead(e, t, q, 40)
        j = np.arange(t + 1, t + 41)
        d = np.hypot(tr[:, 0] - feet[j, 0], DEPTH * (tr[:, 1] - feet[j, 1]))
        ok = seen[j] & (j - lastA[j] >= AIR) & (j - lastZ[j] >= ZL) & (np.arange(40) >= START)
        if not ok.any():
            continue
        z = np.flatnonzero(Z[t + 1:t + 13])
        rows.append({"file": f.name, "path": str(f), "t": int(t), "verb": int(g[t, 2]), "r0": float(np.hypot(q[0] - feet[t, 0], DEPTH * (q[1] - feet[t, 1]))), "best": float(d[ok].min()), "landed": bool(d[ok].min() < LAND),
                     "zd": int(z[0]) + 1 if len(z) else 0, "sight": run in ("b6", "b7", "b8", "b9") or any(a <= int(tick[t]) <= b for a, b in sight),
                     "ctx": c, "q": query(e, t, q), "q0": (q - feet[t, :2]).astype(np.float32), "chunk": pads(e["pad"][t:t + 40])})
    return rows


@torch.no_grad()
def scores(net, rows, perm=None, dev=DEV):
    C = torch.as_tensor(np.stack([r["ctx"] for r in rows]), device=dev)
    Q = torch.as_tensor(np.stack([r["q"] for r in rows]), device=dev)
    Q0 = torch.as_tensor(np.stack([r["q0"] for r in rows]), device=dev)
    P = torch.as_tensor(np.stack([r["chunk"] for r in rows]), device=dev)[:, :net.k]
    if perm is not None:
        P = P[torch.as_tensor(perm, device=dev)]
    out = []
    for s in range(0, len(rows), 512):
        if net.cfg.get("heads"):
            _, e = net(C[s:s + 512], Q[s:s + 512], P[s:s + 512], Q0[s:s + 512], ev=True)
            out.append(e[..., 0].mean(0).cpu().numpy())
        else:
            p = net(C[s:s + 512], Q[s:s + 512], P[s:s + 512], Q0[s:s + 512])
            out.append(-torch.hypot(p[..., 0], DEPTH * p[..., 1])[:, START:].min(-1).values.cpu().numpy())
    return np.concatenate(out)


def swap(rows, seed=3):
    rng = np.random.default_rng(seed)
    perm = np.arange(len(rows))
    for v in {r["verb"] for r in rows}:
        idx = [i for i, r in enumerate(rows) if r["verb"] == v]
        for i in idx:
            other = [j for j in idx if rows[j]["file"] != rows[i]["file"]]
            perm[i] = rng.choice(other) if other else i
    return perm


def boot(rows, S, pairs, n=2000, seed=4):
    files = sorted({r["file"] for r in rows})
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["file"]].append(i)
    land = np.array([r["landed"] for r in rows])
    rng, diffs = np.random.default_rng(seed), defaultdict(list)
    for _ in range(n):
        idx = np.concatenate([by[f] for f in rng.choice(files, len(files))])
        for a, b in pairs:
            x, y = auc(S[a][idx][land[idx]], S[a][idx][~land[idx]]), auc(S[b][idx][land[idx]], S[b][idx][~land[idx]])
            if x is not None and y is not None:
                diffs[f"{a}-{b}"].append(x - y)
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in diffs.items()}


def table(rows, S):
    land = np.array([r["landed"] for r in rows])
    return {"n": len(rows), "landed": int(land.sum()), **{k: round(auc(s[land], s[~land]), 3) if land.any() and (~land).any() else None for k, s in S.items()}}


@torch.no_grad()
def look(rows, s, net, runs, path, n=12, dev=DEV):
    import cv2
    from couch.agent.film import jpegs
    land = np.array([r["landed"] for r in rows])
    order = np.argsort(s)
    pick = [("miss", i) for i in order[::-1] if not land[i]][:n] + [("land", i) for i in order if land[i]][:n]
    tiles = []
    for kind, i in pick:
        r = rows[i]
        e = dict(np.load(r["path"]))
        tr = ahead(e, r["t"], r["q0"] + e["feet"][r["t"], :2], 40)
        p = net(*(torch.as_tensor(r[k][None], device=dev) for k in ("ctx", "q")), torch.as_tensor(r["chunk"][None], device=dev), torch.as_tensor(r["q0"][None], device=dev))[0].cpu().numpy()
        stem = r["file"].split("_", 1)[1]
        fr = jpegs(np.load(Path(runs[r["file"].split("_")[0]]) / "episodes" / stem), [r["t"] + d for d in (0, 13, 20, 30, 40)])
        row = []
        for f, d in zip(fr, (0, 13, 20, 30, 40)):
            f = np.ascontiguousarray(f)
            g = r["q0"] + e["feet"][r["t"], :2] if d == 0 else tr[d - 1]
            cv2.circle(f, (int(g[0]), int(g[1])), 6, (255, 255, 0), 2)
            ft = e["feet"][r["t"] + d]
            if ft[2] >= 0.5:
                cv2.circle(f, (int(ft[0]), int(ft[1])), 4, (0, 255, 0), -1)
            if d:
                pf = tr[d - 1] - p[d - 1]
                cv2.circle(f, (int(pf[0]), int(pf[1])), 4, (255, 0, 0), -1)
            cv2.putText(f, f"{kind} +{d} s={s[i]:.1f} r0={r['r0']:.0f} {'pound' if r['verb'] == 2 else 'jump'} {r['file'][:7]}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            row.append(f)
        tiles.append(np.concatenate(row, 1))
    cv2.imwrite(str(path), np.concatenate(tiles, 0)[..., ::-1])


def evaluate(a):
    runs = dict(x.split("=") for x in a.runs.split(","))
    files = [Path(f) for g in a.files.split(",") for f in sorted(Path().glob(g))]
    with Pool(a.workers) as p:
        rows = [r for rs in p.starmap(attempts, [(f, runs) for f in files]) for r in rs]
    nets = {k: Forward.load(v, DEV) for k, v in (x.split("=") for x in a.nets.split(","))}
    S = {k: scores(n, rows) for k, n in nets.items()}
    if a.m in nets:
        S[f"{a.m}_tts"] = scores(nets[a.m], rows, swap(rows))
    S["r0"] = -np.array([r["r0"] for r in rows])
    subsets = {"all": lambda r: True, "pound": lambda r: r["verb"] == 2, "jump": lambda r: r["verb"] == 1, "sight": lambda r: r["sight"], "near60": lambda r: r["r0"] < 60}
    subsets |= {k: (lambda r, k=k: r["file"].startswith(k + "_")) for k in sorted({r["file"].split("_")[0] for r in rows})}
    subsets |= {f"pound_z{d}": (lambda r, d=d: r["verb"] == 2 and r["zd"] == d) for d in sorted({r["zd"] for r in rows if r["verb"] == 2})}
    res = {}
    for k, sel in subsets.items():
        idx = np.array([sel(r) for r in rows], bool)
        if idx.any():
            res[k] = table([r for r, i in zip(rows, idx) if i], {n: s[idx] for n, s in S.items()})
    if a.m in nets:
        res["ci"] = boot(rows, S, [(a.m, o) for o in S if o != a.m])
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.m in nets:
        look(rows, S[a.m], nets[a.m], runs, Path(a.out).with_suffix(".look.png"))
    Path(a.out).with_suffix(".rows.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("file", "t", "verb", "r0", "best", "landed", "sight", "zd")} | {n: float(s[j]) for n, s in S.items()}) + "\n" for j, r in enumerate(rows)))
    print(json.dumps(res))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--cache", default="")
    f.add_argument("--out", required=True)
    f.add_argument("--held", default="c2_e2,p2_e20,p2_e21,p2_e22,p2_e23")
    f.add_argument("--val", default="_e11_")
    f.add_argument("--base", default="")
    f.add_argument("--k", type=int, default=40)
    f.add_argument("--near", type=int, default=2)
    f.add_argument("--far", type=int, default=2)
    f.add_argument("--stride", type=int, default=3)
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--g", type=int, default=256)
    f.add_argument("--heads", type=int, default=0)
    f.add_argument("--workers", type=int, default=14)
    f.add_argument("--act", type=int, default=0, help="every tick within this many ticks of an active jump/pound goal is an anchor")
    f.add_argument("--reuse", default="", help="data files of earlier builds whose sets are merged with the samples built here")
    e = sub.add_parser("attempts")
    e.add_argument("--out", required=True)
    e.add_argument("--nets", required=True, help="name=path,...")
    e.add_argument("--m", default="m", help="the model whose paired bootstrap and chunk-swap control are reported")
    e.add_argument("--files", required=True, help="cache globs, comma separated")
    e.add_argument("--runs", default="b3=runs/s3/b3,b4=runs/s3/b4,b5=runs/s3/b5,b6=runs/s3/b6,b7=runs/s3/b7,b8=runs/s3/b8,b9=runs/s3/b9,p1=runs/b2/p1,p2=runs/b2/p2")
    e.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    fit(a) if a.cmd == "fit" else evaluate(a)


if __name__ == "__main__":
    main()
