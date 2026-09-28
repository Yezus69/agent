import argparse
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.film import jpegs
from couch.agent.reach import Reach, pooled

CACHE = Path("runs/s3/cache")
STRIDE, DARK, NEAR, FAR, COURSE = 5, 20.0, 30, 150, 9


def split():
    fs = sorted(CACHE.glob("b[3-9]_*.npz"))
    held = [f for f in fs if f.name[:2] in ("b8", "b9") or re.search(r"_e2[0-3]_", f.name)]
    val = [f for f in fs if f not in held and "_e11_" in f.name]
    return [f for f in fs if f not in held and f not in val], val, held


def one(f):
    z = np.load(f)
    t = np.flatnonzero(z["dark"][::STRIDE] >= DARK) * STRIDE
    return z["tok"][t], t


def frames(files, workers=8):
    with Pool(workers) as p:
        out = p.map(one, [str(f) for f in files])
    film = np.concatenate([np.full(len(t), i) for i, (_, t) in enumerate(out)])
    lo = np.concatenate([[0], np.cumsum([len(t) for _, t in out])])
    return np.concatenate([x for x, _ in out]), np.concatenate([t for _, t in out]), film, lo


def pairs(tick, film, lo, n, g):
    m = len(tick)
    a = torch.randint(0, m, (4 * n,), generator=g)
    b = (a + torch.randint(1, NEAR // STRIDE + 1, (4 * n,), generator=g) * (torch.randint(0, 2, (4 * n,), generator=g) * 2 - 1)).clamp(0, m - 1)
    ok = (film[a] == film[b]) & ((tick[a] - tick[b]).abs() <= NEAR)
    pa, pb = a[ok][:n // 2], b[ok][:n // 2]
    f = film[a]
    c = lo[f] + (torch.rand(4 * n, generator=g) * (lo[f + 1] - lo[f]).float()).long()
    ok = (tick[a] - tick[c]).abs() >= FAR
    na, nb = a[ok][:n // 2], c[ok][:n // 2]
    y = torch.cat([torch.ones(len(pa)), torch.zeros(len(na))])
    return torch.cat([pa, na]), torch.cat([pb, nb]), y


def auc(pos, neg):
    x = np.concatenate([pos, neg])
    r = x.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def embed(net, tok, dev, bs=4096):
    return torch.cat([net.embed(torch.as_tensor(tok[j:j + bs], device=dev)) for j in range(0, len(tok), bs)])


@torch.no_grad()
def scores(net, E, a, b, bs=65536):
    return torch.cat([net.score(E[a[j:j + bs]], E[b[j:j + bs]]) for j in range(0, len(a), bs)]).float().cpu().numpy()


def fit(args):
    dev = args.dev
    torch.manual_seed(args.seed)
    tr, va, _ = split()
    t0 = time.time()
    X, tick, film, lo = frames(tr[:args.films] if args.films else tr)
    V, vtick, vfilm, vlo = frames(va)
    print(f"train {len(tr)} films {len(X)} frames, val {len(va)} films {len(V)} frames, load {time.time() - t0:.0f}s", flush=True)
    tick, film, lo = torch.as_tensor(tick), torch.as_tensor(film), torch.as_tensor(lo)
    g = torch.Generator().manual_seed(args.seed)
    va_a, va_b, va_y = pairs(torch.as_tensor(vtick), torch.as_tensor(vfilm), torch.as_tensor(vlo), 20000, torch.Generator().manual_seed(123))
    net = Reach().to(dev)
    s = torch.as_tensor(X[np.random.default_rng(0).choice(len(X), 2000)], dtype=torch.float32)
    net.mu.copy_(s.mean((0, 1, 2))), net.sd.copy_(s.std((0, 1, 2)) + 1e-6)
    X, V = torch.as_tensor(X, device=dev), torch.as_tensor(V, device=dev)
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    best, log = -1, []
    for step in range(1, args.steps + 1):
        net.train()
        a, b, y = pairs(tick, film, lo, args.batch, g)
        if args.shuffle:
            y = y[torch.randperm(len(y), generator=g)]
        loss = F.binary_cross_entropy_with_logits(net(X[a.to(dev)], X[b.to(dev)]), y.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.every == 0 or step == args.steps:
            net.eval()
            E = embed(net, V, dev)
            p = scores(net, E, va_a.to(dev), va_b.to(dev))
            v = auc(p[va_y.numpy() == 1], p[va_y.numpy() == 0])
            log.append({"step": step, "loss": round(loss.item(), 4), "val_auc": round(v, 4), "min": round((time.time() - t0) / 60, 1)})
            print(log[-1], flush=True)
            if v > best:
                best = v
                net.save(args.out, step=step, val_auc=v, shuffle=args.shuffle, log=log)
    print(f"best val auc {best:.4f}", flush=True)


def yawdiff(a, b):
    d = (a.astype(np.int64) - b.astype(np.int64)) % 65536
    return np.minimum(d, 65536 - d) * 360.0 / 65536


def cases(held, rng, cap):
    out = []
    for i, f in enumerate(held):
        z = np.load(f"runs/s3/{f.name[:2]}/eval_trace/{f.name[3:]}")
        z9 = np.load(f)
        t = np.flatnonzero(z9["dark"][::STRIDE] >= DARK) * STRIDE
        t = t[z["level"][t] == COURSE]
        if len(t) < 2:
            continue
        P = np.stack([z["x"][t], z["y"][t], z["z"][t]], 1).astype(np.float64)
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        Y = yawdiff(z["cam_yaw"][t][:, None], z["cam_yaw"][t][None])
        G = np.abs(t[:, None] - t[None])
        up = np.triu(np.ones_like(D, bool), 1) & (G >= FAR)
        si, sj = np.nonzero(up & (D <= 150) & (Y >= 90))
        di, dj = np.nonzero(up & (D >= 1000) & (Y <= 30))
        if not len(si) or not len(di):
            continue
        k = rng.permutation(len(si))[:cap]
        dg = G[di, dj]
        for x in k:
            gap = G[si[x], sj[x]]
            c = np.flatnonzero((dg >= 0.75 * gap) & (dg <= 1.25 * gap))
            if not len(c):
                continue
            y = rng.choice(c)
            for same, (p, q) in ((1, (si[x], sj[x])), (0, (di[y], dj[y]))):
                out.append((i, same, t[p], t[q], D[p, q], Y[p, q]))
    return np.array(out)


def boot(film, same, S, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    fs = np.unique(film)
    idx = {f: np.flatnonzero(film == f) for f in fs}
    out = []
    for _ in range(n):
        j = np.concatenate([idx[f] for f in rng.choice(fs, len(fs))])
        s = same[j]
        out.append([auc(x[j][s == 1], x[j][s == 0]) for x in S])
    return np.array(out)


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def look(held, C, P, cos, path, rng):
    rows = []
    for same in (1, 0):
        for k in rng.choice(np.flatnonzero(C[:, 1] == same), 8, replace=False):
            i, _, ta, tb, d, y = C[k]
            f = held[int(i)]
            z = np.load(f"runs/s3/{f.name[:2]}/episodes/{f.name[3:]}")
            im = np.concatenate(list(jpegs(z, [int(ta), int(tb)])), 1)[..., ::-1].copy()
            txt = f"{'SAME' if same else 'DIFF'} {f.stem} t{int(ta)}-{int(tb)} P={P[k]:.2f} cos={cos[k]:.3f} d={d:.0f} yaw={y:.0f}"
            cv2.rectangle(im, (0, 0), (640, 18), (0, 0, 0), -1)
            cv2.putText(im, txt, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255) if same else (120, 200, 255), 1, cv2.LINE_AA)
            rows.append(im)
    sheet = np.concatenate([np.concatenate(rows[r:r + 2], 1) for r in range(0, 16, 2)], 0)
    cv2.imwrite(str(path), sheet)


def evaluate(args):
    dev = args.dev
    _, _, held = split()
    rng = np.random.default_rng(args.seed)
    C = cases(held, rng, args.cap)
    film, same, ta, tb = C[:, 0].astype(int), C[:, 1].astype(int), C[:, 2].astype(int), C[:, 3].astype(int)
    R, Rs = Reach.load(args.net, dev), Reach.load(args.shuf, dev)
    S = {"R": [], "shuf": [], "cos": []}
    for i in np.unique(film):
        z = np.load(held[i])
        j = film == i
        A, B = (torch.as_tensor(z["tok"][t[j]], device=dev) for t in (ta, tb))
        with torch.no_grad():
            S["R"].append(torch.sigmoid(R(A, B)).cpu().numpy())
            S["shuf"].append(torch.sigmoid(Rs(A, B)).cpu().numpy())
            S["cos"].append((pooled(A) * pooled(B)).sum(-1).cpu().numpy())
    S = {k: np.concatenate(v) for k, v in S.items()}
    order = np.argsort(film, kind="stable")
    C, film, same = C[order], film[order], same[order]
    res = {"pairs_same": int(same.sum()), "pairs_diff": int((same == 0).sum()), "films": int(len(np.unique(film))), "held_films": len(held)}
    for k, x in S.items():
        res[f"auc_{k}"] = round(auc(x[same == 1], x[same == 0]), 4)
    b = boot(film, same, [S["R"], S["cos"], S["shuf"]])
    res["ci_auc_R"] = ci(b[:, 0])
    res["ci_R_minus_cos"] = ci(b[:, 0] - b[:, 1])
    res["ci_R_minus_shuf"] = ci(b[:, 0] - b[:, 2])
    res["same_share_P_below_0.5"] = round(float((S["R"][same == 1] < 0.5).mean()), 4)
    res["diff_share_P_below_0.5"] = round(float((S["R"][same == 0] < 0.5).mean()), 4)
    res["same_median_P"], res["diff_median_P"] = round(float(np.median(S["R"][same == 1])), 4), round(float(np.median(S["R"][same == 0])), 4)
    X, tick, fl, lo = frames(held)
    a, bb, y = pairs(torch.as_tensor(tick), torch.as_tensor(fl), torch.as_tensor(lo), 40000, torch.Generator().manual_seed(7))
    Xg = torch.as_tensor(X, device=dev)
    for k, net in (("R", R), ("shuf", Rs)):
        p = scores(net, embed(net, Xg, dev), a.to(dev), bb.to(dev))
        res[f"own_task_auc_{k}"] = round(auc(p[y.numpy() == 1], p[y.numpy() == 0]), 4)
    res["own_task_pairs"] = int(len(y))
    res["pass"] = bool(res["auc_R"] >= 0.70 and res["ci_R_minus_cos"][0] > 0 and res["auc_shuf"] <= 0.60)
    res["net"], res["shuf_net"] = args.net, args.shuf
    Path(args.result).write_text(json.dumps(res, indent=1))
    np.savez_compressed(Path(args.result).with_suffix(".pairs.npz"), C=C, R=S["R"], shuf=S["shuf"], cos=S["cos"])
    print(json.dumps(res, indent=1))
    look(held, C, S["R"], S["cos"], Path(args.result).parent / "look.png", np.random.default_rng(args.seed + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--out", default="runs/e1/reach/r.pt")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--films", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--net", default="runs/e1/reach/r.pt")
    ap.add_argument("--shuf", default="runs/e1/reach/r_shuf.pt")
    ap.add_argument("--cap", type=int, default=60)
    ap.add_argument("--result", default="runs/e1/reach/result.json")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fit(args) if args.cmd == "fit" else evaluate(args)
