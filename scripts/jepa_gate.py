import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from couch.agent.learn import Learner
from couch.agent.wm import CAM, NEUTRAL, Store, blocks, padvec, split

HORIZONS, HIST, N, BOOT = (10, 20, 50), 150, 1000, 1000
ROW = np.dtype([("tick", "<i4"), ("i", "<i2"), ("flag", "u1"), ("allow", "u1"), ("cell", "u1"), ("gx", "<f2"), ("gy", "<f2"), ("sum", "<i8")])
XP = 2


def telemetry(run):
    fs = sorted(glob.glob(str(run / "telem" / "t*.npz")))
    assert fs and Path(fs[0]).stem == "t00000000"
    return np.concatenate([np.load(f)["level"] for f in fs]), np.concatenate([np.load(f)["pos"] for f in fs])


def chunks(s, run):
    pl = np.fromfile(run / "plan.bin", ROW)
    pl = pl[:len(pl) // s.n * s.n].reshape(-1, s.n)
    assert (pl["tick"] == np.arange(len(pl))[:, None]).all()
    x = (pl["flag"] & XP) > 0
    on = x & ~np.r_[np.zeros((1, s.n), bool), x[:-1]]
    out = []
    for t, b in zip(*np.nonzero(on)):
        L = int(np.argmin(x[t:, b])) if not x[t:, b].all() else len(x) - t
        out.append((int(t), int(b), L))
    return out


def windows(s, rng, n, h=max(HORIZONS)):
    out = []
    while len(out) < n:
        t, b = int(rng.integers(HIST, s.R - h)), int(rng.integers(s.n))
        if s.ok(t - HIST + 1, b, HIST + h):
            out.append((t, b))
    return out


@torch.no_grad()
def embed(model, s, items, dev, h=max(HORIZONS)):
    zs = []
    for i in range(0, len(items), 16):
        tok = np.stack([s.window(t - HIST + 1, b, HIST + h)[0] for t, b in items[i:i + 16]])
        with torch.autocast("cuda", torch.bfloat16):
            zs.append(model.encode(torch.from_numpy(tok).to(dev)).float())
    return torch.cat(zs)


def pads(s, items, h=max(HORIZONS)):
    return torch.from_numpy(np.stack([s.window(t - HIST + 1, b, HIST + h)[1] for t, b in items]))


@torch.no_grad()
def predict(model, z, p, h, dev):
    k, out = model.k, []
    P = HIST // k
    for i in range(0, len(z), 64):
        zz, pp = z[i:i + 64].to(dev), p[i:i + 64].to(dev)
        ctx = zz[:, k - 1:HIST:k]
        a = blocks(pp[:, k - 1:HIST - 1 + h + k - 1][:, :(P - 1 + h // k) * k], k)
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.rollout(ctx, a[:, :P], a[:, P - 1:P - 1 + h // k])[:, -1].float())
    return torch.cat(out)


def boot(groups, fn, rng, n=BOOT):
    g = np.asarray(groups)
    u = np.unique(g)
    idx = {x: np.flatnonzero(g == x) for x in u}
    v = [fn(np.concatenate([idx[x] for x in rng.choice(u, len(u))])) for _ in range(n)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def auc(e, s):
    return float(((e < s) + 0.5 * (e == s)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    dev, rng, t0 = torch.device(a.device), np.random.default_rng(a.seed), time.time()
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = Learner.build(st, None, a.device).model.eval()
    k = model.k
    _, held = split()
    res = {"ckpt": a.ckpt, "step": st.get("step"), "block": k, "held": [str(x) for x in held], "horizons": HORIZONS, "hist": HIST}
    W, X = [], []
    for root in held:
        s, run = Store(root), Path(root).parent
        lv, pos = telemetry(run)
        W += [(s, run, t, b) for t, b in windows(s, rng, N // len(held))]
        ch = chunks(s, run)
        ok = [(t, b, L) for t, b, L in ch if t - HIST + 1 >= 0 and t + max(HORIZONS) < min(s.R, len(lv)) and s.ok(t - HIST + 1, b, HIST + max(HORIZONS))]
        T_, B_ = np.array([c[0] for c in ok]), np.array([c[1] for c in ok])
        LV, PS = lv[T_, B_], pos[T_, B_]
        for i, (t, b, L) in enumerate(ok):
            same = np.flatnonzero((LV == LV[i]) & ~((B_ == b) & (np.abs(T_ - t) < 50)))
            if not len(same):
                continue
            j = same[int(rng.choice(np.argsort(np.linalg.norm(PS[same] - PS[i], axis=-1))[:10]))]
            X.append((s, run, t, b, L, int(T_[j]), int(B_[j])))
    X = [X[i] for i in rng.permutation(len(X))[:N]]
    res["n_windows"], res["n_xp"] = len(W), len(X)
    group = lambda items: [f"{it[1].parent.name}/{it[3]}" for it in items]

    def load(items):
        z, p = [], []
        for s in {id(it[0]): it[0] for it in items}.values():
            sub = [(it[2], it[3]) for it in items if it[0] is s]
            z.append(embed(model, s, sub, dev).cpu())
            p.append(pads(s, sub))
        return torch.cat(z), torch.cat(p)

    W = sorted(W, key=lambda it: id(it[0]))
    zw, pw = load(W)
    pred, decoy = {}, {}
    for h in HORIZONS:
        tgt = zw[:, HIST - 1 + h]
        em = (predict(model, zw, pw, h, dev).cpu() - tgt).pow(2).mean(-1).numpy()
        ep = (zw[:, HIST - 1] - tgt).pow(2).mean(-1).numpy()
        red = lambda i: 1 - em[i].mean() / ep[i].mean()
        pred[h] = {"n": len(em), "model_err": round(float(em.mean()), 5), "persist_err": round(float(ep.mean()), 5), "reduction": round(float(red(np.arange(len(em)))), 4), "ci95": boot(group(W), red, rng), "pass": bool(red(np.arange(len(em))) >= 0.20)}
        noc = ~(pw[:, HIST - 1:HIST - 1 + h, 1 + CAM[0]:1 + CAM[-1] + 1] > 0).any(-1).any(-1).numpy()
        zz, pp, g = zw[noc], pw[noc], tgt[noc]
        cost = lambda p: (predict(model, zz, p, h, dev).cpu() - g).pow(2).sum(-1).numpy()
        stat = pp.clone()
        stat[:, HIST - 1:] = torch.tensor(NEUTRAL)
        cs, cl, cc = cost(stat), cost(pp), {}
        for j, name in zip(CAM, ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")):
            cp = stat.clone()
            cp[:, HIST - 1:HIST - 1 + h, 1 + j] = 1
            cc[name] = cost(cp)
        decoy[h] = {"n": int(noc.sum()), "stationary": round(float(cs.mean()), 4), "logged": round(float(cl.mean()), 4)}
        for name, c in cc.items():
            decoy[h][name] = {"mean": round(float(c.mean()), 4), "reduction_vs_stationary": round(float(1 - c.mean() / cs.mean()), 4), "frac_below_stationary": round(float((c < cs).mean()), 4)}
        decoy[h]["pass"] = bool(all(c.mean() >= cs.mean() for c in cc.values()))
    res["prediction"], res["decoy"] = pred, decoy
    X = sorted(X, key=lambda it: id(it[0]))
    zx, px = load(X)
    alt = torch.cat([pads(s, [(t2, b2) for it in X if it[0] is s for t2, b2 in [(it[5], it[6])]]) for s in {id(it[0]): it[0] for it in X}.values()])
    disc = {}
    for h in HORIZONS:
        tgt = zx[:, HIST - 1 + h]
        ee = (predict(model, zx, px, h, dev).cpu() - tgt).pow(2).sum(-1).numpy()
        sh = px.clone()
        for i, it in enumerate(X):
            n = min(it[4], h)
            sh[i, HIST - 1:HIST - 1 + n] = alt[i, HIST - 1:HIST - 1 + n]
        es = (predict(model, zx, sh, h, dev).cpu() - tgt).pow(2).sum(-1).numpy()
        A = auc(ee, es)
        ci = boot(group(X), lambda i: auc(ee[i], es[i]), rng)
        disc[h] = {"n": len(ee), "auc": round(A, 4), "ci95": ci, "identical": round(float((ee == es).mean()), 4), "pass": bool(A >= 0.65 and ci[0] > 0.55)}
    res["discrimination"] = disc
    res["xp_len_median"] = float(np.median([it[4] for it in X])) if X else None
    res["pass"] = {"prediction": all(v["pass"] for v in pred.values()), "discrimination": all(v["pass"] for v in disc.values()), "decoy": all(v["pass"] for v in decoy.values())}
    res["sec"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
