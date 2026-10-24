import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from couch.agent.archive import Archive, stores
from couch.agent.learn import Learner
from couch.agent.wm import CAM, NEUTRAL, Feed, blocks

HORIZONS, HIST, N, BOOT, NEAR = (10, 20, 50), 150, 1000, 1000, 10
L = HIST + max(HORIZONS)


def telemetry(run):
    fs = sorted(glob.glob(str(run / "telem" / "t*.npz")))
    if not fs or Path(fs[0]).stem != "t00000000":
        return None
    return np.concatenate([np.load(f)["level"] for f in fs]), np.concatenate([np.load(f)["pos"] for f in fs])


def xp_items(ar, rng):
    x, out = ar.xp(), []
    for si, run in enumerate(ar.runs):
        tel = telemetry(run.root.parent)
        c = x[(x["store"] == si) & (x["row"] >= HIST - 1) & np.isin(x["body"], ar.bodies["held"][si])]
        if tel is None or not len(c):
            continue
        lv, pos = tel
        t0 = c["row"] - HIST + 1
        ok = (t0 + L <= run.R) & (c["tick"] < len(lv))
        ok[ok] &= run.send[t0[ok], c["body"][ok]] >= t0[ok] + L - 1
        c = c[ok]
        LV, PS = lv[c["tick"], c["body"]], pos[c["tick"], c["body"]]
        for i in range(len(c)):
            same = np.flatnonzero((LV == LV[i]) & ~((c["body"] == c["body"][i]) & (np.abs(c["row"] - c["row"][i]) < 50)))
            if len(same):
                j = same[int(rng.choice(np.argsort(np.linalg.norm(PS[same] - PS[i], axis=-1))[:NEAR]))]
                out.append((si, int(c["row"][i]) - HIST + 1, int(c["body"][i]), int(c["len"][i]), int(c["row"][j]) - HIST + 1, int(c["body"][j])))
    return [out[i] for i in rng.permutation(len(out))]


@torch.no_grad()
def embed(model, feed, key, dev):
    zs, ps = [], []
    for i in range(0, len(key), 16):
        tok, pad = feed.read(key[i:i + 16], L)
        with torch.autocast("cuda", torch.bfloat16):
            zs.append(model.encode(tok.to(dev)).float().cpu())
        ps.append(pad)
    return torch.cat(zs), torch.cat(ps)


@torch.no_grad()
def predict(model, z, p, h, dev):
    k, out = model.k, []
    P = HIST // k
    for i in range(0, len(z), 64):
        zz, pp = z[i:i + 64].to(dev), p[i:i + 64].to(dev)
        a = blocks(pp[:, k - 1:k - 1 + (P - 1 + h // k) * k], k)
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.rollout(zz[:, k - 1:HIST:k], a[:, :P], a[:, P - 1:P - 1 + h // k])[:, -1].float().cpu())
    return torch.cat(out)


def boot(groups, fn, rng, n=BOOT):
    g = np.asarray(groups)
    idx = {x: np.flatnonzero(g == x) for x in np.unique(g)}
    u = list(idx)
    v = [fn(np.concatenate([idx[u[j]] for j in rng.integers(len(u), size=len(u))])) for _ in range(n)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def auc(e, s):
    return float(((e < s) + 0.5 * (e == s)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n", type=int, default=N)
    a = ap.parse_args()
    dev, rng, t0 = torch.device(a.device), np.random.default_rng(a.seed), time.time()
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = Learner.build(st, None, a.device).model.eval()
    ar = Archive(stores(), seed=a.seed)
    feed = Feed(ar, HIST)
    res = {"ckpt": a.ckpt, "step": st.get("step"), "block": model.k, "split": "Archive held bodies (b % 6 == 5)", "horizons": HORIZONS, "hist": HIST}
    W = feed.keys(a.n, L, "held", np.zeros(a.n, bool))
    zw, pw = embed(model, feed, W, dev)
    gw = [f"{ar.runs[s].root.parent.name}/{b}" for s, _, b in W]
    pred, decoy = {}, {}
    for h in HORIZONS:
        tgt = zw[:, HIST - 1 + h]
        em = (predict(model, zw, pw, h, dev) - tgt).pow(2).mean(-1).numpy()
        ep = (zw[:, HIST - 1] - tgt).pow(2).mean(-1).numpy()
        red = lambda i: 1 - em[i].mean() / ep[i].mean()
        r0 = red(np.arange(len(em)))
        pred[h] = {"n": len(em), "bodies": len(set(gw)), "model_err": round(float(em.mean()), 5), "persist_err": round(float(ep.mean()), 5), "reduction": round(float(r0), 4), "ci95": boot(gw, red, rng), "pass": bool(r0 >= 0.20)}
        noc = ~(pw[:, HIST - 1:HIST - 1 + h, 1 + CAM[0]:2 + CAM[-1]] > 0).any(-1).any(-1).numpy()
        zz, pp, g = zw[noc], pw[noc], tgt[noc]
        cost = lambda p: (predict(model, zz, p, h, dev) - g).pow(2).sum(-1).numpy()
        stat = pp.clone()
        stat[:, HIST - 1:] = torch.tensor(NEUTRAL)
        cs, cl = cost(stat), cost(pp)
        decoy[h] = {"n": int(noc.sum()), "stationary": round(float(cs.mean()), 4), "logged": round(float(cl.mean()), 4)}
        ok = True
        for j, name in zip(CAM, ("C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")):
            cp = stat.clone()
            cp[:, HIST - 1:HIST - 1 + h, 1 + j] = 1
            c = cost(cp)
            decoy[h][name] = {"mean": round(float(c.mean()), 4), "reduction_vs_stationary": round(float(1 - c.mean() / cs.mean()), 4), "frac_below_stationary": round(float((c < cs).mean()), 4)}
            ok &= bool(c.mean() >= cs.mean())
        decoy[h]["pass"] = ok
    res["prediction"], res["decoy"] = pred, decoy
    X = xp_items(ar, rng)[:a.n]
    res["n_xp"] = len(X)
    kx = np.array([(s, t, b) for s, t, b, *_ in X], np.int64).reshape(-1, 3)
    ka = np.array([(s, t2, b2) for s, _, _, _, t2, b2 in X], np.int64).reshape(-1, 3)
    zx, px = embed(model, feed, kx, dev)
    alt = torch.cat([feed.read(ka[i:i + 64], L)[1] for i in range(0, len(ka), 64)])
    gx = [f"{ar.runs[s].root.parent.name}/{b}" for s, _, b in kx]
    disc = {}
    for h in HORIZONS:
        tgt = zx[:, HIST - 1 + h]
        ee = (predict(model, zx, px, h, dev) - tgt).pow(2).sum(-1).numpy()
        sh = px.clone()
        for i, it in enumerate(X):
            n = min(it[3], h)
            sh[i, HIST - 1:HIST - 1 + n] = alt[i, HIST - 1:HIST - 1 + n]
        es = (predict(model, zx, sh, h, dev) - tgt).pow(2).sum(-1).numpy()
        A = auc(ee, es)
        ci = boot(gx, lambda i: auc(ee[i], es[i]), rng)
        disc[h] = {"n": len(ee), "bodies": len(set(gx)), "auc": round(A, 4), "ci95": ci, "identical_pads": round(float((sh == px).all(-1).all(-1).float().mean()), 4), "pass": bool(A >= 0.65 and ci[0] > 0.55)}
    res["discrimination"] = disc
    res["xp_len_median"] = float(np.median([it[3] for it in X])) if X else None
    res["pass"] = {"prediction": all(v["pass"] for v in pred.values()), "discrimination": all(v["pass"] for v in disc.values()), "decoy": all(v["pass"] for v in decoy.values())}
    res["sec"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
