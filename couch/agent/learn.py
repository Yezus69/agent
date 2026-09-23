import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from couch.agent import hud
from couch.agent.pursuit import CANDS, TEXT, WATER, QNet, place

HEADS = ("water", "text", "progress", "regress", "depth")
RATE = ("water", "depth")
WEIGHTS = (-1 / 30, 0.0, 1.0, -3.0, 0.0)
PCA = 64


def rank_of(plan):
    return {s["name"]: i for i, s in enumerate(reversed(plan["scenes"]))}


def died(path, body):
    cache = path.with_suffix(f".died{hashlib.md5((Path(body) / 'hud.npz').read_bytes()).hexdigest()[:8]}.npy")
    if cache.exists():
        return np.load(cache)
    d = hud.deaths(hud.lives(path, body))
    np.save(cache, d)
    return d


class Places:
    def __init__(self, body, device):
        self.keep = ~np.load(Path(body) / "hud_mask.npy")
        self.tag = hashlib.md5(self.keep.tobytes()).hexdigest()[:8]
        self.dev, self.enc = torch.device(device), None

    def encode(self, z, idx):
        from couch.perception.encoder import Encoder, prep
        jpg, off = z["jpg"], z["off"]
        frames = [np.asarray(Image.open(io.BytesIO(jpg[off[i]:off[i + 1]].tobytes())).convert("RGB")) for i in idx]
        hw = tuple(16 * (v // 16) for v in frames[0].shape[:2])
        if self.enc is None:
            self.enc = Encoder(self.dev, hw, batch_size=64)
        out = []
        for s in range(0, len(frames), 64):
            x = prep(np.stack(frames[s:s + 64]), self.dev, long_side=max(hw))
            m = len(x)
            if m < 64:
                x = torch.cat([x, x.new_zeros(64 - m, *x.shape[1:])])
            p, _ = self.enc(x)
            out.append(place(p[:m], hw, torch.as_tensor(self.keep, device=self.dev)).half().cpu().numpy())
        return np.concatenate(out)

    def __call__(self, path, z, idx):
        cache = path.with_suffix(f".place{self.tag}.npz")
        have = {}
        if cache.exists():
            c = np.load(cache)
            have = dict(zip(c["idx"].tolist(), c["g"]))
        need = [i for i in idx if i not in have]
        if need:
            have |= dict(zip(need, self.encode(z, need)))
            k = sorted(have)
            np.savez(cache, idx=np.array(k, np.int32), g=np.stack([have[i] for i in k]))
        return np.stack([have[i] for i in idx]).astype(np.float32)


def gauge(G, V, T, q=0.2, k=2, device="cuda", chunk=512, seed=0):
    dev = torch.device(device)
    mean = G.mean(0)
    X = F.normalize(torch.as_tensor(G - mean, device=dev), dim=1).half()
    Vt, Tt, nv = torch.as_tensor(V, device=dev), torch.as_tensor(T, dtype=torch.float32, device=dev), int(V.max()) + 1
    rng = np.random.default_rng(seed)
    probe = torch.as_tensor(rng.choice(len(X), min(20000, len(X)), replace=False), device=dev)
    nn = torch.cat([torch.where(Vt[probe[s:s + chunk], None] == Vt[None], -2.0, (X[probe[s:s + chunk]] @ X.T).float()).max(1).values for s in range(0, len(probe), chunk)])
    radius = float(torch.quantile(nn, q))
    out = torch.full((len(X),), float("nan"), device=dev)
    for s in range(0, len(X), chunk):
        S = (X[s:s + chunk] @ X.T).float()
        m = (S >= radius) & (Vt[s:s + chunk, None] != Vt[None])
        first = torch.full((len(S), nv), float("inf"), device=dev).scatter_reduce(1, Vt[None].expand_as(S), torch.where(m, Tt[None].expand_as(S), float("inf")), "amin")
        kth = first.sort(1).values[:, k - 1]
        out[s:s + chunk] = torch.where(torch.isfinite(kth), kth, Tt[s:s + chunk])
    return out.cpu().numpy(), {"mean": mean, "radius": radius, "q": q, "k": k}


def progress(depth, frontier_mask):
    d = np.where(frontier_mask, depth, np.nan)
    pad = np.concatenate([[np.nan], d, [np.nan]])
    win = np.stack([pad[:-2], pad[1:-1], pad[2:]])
    ok = np.isfinite(win).sum(0) >= 2
    med = np.zeros(len(d))
    med[ok] = np.nanmedian(win[:, ok], 0)
    best = np.maximum.accumulate(med)
    return np.diff(best, append=best[-1])


def cached(path, name, tag, make):
    cache = path.with_suffix(f".{name}{tag}.npy")
    if cache.exists():
        return np.load(cache)
    v = make()
    np.save(cache, v)
    return v


def load(runs, plan, body, last=2000, device="cuda", pca=None):
    rank = rank_of(plan)
    frontier = max(rank.values())
    wc = torch.load(Path(body) / "certs" / "water.pt", weights_only=False)
    w, b, mu, sd = (np.asarray(v, np.float32) if not np.isscalar(v) else v for v in (wc["w"], wc["b"], wc["mu"], wc["sd"]))
    wtag = hashlib.md5(np.asarray(w).tobytes()).hexdigest()[:8]
    places = Places(body, device)
    paths = sorted((p for run in runs for p in (Path(run) / "episodes").glob("e*_*.npz") if p.stem.count(".") == 0), key=lambda p: p.stat().st_mtime)[-last:]
    use_hud = (Path(body) / "hud.npz").exists()
    rng = np.random.default_rng(0)
    eps, sample, G, V, T, nvis = [], [], [], [], [], 0
    for p in paths:
        z = np.load(p)
        tick = z["tick"]
        if len(tick) < 10:
            continue
        x = z["x"]
        r = np.array([rank.get(s, 0) for s in z["scene"]])
        wet = cached(p, "wet", wtag, lambda: (1 / (1 + np.exp(-(((z["f"][:, :768].astype(np.float32) - mu) / sd) @ w + b))) / (1 + np.exp(-x[:, 64 + WATER]))).astype(np.float32))
        idx = np.flatnonzero(r == frontier)
        if len(idx):
            start = np.r_[True, np.diff(idx) > 1]
            vis = np.cumsum(start) - 1
            G.append(places(p, z, idx))
            V.append(vis + nvis)
            T.append((tick[idx] - tick[idx][start][vis]) / 10.0)
            nvis += vis.max() + 1
        if pca is None:
            sample.append(z["f"][np.sort(rng.choice(len(tick), min(20, len(tick)), replace=False))].astype(np.float32))
        gap = np.diff(tick, append=tick[-1] + 10).clip(1, 60)
        eps.append((p, x, z["pick"].astype(np.int64), r, gap, died(p, body) if use_hud else np.zeros(len(tick), bool), wet, idx))
    if pca is None:
        S = np.concatenate(sample)
        m = S.mean(0)
        lam, vec = np.linalg.eigh(np.cov((S - m).T))
        pca = {"m": m, "w": (vec[:, ::-1][:, :PCA] / np.sqrt(lam[::-1][:PCA] + 1e-6)).astype(np.float32)}
    ptag = hashlib.md5(pca["w"].tobytes()).hexdigest()[:8]
    depth, info = gauge(np.concatenate(G), np.concatenate(V), np.concatenate(T), device=device) if G else (np.zeros(0), None)
    scale = float(np.nanpercentile(depth, 95)) if len(depth) else 1.0
    if info is not None:
        info["scale"] = scale
    Tn, E = max(len(e[1]) for e in eps), len(eps)
    nin = eps[0][1].shape[1]
    X, A = np.zeros((Tn, E, nin + PCA), np.float32), np.zeros((Tn, E), np.int64)
    R, Gp, D, Vm, W, P = np.zeros((Tn, E), np.int64), np.full((Tn, E), 10, np.int64), np.zeros((Tn, E), bool), np.zeros((Tn, E), bool), np.zeros((Tn, E), np.float32), np.zeros((Tn, E), np.float32)
    off = 0
    for j, (p, x, a, r, g, d, wet, idx) in enumerate(eps):
        n = len(x)
        X[:n, j, :nin], X[:n, j, nin:] = x, cached(p, "pca", ptag, lambda: ((np.load(p)["f"].astype(np.float32) - pca["m"]) @ pca["w"]).astype(np.float32))
        A[:n, j], R[:n, j], Gp[:n, j], D[:n, j], Vm[:n, j], W[:n, j] = a, r, g, d, True, wet
        dd = np.full(n, np.nan)
        dd[idx] = depth[off:off + len(idx)] / scale
        off += len(idx)
        P[:n, j] = progress(dd, r == frontier)
    return X, A, R, Gp, D, Vm, W, P, pca, info, [str(e[0]) for e in eps]


def memory(X, A, R, G, V, P, frontier, gamma=0.97, perm=None):
    ret, acc = np.zeros_like(P), np.zeros(P.shape[1], np.float32)
    for t in range(len(P) - 1, -1, -1):
        acc = np.where(R[t] == frontier, P[t] + gamma ** (G[t] / 10.0) * acc, 0.0)
        ret[t] = acc
    if perm is not None:
        ret = ret[:, perm]
    m = V & (R == frontier)
    e = X[..., -PCA:][m]
    return {"e": (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float16), "a": A[m].astype(np.int16), "r": ret[m].astype(np.float16)}


def recall(q, mem, k=64, nact=18, optimism=None):
    out = torch.full((len(q), nact), float("nan"), device=q.device)
    for a, (E, r) in enumerate(mem["by"]):
        if len(r) >= k:
            v = r[(q @ E.T).topk(k, dim=1).indices].float()
            out[:, a] = v.mean(1) if optimism is None else v.kthvalue(max(1, round(optimism * k)), dim=1).values
    return torch.where(torch.isnan(out), out.nanmean(1, keepdim=True), out)


def episodic(mem, device, k=64, sample=4000, seed=0, optimism=None):
    t = {"e": torch.as_tensor(mem["e"], device=device), "r": torch.as_tensor(mem["r"], device=device)}
    a = torch.as_tensor(mem["a"].astype(np.int64), device=device)
    t["by"] = [(t["e"][a == j].contiguous(), t["r"][a == j].contiguous()) for j in range(18)]
    pick = np.random.default_rng(seed).choice(len(mem["a"]), min(sample, len(mem["a"])), replace=False)
    q = recall(t["e"][torch.as_tensor(pick, device=device)], t, k, optimism=optimism)
    return t, 5.0 / (float((q.max(1).values - q.mean(1)).median()) + 1e-6)


def events(X, R, V, D, W, P, frontier):
    box = 1 / (1 + np.exp(-X[..., 64 + TEXT])) > .9
    ev = np.zeros((len(HEADS),) + R.shape, np.float32)
    best = np.maximum.accumulate(R, 0)
    ev[0, :-1] = W[1:] * (R[1:] < frontier)
    ev[1, :-1] = box[:-1] & ~box[1:] & V[1:]
    ev[2, :-1] = (R[1:] > best[:-1]) & V[1:]
    ev[3, :-1] = ((R[1:] < R[:-1]) | D[1:]) & V[1:]
    ev[4] = P
    end = np.zeros(R.shape, np.float32)
    end[:-1] = D[1:] & V[1:]
    return ev * V[None], end


def warm(q0, nin, nact, H):
    old = {k: torch.as_tensor(v) for k, v in q0["net"].items()}
    nin0 = q0["nin"]
    na0 = old["inp.weight"].shape[1] - nin0
    h0 = len(old["out.bias"]) // na0
    names0 = q0.get("heads", HEADS[:3])[:h0]
    net = QNet(nin, H, nact)
    sd = net.state_dict()
    for k in ("gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "inp.bias"):
        sd[k] = old[k]
    xin = min(nin0, nin)
    sd["inp.weight"].zero_()
    sd["inp.weight"][:, :xin] = old["inp.weight"][:, :xin]
    sd["inp.weight"][:, nin:nin + na0] = old["inp.weight"][:, nin0:]
    ow, ob = old["out.weight"].view(h0, na0, -1), old["out.bias"].view(h0, na0)
    Wt, Bt = sd["out.weight"].view(H, nact, -1), sd["out.bias"].view(H, nact)
    for j, h in enumerate(HEADS):
        if h in names0:
            s = names0.index(h)
            Wt[j] = torch.cat([ow[s], ow[s].mean(0, keepdim=True).expand(nact - na0, -1)])
            Bt[j] = torch.cat([ob[s], ob[s].mean(0, keepdim=True).expand(nact - na0)])
        else:
            Wt[j], Bt[j] = 0, float(np.log(0.02 / 0.98))
    net.load_state_dict(sd)
    return net


def refit(runs, body, steps=3000, gamma=0.97, lr=1e-3, shuffle=False, seed=0, device="cuda", last=2000, beta=None):
    body = Path(body)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    plan = json.loads((body / "plan.json").read_text())
    frontier = max(rank_of(plan).values())
    q0 = torch.load(body / "critic.pt", weights_only=False, map_location="cpu")
    X, A, R, G, D, V, W, P, pca, info, paths = load(runs, plan, body, last, device, {k: np.asarray(v) for k, v in q0["pca"].items()} if "pca" in q0 else None)
    nx = X.shape[-1]
    ev, end = events(X, R, V, D, W, P, frontier)
    perm = rng.permutation(X.shape[1]) if shuffle else None
    mem = memory(X, A, R, G, V, P, frontier, gamma, perm)
    if shuffle:
        for j in (0, 2, 3, 4):
            ev[j] = ev[j][:, perm] * V
        end = end[:, perm] * V
    dev = torch.device(device)
    t = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
    mu0, sd0 = np.asarray(q0["mu"], np.float32), np.asarray(q0["sd"], np.float32)
    mu = np.concatenate([mu0, np.zeros(nx - len(mu0), np.float32)])
    sdv = np.concatenate([sd0, np.ones(nx - len(sd0), np.float32)])
    x = (t(X) - t(mu)) / t(sdv)
    a = t(A, torch.long)
    prev = torch.cat([torch.zeros_like(a[:1]), a[:-1]])
    e, v = t(ev).permute(1, 2, 0), t(V)
    disc, alive = t(gamma ** (G / 10.0)), t(1 - end)
    live_next = torch.cat([v[1:], torch.zeros_like(v[:1])])
    nact, H = len(CANDS), len(HEADS)
    net = warm(q0, nx, nact, H).to(dev)
    tgt = QNet(nx, H, nact).to(dev)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr)
    E, log = X.shape[1], []
    rate = torch.tensor([h in RATE for h in HEADS], device=dev)
    for it in range(steps):
        ep = t(rng.choice(E, min(64, E), replace=False), torch.long)
        lg, _ = net(x[:, ep], prev[:, ep])
        with torch.no_grad():
            lt, _ = tgt(x[:, ep], prev[:, ep])
            q = torch.sigmoid(lt.gather(-1, a[:, ep, None, None].expand(-1, -1, H, 1))[..., 0])
            boot = torch.cat([q[1:], torch.zeros_like(q[:1])]) * live_next[:, ep, None]
            g, k = disc[:, ep, None], alive[:, ep, None] * boot
            y = torch.where(rate, (1 - g) * e[:, ep] + g * k, e[:, ep] + g * (1 - e[:, ep]) * k)
        qa = lg.gather(-1, a[:, ep, None, None].expand(-1, -1, H, 1))[..., 0]
        w = v[:, ep, None].expand(-1, -1, H)
        loss = (F.binary_cross_entropy_with_logits(qa, y.clamp(0, 1), reduction="none") * w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pt, pn in zip(tgt.parameters(), net.parameters()):
                pt.mul_(.99).add_(.01 * pn)
        if it % 500 == 0 or it == steps - 1:
            log.append({"it": it, "loss": round(float(loss), 5), "q": [round(float((torch.sigmoid(qa[..., j]) * w[..., j]).sum() / w[..., j].sum()), 4) for j in range(H)]})
    with torch.no_grad():
        lg = torch.cat([net(x[:, s:s + 64], prev[:, s:s + 64])[0] for s in range(0, E, 64)], 1)
        live = v > 0
        tau = [0.2 * float((lg[..., j, :].max(-1).values - lg[..., j, :].mean(-1))[live].median()) + 1e-6 for j in range(H)]
        if beta is None:
            beta = calibrate(lg, live, gamma)
            beta["episodic"] = episodic(mem, dev, optimism=q0.get("optimism"))[1]
    reach, gain = (R == frontier).any(0), P.sum(0)
    curve = [[s, round(float(reach[s:s + 200].mean()), 3), round(float(gain[s:s + 200].mean()), 3)] for s in range(0, E, 200)]
    stats = {"episodes": int(E), "decisions": int(V.sum()), "events": {h: round(float(ev[j].sum()), 1) for j, h in enumerate(HEADS)}, "tau": tau, "beta": beta, "shuffle": shuffle,
             "gauge": {k: v for k, v in (info or {}).items() if k != "mean"}, "curve": curve, "log": log}
    state = {"net": {k: val.cpu() for k, val in net.state_dict().items()}, "mu": mu, "sd": sdv, "tau": tau, "beta": beta, "weights": list(WEIGHTS), "heads": list(HEADS), "nact": nact, "nin": nx,
             "gamma": gamma, "pca": pca, "gauge": info, "episodic": mem, "optimism": q0.get("optimism"), "source": {"runs": [str(r) for r in runs], "stats": stats}}
    return state, stats


def remember(runs, body, device="cuda", last=2000):
    body = Path(body)
    plan = json.loads((body / "plan.json").read_text())
    q = torch.load(body / "critic.pt", weights_only=False, map_location="cpu")
    X, A, R, G, D, V, W, P, pca, info, paths = load(runs, plan, body, last, device, {k: np.asarray(v) for k, v in q["pca"].items()})
    mem = memory(X, A, R, G, V, P, max(rank_of(plan).values()), q["gamma"])
    beta = {"": q["beta"][""], "episodic": episodic(mem, torch.device(device), optimism=q.get("optimism"))[1]}
    reach, gain = (R == max(rank_of(plan).values())).any(0), P.sum(0)
    curve = [[s, round(float(reach[s:s + 200].mean()), 3), round(float(gain[s:s + 200].mean()), 3)] for s in range(0, X.shape[1], 200)]
    return q | {"episodic": mem, "beta": beta, "gauge": info}, {"episodes": int(X.shape[1]), "memory": len(mem["a"]), "beta": beta, "curve": curve}


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


def visits(runs, body, last=2000, least=20, tail=10, spawn=0.8, share=0.1, dark=20):
    plan = json.loads((Path(body) / "plan.json").read_text())
    deepest, when = plan["scenes"][0]["name"], plan["scenes"][0].get("when")
    c = torch.load(Path(body) / "certs" / f"{when}.pt", weights_only=False)
    cw, cb, cm, cs = np.asarray(c["w"], np.float32), float(c["b"]), np.asarray(c["mu"], np.float32), np.asarray(c["sd"], np.float32)
    paths = sorted((p for run in runs for p in (Path(run) / "episodes").glob("e*_*.npz") if p.stem.count(".") == 0), key=lambda p: p.stat().st_mtime)[-last:]
    eps = []
    for p in paths:
        z = np.load(p)
        idx = np.flatnonzero(z["scene"] == deepest) if "g" in z.files else []
        if len(idx):
            eps.append((p, z, np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)))
    if not eps:
        return None
    gm = np.concatenate([z["g"][::20] for _, z, _ in eps]).astype(np.float32).mean(0)
    ex = unit(np.stack([z["g"][segs[0][:3]].astype(np.float32).mean(0) for _, z, segs in eps]) - gm)
    G, V, T, ok, P, src = [], [], [], [], [], []
    for p, z, segs in eps:
        entries = [segs[0][0]]
        for k in range(1, len(segs)):
            w = np.arange(segs[k - 1][-1] + 1, min(segs[k][0] + 3, len(z["tick"])))
            like = ((unit(z["g"][w].astype(np.float32) - gm) @ ex.T) >= spawn).mean(1) >= share
            if like.any():
                entries.append(w[np.argmax(like)])
        cert = (((z["f"][:, :768].astype(np.float32) - cm) / cs) @ cw + cb) > 0
        box = 1 / (1 + np.exp(-z["x"][:, 64 + TEXT])) > .9
        for e, nxt in zip(entries, entries[1:] + [segs[-1][-1] + 1]):
            s = np.arange(e, nxt)
            t = (z["tick"][s] - z["tick"][s[0]]) / 10.0
            blk = np.flatnonzero((z["dark"][s] < dark) & (t >= 10))
            s = s[:blk[0]] if len(blk) else s
            ct = np.flatnonzero(cert[s])
            if not len(ct) or ct[-1] + 1 < least:
                continue
            s, t = s[:ct[-1] + 1], t[:ct[-1] + 1]
            G.append(z["g"][s].astype(np.float32))
            V.append(np.full(len(s), len(src)))
            T.append(t)
            ok.append(~box[s] & (z["scene"][s] == deepest) & (np.arange(len(s)) < len(s) - tail) & (t >= 10))
            P.append(z["pick"][s].astype(np.int64))
            src.append((str(p), s))
    if not src:
        return None
    return np.concatenate(G), np.concatenate(V), np.concatenate(T), np.concatenate(ok), np.concatenate(P), src


def shortest(X, V, T, near, link, iters=3, chunk=256, gap=5):
    dev, N = X.device, len(X)
    nv = int(V.max()) + 1
    Vt, idx = torch.as_tensor(V, device=dev), torch.arange(N, device=dev)
    Xp = torch.cat([X[:1], X[:-1]])
    cont = torch.cat([torch.zeros(1, dtype=torch.bool, device=dev), Vt[1:] == Vt[:-1]])
    starts = np.r_[0, np.flatnonzero(np.diff(V)) + 1]
    bounds = list(zip(starts, np.r_[starts[1:], N]))
    D = np.full(N, np.inf, np.float32)
    D[starts] = 0
    entry, src, count = np.arange(N), np.full(N, -1), np.zeros(N, np.int64)

    def along():
        for a, b in bounds:
            e = D[a:b] - T[a:b]
            acc = np.minimum.accumulate(e)
            new = e < np.r_[np.inf, acc[:-1]] - 1e-4
            entry[a:b] = a + np.maximum.accumulate(np.where(new, np.arange(b - a), 0))
            D[a:b] = acc + T[a:b]

    along()
    for it in range(iters):
        Dt = torch.as_tensor(D, device=dev)
        for s in range(0, N, chunk):
            S = (X[s:s + chunk] @ X.T).float()
            if it == 0:
                count[s:s + chunk] = torch.zeros(len(S), nv, device=dev).scatter_reduce(1, Vt[None].expand(len(S), -1), (S >= near).float(), "amax").sum(1).long().cpu().numpy()
            m = (S >= link) & ~((Vt[s:s + chunk, None] == Vt[None]) & ((idx[s:s + chunk, None] - idx[None]).abs() < gap))
            m &= ((Xp[s:s + chunk] @ Xp.T).float() >= link) & cont[s:s + chunk, None] & cont[None]
            L, arg = torch.where(m, Dt[None], torch.inf).min(1)
            better = (L < Dt[s:s + chunk] - 1e-3).cpu().numpy()
            j = np.flatnonzero(better) + s
            D[j], src[j] = L.cpu().numpy()[better], arg.cpu().numpy()[better]
        along()
    return D, entry, src, count


def path(c, entry, src):
    segs, i = [], c
    for _ in range(64):
        k = entry[i]
        segs.append(np.arange(k, i + 1))
        if src[k] < 0:
            break
        i = src[k]
    return np.concatenate(segs[::-1]), len(segs)


def routes(runs, body, last=2000, top=24, q=0.2, link=0.92, span=10, device="cuda"):
    v = visits(runs, body, last)
    if v is None or v[1].max() < 7:
        return None, {"visits": 0 if v is None else int(v[1].max()) + 1}
    G, V, T, ok, P, src = v
    mean = G.mean(0)
    dev = torch.device(device)
    X = F.normalize(torch.as_tensor(G - mean, device=dev), dim=1).half()
    Vt = torch.as_tensor(V, device=dev)
    probe = torch.as_tensor(np.random.default_rng(0).choice(len(X), min(20000, len(X)), replace=False), device=dev)
    nn = torch.cat([torch.where(Vt[probe[s:s + 256], None] == Vt[None], -2.0, (X[probe[s:s + 256]] @ X.T).float()).max(1).values for s in range(0, len(probe), 256)])
    near = float(torch.quantile(nn, q))
    D, entry, lsrc, count = shortest(X, V, T, near, link)
    nv = len(src)
    depth = gauge(G, V, T, device=device)[0]
    starts = np.r_[0, np.flatnonzero(np.diff(V)) + 1]
    deep = np.zeros_like(depth)
    for a, b in zip(starts, np.r_[starts[1:], len(V)]):
        deep[a:b] = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(span, depth[a]), depth[a:b], np.full(span, depth[b - 1])], 2 * span + 1).min(1)
    score = np.where(ok & np.isfinite(D), deep / np.sqrt(np.maximum(count, 1)), -np.inf)
    picked, seen = [], set()
    for c in np.argsort(-score):
        if not np.isfinite(score[c]):
            break
        if V[c] in seen or (picked and float((X[[int(c)]] @ X[torch.as_tensor(picked, device=dev)].T).max()) >= near):
            continue
        seen.add(V[c])
        picked.append(int(c))
        if len(picked) == top:
            break
    first = np.r_[0, np.cumsum(np.bincount(V, minlength=nv))[:-1]]
    out = {"mean": mean, "g": [], "pick": [], "w": [], "meta": [], "src": [p for p, _ in src], "nodes": []}
    for c in picked:
        nodes, segs = path(c, entry, lsrc)
        out["nodes"].append(np.stack([V[nodes], [src[V[k]][1][k - first[V[k]]] for k in nodes]], 1).astype(np.int32))
        out["g"].append(X[torch.as_tensor(nodes, device=dev)].float().cpu().numpy().astype(np.float16))
        out["pick"].append(P[nodes])
        out["w"].append(1.0)
        out["meta"].append({"src": src[V[c]][0], "end": int(src[V[c]][1][c - np.flatnonzero(V == V[c])[0]]), "seconds": float(D[c]), "own_seconds": float(T[c]), "count": int(count[c]), "deep": float(deep[c]), "segments": segs, "nodes": len(nodes)})
    return out, {"visits": nv, "near": round(near, 3), "link": round(link, 3), "routes": len(picked), "deep": [round(m["deep"]) for m in out["meta"]], "count": [m["count"] for m in out["meta"]], "depth_median": round(float(np.median(D[np.isfinite(D)])), 1),
                 "seconds": [round(m["seconds"]) for m in out["meta"]], "own": [round(m["own_seconds"]) for m in out["meta"]], "segments": [m["segments"] for m in out["meta"]]}


def publish_routes(r, body):
    body = Path(body)
    r["version"] = 1 + max((int(p.stem[8:]) for p in body.glob("routes_v*.pt")), default=0)
    torch.save(r, body / f"routes_v{r['version']:03d}.pt")
    tmp = body / "routes.tmp"
    torch.save(r, tmp)
    os.replace(tmp, body / "routes.pt")
    return r["version"]


def calibrate(lg, live, gamma=0.97, weights=WEIGHTS):
    adv = advantage(lg, 1.0, gamma, weights)
    spread = adv.max(-1).values - adv.mean(-1)
    return {"": 5.0 / (float(spread[live].median()) + 1e-6)}


def advantage(lg, beta, gamma=0.97, weights=WEIGHTS):
    p = torch.sigmoid(lg)
    c = p - p.mean(-1, keepdim=True)
    return beta * sum(wj * c[..., j, :] / ((1 - gamma) if HEADS[j] in RATE else 1) for j, wj in enumerate(weights) if wj)


def publish(state, body):
    body = Path(body)
    versions = sorted(body.glob("critic_v*.pt"))
    version = 1 + max((int(p.stem[8:]) for p in versions), default=0)
    torch.save(torch.load(body / "critic.pt", weights_only=False), body / f"critic_v{version:03d}.pt")
    tmp = body / "critic.tmp"
    torch.save(state, tmp)
    os.replace(tmp, body / "critic.pt")
    return version
