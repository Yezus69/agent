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
from couch.agent.pursuit import CANDS, TEXT, WATER, QNet

HEADS = ("water", "text", "progress", "regress", "novelty")


def brightness(path):
    cache = path.with_suffix(".dark.npy")
    if cache.exists():
        return np.load(cache)
    z = np.load(path)
    if "dark" in z.files:
        return z["dark"]
    g = np.array([np.asarray(Image.open(io.BytesIO(z["jpg"][z["off"][i]:z["off"][i + 1]].tobytes())).convert("L").reduce(4), np.float32).mean() for i in range(len(z["tick"]))], np.float32)
    np.save(cache, g)
    return g


def rank_of(plan):
    return {s["name"]: i for i, s in enumerate(reversed(plan["scenes"]))}


def died(path, body):
    cache = path.with_suffix(f".died{hashlib.md5((Path(body) / 'hud.npz').read_bytes()).hexdigest()[:8]}.npy")
    if cache.exists():
        return np.load(cache)
    d = hud.deaths(hud.lives(path, body))
    np.save(cache, d)
    return d


def load(runs, plan, body, last=2000):
    rank, eps = rank_of(plan), []
    paths = sorted((p for run in runs for p in (Path(run) / "episodes").glob("e*_*.npz")), key=lambda p: p.stat().st_mtime)[-last:]
    use_hud = (Path(body) / "hud.npz").exists()
    for p in paths:
        z = np.load(p)
        if len(z["tick"]) < 10:
            continue
        gap = np.diff(z["tick"], append=z["tick"][-1] + 10).clip(1, 10)
        eps.append((z["x"], z["pick"].astype(np.int64), z["f"][:, :768].astype(np.float32), np.array([rank.get(s, 0) for s in z["scene"]]), gap, died(p, body) if use_hud else np.zeros(len(z["tick"]), bool)))
    T, E = max(len(e[0]) for e in eps), len(eps)
    X, A, F7 = np.zeros((T, E, 85), np.float32), np.zeros((T, E), np.int64), np.zeros((T, E, 768), np.float32)
    R, G, D, V = np.zeros((T, E), np.int64), np.full((T, E), 10, np.int64), np.zeros((T, E), bool), np.zeros((T, E), bool)
    for j, (x, a, f, r, g, d) in enumerate(eps):
        n = len(x)
        X[:n, j], A[:n, j], F7[:n, j], R[:n, j], G[:n, j], D[:n, j], V[:n, j] = x, a, f, r, g, d, True
    return X, A, F7, R, G, D, V


def novelty(F7, R, V, frontier, k=64, seed=0):
    m = V & (R == frontier)
    if m.sum() < 10 * k:
        return np.zeros(R.shape, np.float32), None
    Xc = F7[m] / np.linalg.norm(F7[m], axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    C = Xc[rng.choice(len(Xc), k, replace=False)]
    for _ in range(25):
        a = np.argmax(Xc @ C.T, 1)
        C = np.stack([Xc[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    cell = np.full(R.shape, -1)
    cell[m] = np.argmax(Xc @ C.T, 1)
    visits = np.array([(cell == j).any(0).sum() for j in range(k)])
    w = np.sqrt(visits[visits > 0].min() / np.maximum(visits, 1))
    nov = np.zeros(R.shape, np.float32)
    for e in range(R.shape[1]):
        seen = set()
        for t in np.flatnonzero(cell[:, e] >= 0):
            if cell[t, e] not in seen:
                seen.add(cell[t, e])
                nov[t, e] = w[cell[t, e]]
    return nov, {"centroids": C, "weight": w, "visits": visits}


def events(X, F7, R, V, D, water_cert, frontier):
    w, b, mu, sd = (np.asarray(v, np.float32) if not np.isscalar(v) else v for v in (water_cert["w"], water_cert["b"], water_cert["mu"], water_cert["sd"]))
    cost = 1 / (1 + np.exp(-(((F7 - mu) / sd) @ w + b))) / (1 + np.exp(-X[..., 64 + WATER])) * (R < frontier)
    box = 1 / (1 + np.exp(-X[..., 64 + TEXT])) > .9
    nov, cells = novelty(F7, R, V, frontier)
    ev = np.zeros((len(HEADS),) + R.shape, np.float32)
    best = np.maximum.accumulate(R, 0)
    ev[0, :-1] = cost[1:]
    ev[1, :-1] = box[:-1] & ~box[1:] & V[1:]
    ev[2, :-1] = (R[1:] > best[:-1]) & V[1:]
    ev[3, :-1] = ((R[1:] < R[:-1]) | D[1:]) & V[1:]
    ev[4, :-1] = nov[1:]
    end = np.zeros(R.shape, np.float32)
    end[:-1] = D[1:] & V[1:]
    return ev * V[None], end, cells


def refit(runs, body, steps=3000, gamma=0.97, lr=1e-3, shuffle=False, seed=0, device="cuda", last=2000, beta=None):
    body = Path(body)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    plan = json.loads((body / "plan.json").read_text())
    frontier = max(rank_of(plan).values())
    X, A, F7, R, G, D, V = load(runs, plan, body, last)
    ev, end, cells = events(X, F7, R, V, D, torch.load(body / "certs" / "water.pt", weights_only=False), frontier)
    if shuffle:
        perm = rng.permutation(X.shape[1])
        for j in (0, 2, 3, 4):
            ev[j] = ev[j][:, perm] * V
        end = end[:, perm] * V
    q0 = torch.load(body / "critic.pt", weights_only=False, map_location="cpu")
    dev = torch.device(device)
    t = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
    x = (t(X) - t(np.asarray(q0["mu"]))) / t(np.asarray(q0["sd"]))
    a = t(A, torch.long)
    prev = torch.cat([torch.zeros_like(a[:1]), a[:-1]])
    e, v = t(ev).permute(1, 2, 0), t(V)
    disc, alive = t(gamma ** (G / 10.0)), t(1 - end)
    live_next = torch.cat([v[1:], torch.zeros_like(v[:1])])
    nact, H = len(CANDS), len(HEADS)
    net, tgt = QNet(q0["nin"], H, nact).to(dev), QNet(q0["nin"], H, nact).to(dev)
    old = {k: torch.as_tensor(val) for k, val in q0["net"].items()}
    na0, h0 = old["inp.weight"].shape[1] - q0["nin"], len(old["out.bias"]) // (old["inp.weight"].shape[1] - q0["nin"])
    sd = net.state_dict()
    for k in ("gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "inp.bias"):
        sd[k] = old[k]
    sd["inp.weight"][:, :q0["nin"] + na0] = old["inp.weight"]
    sd["inp.weight"][:, q0["nin"] + na0:] = 0
    ow, ob = old["out.weight"].view(h0, na0, -1), old["out.bias"].view(h0, na0)
    W, B = sd["out.weight"].view(H, nact, -1), sd["out.bias"].view(H, nact)
    for j in range(H):
        src = j if j < min(h0, 3) else None
        W[j] = torch.cat([ow[src], ow[src].mean(0, keepdim=True).expand(nact - na0, -1)]) if src is not None else 0
        B[j] = torch.cat([ob[src], ob[src].mean(0, keepdim=True).expand(nact - na0)]) if src is not None else float(np.log(0.02 / 0.98))
    net.load_state_dict(sd)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr)
    E, log = X.shape[1], []
    rate = torch.tensor([j in (0, 4) for j in range(H)], device=dev)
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
        adv = advantage(lg, 1.0, gamma)
        if beta is None:
            beta = 5.0 / (float((adv.max(-1).values - adv.mean(-1))[live].median()) + 1e-6)
    stats = {"episodes": int(E), "decisions": int(V.sum()), "events": {h: round(float(ev[j].sum()), 1) for j, h in enumerate(HEADS)}, "tau": tau, "beta": beta, "shuffle": shuffle, "log": log}
    state = {"net": {k: val.cpu() for k, val in net.state_dict().items()}, "mu": q0["mu"], "sd": q0["sd"], "tau": tau, "beta": beta, "weights": list(WEIGHTS), "heads": list(HEADS), "nact": nact, "nin": q0["nin"], "gamma": gamma, "source": {"runs": [str(r) for r in runs], "stats": stats}}
    if cells is not None:
        state["cells"] = {k: np.asarray(val) for k, val in cells.items()}
    return state, stats


WEIGHTS = (-1 / 30, 0.0, 1.0, -3.0, 0.0)


def advantage(lg, beta, gamma=0.97, weights=WEIGHTS):
    p = torch.sigmoid(lg)
    c = p - p.mean(-1, keepdim=True)
    return beta * sum(wj * c[..., j, :] / ((1 - gamma) if HEADS[j] in ("water", "novelty") else 1) for j, wj in enumerate(weights) if wj)


def publish(state, body):
    body = Path(body)
    versions = sorted(body.glob("critic_v*.pt"))
    version = 1 + max((int(p.stem[8:]) for p in versions), default=0)
    torch.save(torch.load(body / "critic.pt", weights_only=False), body / f"critic_v{version:03d}.pt")
    tmp = body / "critic.tmp"
    torch.save(state, tmp)
    os.replace(tmp, body / "critic.pt")
    return version
