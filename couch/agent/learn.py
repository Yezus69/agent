import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from couch.agent.pursuit import TEXT, WATER, QNet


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


def level(plan, scenes, targets):
    rank, chains = rank_of(plan), {s["name"]: s.get("nouns", []) for s in plan["scenes"]}
    return np.array([10 * rank.get(s, 0) + (chains.get(s, []).index(t) + 1 if t in chains.get(s, []) else 0) for s, t in zip(scenes, targets)])


def load(runs, plan, last=600):
    rank, eps = rank_of(plan), []
    paths = sorted((p for run in runs for p in (Path(run) / "episodes").glob("e*_*.npz")), key=lambda p: p.stat().st_mtime)[-last:]
    for p in paths:
        z = np.load(p)
        if len(z["tick"]) < 10:
            continue
        eps.append((z["x"], z["pick"].astype(np.int64), z["f"][:, :768].astype(np.float32), level(plan, z["scene"], z["target"]), brightness(p)))
    T, E = max(len(e[0]) for e in eps), len(eps)
    X, A, F7, R, V = np.zeros((T, E, 85), np.float32), np.zeros((T, E), np.int64), np.zeros((T, E, 768), np.float32), np.zeros((T, E), np.int64), np.zeros((T, E), bool)
    D = np.full((T, E), 128, np.float32)
    for j, (x, a, f, r, g) in enumerate(eps):
        n = len(x)
        X[:n, j], A[:n, j], F7[:n, j], R[:n, j], V[:n, j], D[:n, j] = x, a, f, r, True, g
    return X, A, F7, R, V, D


def blackouts(R, V, D, dark=35, within=15, penalty=60):
    T = len(R)
    cost = np.zeros(R.shape, np.float32)
    best = np.maximum.accumulate(R, 0)
    for t, j in zip(*np.nonzero((D < dark) & V)):
        if not (R[t + 1:t + within, j] > best[t, j]).any():
            cost[t:t + penalty, j] = 1
    return cost * V


def events(X, F7, R, V, water_cert, D=None):
    w, b, mu, sd = (np.asarray(v, np.float32) if not np.isscalar(v) else v for v in (water_cert["w"], water_cert["b"], water_cert["mu"], water_cert["sd"]))
    cost = 1 / (1 + np.exp(-(((F7 - mu) / sd) @ w + b))) / (1 + np.exp(-X[..., 64 + WATER]))
    if D is not None:
        cost = np.maximum(cost, blackouts(R, V, D))
    box = 1 / (1 + np.exp(-X[..., 64 + TEXT])) > .9
    done = np.zeros((3,) + R.shape, bool)
    done[1, :-1] = box[:-1] & ~box[1:] & V[1:]
    best = np.maximum.accumulate(R, 0)
    done[2, :-1] = (R[1:] > best[:-1]) & V[1:]
    return cost * V, done


def refit(runs, body, steps=2000, gamma=0.97, lr=1e-3, shuffle=False, seed=0, device="cuda", last=600):
    body = Path(body)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    plan = json.loads((body / "plan.json").read_text())
    X, A, F7, R, V, D = load(runs, plan, last)
    cost, done = events(X, F7, R, V, torch.load(body / "certs" / "water.pt", weights_only=False), D)
    if shuffle:
        perm = rng.permutation(X.shape[1])
        cost, done = cost[:, perm] * V, done[:, :, perm] & V[None]
    q0 = torch.load(body / "critic.pt", weights_only=False, map_location="cpu")
    dev = torch.device(device)
    t = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
    x = (t(X) - t(np.asarray(q0["mu"]))) / t(np.asarray(q0["sd"]))
    a = t(A, torch.long)
    prev = torch.cat([torch.zeros_like(a[:1]), a[:-1]])
    nxt = torch.cat([a[1:], torch.zeros_like(a[:1])])
    d, c, v = t(done).permute(1, 2, 0), t(cost), t(V)
    live_next = torch.cat([v[1:], torch.zeros_like(v[:1])])
    net, tgt = QNet(q0["nin"]).to(dev), QNet(q0["nin"]).to(dev)
    net.load_state_dict({k: torch.as_tensor(val)[:48] if k.startswith("out.") else torch.as_tensor(val) for k, val in q0["net"].items()})
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr)
    E, log = X.shape[1], []
    for it in range(steps):
        ep = t(rng.choice(E, min(64, E), replace=False), torch.long)
        lg, _ = net(x[:, ep], prev[:, ep])
        with torch.no_grad():
            lt = tgt(x[:, ep], prev[:, ep])[0]
            q_next = torch.sigmoid(lt.gather(-1, nxt[:, ep, None, None].expand(-1, -1, 3, 1))[..., 0])
            boot = torch.cat([q_next[1:], torch.zeros_like(q_next[:1])]) * live_next[:, ep, None]
            y = d[:, ep] + gamma * (1 - d[:, ep]) * boot
            y[..., 0] = (1 - gamma) * torch.cat([c[1:, ep], torch.zeros_like(c[:1, ep])]) + gamma * boot[..., 0]
        qa = lg.gather(-1, a[:, ep, None, None].expand(-1, -1, 3, 1))[..., 0]
        w = v[:, ep, None].expand(-1, -1, 3)
        loss = (F.binary_cross_entropy_with_logits(qa, y.clamp(0, 1), reduction="none") * w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pt, pn in zip(tgt.parameters(), net.parameters()):
                pt.mul_(.99).add_(.01 * pn)
        if it % 500 == 0 or it == steps - 1:
            log.append({"it": it, "loss": round(float(loss), 5), "q": [round(float((torch.sigmoid(qa[..., j]) * w[..., j]).sum() / w[..., j].sum()), 4) for j in range(3)]})
    with torch.no_grad():
        lg = torch.cat([net(x[:, s:s + 64], prev[:, s:s + 64])[0] for s in range(0, E, 64)], 1)
        live = v > 0
        tau = [0.2 * float((lg[..., j, :].max(-1).values - lg[..., j, :].mean(-1))[live].median()) + 1e-6 for j in range(3)]
    stats = {"episodes": int(E), "decisions": int(V.sum()), "water_cost": round(float(cost[V].mean()), 4), "box_cleared": int(done[1].sum()), "progress": int(done[2].sum()), "tau": tau, "shuffle": shuffle, "log": log}
    return {"net": {k: val.cpu() for k, val in net.state_dict().items()}, "mu": q0["mu"], "sd": q0["sd"], "tau": tau, "nin": q0["nin"], "source": {"runs": [str(r) for r in runs], "stats": stats}}, stats


def publish(state, body):
    body = Path(body)
    versions = sorted(body.glob("critic_v*.pt"))
    version = 1 + max((int(p.stem[8:]) for p in versions), default=0)
    torch.save(torch.load(body / "critic.pt", weights_only=False), body / f"critic_v{version:03d}.pt")
    tmp = body / "critic.tmp"
    torch.save(state, tmp)
    os.replace(tmp, body / "critic.pt")
    return version
