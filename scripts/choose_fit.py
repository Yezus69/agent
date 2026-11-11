import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time

from couch.agent.choose import GAMMA, NA, NS, Net

PAY = {"star": 100.0, "coin": 1.0, "new": 10.0}


def auc(y, s):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def body(d):
    # one power-on: every choice with what followed it, sensed by the agent itself
    z, log = np.load(d / "dec.npz"), [json.loads(l) for l in open(d / "log.jsonl")]
    # what pays: a scene this body has not been in since power-on (its own scene memory says so; the way back out of a door is not one), a coin, a star
    pay = [(r["t"], PAY[r["event"]] * r["n"]) for r in log if r.get("event") in PAY]
    lost = np.array([r["t"] for r in log if r.get("regime") is True] or [-1])
    back = np.array([r["t"] for r in log if r.get("regime") is False] or [-1])
    harm = np.array([r["t"] for r in log if r.get("event") == "hurt" or (r.get("event") == "life" and r["n"] < 0)] or [-1])
    t, t1, st, dead = z["t"], z["t1"], z["status"], z["dead"]
    within = lambda ev, a, b: np.array([((ev >= x) & (ev <= y)).any() for x, y in zip(a, b)])
    got = np.isin(st, ["arrived", "under", "bump", "scene"]) & ~within(lost, t, t1 + 40)
    y = np.stack([np.where(dead, within(back, t, t1 + 20), got), within(lost, t, t + 150), within(harm, t, t + 100)] +
                 [np.array([sum(v * g ** (te - x) for te, v in pay if te > x) for x in t]) for g in GAMMA], 1).astype(np.float32)
    m = np.stack([~np.isin(st, ["cut", "open"]), ~dead, np.ones(len(t), bool), st != "open", st != "open"], 1) & (t < max(r["t"] for r in log) - 300)[:, None]
    act, been = z["act"] if "act" in z.files else np.zeros(len(t), int), {r["t"]: r["parts"][3] for r in log if "option" in r}
    # what the body had done since power-on when it chose, read back from its own log
    news, came, seen = np.array([r["t"] for r in log if r.get("event") == "new"] or [10 ** 9]), [], collections.Counter()
    for r in log:
        if "place" in r:
            seen[r["place"]] += 1
            came.append((r["t"], seen[r["place"]]))
    life = np.array([[min(been.get(b, 0.0), 5.0), min((news <= x).sum(), 5), min(next((c for tp, c in reversed(came) if tp <= x), 1), 5)] for x, b in zip(t, t1)], np.float32).reshape(-1, 3)
    return z["x"].astype(np.float32), np.concatenate([z["s"][:, :12], life, np.eye(NA, dtype=np.float32)[act][:, 1:]], 1), y, m, z["p"], z["val"]


def fit(X, S, Y, M, dev, steps, seed):
    torch.manual_seed(seed)
    net = Net(a.k, 384, a.drop).to(dev)
    with torch.no_grad():
        net.body[0].weight[:, 1 - NA:] = 0
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=a.wd)
    for i in range(steps):
        b = torch.randint(len(X), (256,), device=dev)
        o = net(X[b, :3], X[b, 3], X[b, 4], S[b])
        loss = (F.binary_cross_entropy_with_logits(o[:, :3], Y[b, :3], reduction="none") * M[b, :3]).mean() + a.payw * (F.smooth_l1_loss(o[:, 3:], Y[b, 3:], reduction="none") * M[b, 3:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--nets", type=int, default=5)
ap.add_argument("--drop", type=float, default=0.3)
ap.add_argument("--payw", type=float, default=1.0)
ap.add_argument("--k", type=int, default=96)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--watch", type=float, default=0.0)
a = ap.parse_args()


def once(check):
    dirs = sorted(d for r in a.runs for d in Path(r).glob("s*") if (d / "dec.npz").exists())
    rows = [body(d) for d in dirs]
    who = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(rows)])
    X, S, Y, M, P0, V0 = (np.concatenate([r[i] for r in rows]) for i in range(6))
    mu, smu, ssd = X.reshape(-1, X.shape[-1]).mean(0), S.mean(0), S.std(0) + 1e-3
    smu[NS:], ssd[NS:] = 0.0, 1.0
    t = lambda v: torch.from_numpy(np.ascontiguousarray(v)).float().to(a.device)
    Xt, St, Yt, Mt = t(X - mu), t((S - smu) / ssd), t(Y), t(M)
    steps = a.steps or max(300, len(X) // 20)
    print(f"bodies {len(dirs)} choices {len(X)} | got there {Y[M[:, 0], 0].mean():.2f} | lost controls {Y[M[:, 1], 1].mean():.3f} | hurt {Y[:, 2].mean():.3f} | pay followed {(Y[:, 4] > 0).mean():.3f} | with a button {(S[:, NS:].sum(1) > 0).sum()}", flush=True)
    if check:
        # bodies never seen in training: does the network know better than the hand-set numbers the agent chose by
        out = np.zeros_like(Y)
        for f in range(4):
            te = who % 4 == f
            tr = torch.from_numpy(np.flatnonzero(~te)).to(a.device)
            net = fit(Xt[tr], St[tr], Yt[tr], Mt[tr], a.device, steps, f)
            with torch.no_grad():
                out[te] = net(Xt[te][:, :3], Xt[te][:, 3], Xt[te][:, 4], St[te]).cpu().numpy()
        k0, k1 = M[:, 0], M[:, 1]
        nll = lambda y, o: float(np.mean(np.logaddexp(0, o) - y * o))
        print(f"held-out loss | got there {nll(Y[k0, 0], out[k0, 0]):.3f} | lost controls {nll(Y[k1, 1], out[k1, 1]):.3f} | pay {float(np.abs(Y[:, 4] - out[:, 4]).mean()):.4f} (always zero: {float(np.abs(Y[:, 4]).mean()):.4f})")
        print(f"held-out bodies | got there: AUC learned {auc(Y[k0, 0], out[k0, 0]):.3f}, hand-set {auc(Y[k0, 0], P0[k0]):.3f} | lost controls: AUC learned {auc(Y[k1, 1], out[k1, 1]):.3f}, hand-set {auc(Y[k1, 1], -P0[k1]):.3f}"
              f" | pay: rank corr learned {spearmanr(Y[:, 4], out[:, 4])[0]:.3f}; AUC pay>0 learned {auc(Y[:, 4] > 0.25, out[:, 4]):.3f}")
    nets = []
    for i in range(a.nets):
        pick = np.random.default_rng(i).choice(len(dirs), len(dirs))
        tr = torch.from_numpy(np.concatenate([np.flatnonzero(who == j) for j in pick])).to(a.device)
        nets.append(fit(Xt[tr], St[tr], Yt[tr], Mt[tr], a.device, steps, 100 + i).state_dict())
    # how often each button has been tried on each kind of look (in the 32 directions the looks of chosen things vary most)
    E = torch.linalg.svd(Xt[torch.randperm(len(Xt), device=a.device)[:20000], 0], full_matrices=False)[2][:32].T
    Z = F.normalize(Xt[:, 0] @ E, dim=-1)
    P = torch.stack([torch.linalg.inv(torch.eye(32, device=a.device) + Z[St[:, NS - 1 + b] > 0].T @ Z[St[:, NS - 1 + b] > 0]) for b in range(1, NA)])
    torch.save({"E": E.cpu(), "P": P.cpu(), "nets": nets, "mu": torch.from_numpy(mu), "smu": torch.from_numpy(smu[:NS]), "ssd": torch.from_numpy(ssd[:NS]), "k": a.k, "h": 384, "rows": len(X), "runs": a.runs}, a.out + ".tmp")
    Path(a.out + ".tmp").replace(a.out)
    print("saved", a.out, flush=True)


once(not a.watch)
while a.watch:
    # the bodies are still playing: fit again on what they have done since
    time.sleep(a.watch)
    once(False)
