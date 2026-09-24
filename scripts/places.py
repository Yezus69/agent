import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.nav import Nav, Tokens, jpegs
from couch.agent.signals import Eyes


@torch.no_grad()
def embed(net, tokens, v, bs=256):
    out, base = [], []
    for s in range(0, len(v), bs):
        raw = tokens.raw(v[s:s + bs])
        _, e = net.embed(tokens(raw))
        out.append(e.float().cpu())
        base.append(F.normalize((raw.float() * tokens.keep[None, :, None]).sum(1), dim=-1).cpu())
    return torch.cat(out).numpy(), torch.cat(base).numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nav", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--level", type=int, default=9)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--episodes", type=int, default=40)
    a = p.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(a.nav, weights_only=False)
    net = Nav().to(dev).eval()
    net.load_state_dict(ck["net"])
    eyes = Eyes(dev, (240, 320), batch_size=1)
    tokens = Tokens(eyes, np.ones((15, 20), bool))
    tokens.mu, tokens.W, tokens.keep = ck["tokens"]["mu"].to(dev), ck["tokens"]["W"].to(dev), ck["tokens"]["keep"].to(dev)
    held = set(Path(h).name for h in ck["held"])
    E, B, P, ep, tt = [], [], [], [], []
    paths = sorted(q for r in a.runs for q in (Path(r) / "episodes").glob("e??_?????.npz"))[: a.episodes]
    for i, q in enumerate(paths):
        tr = q.parent.parent / "eval_trace" / q.name
        z = np.load(q)
        if not tr.exists() or "film_tick" not in z.files:
            continue
        e = np.load(tr)
        v = jpegs(z)
        T = min(len(v), len(e["x"]))
        idx = np.arange(0, T, a.every)
        idx = idx[e["level"][idx] == a.level]
        if len(idx) < 10:
            continue
        em, bs = embed(net, tokens, v[idx])
        E.append(em)
        B.append(bs)
        P.append(np.stack([e["x"][idx], e["y"][idx], e["z"][idx]], 1))
        ep += [i] * len(idx)
        tt += list(idx)
        print(q.name, len(idx), flush=True)
    E, B, P, ep = np.concatenate(E), np.concatenate(B), np.concatenate(P), np.array(ep)
    out = {"frames": len(E), "episodes": len(set(ep))}
    rng = np.random.default_rng(0)
    q = rng.choice(len(E), min(3000, len(E)), replace=False)
    for name, X in (("nav", E), ("dino_mean", B)):
        S = X[q] @ X.T
        S[ep[q][:, None] == ep[None, :]] = -9
        nn = S.argmax(1)
        d = np.linalg.norm(P[q] - P[nn], axis=1)
        top5 = np.argsort(-S, 1)[:, :5]
        d5 = np.linalg.norm(P[q][:, None] - P[top5], axis=2)
        rand = np.linalg.norm(P[q] - P[rng.integers(0, len(P), len(q))], axis=1)
        out[name] = {"nn_median": round(float(np.median(d)), 0), "nn_within_500": round(float((d < 500).mean()), 3), "nn_within_1000": round(float((d < 1000).mean()), 3),
                     "top5_all_within_1000": round(float((d5 < 1000).all(1).mean()), 3), "random_median": round(float(np.median(rand)), 0)}
    print(json.dumps(out, indent=1))
