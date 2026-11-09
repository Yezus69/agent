import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from climb_read import telemetry


class Place(nn.Module):
    def __init__(self, d=384, h=512, k=64):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, k))

    def forward(self, x):
        return F.normalize(self.f((x.float() - self.mu) / self.sd), dim=-1)


def load(files):
    cols, tele = [], {}
    for f in files:
        run = f.parent.parent
        if run not in tele:
            tele[run] = telemetry(run)
        z = np.load(f)
        D, tk = tele[run], z["ticks"]
        for j in range(z["h"].shape[1]):
            b = int(z["bodies"][j])
            cols.append({"run": str(run), "h": z["h"][:, j], "lid": z["lid"][:, j], "lit": z["lit"][:, j], "pos": D["pos"][tk, b], "lv": D["level"][tk, b]})
    return cols


def batch(cols, n, rng, lo=1, hi=30):
    A, P = [], []
    while len(A) < n:
        c = cols[rng.integers(len(cols))]
        t = int(rng.integers(0, len(c["h"]) - hi))
        u = t + int(rng.integers(lo, hi + 1))
        if c["lit"][t] and c["lit"][u] and c["lid"][t] == c["lid"][u]:
            A.append(c["h"][t])
            P.append(c["h"][u])
    return torch.as_tensor(np.stack(A)), torch.as_tensor(np.stack(P))


@torch.no_grad()
def place_auc(net, cols, dev, rng, n=4000):
    rows = []
    for c in cols:
        ok = np.flatnonzero(c["lit"] & (c["lv"] == 9) & (np.abs(c["pos"][:, 0]) + np.abs(c["pos"][:, 2]) > 0))
        if len(ok):
            sel = rng.choice(ok, size=min(600, len(ok)), replace=False)
            rows.append((net(torch.as_tensor(c["h"][sel], device=dev)).cpu().numpy(), c["pos"][sel], np.full(len(sel), len(rows)), c["lid"][sel]))
    Z, P, C, L = (np.concatenate([r[k] for r in rows]) for k in range(4))
    i, j = rng.integers(0, len(Z), n * 20), rng.integers(0, len(Z), n * 20)
    other = (C[i] != C[j]) | (L[i] != L[j])
    d = np.linalg.norm(P[i] - P[j], axis=1)
    s = (Z[i] * Z[j]).sum(1)
    near, far = other & (d < 300), other & (d > 1500)
    pos, neg = s[near][:n], s[far][:n]
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    auc = (r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / max(len(pos) * len(neg), 1)
    return round(float(auc), 4), int(len(pos)), int(len(neg))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--hold", default="O72-read")
    ap.add_argument("--dev", default="cuda:2")
    a = ap.parse_args()
    dev, rng = torch.device(a.dev), np.random.default_rng(0)
    files = sorted(p for d in a.dirs for p in Path(d).glob("**/star_windows/*.npz"))
    cols = load(files)
    tr, te = [c for c in cols if a.hold not in c["run"]], [c for c in cols if a.hold in c["run"]]
    net = Place().to(dev)
    allh = torch.as_tensor(np.concatenate([c["h"][::10] for c in tr])).float()
    net.mu.copy_(allh.mean(0).to(dev))
    net.sd.copy_(allh.std(0).clamp(min=1e-3).to(dev))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    log = []
    print(json.dumps({"train_cols": len(tr), "test_cols": len(te), "untrained_auc": place_auc(net, te, dev, np.random.default_rng(1))}), flush=True)
    for step in range(1, a.steps + 1):
        x, y = batch(tr, a.bs, rng)
        za, zp = net(x.to(dev)), net(y.to(dev))
        lg = za @ zp.T / a.temp
        lab = torch.arange(len(lg), device=dev)
        loss = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            row = {"step": step, "loss": round(float(loss), 4), "test_auc": place_auc(net, te, dev, np.random.default_rng(1)), "train_auc": place_auc(net, tr[::4], dev, np.random.default_rng(1))}
            log.append(row)
            print(json.dumps(row), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"net": net.state_dict(), "log": log, "files": [str(f) for f in files], "hold": a.hold}, out / "place.pt")
