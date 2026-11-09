import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from one import load_net


def windows(dirs):
    return sorted(p for d in dirs for p in Path(d).glob("**/star_windows/*.npz"))


def labelled(path, tau, stride):
    z = np.load(path)
    h, lid, lit, ticks, at = z["h"], z["lid"], z["lit"], z["ticks"], int(z["at"])
    pre = ticks <= at
    life = lid[pre][-1, 0] if pre.any() else -1
    keep = np.flatnonzero(lit[:, 0] & (ticks % stride == 0))
    own = keep[pre[keep] & (lid[keep, 0] == life)]
    y_own = np.exp(-(at - ticks[own]) / tau)
    other = np.flatnonzero(ticks % stride == 0)
    hs = [h[own, 0]] + [h[other[lit[other, j]], j] for j in range(1, h.shape[1])]
    ys = [y_own] + [np.zeros(int(lit[other, j].sum())) for j in range(1, h.shape[1])]
    near = [at - ticks[own] <= 600] + [np.zeros(int(lit[other, j].sum()), bool) for j in range(1, h.shape[1])]
    return np.concatenate(hs).astype(np.float32), np.concatenate(ys), np.concatenate(near)


def feats(net, h, dev):
    with torch.no_grad():
        return net.fast_x(torch.as_tensor(h, device=dev)).double()


def fit(X, y, ridge):
    mu = X.mean(0)
    Xc = X - mu
    w = torch.linalg.solve(Xc.T @ Xc + ridge * len(X) * torch.eye(X.shape[1], device=X.device, dtype=X.dtype), Xc.T @ (y - y.mean()))
    return w, float(y.mean() - mu @ w)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


if __name__ == "__main__":
    ckpt, out, dirs = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    tau, stride, ridge = 1800.0, 10, 1e-2
    dev = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    net, _ = load_net(ckpt, dev)
    files = windows(dirs)
    data = [labelled(f, tau, stride) for f in files]
    rows = []
    for k in range(len(data)):
        tr = [d for j, d in enumerate(data) if j != k]
        if not tr:
            break
        X = feats(net, np.concatenate([d[0] for d in tr]), dev)
        w, b = fit(X, torch.as_tensor(np.concatenate([d[1] for d in tr]), device=dev), ridge)
        Xk = feats(net, data[k][0], dev)
        s = (Xk @ w + b).cpu().numpy()
        rows.append({"held_out": files[k].name, "auc_last_min_vs_other_bodies": auc(s[data[k][2]], s[data[k][1] == 0]),
                     "auc_own_life_vs_other_bodies": auc(s[data[k][1] > 0], s[data[k][1] == 0]), "own": int((data[k][1] > 0).sum()), "other": int((data[k][1] == 0).sum())})
    X = feats(net, np.concatenate([d[0] for d in data]), dev)
    w, b = fit(X, torch.as_tensor(np.concatenate([d[1] for d in data]), device=dev), ridge)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"w": w.float().cpu(), "b": b, "tau": tau, "stride": stride, "ridge": ridge, "files": [str(f) for f in files], "ckpt": ckpt}, out / "precursor.pt")
    a1 = [r["auc_last_min_vs_other_bodies"] for r in rows if r["auc_last_min_vs_other_bodies"] is not None]
    print(json.dumps({"windows": len(files), "held_out": rows, "median_auc_last_min": float(np.median(a1)) if a1 else None}, indent=1))
