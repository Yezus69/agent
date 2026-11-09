import argparse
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
    earlier = keep[pre[keep] & (lid[keep, 0] != life)]
    other = np.flatnonzero(ticks % stride == 0)
    hs = [h[own, 0], h[earlier, 0]] + [h[other[lit[other, j]], j] for j in range(1, h.shape[1])]
    n_other = [int(lit[other, j].sum()) for j in range(1, h.shape[1])]
    y = np.concatenate([np.exp(-(at - ticks[own]) / tau), np.zeros(len(earlier))] + [np.zeros(k) for k in n_other])
    kind = np.concatenate([np.where(at - ticks[own] <= 600, 3, 2), np.ones(len(earlier))] + [np.zeros(k) for k in n_other]).astype(np.int8)
    dt = np.concatenate([(at - ticks[own]).astype(np.float64), np.full(len(earlier) + sum(n_other), np.nan)])
    return np.concatenate(hs).astype(np.float32), y, kind, dt


def own_life(path):
    z = np.load(path)
    lid, lit, ticks, at = z["lid"], z["lit"], z["ticks"], int(z["at"])
    pre = ticks <= at
    life = lid[pre][-1, 0] if pre.any() else -1
    m = pre & (lid[:, 0] == life) & lit[:, 0]
    return z["h"][m, 0].astype(np.float32), ticks[m]


def feats(net, h):
    with torch.no_grad():
        return net.fast_x(torch.as_tensor(h)).double()


def fit(X, y, ridge):
    mu = X.mean(0)
    Xc = X - mu
    w = torch.linalg.solve(Xc.T @ Xc + ridge * len(X) * torch.eye(X.shape[1], dtype=X.dtype), Xc.T @ (y - y.mean()))
    return w, float(y.mean() - mu @ w)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    r = np.argsort(np.argsort(np.r_[pos, neg]))
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))), 4)


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


def judge(s, kind, dt):
    own = kind >= 2
    early = own & (dt > np.nanmedian(dt[own])) if own.any() else own
    return {"auc_last_min_vs_other_bodies": auc(s[kind == 3], s[kind == 0]), "auc_own_life_vs_other_bodies": auc(s[own], s[kind == 0]),
            "auc_last_min_vs_own_earlier_lives": auc(s[kind == 3], s[kind == 1]), "spearman_phi_vs_nearness": spearman(s[own], -dt[own]),
            "rise_last_min_minus_early_half": None if not (kind == 3).any() or not early.any() else round(float(s[kind == 3].mean() - s[early].mean()), 4),
            "own": int(own.sum()), "earlier": int((kind == 1).sum()), "other": int((kind == 0).sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tau", type=float, default=1800.0)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--ridge", type=float, default=1e-2)
    a = ap.parse_args()
    torch.set_num_threads(8)
    net, _ = load_net(a.ckpt, "cpu")
    files = windows(a.dirs)
    data = [labelled(f, a.tau, a.stride) for f in files]
    rows = []
    for k in range(len(data)):
        tr = [d for j, d in enumerate(data) if j != k]
        if not tr:
            break
        w, b = fit(feats(net, np.concatenate([d[0] for d in tr])), torch.as_tensor(np.concatenate([d[1] for d in tr]), dtype=torch.float64), a.ridge)
        s = (feats(net, data[k][0]) @ w + b).numpy()
        rows.append({"held_out": files[k].name} | judge(s, data[k][2], data[k][3]))
    w, b = fit(feats(net, np.concatenate([d[0] for d in data])), torch.as_tensor(np.concatenate([d[1] for d in data]), dtype=torch.float64), a.ridge)
    jit = []
    for f in files:
        hh, tk = own_life(f)
        if len(hh) > 1:
            phi = (feats(net, hh) @ w + b).clamp(0, 1).numpy()
            step = np.diff(tk) == 1
            jit.append({"window": f.name, "ticks": len(hh), "dphi_rms": round(float(np.sqrt((np.diff(phi)[step] ** 2).mean())) if step.any() else 0.0, 5),
                        "phi_first": round(float(phi[:600].mean()), 4), "phi_last_min": round(float(phi[-600:].mean()), 4)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"w": w.float(), "b": b, "tau": a.tau, "stride": a.stride, "ridge": a.ridge, "files": [str(f) for f in files], "ckpt": a.ckpt}, out / "precursor.pt")
    med = lambda key: (lambda v: float(np.median(v)) if v else None)([r[key] for r in rows if r[key] is not None])
    summary = {"windows": len(files), "tau": a.tau, "median": {k: med(k) for k in ("auc_last_min_vs_other_bodies", "auc_own_life_vs_other_bodies", "auc_last_min_vs_own_earlier_lives",
               "spearman_phi_vs_nearness", "rise_last_min_minus_early_half")}, "held_out": rows, "jitter": jit}
    (out / "precursor.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
