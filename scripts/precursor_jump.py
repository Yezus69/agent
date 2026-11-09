import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import precursor as P
from one import load_net


def events(phi, tk, lid, lo=0.2, hi=0.4, span=600, gap=3000, smooth=30):
    sm = np.convolve(np.asarray(phi, np.float64), np.ones(smooth) / smooth, mode="same")
    ev = []
    for k in range(len(sm)):
        if sm[k] >= hi:
            j0 = max(0, k - span)
            if sm[j0:k + 1].min() <= lo and lid[j0] == lid[k] and (not ev or tk[k] - ev[-1] > gap):
                ev.append(int(tk[k]))
    return ev


def labelled(net, w1, b1, path, a, release_of=None):
    z = np.load(path)
    h, lid, lit, ticks, bodies = z["h"], z["lid"], z["lit"], z["ticks"], z["bodies"]
    X, Y, D, PRE, det = [], [], [], [], []
    for j in range(h.shape[1]):
        m = np.flatnonzero(lit[:, j])
        if len(m) < 1000:
            continue
        x = P.feats(net, h[m, j].astype(np.float32))
        phi = (x @ w1 + b1).clamp(0, 1).numpy()
        tk, ld = ticks[m], lid[m, j]
        ev = events(phi, tk, ld, a.lo, a.hi, a.span)
        nxt = np.full(len(m), np.inf)
        for k in range(len(m)):
            i = np.searchsorted(ev, tk[k])
            if i < len(ev):
                u = min(np.searchsorted(tk, ev[i]), len(m) - 1)
                if ld[u] == ld[k]:
                    nxt[k] = ev[i] - tk[k]
        keep = (np.arange(len(m)) % a.stride == 0) & (np.isfinite(nxt) | (tk[-1] - tk > 2 * a.tau)) & (phi < a.hi)
        true = release_of(int(bodies[j]), tk[0], tk[-1]) if release_of else []
        if release_of:
            det.append((len(ev), sum(any(abs(e - t) <= 900 for e in ev) for t in true), len(true), sum(any(abs(e - t) <= 900 for t in true) for e in ev)))
        pre = np.zeros(len(m), bool)
        for t in true:
            pre |= (tk >= t - 1200) & (tk < t)
        X.append(x[keep]); Y.append(np.where(np.isfinite(nxt[keep]), np.exp(-nxt[keep] / a.tau), 0.0)); D.append(nxt[keep]); PRE.append(pre[keep])
    if not X:
        return None, det
    return (torch.cat(X), np.concatenate(Y), np.concatenate(D), np.concatenate(PRE)), det


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("first", help="precursor.pt of the sense whose jumps mark the events")
    ap.add_argument("out")
    ap.add_argument("cards", nargs="+", help="card run dirs holding <run>/star_windows and post_read_<run>.json (telemetry releases, evaluation only)")
    ap.add_argument("--lo", type=float, default=0.2)
    ap.add_argument("--hi", type=float, default=0.4)
    ap.add_argument("--span", type=int, default=600)
    ap.add_argument("--tau", type=float, default=1800.0)
    ap.add_argument("--stride", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(16)
    net, _ = load_net(a.ckpt, "cpu")
    st = torch.load(a.first, map_location="cpu", weights_only=False)
    w1, b1 = st["w"].double(), float(st["b"])
    data, det = [], []
    for card in a.cards:
        for f in sorted(Path(card).glob("*/star_windows/*.npz")):
            run = f.parent.parent
            pr = run.parent / f"post_read_{run.name}.json"
            rel = json.loads(pr.read_text()).get("after_release", []) if pr.exists() else None
            release_of = (lambda body, t0, t1, rel=rel: [r["tick"] for r in rel if r["body"] == body and t0 <= r["tick"] <= t1]) if rel is not None else None
            d, dt = labelled(net, w1, b1, f, a, release_of)
            det += dt
            if d is not None:
                data.append((f"{run.name}/{f.name}",) + d)
    rows = []
    for k in range(len(data)):
        tr = [x for j, x in enumerate(data) if j != k]
        w, b = P.fit(torch.cat([x[1] for x in tr]), torch.as_tensor(np.concatenate([x[2] for x in tr]), dtype=torch.float64), 1e-2)
        s = (data[k][1] @ w + b).numpy()
        dd, pre = data[k][3], data[k][4]
        near, never = np.isfinite(dd) & (dd <= 600), ~np.isfinite(dd)
        rows.append({"held_out": data[k][0], "auc_event_1min_vs_never": P.auc(s[near], s[never]), "auc_pre_release_vs_rest": P.auc(s[pre], s[~pre]) if pre.any() else None,
                     "pre_release_mean": round(float(s[pre].mean()), 3) if pre.any() else None, "rest_mean": round(float(s[~pre].mean()), 3)})
    med = lambda key: float(np.median([r[key] for r in rows if r[key] is not None])) if any(r[key] is not None for r in rows) else None
    d = np.array(det) if det else np.zeros((0, 4))
    summary = {"windows": len(data), "detector": {"bodies": len(d), "events": int(d[:, 0].sum()), "releases": int(d[:, 2].sum()), "releases_found": int(d[:, 1].sum()), "events_on_a_release": int(d[:, 3].sum())},
               "median_auc_event_1min_vs_never": med("auc_event_1min_vs_never"), "median_auc_pre_release_vs_rest": med("auc_pre_release_vs_rest"), "rows": rows}
    w, b = P.fit(torch.cat([x[1] for x in data]), torch.as_tensor(np.concatenate([x[2] for x in data]), dtype=torch.float64), 1e-2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"w": w.float(), "b": b, "tau": a.tau, "event": {"lo": a.lo, "hi": a.hi, "span": a.span}, "first": a.first, "ckpt": a.ckpt}, out / "precursor.pt")
    (out / "precursor.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
