import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from couch.agent.forward import Forward, ahead, context, pads, query
from couch.agent.hindsight import edges

K, START, LAND, DEPTH, AIR, ZL = 40, 12, 20.0, 2.0, 10, 8
RUNS = {"b3": "runs/s3/b3", "b4": "runs/s3/b4", "b5": "runs/s3/b5", "b6": "runs/s3/b6", "b7": "runs/s3/b7", "b8": "runs/s3/b8", "p1": "runs/b2/p1", "p2": "runs/b2/p2"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sights(run):
    out = defaultdict(list)
    p = Path(run) / "drill.jsonl"
    for r in (json.loads(l) for l in open(p)) if p.exists() else []:
        if r["src"] == "sight":
            out[(r["env"], r["ep"])].append((r["tick"], r["tick"] + r["ticks"]))
    return out


def attempts(f, sight):
    e = dict(np.load(f))
    n, g, feet = len(e["pad"]), e["goal"], e["feet"]
    if g.shape[1] < 5:
        return []
    A, Z = edges(e["pad"][:, 1]), edges(e["pad"][:, 3])
    lastA = np.maximum.accumulate(np.where(A, np.arange(n), -999))
    lastZ = np.maximum.accumulate(np.where(Z, np.arange(n), -999))
    seen = feet[:, 2] >= 0.5
    run, stem = f.name.split("_")[0], f.stem.split("_", 1)[1]
    env, ep = int(stem.split("_")[0][1:]), int(stem.split("_")[1])
    tick = np.load(Path(RUNS[run]) / "episodes" / f"{stem}.npz")["film_tick"]
    rows = []
    for t in np.flatnonzero(A & (g[:, 0] >= 0) & (g[:, 2] >= 1)):
        if t < 4 or t + K + 1 >= n or not seen[t - 3:t + 1].all() or not (e["dark"][t:t + K + 1] >= 20).all():
            continue
        c = context(e, t)
        if not np.isfinite(c).all():
            continue
        q = g[t, :2].astype(np.float64)
        tr = ahead(e, t, q, K)
        j = np.arange(t + 1, t + K + 1)
        d = np.hypot(tr[:, 0] - feet[j, 0], DEPTH * (tr[:, 1] - feet[j, 1]))
        ok = seen[j] & (j - lastA[j] >= AIR) & (j - lastZ[j] >= ZL) & (np.arange(K) >= START)
        if not ok.any():
            continue
        best = float(d[ok].min())
        ft = int(tick[t])
        z = np.flatnonzero(Z[t + 1:t + 13])
        rows.append({"file": f.name, "t": int(t), "verb": int(g[t, 2]), "r0": float(np.hypot(q[0] - feet[t, 0], DEPTH * (q[1] - feet[t, 1]))), "best": best, "landed": best < LAND, "zd": int(z[0]) + 1 if len(z) else 0,
                     "sight": run in ("b6", "b7", "b8") or any(a <= ft <= b for a, b in sight.get((env, ep), [])), "ctx": c, "q": query(e, t, q), "q0": (q - feet[t, :2]).astype(np.float32), "chunk": pads(e["pad"][t:t + K])})
    return rows


@torch.no_grad()
def scores(net, rows, dev=DEV):
    C = torch.as_tensor(np.stack([r["ctx"] for r in rows]), device=dev)
    Q = torch.as_tensor(np.stack([r["q"] for r in rows]), device=dev)
    Q0 = torch.as_tensor(np.stack([r["q0"] for r in rows]), device=dev)
    P = torch.as_tensor(np.stack([r["chunk"] for r in rows]), device=dev)[:, :net.k]
    out = []
    for s in range(0, len(rows), 512):
        p = net(C[s:s + 512], Q[s:s + 512], P[s:s + 512], Q0[s:s + 512])
        out.append(torch.hypot(p[..., 0], DEPTH * p[..., 1])[:, START:].min(-1).values.cpu().numpy())
    return np.concatenate(out)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    x = np.concatenate([pos, neg])
    r = x.argsort().argsort() + 1.0
    return round(float(1 - (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 3)


def table(rows, S):
    land = np.array([r["landed"] for r in rows])
    out = {"n": len(rows), "landed": int(land.sum())}
    for name, s in S.items():
        pos, neg = s[land], s[~land]
        out[name] = {"pred_land_if_landed": round(float((pos < LAND).mean()), 3) if len(pos) else None, "pred_land_if_not": round(float((neg < LAND).mean()), 3) if len(neg) else None,
                     "median_score_landed": round(float(np.median(pos)), 1) if len(pos) else None, "median_score_not": round(float(np.median(neg)), 1) if len(neg) else None, "auc": auc(pos, neg)}
    return out


if __name__ == "__main__":
    out, nets, files = sys.argv[1], dict(x.split("=") for x in sys.argv[2].split(",")), sys.argv[3:]
    rows = []
    for f in map(Path, files):
        rows += attempts(f, sights(RUNS[f.name.split("_")[0]]))
    S = {name: scores(Forward.load(p, DEV), rows) for name, p in nets.items()}
    res = {}
    for key, sel in (("all", lambda r: True), ("pound", lambda r: r["verb"] == 2), ("jump", lambda r: r["verb"] == 1), ("sight", lambda r: r["sight"]), ("near60", lambda r: r["r0"] < 60)) + tuple((k, lambda r, k=k: r["file"].startswith(k)) for k in ("b3", "b4", "b5", "b6", "b7", "b8")) + (("sight_pound_near60", lambda r: r["sight"] and r["verb"] == 2 and r["r0"] < 60),) + tuple((f"pound_z{d}", lambda r, d=d: r["verb"] == 2 and r["zd"] == d) for d in range(1, 13)):
        idx = np.array([sel(r) for r in rows], bool)
        if idx.any():
            res[key] = table([r for r, i in zip(rows, idx) if i], {k: v[idx] for k, v in S.items()})
    res["runs"] = {k: sum(r["file"].startswith(k) for r in rows) for k in ("b3", "b4", "b5", "b6", "b7", "b8")}
    Path(out).write_text(json.dumps(res, indent=1))
    Path(out).with_suffix(".rows.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("file", "t", "verb", "r0", "best", "landed", "sight", "zd")} | {n: float(s[j]) for n, s in S.items()}) + "\n" for j, r in enumerate(rows)))
    print(json.dumps(res))
