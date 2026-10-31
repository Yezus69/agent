import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from landings import telemetry  # noqa: E402
from sense_heldout import features, own_reviews, zone_of  # noqa: E402

from couch.agent.replay import Tokens  # noqa: E402
from couch.agent.squirrel import load  # noqa: E402

TOKENS = "/home/yezus/agent/runs/n5/start.pt"


def frame_index(run):
    idx = {}
    for p in sorted((Path(run) / "frames").glob("f*.npz")):
        z = np.load(p)
        for j, (t, b) in enumerate(zip(z["tick"], z["body"], strict=True)):
            idx[(int(t), int(b))] = (p, j)
    return idx


def anchors(dirs, zone_runs):
    rows, tels, fidx = {}, {}, {}
    for run in zone_runs:
        tels[run], fidx[run] = telemetry(run), frame_index(run)
        for nm, r in own_reviews(run).items():
            rows[nm] = (r, run)
    out, seen = [], set()
    for d in dirs:
        d, own = (d[:-4], True) if d.endswith(",own") else (d, False)
        for nm in sorted(p.name for p in Path(d).glob("c*.npz")):
            if nm in seen or nm not in rows:
                continue
            seen.add(nm)
            z = np.load(Path(d) / nm)
            if "xs" not in z.files:
                continue
            r = z if "rs" in z.files else np.load(Path(d) / ("r" + nm[1:]))
            row, run = rows[nm]
            ts, rs = r["ts"].astype(np.int64), r["rs"].astype(np.float64)
            zone, east = zone_of(row, ts, tels[run])
            keys = [fidx[run].get((int(t), row["body"])) for t in ts]
            out.append({"name": nm, "key": row["key"], "body": row["body"], "ts": ts, "rs": rs, "zone": zone, "east": east, "frames": keys, "xs": z["xs"], "as": z["as"], "fs": z["fs"]})
    return out


def jpg(p, j, cache):
    if p not in cache:
        cache.clear()
        cache[p] = np.load(p)
    z = cache[p]
    return cv2.imdecode(z["jpg"][z["off"][j]:z["off"][j + 1]], cv2.IMREAD_COLOR)[..., ::-1]


@torch.no_grad()
def represent(revs, ag, dev):
    from couch.perception.encoder import Eyes
    eyes = Eyes(torch.device(dev), batch_size=64)
    tok = Tokens().to(dev)
    tok.load_state_dict({k[7:]: v for k, v in torch.load(TOKENS, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
    cache = {}
    for rv in revs:
        ok = np.array([k is not None for k in rv["frames"]])
        imgs = np.stack([jpg(*k, cache) if k is not None else np.zeros((192, 256, 3), np.uint8) for k in rv["frames"]])
        imgs = np.stack([cv2.resize(im, (320, 240), interpolation=cv2.INTER_LINEAR) for im in imgs])
        patches, cls = eyes(imgs)
        t = tok.encode(patches).float()
        g = t.reshape(len(t), 3, 5, 4, 5, t.shape[-1]).mean((2, 4)).flatten(1)
        rv["rep"] = {"dino_cls": cls.float().cpu().numpy(), "dino_patch": patches.float().mean(1).cpu().numpy(),
                     "tokens": torch.cat([g, t.mean((1, 2)), t.std((1, 2))], -1).cpu().numpy()}
        _, fm = features(ag, rv["xs"], rv["as"], rv["fs"], 1, 0)
        rv["rep"]["world_model"] = fm.float().numpy()
        for name in ("world_model", "dino_patch"):
            v = rv["rep"][name]
            prev = np.stack([v[max(0, i - 2):i].mean(0) if i else v[0] for i in range(len(v))])
            rv["rep"][name + "+context"] = np.concatenate([v, prev], 1)
        rv["ok"] = ok
        for k in ("xs", "as", "fs"):
            rv.pop(k)
    return revs


def ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda A: ((A - mu) / sd) @ w + y.mean()


def stack(revs, name):
    X = np.concatenate([r["rep"][name][r["ok"]] for r in revs])
    y = np.concatenate([(r["rs"] - r["rs"][r["ok"]].mean())[r["ok"]] for r in revs])
    return X, y


def pick_lam(revs, name, grid=(1e-3, 1e-2, 1e-1, 1.0)):
    folds = [revs[k::5] for k in range(5)]
    best = None
    for lam in grid:
        err = []
        for k in range(5):
            tr = [r for j, f in enumerate(folds) if j != k for r in f]
            f = ridge(*stack(tr, name), lam)
            X, y = stack(folds[k], name)
            err.append(float(np.mean((f(X) - y) ** 2)))
        best = min(best or (np.inf, lam), (float(np.mean(err)), lam))
    return best[1]


def judge(f, pool, held, name):
    east = np.concatenate([f(r["rep"][name][r["ok"] & r["east"]]) for r in pool if (r["ok"] & r["east"]).any()])
    s = f(held["rep"][name])
    z, ok = held["zone"], held["ok"]
    med = {k: (round(float(np.median(s[ok & (z == k)])), 2) if (ok & (z == k)).any() else None) for k in ("climb", "foot", "trench")}
    terra = {k: (round(float(np.median(held["rs"][z == k])), 2) if (z == k).any() else None) for k in ("climb", "foot", "trench")}
    e = round(float(np.median(east)), 2)
    need_foot = terra["climb"] is not None and terra["foot"] is not None and terra["climb"] - terra["foot"] > 1.0
    out = {"key": held["key"], "pred": med, "terra": terra, "east_hillside_pool": e, "above_hillside": bool(med["climb"] is not None and med["climb"] > e),
           "above_trench": bool(med["climb"] is not None and med["trench"] is not None and med["climb"] > med["trench"]),
           "above_foot": bool(med["climb"] is not None and med["foot"] is not None and med["climb"] > med["foot"]), "foot_required": bool(need_foot)}
    out["pass"] = bool(out["above_hillside"] and out["above_trench"] and (out["above_foot"] or not need_foot))
    return out


def neighbours(revs, held_names, name, k=20):
    X = np.concatenate([r["rep"][name][r["ok"]] for r in revs])
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    who = np.concatenate([[i] * int(r["ok"].sum()) for i, r in enumerate(revs)])
    zone = np.concatenate([r["zone"][r["ok"]] for r in revs])
    out = {}
    for i, r in enumerate(revs):
        if r["name"] not in held_names:
            continue
        q = np.flatnonzero((who == i) & (zone == "climb"))
        if not len(q):
            continue
        d = ((X[q, None] - X[None]) ** 2).sum(-1)
        d[:, who == i] = np.inf
        nn = np.argsort(d, 1)[:, :k]
        zs, cnt = np.unique(zone[nn], return_counts=True)
        out[r["name"]] = {str(a): round(float(c) / nn.size, 3) for a, c in zip(zs, cnt, strict=True)}
    return out


def main():
    ap = argparse.ArgumentParser(description="link 3, representation check: leave one climbing life out, ridge readout of Terra's within-review ratings on four representations of the same anchor frames (raw DINOv3 CLS, mean patch, the agent's token codec, the world model's state); same bar as Q4-L3-unseen (telemetry for evaluation only)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--judged", action="append", default=[])
    ap.add_argument("--zones", action="append", default=[])
    ap.add_argument("--held", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reps", default="dino_cls,dino_patch,tokens,world_model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ag = load(a.ckpt, 2, a.device, learn=False, replay=False)
    revs = represent(anchors(a.judged, a.zones), ag, a.device)
    held_names = a.held.split(",")
    res = {"reviews": len(revs), "frames_missing": int(sum((~r["ok"]).sum() for r in revs)), "reps": {}}
    for name in a.reps.split(","):
        R = {"folds": {}}
        for h in [r for r in revs if r["name"] in held_names]:
            pool = [r for r in revs if r is not h]
            lam = pick_lam([r for r in pool if not (r["zone"] == "climb").any()], name)
            f = ridge(*stack(pool, name), lam)
            R["folds"][h["name"]] = judge(f, pool, h, name) | {"lam": lam}
        R["passes"] = int(sum(v["pass"] for v in R["folds"].values()))
        R["pass"] = bool(R["passes"] == len(R["folds"]) and len(R["folds"]))
        R["climb_neighbours"] = neighbours(revs, held_names, name)
        res["reps"][name] = R
        print(json.dumps({"rep": name, "passes": R["passes"], **{k: {kk: v[kk] for kk in ("pred", "east_hillside_pool", "pass")} for k, v in R["folds"].items()}}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
