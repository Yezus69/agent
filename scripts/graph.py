import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.graph import Graph
from couch.agent.nav import Nav, jpegs, pooled
from couch.agent.signals import Eyes


def keyframes(z, scene, every):
    film = "film_tick" in z.files and len(z["film_tick"]) > 100 and len(set(np.diff(z["film_tick"]).tolist())) == 1 and every % int(z["film_tick"][1] - z["film_tick"][0]) == 0
    ticks = z["film_tick"] if film else z["tick"]
    dt, ds = z["tick"], z["scene"]
    sc = ds[np.clip(np.searchsorted(dt, ticks, "right") - 1, 0, len(ds) - 1)]
    idx = np.flatnonzero((sc == scene) & ((ticks % every == 0) if film else True))
    v = jpegs(z, idx, film) if len(idx) else np.zeros((0, 240, 320, 3), np.uint8)
    return v, ticks[idx], idx if film else None


def points(q, z, idx, n, lead=25):
    out = np.full((n, 2), np.nan, np.float32)
    h = q.parent.parent / "hindsight" / q.name
    if idx is None or not h.exists():
        return out
    rows = np.load(h)["rows"]
    k = rows[:, 1] * int(z["film_tick"][1] - z["film_tick"][0])
    m = (np.abs(k - lead) <= 5) & (rows[:, 5] <= 30)
    best = {}
    for r in rows[m][np.argsort(-np.abs(k[m] - lead), kind="stable")]:
        best[int(r[0])] = r[2:4]
    for j, i in enumerate(idx):
        if int(i) in best:
            out[j] = best[int(i)]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nav", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene", default="course")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--theta", type=float, default=0.8)
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument("--evalpos")
    a = p.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(a.nav, weights_only=False)
    net = Nav(**ck.get("cfg", {})).to(dev).eval()
    net.load_state_dict(ck["net"])
    t = ck["tokens"]
    mu, W, keep = t["mu"].to(dev), t["W"].to(dev), t["keep"].to(dev)
    eyes = Eyes(dev, (240, 320), batch_size=1)
    G = Graph(theta=a.theta)
    lead = {}
    paths = sorted((q for r in a.runs for q in (Path(r) / "episodes").glob("e??_?????.npz")), key=lambda q: q.stat().st_mtime)
    if a.max_episodes:
        paths = paths[: a.max_episodes]
    evalpos = {}
    KE, KC, KG, KT, KS, KN, KP, KQ, K8, KI, KR, KK = [], [], [], [], [], [], [], [], [], [], [], []
    names, n8 = [], 0
    nseg = 0
    for q in paths:
        z = np.load(q)
        v, ticks, idx = keyframes(z, a.scene, a.every)
        gap = np.r_[True, np.diff(ticks) > 3 * a.every]
        last = ticks[np.r_[np.flatnonzero(gap)[1:] - 1, len(ticks) - 1]][np.cumsum(gap) - 1] if len(ticks) else ticks
        tail = (ticks > last - 60) & (last < int(json.loads(str(z["outcome"])).get("ticks", 0)) - 3 * a.every)
        v, ticks, idx = v[~tail], ticks[~tail], idx[~tail] if idx is not None else None
        if len(v) < 5:
            continue
        pt = points(q, z, idx, len(ticks))
        with torch.no_grad():
            E, CL, GR, TK, T8 = [], [], [], [], []
            for s in range(0, len(v), 256):
                raw, _ = eyes(torch.from_numpy(np.ascontiguousarray(v[s:s + 256])).to(dev))
                tok = (((raw.float() - mu) @ W) * keep[None, :, None]).half()
                T8.append((torch.nn.functional.normalize(tok.float(), dim=-1) * 127).round().to(torch.int8)[torch.as_tensor(np.isfinite(pt[s:s + 256, 0]), device=dev)].cpu())
                c, e = net.embed(tok)
                E.append(e.float().cpu())
                CL.append(c.float().cpu())
                GR.append(pooled(tok).half().cpu())
                TK.append(tok.cpu() if net.fuse else tok[:, :0].cpu())
            E, CL, GR, TK = torch.cat(E).numpy(), torch.cat(CL).numpy(), torch.cat(GR).numpy(), torch.cat(TK).numpy()
        gap = np.r_[True, np.diff(ticks) > 3 * a.every]
        seg = np.cumsum(gap)
        starts = np.flatnonzero(gap)
        entry = ticks[starts[np.searchsorted(starts, np.arange(len(ticks)), "right") - 1]]
        since = (ticks - entry) / 10.0
        cut = int(json.loads(str(z["outcome"])).get("ticks", 0)) - int(ticks[-1]) <= 3 * a.every
        nodes, new = G.add(E, since, seg, cut)
        for j in np.flatnonzero(new):
            lead[int(nodes[j])] = (CL[j], GR[j], TK[j])
        KE.append(E.astype(np.float16))
        KC.append(CL.astype(np.float16))
        KG.append(GR)
        KT.append(TK)
        KS.append(seg + nseg)
        KN.append(nodes)
        KP.append(since.astype(np.float32))
        has = np.isfinite(pt[:, 0])
        KQ.append(pt)
        K8.append(torch.cat(T8).numpy())
        KI.append(np.where(has, n8 + np.cumsum(has) - 1, -1))
        n8 += int(has.sum())
        KR.append(np.full(len(ticks), len(names)))
        KK.append(ticks.astype(np.int32))
        names.append(str(q))
        nseg += int(seg.max()) + 1
        tr = q.parent.parent / "eval_trace" / q.name
        if tr.exists():
            e = np.load(tr)
            ti = np.clip(ticks, 0, len(e["x"]) - 1)
            for k, x, y, zz in zip(nodes, e["x"][ti], e["y"][ti], e["z"][ti]):
                evalpos.setdefault(int(k), []).append((x, y, zz))
        print(f"{q.name} {len(v)} keyframes, {int(new.sum())} new, {len(G.C)} nodes", flush=True)
    score = G.frontier()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gcls = np.stack([lead[k][0] for k in range(len(G.C))])
    ggrid = np.stack([lead[k][1] for k in range(len(G.C))])
    gtok = np.stack([lead[k][2] for k in range(len(G.C))])
    KE, KC, KG, KT, KS, KN, KP, KQ, K8, KI, KR, KK = (np.concatenate(x) for x in (KE, KC, KG, KT, KS, KN, KP, KQ, K8, KI, KR, KK))
    best = np.full(len(G.C), -1)
    for j in np.argsort(KP, kind="stable")[::-1]:
        best[KN[j]] = j
    first = np.r_[0, np.flatnonzero(np.diff(KS)) + 1]
    start = first[np.searchsorted(first, np.arange(len(KS)), "right") - 1]
    last = np.r_[first[1:], len(KS)] - 1
    end = last[np.searchsorted(first, np.arange(len(KS)), "right") - 1]
    keys = {"emb": KE, "cls": KC, "grid": KG, "tok": KT, "seg": KS, "node": KN, "since": KP, "start": start, "end": end, "pt": KQ, "tok8": K8, "tix": KI}
    keysrc = {"names": names, "src": KR, "tick": KK}
    gid = time.time_ns()
    torch.save({"id": gid, "C": G.C, "gcls": gcls, "ggrid": ggrid, "gtok": gtok, "keys": keys, "best": best, "score": score, "edges": G.edges, "visits": G.visits, "reach": G.reach, "tried": G.tried, "found": G.found, "stale": G.stale, "theta": a.theta, "keysrc": keysrc, "nav": Path(a.nav).as_posix()}, out)
    pos = np.full((len(G.C), 3), np.nan, np.float32)
    for k, v in evalpos.items():
        pos[k] = np.median(np.array(v), 0)
    ev = Path(a.evalpos) if a.evalpos else out.parent.parent / "eval_graph"
    ev.mkdir(parents=True, exist_ok=True)
    np.save(ev / f"evalpos_{gid}.npy", pos)
    torch.save({k: v for k, v in torch.load(out, weights_only=False).items() if k not in ("C", "gcls", "ggrid", "gtok", "keys")}, ev / f"graph_{gid}.pt")
    print(json.dumps({"nodes": len(G.C), "edges": len(G.edges), "keyframes": int(G.visits.sum()), "points": n8}))
