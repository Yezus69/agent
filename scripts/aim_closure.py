import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.aim import L, world_from
from aim_fit import encode_rows, from_old, telemetry


def keyframes(ring, stride):
    rows = np.arange(ring.lo() + 2, ring.t - L - 1, stride)
    R = np.repeat(rows[None], ring.n, 0)
    B = np.repeat(np.arange(ring.n)[:, None], len(rows), 1)
    ok = ring.lit[R % ring.c, B] & ring.same(R - 2, R, B)
    return R[ok], B[ok]


@torch.no_grad()
def token_desc(ring, r, b, crop, dev, bs=8192):
    out = []
    for s in range(0, len(r), bs):
        x = torch.from_numpy(ring.x[r[s:s + bs] % ring.c, b[s:s + bs]]).to(dev).float()[:, crop:]
        h = (x.shape[1] // 3) * 3
        x = F.avg_pool2d(x[:, x.shape[1] - h:].permute(0, 3, 1, 2), (3, 4))
        x = F.normalize(x, dim=1).flatten(1) / math.sqrt(x.shape[2] * x.shape[3])
        out.append(x.half())
    return torch.cat(out)


@torch.no_grad()
def topk_other(D, seg, row, k, sep, bs=1024):
    dev = D.device
    segd, rowd = torch.as_tensor(seg, device=dev), torch.as_tensor(row, device=dev)
    vals, idxs = [], []
    for s in range(0, len(D), bs):
        S = (D[s:s + bs] @ D.T).float()
        S.masked_fill_((segd[s:s + bs, None] == segd[None]) & ((rowd[s:s + bs, None] - rowd[None]).abs() < sep), -2.0)
        v, i = S.topk(k, dim=1)
        vals.append(v.cpu())
        idxs.append(i.cpu())
    return torch.cat(vals).numpy(), torch.cat(idxs).numpy()


def mutual(idx):
    n, k = idx.shape
    a = np.repeat(np.arange(n), k)
    b = idx.ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * n + hi
    u, c = np.unique(key, return_counts=True)
    m = u[c >= 2]
    return m // n, m % n


@torch.no_grad()
def seq_score(D, seg, row, i, j, stride, span=3, need=5, bs=65536):
    n = len(D)
    us = np.arange(-span, span + 1)
    total = np.zeros(len(i), np.float32)
    cnt = np.zeros(len(i), np.int32)
    for u in us:
        iu = np.clip(i + u, 0, n - 1)
        okj = (seg[iu] == seg[i]) & (row[iu] == row[i] + u * stride)
        best = np.full(len(i), -2.0, np.float32)
        for v in (u - 1, u, u + 1):
            jv = np.clip(j + v, 0, n - 1)
            ok = okj & (seg[jv] == seg[j]) & (row[jv] == row[j] + v * stride)
            for s in range(0, len(i), bs):
                sl = slice(s, s + bs)
                c = (D[torch.as_tensor(iu[sl], device=D.device)].float() * D[torch.as_tensor(jv[sl], device=D.device)].float()).sum(-1).cpu().numpy()
                best[sl] = np.where(ok[sl], np.maximum(best[sl], c), best[sl])
        has = best > -2.0
        total += np.where(has, best, 0.0)
        cnt += has
    score = np.where(cnt >= need, total / np.maximum(cnt, 1), -1.0)
    return score


def positions(rings, tels, run, r, b):
    lv = np.full(len(r), -1, np.int64)
    P = np.full((len(r), 3), np.nan, np.float32)
    for k, ((ring, off), (k0, T)) in enumerate(zip(rings, tels)):
        s = run == k
        tick = r[s] - off - 1 - k0
        ok = (tick >= 0) & (tick < len(T["level"]))
        tc = np.clip(tick, 0, len(T["level"]) - 1)
        lv[np.flatnonzero(s)[ok]] = T["level"][tc[ok], b[s][ok]]
        P[np.flatnonzero(s)[ok]] = T["pos"][tc[ok], b[s][ok]]
    return lv, P


def stats(d, same_level, bob):
    d = d[bob & same_level]
    if not len(d):
        return {}
    return {"n": int(len(d)), "med": round(float(np.median(d)), 1), "p100": round(float((d < 100).mean()), 3), "p300": round(float((d < 300).mean()), 3), "p600": round(float((d < 600).mean()), 3), "p90": round(float(np.quantile(d, 0.9)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--sep", type=int, default=100)
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--desc", default="tokens", choices=("tokens", "world"))
    ap.add_argument("--keep", type=float, default=0.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"closure_{a.desc}_c{a.crop}.jsonl", "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    dev = torch.device(a.device)
    runs = a.runs.split(",")
    rings = [from_old(r, log) for r in runs]
    tels = [telemetry(r) for r in runs]
    t0 = time.time()
    parts = []
    for k, (ring, off) in enumerate(rings):
        r, b = keyframes(ring, a.stride)
        parts.append((np.full(len(r), k), r, b, (k * 64 + b) * 10 ** 7 + ring.seg[r % ring.c, b]))
    run = np.concatenate([p[0] for p in parts])
    row = np.concatenate([p[1] for p in parts])
    body = np.concatenate([p[2] for p in parts])
    seg = np.concatenate([p[3] for p in parts])
    if a.desc == "world":
        m, _ = world_from(a.world, dev)
        m.eval()
        D = torch.cat([encode_rows(m, rings[k][0], row[run == k], body[run == k], dev)[0].half() for k in range(len(rings))])
    else:
        D = torch.cat([token_desc(rings[k][0], row[run == k], body[run == k], a.crop, dev) for k in range(len(rings))])
    log(json.dumps({"keyframes": int(len(D)), "dim": int(D.shape[1]), "desc_s": round(time.time() - t0, 1)}))
    vals, idx = topk_other(D, seg, row, a.k, a.sep)
    log(json.dumps({"knn_s": round(time.time() - t0, 1)}))
    lv, P = positions(rings, tels, run, row, body)
    bob = lv == 9
    j1 = idx[:, 0]
    d1 = np.linalg.norm(P - P[j1], axis=1)
    res = {"top1": stats(d1, lv == lv[j1], bob), "top1_wrong_scene": round(float((bob & (lv[j1] != 9)).sum() / max(1, bob.sum())), 4)}
    mi, mj = mutual(idx)
    dm = np.linalg.norm(P[mi] - P[mj], axis=1)
    res["mutual"] = stats(dm, lv[mi] == lv[mj], lv[mi] == 9) | {"pairs": int(len(mi))}
    sc = seq_score(D, seg, row, mi, mj, a.stride)
    res["seq"] = {}
    for tau in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        s = sc >= tau
        st = stats(dm[s], (lv[mi] == lv[mj])[s], (lv[mi] == 9)[s])
        cover = np.zeros(len(D), bool)
        cover[mi[s]] = True
        cover[mj[s]] = True
        st |= {"pairs": int(s.sum()), "wrong_scene": int(((lv[mi] != lv[mj]) & s).sum()), "bob_cover": round(float(cover[bob].mean()), 3), "cross_run": round(float((run[mi] != run[mj])[s].mean()), 3) if s.any() else None,
               "revisit": round(float((seg[mi] == seg[mj])[s].mean()), 3) if s.any() else None, "far1500": int(((dm > 1500) & s & (lv[mi] == lv[mj])).sum())}
        res["seq"][str(tau)] = st
    log(json.dumps({"desc": a.desc, "crop": a.crop, "stride": a.stride, "k": a.k} | res))
    if a.keep > 0:
        s = sc >= a.keep
        np.savez(out / f"closures_{a.desc}_c{a.crop}.npz", run_i=run[mi[s]], row_i=row[mi[s]], body_i=body[mi[s]], run_j=run[mj[s]], row_j=row[mj[s]], body_j=body[mj[s]], score=sc[s],
                 cos=(D[torch.as_tensor(mi[s], device=dev)].float() * D[torch.as_tensor(mj[s], device=dev)].float()).sum(-1).cpu().numpy())


if __name__ == "__main__":
    main()
