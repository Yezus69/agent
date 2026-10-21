import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crl_gate import CTX, RUNS, Run, chunks, fetch, held, stages
from funnel import STAKE
from couch.agent.crl import CRL, MEM, OK, OTHR, memory, opp_rows, scene
from couch.agent.trigger import auc

MID = (10, 20, 30)


def rows(run, kind, every, cap, seed):
    bob = run.lv == 9
    x, y, z = run.pos[..., 0], run.pos[..., 1], run.pos[..., 2]
    m = bob & (y > 650) & (np.hypot(x - STAKE[0], z - STAKE[1]) < 900) if kind == "zone" else bob
    if kind == "prehit":
        hp = stages.telem(RUNS / run.name / "telem")["health"][np.clip(run.trow, 0, None), :run.n].astype(np.int64) >> 8
        hit = np.zeros_like(bob)
        hit[1:] = bob[1:] & bob[:-1] & (hp[1:] < hp[:-1]) & (run.trow[1:, None] == run.trow[:-1, None] + 1) & (run.trow[1:, None] >= 0)
        c = np.cumsum(np.r_[np.zeros((1, run.n), np.int64), hit], 0)
        m = bob & (c[np.minimum(np.arange(run.R) + max(OK), run.R)] > c[np.arange(run.R) + 1])
    fl = np.cumsum(np.asarray(run.flag[:run.R]) > 0, 0)
    rng, out = np.random.default_rng(seed), []
    for b in [b for b in range(run.n) if held(b)]:
        t = np.flatnonzero(m[:, b])
        t = t[(t >= CTX) & (t + max(OK) < run.R)]
        t = t[run.fits(t) & (t + max(OK) < run.end[t]) & (fl[t + max(OK), b] == fl[t - CTX + 1, b])]
        t = t[np.r_[True, np.diff(t // every) > 0]] if len(t) else t
        t = np.sort(rng.permutation(t)[:cap])
        out += [(b, int(r)) for r in t]
    return np.array(out, np.int64).reshape(-1, 2)


@torch.no_grad()
def predict(net, run, b, t, dev, B=8):
    C, out = CTX if net.belief or net.memo else 4, []
    for i in range(0, len(t), B):
        tok, foot, pad, flag = (x.to(dev) for x in fetch(run, b[i:i + B], t[i:i + B], C))
        e, bb = net.context(tok, foot, torch.cat([pad, pad[:, -1:]], 1), flag)
        s, bl = net.start(e[:, -1], bb[:, -2]), bb[:, -2]
        h = net.roll(s, chunks(run, b[i:i + B], t[i:i + B]).to(dev))
        z = memory(net, tok[:, -1], tok[:, [-1 - x for x in MEM]]) if net.memo else None
        out.append(torch.stack([torch.cat([lo[..., None], yo], -1) for lo, yo in (opp_rows(net, h, bl, tok[:, -1], tok[:, -3], torch.full((len(h),), k, device=dev), z) for k in range(len(OK)))], 1).float().cpu())
    return torch.cat(out)


def targets(run, b, t):
    g = lambda r: (torch.from_numpy(np.ascontiguousarray(run.tok[r, b])), torch.nan_to_num(torch.from_numpy(np.asarray(run.foot[r, b], np.float32))))
    t0, f0 = g(t)
    d, cv, keep = [], [], []
    for K in OK:
        tk, fk = g(t + K)
        tp, fp = g(t - K)
        x, k1 = scene(t0, tk, f0, fk)
        c, _ = scene(tp, t0, fp, f0)
        d.append(x)
        cv.append(c)
        keep.append(k1)
    return torch.stack(d, 1), torch.stack(cv, 1), torch.stack(keep, 1)


def boot(diff, body, n=2000, seed=0):
    ok = np.isfinite(diff)
    diff, body = diff[ok], body[ok]
    ub = np.unique(body)
    per = [diff[body == u] for u in ub]
    rng = np.random.default_rng(seed)
    bs = [np.concatenate([per[j] for j in rng.integers(len(per), size=len(per))]).mean() for _ in range(n)]
    return {"mean": round(float(diff.mean()), 4), "ci": [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)], "rows": int(len(diff)), "bodies": int(len(ub))}


def gate(models, runs, kind, every, cap, dev, seed=0):
    err, where, body = {}, {}, []
    for name in runs:
        run = Run(name)
        bt = rows(run, kind, every, cap, seed)
        if not len(bt):
            continue
        b, t = bt[:, 0], bt[:, 1]
        d, cv, keep = targets(run, b, t)
        mv = (d.norm(dim=-1) > torch.tensor(OTHR)[None, :, None]) & keep
        cnt = mv.sum(-1).float()
        rm = lambda e: torch.where(cnt > 0, (e * mv).sum(-1) / cnt.clamp_min(1), torch.nan)
        pred = {"zero": torch.zeros_like(d), "cv": cv}
        sc = {"cv": cv.norm(dim=-1)}
        for mn, net in models.items():
            p = predict(net, run, b, t, dev)
            pred[mn], sc[mn] = p[..., 1:], p[..., 0]
        for mn, y in pred.items():
            err.setdefault(mn, []).append(rm(((y - d) ** 2).mean(-1)).numpy())
        for mn, s in sc.items():
            where.setdefault(mn, []).append((s[keep].numpy(), mv[keep].numpy(), np.broadcast_to(np.arange(len(OK)), keep.shape[:2])[..., None].repeat(300, -1)[keep.numpy()]))
        body += [f"{name}/{x}" for x in b]
        print(name, kind, len(b), "rows", flush=True)
    body = np.array(body)
    err = {k: np.concatenate(v) for k, v in err.items()}
    res = {"rows": int(len(body)), "bodies": int(len(set(body))), "moving_share": None, "err": {}, "vs": {}, "where_auc": {}}
    for mn, e in err.items():
        res["err"][mn] = {f"k{K}": round(float(np.nanmean(e[:, i])), 4) for i, K in enumerate(OK)}
    mid = [OK.index(k) for k in MID]
    for mn in models:
        for base in [x for x in err if x != mn]:
            dd = err[base] - err[mn]
            res["vs"][f"{base}-{mn}"] = {"1-3s": boot(np.nanmean(dd[:, mid], 1), body)} | {f"k{K}": boot(dd[:, i], body) for i, K in enumerate(OK)}
    for mn, parts in where.items():
        s, y, k = (np.concatenate([p[j] for p in parts]) for j in range(3))
        res["where_auc"][mn] = {f"k{K}": round(float(auc(s[k == i], y[k == i])), 4) for i, K in enumerate(OK)}
        res["moving_share"] = {f"k{K}": round(float(y[k == i].mean()), 4) for i, K in enumerate(OK)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=checkpoint")
    ap.add_argument("--runs", nargs="+", default=["s4/full/run", "s4/n1", "s4/gbR", "s3/x3C", "s3/x3D", "s3/x1K"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--kinds", default="zone,prehit,course")
    a = ap.parse_args()
    models = {k: CRL.load(v, a.dev) for k, v in (x.split("=", 1) for x in a.model)}
    res = {"models": dict(x.split("=", 1) for x in a.model), "runs": a.runs, "ok": OK, "othr": OTHR}
    for kind in a.kinds.split(","):
        res[kind] = gate(models, a.runs, kind, {"zone": 3, "prehit": 5}.get(kind, 50), a.cap, a.dev)
        json.dump(res, open(a.out, "w"), indent=1)
    print(text(res, list(models)))
    Path(a.out).with_suffix(".txt").write_text(text(res, list(models)))


def text(res, names):
    out = []
    for kind in [k for k in ("zone", "prehit", "course") if k in res]:
        r = res[kind]
        out.append(f"{kind}: rows {r['rows']} bodies {r['bodies']} moving share {r['moving_share']}")
        for mn, e in r["err"].items():
            out.append(f"  err {mn:5s} " + " ".join(f"{k} {v:.4f}" for k, v in e.items()) + "   where-AUC " + " ".join(f"{v:.3f}" for v in r["where_auc"].get(mn, {}).values()))
        for vs, d in r["vs"].items():
            out.append(f"  {vs:8s} 1-3s {d['1-3s']['mean']:+.4f} {d['1-3s']['ci']}  " + " ".join(f"{k} {v['mean']:+.4f}{v['ci']}" for k, v in d.items() if k != "1-3s"))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
