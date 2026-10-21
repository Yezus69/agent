import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crl_gate import CTX, RUNS, Run, stages
from crl_vgate import frows
from couch.agent.crl import CRL, OUTCOMES, Source
from couch.agent.motor import H
from couch.agent.scorer import DELAYS, PX, ROW, delayed, grid, price
from couch.agent.trigger import auc

NAMES = ("s4/full/run", "s4/n1", "s4/gbR")
LONG = max(DELAYS) + H


def telhits(r, d, n):
    t = stages.telem(d / "telem")
    hp = np.full((r.R, n), -1, np.int64)
    ok = (r.trow >= 0) & (r.trow < len(t["health"]))
    hp[ok] = t["health"][r.trow[ok], :n].astype(np.int64) >> 8
    drop = np.r_[np.zeros((1, n), bool), (hp[1:] < hp[:-1]) & (hp[1:] >= 0) & (hp[:-1] >= 0)]
    return drop, np.cumsum(np.r_[np.zeros((1, n), np.int64), r.wet], 0), hp >= 0


def rows(nm, s, r, far, seed):
    d = RUNS / nm
    drop, wet, tel = telhits(r, d, s.n)
    R = min(s.R, r.R) - LONG - 2
    x = frows(s, 0, np.random.default_rng([seed, s.sid]), far=150 + LONG)
    x = x[(x[:, 0] < R) & (r.lv[x[:, 0], x[:, 1]] == 9) & tel[x[:, 0], x[:, 1]]]
    win = lambda a, b, lo, hi: a[np.clip(x[:, 0] + lo, 0, None)[:, None] + np.arange(hi - lo + 1)[None], b[:, None]].any(1)
    b = x[:, 1]
    near = win(drop, b, -50, 50)
    dry = wet[x[:, 0] + LONG, b] - wet[np.clip(x[:, 0] - 30, 0, None), b] == 0
    keep = dry & (near | (np.random.default_rng([seed, s.sid, 1]).random(len(x)) < far))
    x, near = x[keep], near[keep]
    tk = np.asarray(s.view("tick", np.int64)[:s.R, 0])
    pl = np.fromfile(d / "plan.bin", ROW)
    pl = pl[:len(pl) // s.n * s.n].reshape(-1, s.n)
    pt = pl["tick"][:, 0].astype(np.int64)
    o = np.argsort(pt, kind="stable")
    i = o[np.clip(np.searchsorted(pt[o], tk[x[:, 0]]), 0, len(pt) - 1)]
    q = pl[i, x[:, 1]]
    ok = (pt[i] == tk[x[:, 0]]) & (q["i"] >= 0)
    x, near, g = x[ok], near[ok], np.stack([q["gx"], q["gy"]], -1)[ok].astype(np.float32)
    y = {k: drop[x[:, 0][:, None] + 1 + np.arange(lo, hi)[None], x[:, 1][:, None]].any(1) for k, (lo, hi) in {"y30": (0, 30), "y20": (0, 20), "late": (20, 50), "y70": (0, 70)}.items()}
    return x, near, g, y


@torch.no_grad()
def evaluate(models, s, x, g, foreign, dev, ret, terms=(0, 1, 2, 3), hit=None, B=16, K=24, seed=0):
    out = {k: [] for k in models}
    rng = np.random.default_rng(seed)
    for a in range(0, len(x), B):
        r, b = x[a:a + B, 0], x[a:a + B, 1]
        idx = r[:, None] + np.arange(-CTX + 1, 1)[None]
        tok = torch.from_numpy(np.stack([s.frames(int(bb), int(rr) - CTX + 1, CTX, np.empty((CTX, 15, 20, 64), np.int8)) for rr, bb in zip(r, b)])).to(dev)
        foot = torch.nan_to_num(torch.from_numpy(np.asarray(s.foot[idx, b[:, None]], np.float32))).to(dev)
        pad, flag = torch.from_numpy(s.pad[idx, b[:, None]].astype(np.int64)).to(dev), torch.from_numpy(s.flag[idx, b[:, None]].astype(np.int64)).to(dev)
        real = torch.from_numpy(s.pad[r[:, None] + np.arange(LONG)[None], b[:, None]].astype(np.int64)).to(dev)
        fr = foreign[rng.integers(0, len(foreign), (len(r), K - 2))]
        fo = torch.from_numpy(s.pad[fr[..., 0, None] + np.arange(H), fr[..., 1, None]].astype(np.int64)).to(dev)
        cand = torch.cat([real[:, None, :H], fo, torch.zeros_like(real[:, None, :H])], 1)
        for k, m in models.items():
            cut = k.endswith("0")
            cand[:, -1] = m.start_pad
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                _, bel = m.context(tok, foot, pad, flag)
                bb = torch.zeros_like(bel[:, -2]) if cut else bel[:, -2]
                s0 = m.start(m.embed(tok[:, -3:], pad[:, -3:-1], foot[:, -3:]), bb)
                dl, cx = grid(K)
                dl, cx = dl.to(dev).expand(len(r), -1).contiguous(), cx.to(dev).expand(len(r), -1)
                P = price(m, np.full(len(r), PX * ret, np.float32)) * np.isin(np.arange(4), terms)
                P[:, 1] = P[:, 1] if hit is None else hit * P[:, 0]
                c = delayed(m, s0, bb.float(), cand[torch.arange(len(r), device=dev)[:, None], cx], dl, foot[:, -1, :2], torch.from_numpy(g[a:a + B]).to(dev), P, (4, 9, 19), 3.0).float()
                h = m.roll(s0, real)
                ph = torch.sigmoid(m.ev(h).float()[..., 4])
            best = c.argmin(-1)
            bd = dl.gather(1, best[:, None])[:, 0]
            cex = c.view(len(r), len(DELAYS), K)[:, :, 0]
            c0 = c.view(len(r), len(DELAYS), K)[:, 0].min(-1).values
            out[k].append(np.c_[bd.cpu().numpy(), (c0 - c.min(-1).values).cpu().numpy(), (cex[:, 0] - cex.min(-1).values).cpu().numpy(), cex.argmin(-1).cpu().numpy(), ph[:, H - 1].cpu().numpy(), ph[:, 49].cpu().numpy(), ph[:, LONG - 1].cpu().numpy(), cex[:, 0].cpu().numpy()])
    return {k: np.concatenate(v) for k, v in out.items()}


def boot(f, groups, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [f(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(B)]
    v = [x for x in v if np.isfinite(x)]
    return [round(float(q), 4) for q in np.percentile(v, [5, 95])] if v else None


def summarise(rec, models, seed=0):
    U = np.array(rec["unit"])
    rep = {"rows": int(len(U)), "near_rows": int(rec["near"].sum()), "units": len(set(rec["unit"]))}
    y30, y20, late = rec["y30"], rec["y20"], rec["late"]
    for part, mask in (("near", rec["near"]), ("far", ~rec["near"])):
        G = [ix for ix in (np.flatnonzero(mask & (U == u)) for u in sorted(set(rec["unit"]))) if len(ix)]
        al = np.concatenate(G) if G else np.zeros(0, int)
        P = {"rows": int(mask.sum()), "units": len(G), "y30": int(y30[mask].sum()), "late_pos": int((late & ~y20)[mask].sum())}
        exg = lambda k: lambda ix: auc(rec[k][ix, 2], y30[ix])
        lat = lambda k: lambda ix: auc(rec[k][ix[~y20[ix]], 5], late[ix[~y20[ix]]])
        for k in models:
            v = rec[k]
            wait = v[:, 0] > 0
            P[k] = {"share_wait": round(float(wait[mask].mean()), 4), "delays": {int(d): int(((v[:, 0] == d) & mask).sum()) for d in DELAYS}, "ex_wait_share": round(float((v[mask, 3] > 0).mean()), 4),
                    "auc_exgain_y30": round(exg(k)(al), 4), "auc_exgain_ci90": boot(exg(k), G, seed=seed),
                    "hit_rate_exec_where_wait": round(float(y30[mask & wait].mean()), 4) if (mask & wait).any() else None, "hit_rate_exec_where_go": round(float(y30[mask & ~wait].mean()), 4) if (mask & ~wait).any() else None,
                    "rows_wait": int((mask & wait).sum()), "auc_by20": round(auc(v[mask, 4], y20[mask]), 4), "auc_late_21_50": round(lat(k)(al), 4), "auc_late_ci90": boot(lat(k), G, seed=seed),
                    "median_gain": round(float(np.median(v[mask, 1])), 2)}
        for k in [m for m in models if m != "F"]:
            P[f"F_minus_{k}_exgain_ci90"] = boot(lambda ix, k=k: exg("F")(ix) - exg(k)(ix), G, seed=seed)
            P[f"F_minus_{k}_late_ci90"] = boot(lambda ix, k=k: lat("F")(ix) - lat(k)(ix), G, seed=seed)
        rep[part] = P
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--twin", required=True)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=",".join(NAMES))
    ap.add_argument("--far", type=float, default=0.05, help="share of held-out forced rows without a telemetry hit within 50 ticks kept as the general case")
    ap.add_argument("--ret", type=float, default=60.0)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--terms", default="death,hit,dealt,milestone")
    ap.add_argument("--hit-price", type=float, default=None, help="sensitivity only: price a hit at this share of a death instead of the model's own p_dh")
    a = ap.parse_args()
    t0, dev = time.time(), torch.device(a.dev)
    F, Fs = CRL.load(a.ckpt, dev), CRL.load(a.twin, dev)
    models = {"F": F, "Fs": Fs, "F0": F}
    rec = {"unit": [], "near": [], "y30": [], "y20": [], "late": [], "y70": []} | {k: [] for k in models}
    info = {}
    for nm in a.runs.split(","):
        s, r = Source(RUNS / nm / "store"), Run(nm)
        x, near, g, y = rows(nm, s, r, a.far, 0)
        if a.cap and len(x) > a.cap:
            k = np.sort(np.random.default_rng(0).choice(len(x), a.cap, replace=False))
            x, near, g, y = x[k], near[k], g[k], {q: v[k] for q, v in y.items()}
        info[nm] = {"rows": int(len(x)), "near": int(near.sum()), "y30_near": int((y["y30"] & near).sum())}
        print(nm, info[nm], flush=True)
        if not len(x):
            continue
        p = evaluate(models, s, x, g, x, dev, a.ret, tuple(OUTCOMES.index(t) for t in a.terms.split(",")), a.hit_price)
        rec["unit"] += [f"{nm}:{b}" for b in x[:, 1]]
        rec["near"].append(near)
        for q in ("y30", "y20", "late", "y70"):
            rec[q].append(y[q])
        for k in models:
            rec[k].append(p[k])
    rec = {k: (np.concatenate(v) if k != "unit" else v) for k, v in rec.items()}
    rep = {"ckpt": a.ckpt, "twin": a.twin, "delays": list(DELAYS), "ret": a.ret, "terms": a.terms, "hit_price": a.hit_price, "runs": info, "models": {"F": "lineage", "Fs": "shuffled-outcome twin", "F0": "lineage with the belief cut (b = 0)"}} | summarise(rec, models)
    rep["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    np.savez(Path(a.out).with_suffix(".npz"), **{k: np.asarray(v) for k, v in rec.items()})
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
