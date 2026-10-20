import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.agent.crl import CRL, HELD, Source, stores
from couch.agent.motor import H, Store
from couch.agent.scorer import FORCED, ROW, XP

TS = (5, 10, 20, 40, 80, 150)
SL = list(Store.SLOTS)
ARMS = ("belief", "twin", "shuffled")


def flags(s):
    p = s.run / "plan.bin"
    if not p.exists() or not s.R:
        return None
    raw, w = p.read_bytes(), ROW.itemsize * s.n
    pl = np.frombuffer(raw[:len(raw) // w * w], ROW).reshape(-1, s.n)
    pt = pl["tick"][:, 0].astype(np.int64)
    cut = np.r_[0, np.flatnonzero(np.diff(pt) != 1) + 1, len(pt)]
    out, L = np.zeros((s.R, s.n), np.uint8), 0
    for r0, t0, k in zip(s.starts, s.tick0, s.lens):
        j = next((j for j in range(L, len(cut) - 1) if pt[cut[j]] <= t0 and t0 + k <= pt[cut[j + 1] - 1] + 1), None)
        if j is not None:
            L, a = j, cut[j] + t0 - pt[cut[j]]
            out[r0:r0 + k] = pl["flag"][a:a + k]
    return out


def left(fl, starts, t, b):
    if fl is None or not fl[t, b] & (FORCED | XP):
        return 0
    run = (fl[t:t + H, b] & (FORCED | XP)) > 0
    n = len(run) if run.all() else int(run.argmin())
    x = starts.get(b, np.zeros(0, np.int64))
    k = np.searchsorted(x, t, "right")
    return min(n, int(x[k] - t)) if k < len(x) else n


def onsets(s):
    out = []
    for b in range(s.n):
        m, ms, c = s.map[:, b], s.mseg[:, b], s.cont[:, b]
        ends = np.r_[np.flatnonzero(np.diff(ms) != 0) + 1, s.R]
        for o in np.flatnonzero(np.diff(m) != 0) + 1:
            if o < 2 or m[o] < 0 or m[o - 1] < 0 or c[o - 2] != c[o] or (m[o] not in HELD and b % 6 != 5):
                continue
            e = ends[np.searchsorted(ends, o, "right")]
            T = [t for t in TS if o + t + H < e]
            if T:
                out.append((int(b), int(o), int(m[o]), max(T) + H + 3))
    return out


def window(s, b, o, L):
    r = slice(o - 2, o - 2 + L)
    tok = s.frames(b, o - 2, L, np.empty((L, 15, 20, 64), np.int8))
    return tok, s.foot[r, b].astype(np.float32), s.pad[r, b].astype(np.int64), s.flag[r, b].astype(np.int64)


@torch.no_grad()
def arms(m, tw, tok, foot, pad, flag, donor, T):
    P = max(T) + 1
    x = [v[:, :P + 2] for v in (tok, foot, pad, flag)]
    e, bel = m.context(*x)
    ps = pad.clone()
    ps[:, :P + 2] = donor[:, :P + 2]
    _, bs = m.context(x[0], x[1], ps[:, :P + 2], x[3])
    et, _ = tw.context(*x, torch.tensor(T, device=tok.device)[None].expand(len(tok), -1))
    out = {}
    for i, t in enumerate(T):
        fut = pad[:, t + 2:t + 2 + H]
        for arm, net, s0 in (("belief", m, m.start(e[:, t], bel[:, t - 1])), ("shuffled", m, m.start(e[:, t], bs[:, t - 1])), ("twin", tw, tw.start(et[:, i], None))):
            h = net.roll(s0, fut)
            out[t, arm] = (net.dyn.out(h).float(), net.ev(h)[..., :3].float())
    return out


def score(o, ev, y, f0, fu, ks):
    km = torch.zeros(len(ks), H, dtype=torch.bool)
    for i, k in enumerate(ks):
        km[i, k] = True
    me = torch.isfinite(y[..., 0]) & (f0[:, 2] > 0.5)[:, None] & km[:, SL]
    err = (o[:, SL, :2] - torch.nan_to_num(y, posinf=0.0, neginf=0.0)).norm(dim=-1)
    ms = torch.isfinite(fu[..., 3]) & (fu[..., 2] > 0.5) & (f0[:, 2] > 0.5)[:, None] & km
    fu = torch.nan_to_num(fu)
    t3 = torch.stack([fu[..., 3], fu[..., 4], (1 - fu[..., 3] - fu[..., 4]).clamp_min(0)], -1).clamp_min(0)
    nll = -(t3 / t3.sum(-1, keepdim=True).clamp_min(1e-6) * ev.log_softmax(-1)).sum(-1)
    return (err * me).sum(1), me.sum(1), (nll * ms).sum(1), ms.sum(1)


def evaluate(m, tw, srcs, segs, donors, dev, batch=8):
    rows = []
    for L in sorted({g[4] for g in segs}):
        idx = [j for j, g in enumerate(segs) if g[4] == L]
        T = [t for t in TS if t + H + 3 <= L]
        for i in range(0, len(idx), batch):
            part = idx[i:i + batch]
            got = [window(srcs[segs[j][0]], *segs[j][1:3], L) for j in part]
            tok, foot, pad, flag = (torch.from_numpy(np.stack([g[k] for g in got])).to(dev) for k in range(4))
            donor = torch.from_numpy(np.stack([srcs[donors[j][0]].pad[donors[j][2] - 2:donors[j][2] - 2 + L, donors[j][1]].astype(np.int64) for j in part])).to(dev)
            out = arms(m, tw, tok, foot, pad, flag, donor, T)
            for t in T:
                y = torch.from_numpy(np.stack([np.asarray(srcs[segs[j][0]].y[segs[j][2] + t, segs[j][1]], np.float32) for j in part]))
                y[~torch.isfinite(y)] = float("nan")
                f0, fu = foot[:, t + 2].cpu(), foot[:, t + 3:t + 3 + H].cpu()
                n = [left(srcs[segs[j][0]].fl, srcs[segs[j][0]].xs, segs[j][2] + t, segs[j][1]) for j in part]
                ks = [[k for k in SL if k < q] if q >= SL[0] + 1 else [4, 9] for q in n]
                sc = {a: score(*(v.cpu() for v in out[t, a]), y, f0, fu, ks) for a in ARMS}
                for r, j in enumerate(part):
                    si, b, o, mp, _ = segs[j]
                    rows.append([si, b, o, t, mp, mp in HELD, n[r] >= SL[0] + 1] + [float(sc[a][0][r]) for a in ARMS] + [int(sc["belief"][1][r])] + [float(sc[a][2][r]) for a in ARMS] + [int(sc["belief"][3][r])])
    return np.array(rows, np.float64).reshape(-1, 15)


def interval(cl, X, f, B, seed):
    u, inv = np.unique(cl, return_inverse=True)
    S = np.zeros((len(u), X.shape[1]))
    np.add.at(S, inv, X)
    v = f(np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), B) @ S)
    return [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]


def report(R, B=2000, seed=0):
    out = {}
    rel = lambda a, b: lambda S: 1 - S[:, a] / np.maximum(S[:, b], 1e-9)
    dif = lambda a, b: lambda S: (S[:, b] - S[:, a]) / np.maximum(S[:, 7], 1)
    for name, sel in (("held", R[:, 5] == 1), ("train", R[:, 5] == 0)):
        for split, sp in (("all", np.ones(len(R), bool)), ("xp", R[:, 6] == 1)):
            curve = []
            for t in TS:
                X = R[sel & sp & (R[:, 3] == t)]
                if not len(X) or X[:, 10].sum() == 0:
                    continue
                S = X[:, 7:].sum(0)
                body, seg = X[:, 0] * 1000 + X[:, 1], X[:, 0] * 1e9 + X[:, 1] * 1e7 + X[:, 2]
                c = {"T": t, "anchors": len(X), "labelled": int(S[3]), "nll_n": int(S[7]), "bodies": len(np.unique(body)), "segments": len(np.unique(seg)), "maps": len(np.unique(X[:, 4])),
                     "err": {a: round(S[i] / S[3], 3) for i, a in enumerate(ARMS)}, "nll": {a: round(S[4 + i] / max(S[7], 1), 4) for i, a in enumerate(ARMS)}}
                for key, f, est in (("gap_twin", rel(0, 1), 1 - S[0] / S[1]), ("gap_shuffled", rel(0, 2), 1 - S[0] / S[2]),
                                    ("dnll_twin", dif(4, 5), (S[5] - S[4]) / max(S[7], 1)), ("dnll_shuffled", dif(4, 6), (S[6] - S[4]) / max(S[7], 1))):
                    c[key] = {"est": round(float(est), 4), "ci95_body": interval(body, X[:, 7:], f, B, seed), "ci95_segment": interval(seg, X[:, 7:], f, B, seed)}
                curve.append(c)
            out[f"{name}/{split}"] = curve
    return out


def prepare(srcs, seed=0):
    segs = []
    for si, s in enumerate(srcs):
        s.fl, s.xs = flags(s), {}
        if s.map is None:
            continue
        fr, fb, _ = s.forced
        s.xs = {int(b): np.sort(fr[fb == b]) for b in np.unique(fb)}
        segs += [(si, *g) for g in onsets(s)]
    rng, mp, ln = np.random.default_rng(seed), np.array([g[3] for g in segs]), np.array([g[4] for g in segs])
    pick = [rng.choice(c) if len(c := np.flatnonzero((mp != g[3]) & (ln >= g[4]))) else -1 for g in segs]
    info = {"stores": {str(s.root): {"rows": s.R, "mapped": s.map is not None, "plan": s.fl is not None} for s in srcs}, "onsets": len(pick), "no_donor": int(sum(p < 0 for p in pick))}
    segs, donors = [g for g, p in zip(segs, pick) if p >= 0], [segs[p][:3] for p in pick if p >= 0]
    return segs, donors, info | {"held_onsets": int(sum(g[3] in HELD for g in segs)), "train_onsets": int(sum(g[3] not in HELD for g in segs))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="comma-separated belief checkpoints")
    ap.add_argument("--twin", required=True, help="comma-separated no-belief twins (--twin 1 lineages), paired with --model in order; one twin pairs with every model")
    ap.add_argument("--runs", default=None, help="comma-separated run dirs; default every store with a maps.bin")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="/home/yezus/agent/runs/s3/remap/adapt.json")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0, dev = time.time(), torch.device(a.device)
    roots = [Path(r) / "store" for r in a.runs.split(",")] if a.runs else [s for s in stores() if (s.parent / "maps.bin").exists()]
    srcs = [Source(r) for r in roots]
    segs, donors, info = prepare(srcs, a.seed)
    print(json.dumps(info), flush=True)
    models, twins = a.model.split(","), a.twin.split(",")
    evals = []
    for mpath, tpath in zip(models, twins * len(models) if len(twins) == 1 else twins):
        m, tw = CRL.load(mpath, dev), CRL.load(tpath, dev)
        if not m.belief or tw.belief:
            raise ValueError(f"{mpath} must have a belief and {tpath} must not")
        R = evaluate(m, tw, srcs, segs, donors, dev, a.batch)
        rep = report(R, a.boot, a.seed)
        evals.append({"model": mpath, "twin": tpath, "anchors": len(R), "xp_anchors": int(R[:, 6].sum()), "curves": rep})
        for k, curve in rep.items():
            for c in curve:
                print(f"{Path(mpath).stem} {k:9s} T {c['T']:3d} n {c['labelled']:5d} b {c['bodies']} seg {c['segments']:4d} err bel/twin/shuf {c['err']['belief']:6.2f} {c['err']['twin']:6.2f} {c['err']['shuffled']:6.2f}"
                      f" gap_twin {c['gap_twin']['est']:+.3f} {c['gap_twin']['ci95_body']} gap_shuf {c['gap_shuffled']['est']:+.3f} {c['gap_shuffled']['ci95_body']}"
                      f" nll {c['nll']['belief']:.3f} {c['nll']['twin']:.3f} {c['nll']['shuffled']:.3f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(info | {"evals": evals, "seconds": round(time.time() - t0, 1)}, open(a.out, "w"), indent=1)
    print("wrote", a.out, "seconds", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
