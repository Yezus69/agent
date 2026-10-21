import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.crl import CHAIN, CRL, GAMMA, PLACES, Source, goals
from couch.agent.motor import H
from couch.agent.trigger import auc

S3 = Path("/home/yezus/agent/runs/s3")
C, GAP, FAR, SOON, BLOCK = 150, 30, 600, 50, 3000
GROUPS = {"all": np.ones(PLACES, bool), "bridge_deck": np.arange(PLACES) == 0, "others": np.arange(PLACES) > 0}


def held(b):
    return b % 6 == 5


def rank(x):
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return (np.bincount(inv, r) / cnt)[inv]


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    a, b = rank(x), rank(y)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def realised(s, b, t):
    r, v, t = s.lrow[b], s.lval[b], np.asarray(t, np.int64)
    tau, known = np.full((len(t), PLACES), np.inf), np.zeros((len(t), PLACES))
    N = len(r)
    if not N or not len(t):
        return tau, known
    k = np.minimum(np.searchsorted(r, t, "right"), N - 1)
    blk = np.r_[0, np.cumsum(np.diff(r) > GAP)]
    end = r[np.r_[np.flatnonzero(np.diff(blk)), N - 1]][blk]
    ok = (r[k] > t) & (r[k] - t <= GAP)
    ce = np.where(ok, end[k], t)
    st = np.flatnonzero(s.stop[:, b] | np.r_[False, np.diff(s.seg[:, b]) != 0])
    ns = np.r_[st, np.iinfo(np.int64).max][np.searchsorted(st, t, "right")]
    for g in range(1, PLACES + 1):
        rg = r[v == g]
        ra = np.r_[rg.astype(float), np.inf][np.searchsorted(rg, t, "right")]
        hit = ok & (ra < ns) & (ra <= ce)
        tau[:, g - 1] = np.where(hit, ra - t, np.inf)
        known[:, g - 1] = np.where(hit, ra - t, np.where(ok & (ns <= ce + GAP), np.inf, ce - t))
    return tau, known


def current(s, b, t):
    r, v = s.lrow[b], s.lval[b]
    i = np.searchsorted(r, t, "right") - 1
    return np.where((i >= 0) & (t - r[np.maximum(i, 0)] <= GAP), v[np.maximum(i, 0)], -1)


def fits(s, b, t, after=0):
    t = np.asarray(t, np.int64)
    ok = (t - C - 1 >= 0) & (t + after < s.R)
    lo, hi = np.clip(t - C - 1, 0, s.R - 1), np.clip(t + after, 0, s.R - 1)
    ok &= (s.mseg[lo, b] == s.mseg[hi, b]) & (s.seg[lo, b] == s.seg[hi, b])
    return ok if s.bad is None else ok & ~s.bad[lo, b]


@torch.no_grad()
def embed(m, s, b, lo, hi, dev, blk=1024):
    out = []
    for a in range(lo, hi - 2, blk):
        z = min(a + blk + 2, hi)
        tok = torch.from_numpy(s.frames(b, a, z - a, np.empty((z - a, 15, 20, 64), np.int8)))[None].to(dev)
        foot = torch.from_numpy(np.asarray(s.foot[a:z, b], np.float32))[None].to(dev)
        pad, flag = (torch.from_numpy(np.asarray(x[a:z, b], np.int64))[None].to(dev) for x in (s.pad, s.flag))
        tok3, foot3, prev = m.inputs(tok, foot, pad, flag, torch.arange(z - a - 2, device=dev)[None])
        out.append(m.embed(tok3[0], prev[0].long(), foot3[0]).float())
    return torch.cat(out)


@torch.no_grad()
def states(m, s, b, T, dev, B=512):
    T = np.asarray(T, np.int64)
    o = np.argsort(T, kind="stable")
    Ts, out = T[o], torch.zeros(len(T), m.dyn.h0.out_features, device=dev)
    cut = np.r_[0, np.flatnonzero(np.diff(Ts) > C + 1) + 1, len(Ts)]
    for i0, i1 in zip(cut[:-1], cut[1:]):
        lo, hi = int(Ts[i0]) - C - 1, int(Ts[i1 - 1]) + 1
        E = embed(m, s, b, lo, hi, dev)
        P = torch.from_numpy(np.asarray(s.pad[lo + 2:hi, b], np.int64)).to(dev)
        for j in range(i0, i1, B):
            idx = torch.from_numpy(Ts[j:min(j + B, i1)] - lo - 2).to(dev)
            w = idx[:, None] + torch.arange(-(C - 1), 0, device=dev)[None]
            bel = m.track(E[w], P[w])[:, -1].float() if m.belief else torch.zeros(len(idx), m.hb, device=dev)
            out[o[j:min(j + B, i1)]] = m.start(E[idx], bel).float()
    return out


@torch.no_grad()
def values(m, x, G):
    N = len(x)
    return torch.sigmoid(m.progress(x[:, None].expand(-1, len(G), -1).reshape(N * len(G), -1), G[None].expand(N, -1, -1).reshape(N * len(G), -1)).float()).view(N, len(G))


def boot(units, f, n=500, seed=0):
    rng, u = np.random.default_rng(seed), np.unique(units)
    pick = [np.concatenate([np.flatnonzero(units == x) for x in rng.choice(u, len(u))]) for _ in range(n)]
    v = np.array([f(p) for p in pick], float)
    v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, [5, 95])] if len(v) else None


def r4(x):
    return round(float(x), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=str(S3))
    ap.add_argument("--place", default=str(S3 / "place"))
    ap.add_argument("--goals", default=None, help="checkpoint whose goal vectors to use when --ckpt has none (e.g. the untrained init as a control)")
    ap.add_argument("--chain", default=CHAIN)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--runs", default=None, help="comma-separated run names; default every <place>/<run>.npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    gd = ck.get("goals") or (torch.load(a.goals, map_location="cpu", weights_only=False).get("goals") if a.goals else None) or goals(a.chain, a.device)
    G = torch.tensor(list(gd.values())[:PLACES], dtype=torch.float32, device=dev)
    m = CRL.load(a.ckpt, dev)
    names = a.runs.split(",") if a.runs else sorted(p.stem for p in Path(a.place).glob("*.npz"))
    rng = np.random.default_rng(a.seed)
    A, Bc, info = [], [], {}
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        for ri, name in enumerate(names):
            s = Source(Path(a.root) / name / "store", place=a.place)
            hb = [b for b in range(s.n) if held(b) and len(s.lrow[b])]
            fr, fb, _ = s.forced
            info[name] = {"labels": int((s.lab >= 0).sum()), "held_labels": int(sum(len(s.lrow[b]) for b in hb)), "held_bodies": hb, "a_anchors": 0, "b_anchors": 0}
            for b in hb:
                ta = s.lrow[b][fits(s, b, s.lrow[b])]
                tb = np.unique(fr[(fb == b) & fits(s, b, fr, H)])
                tb = tb[s.inside[tb, b]]
                tau, kn = realised(s, b, tb)
                tb = tb[(kn > 0).any(1) | np.isfinite(tau).any(1)]
                if not len(ta) and not len(tb):
                    continue
                T = np.r_[ta, tb]
                s0 = states(m, s, b, T, dev)
                tau, kn = realised(s, b, ta)
                A.append({"unit": ri * 1000 + b, "t": ta, "pv": values(m, s0[:len(ta)], G).cpu().numpy(), "tau": tau, "known": kn, "cur": current(s, b, ta)})
                info[name]["a_anchors"] += len(ta)
                if len(tb):
                    tau, kn = realised(s, b, tb)
                    ch = torch.from_numpy(np.asarray(s.pad[tb[:, None] + np.arange(H), b], np.int64)).to(dev)
                    Bc.append({"unit": ri * 1000 + b, "t": tb, "s0": s0[len(ta):], "ch": ch, "tau": tau, "known": kn, "cur": current(s, b, tb)})
                    info[name]["b_anchors"] += len(tb)
        res = {"ckpt": a.ckpt, "step": ck.get("step"), "runs": info, "gamma": GAMMA, "held": "b % 6 == 5"}
        if A:
            pv = np.concatenate([x["pv"] for x in A])
            tau, kn, cur = np.concatenate([x["tau"] for x in A]), np.concatenate([x["known"] for x in A]), np.concatenate([x["cur"] for x in A])
            unit = np.concatenate([np.full(len(x["pv"]), x["unit"]) for x in A])
            blk = unit * 100000 + np.concatenate([x["t"] for x in A]) // BLOCK
            k = rng.integers(1, PLACES, len(pv))
            sh = pv[np.arange(len(pv))[:, None], (np.arange(PLACES)[None] + k[:, None]) % PLACES]
            val = np.where(np.isfinite(tau), GAMMA ** np.where(np.isfinite(tau), tau, 0), 0.0)
            near = np.isfinite(tau) & (tau <= 300)

            def sp(score, mask):
                return lambda p: spearman(score[p][mask[p]], val[p][mask[p]])

            def fa(cm):
                ok = (np.isfinite(tau) | (kn >= FAR)) & cm[None]
                away = ok & (cur[:, None] != np.arange(1, PLACES + 1)[None])
                ok30 = (near | (kn >= 300)) & cm[None]
                return {"pairs": int(ok.sum()), "anchors": int(len(pv)), "arrived": int(np.isfinite(tau)[ok].sum()), "arrived_by_goal": np.isfinite(tau).sum(0).tolist(),
                        "spearman": r4(spearman(pv[ok], val[ok])), "spearman_shuffled": r4(spearman(sh[ok], val[ok])),
                        "spearman_ci90": boot(unit, sp(pv, ok)), "spearman_shuffled_ci90": boot(unit, sp(sh, ok)), "gap_ci90": boot(unit, lambda p: sp(pv, ok)(p) - sp(sh, ok)(p)),
                        "spearman_ci90_blocks": boot(blk, sp(pv, ok)), "spearman_shuffled_ci90_blocks": boot(blk, sp(sh, ok)), "gap_ci90_blocks": boot(blk, lambda p: sp(pv, ok)(p) - sp(sh, ok)(p)),
                        "spearman_away": r4(spearman(pv[away], val[away])), "spearman_away_shuffled": r4(spearman(sh[away], val[away])),
                        "auc_arrive30s": r4(auc(pv[ok30], near[ok30])), "auc_arrive30s_shuffled": r4(auc(sh[ok30], near[ok30])),
                        "per_goal_spearman": [r4(spearman(pv[:, g][ok[:, g]], val[:, g][ok[:, g]])) for g in range(PLACES)],
                        "mean_pv": r4(pv[ok].mean()), "mean_val": r4(val[ok].mean()), "units": int(len(np.unique(unit))), "blocks": int(len(np.unique(blk)))}

            res["a"] = {k: fa(cm) for k, cm in GROUPS.items()}
        if Bc:
            perm = rng.permutation(sum(len(x["ch"]) for x in Bc))
            chs = torch.cat([x["ch"] for x in Bc])
            while (perm == np.arange(len(perm))).any() and len(perm) > 1:
                perm = rng.permutation(len(perm))
            other, at, pe, po, ps = chs[torch.from_numpy(perm).to(dev)], 0, [], [], []
            for x in Bc:
                n = len(x["ch"])
                for j in range(0, n, 512):
                    s0 = x["s0"][j:j + 512]
                    pe.append(values(m, m.roll(s0, x["ch"][j:j + 512])[:, -1].float(), G).cpu().numpy())
                    po.append(values(m, m.roll(s0, other[at + j:at + min(j + 512, n)])[:, -1].float(), G).cpu().numpy())
                    ps.append(values(m, s0, G).cpu().numpy())
                at += n
            pe, po, ps = np.concatenate(pe), np.concatenate(po), np.concatenate(ps)
            tau, kn, cur = np.concatenate([x["tau"] for x in Bc]), np.concatenate([x["known"] for x in Bc]), np.concatenate([x["cur"] for x in Bc])
            unit = np.concatenate([np.full(len(x["ch"]), x["unit"]) for x in Bc])
            blk = unit * 100000 + np.concatenate([x["t"] for x in Bc]) // BLOCK
            lab = np.isfinite(tau) & (tau <= SOON)
            A_ = lambda sc, mk: (lambda p: auc(sc[p][mk[p]], lab[p][mk[p]]))

            def fb(cm):
                ok = (lab | (kn >= SOON)) & cm[None]
                away = ok & (cur[:, None] != np.arange(1, PLACES + 1)[None])
                return {"anchors": int(len(pe)), "pairs": int(ok.sum()), "arrive5s": int(lab[ok].sum()), "arrive5s_away": int(lab[away].sum()),
                        "auc_exec": r4(auc(pe[ok], lab[ok])), "auc_other": r4(auc(po[ok], lab[ok])), "auc_state": r4(auc(ps[ok], lab[ok])),
                        "delta_ci90": boot(unit, lambda p: A_(pe, ok)(p) - A_(po, ok)(p)), "delta_ci90_blocks": boot(blk, lambda p: A_(pe, ok)(p) - A_(po, ok)(p)),
                        "auc_exec_away": r4(auc(pe[away], lab[away])), "auc_other_away": r4(auc(po[away], lab[away])), "auc_state_away": r4(auc(ps[away], lab[away])),
                        "delta_away_ci90": boot(unit, lambda p: A_(pe, away)(p) - A_(po, away)(p)), "delta_away_ci90_blocks": boot(blk, lambda p: A_(pe, away)(p) - A_(po, away)(p)),
                        "exec_gt_other_on_arrivals": r4((pe[lab & ok] > po[lab & ok]).mean()) if (lab & ok).any() else None,
                        "units": int(len(np.unique(unit))), "blocks": int(len(np.unique(blk)))}

            res["b"] = {k: fb(cm) for k, cm in GROUPS.items()}
    print(json.dumps(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
