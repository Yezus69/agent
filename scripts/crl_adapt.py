import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.adapter.remap import TRAIN, apply, chosen
from couch.agent.crl import CRL, HELD, Source, stores
from couch.agent.motor import H, Store
from couch.agent.scorer import FORCED, ROW, XP

BANDS = ((0, 3), (3, 10), (10, 20), (20, 40), (40, 80))
BASE, LATE = (0, 3), (20, 40)
SL = list(Store.SLOTS)
ARMS = ("belief", "twin", "shuffled", "swapped", "equiv")
SPLITS = ("all", "xp")
GROUPS = {"held": ("held",), "ref": ("ref",), "all": ("held", "ref", "train")}
OUT = Path("/home/yezus/agent/runs/s3/remap/adapt")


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


def group(b, m):
    return "held" if m in HELD else "ref" if b % 6 == 5 else "train"


def onsets(s):
    out, tick = [], np.asarray(s.view("tick", np.int64)[:s.R, 0])
    for b in range(s.n):
        m, ms, c = s.map[:, b], s.mseg[:, b], s.cont[:, b]
        ends = np.r_[np.flatnonzero(np.diff(ms) != 0) + 1, s.R]
        for o in np.flatnonzero(np.diff(m) != 0) + 1:
            if o < 2 or m[o] < 0 or m[o - 1] < 0 or c[o - 2] != c[o]:
                continue
            P = min(BANDS[-1][1], int(ends[np.searchsorted(ends, o, "right")]) - o - H)
            if P > 0:
                out.append((int(b), int(o), int(m[o]), P + H + 2, group(b, m[o]), int(tick[o - 2])))
    return out


def prepare(srcs, groups=GROUPS["all"], after=None, seed=0):
    pool = []
    for si, s in enumerate(srcs):
        s.fl, s.xs = flags(s), {}
        if s.map is None:
            continue
        fr, fb, _ = s.forced
        s.xs = {int(b): np.sort(fr[fb == b]) for b in np.unique(fb)}
        pool += [(si, *g) for g in onsets(s)]
    rng = np.random.default_rng(seed)
    key = np.array([g[0] * 10000 + g[1] for g in pool])
    gr, ln = np.array([g[5] for g in pool]), np.array([g[4] for g in pool])
    near = np.array([[srcs[g[0]].map[g[2] + d, g[1]] for d in (-2, -1, 0)] for g in pool]).reshape(-1, 3)
    take = [i for i, g in enumerate(pool) if g[5] in groups and (after is None or g[6] >= after)]
    swap = lambda g: int(np.random.default_rng([seed, srcs[g[0]].sid, g[1], g[2]]).choice([k for k in (HELD if g[3] in HELD else TRAIN) if k != g[3]]))
    pick = [rng.choice(c) if len(c := np.flatnonzero((gr == pool[i][5]) & (key != key[i]) & (ln >= pool[i][4]) & (near != pool[i][3]).all(1))) else -1 for i in take]
    info = {"stores": {str(s.root): {"rows": s.R, "mapped": s.map is not None, "plan": s.fl is not None} for s in srcs}, "groups": list(groups), "after": after,
            "onsets": {g: sum(pool[i][5] == g for i in take) for g in groups}, "no_donor": {g: sum(bool(p < 0) and pool[i][5] == g for i, p in zip(take, pick)) for g in groups}}
    return [(*pool[i], swap(pool[i])) for i, p in zip(take, pick) if p >= 0], [pool[p][:3] for p in pick if p >= 0], info


def window(s, b, o, L):
    r = slice(o - 2, o - 2 + L)
    y = np.asarray(s.y[r, b], np.float32)
    y[~np.isfinite(y)] = np.nan
    return s.frames(b, o - 2, L, np.empty((L, 15, 20, 64), np.int8)), s.foot[r, b].astype(np.float32), s.pad[r, b].astype(np.int64), s.flag[r, b].astype(np.int64), y


def swapped(s, b, o, L, m2):
    c, mp = s.pad[o - 2:o - 2 + L, b].astype(np.int64), s.map[o - 2:o - 2 + L, b]
    ok, mp, k = (mp >= 0)[:, None], np.maximum(mp, 0), np.full(L, m2)
    return np.where(ok, chosen(apply(c, mp), k), c), np.where(ok, chosen(apply(c, k), mp), c)


def history(net, tok, foot, pad, flag):
    e, bel = net.context(tok, foot, pad, flag)
    return e, torch.cat([torch.zeros_like(bel[:, :1]), bel[:, :-1]], 1) if net.belief else None


@torch.no_grad()
def arms(m, tw, tok, foot, pad, flag, donor, swap, eq, P):
    x = [v[:, :P + 2] for v in (tok, foot, pad, flag)]
    e, b = history(m, *x)
    z, alt = m.start(e, b), lambda d: m.start(e, history(m, x[0], x[1], d[:, :P + 2], x[3])[1])
    et, bt = history(tw, *x)
    fut, out = lambda f: f.unfold(1, H, 1)[:, 2:P + 2].transpose(-1, -2), {}
    for arm, net, s0, f in (("belief", m, z, pad), ("shuffled", m, alt(donor), pad), ("swapped", m, alt(swap), pad), ("equiv", m, z, eq), ("twin", tw, tw.start(et, bt), pad)):
        f = fut(f)
        h = net.roll(s0.flatten(0, 1), f.flatten(0, 1)).view(*f.shape[:3], -1)
        out[arm] = (net.dyn.out(h).float(), net.ev(h)[..., :3].float())
    return out


def score(o, ev, y, foot, pad, q, *refs):
    P = o.shape[1]
    f0, fu, y = foot[:, 2:P + 2], foot.unfold(1, H, 1)[:, 3:P + 3].transpose(-1, -2), y[:, 2:P + 2]
    k = torch.arange(H)
    km = torch.isin(k, torch.tensor(SL)) & ((k < q[..., None]) | (q[..., None] <= SL[0]))
    vis = f0[..., 2] > 0.5
    me = torch.isfinite(y[..., 0]) & vis[..., None] & km[..., SL]
    err = (o[..., SL, :2] - torch.nan_to_num(y)).norm(dim=-1)
    press = (pad[:, 2:].unfold(1, 10, 1)[:, :P, 1:4] > 0).flatten(-2).any(-1)
    ms = torch.isfinite(fu[..., 3]) & (fu[..., 2] > 0.5) & vis[..., None] & km & press[..., None]
    fu = torch.nan_to_num(fu)
    t3 = torch.stack([fu[..., 3], fu[..., 4], (1 - fu[..., 3] - fu[..., 4]).clamp_min(0)], -1).clamp_min(0)
    nll = -(t3 / t3.sum(-1, keepdim=True).clamp_min(1e-6) * ev.log_softmax(-1)).sum(-1)
    return torch.stack([(err * me).sum(-1), me.sum(-1), (nll * ms).sum(-1), ms.sum(-1)] + [((o - r)[..., SL, :2].norm(dim=-1) * me).sum(-1) for r in refs], -1).double()


def evaluate(m, tw, srcs, segs, donors, dev, batch=8):
    Z = np.zeros((len(segs), len(SPLITS), len(BANDS), 2 * len(ARMS) + 4))
    for L in sorted({g[4] for g in segs}):
        idx, P = [j for j, g in enumerate(segs) if g[4] == L], L - H - 2
        for i in range(0, len(idx), batch):
            part = idx[i:i + batch]
            tok, foot, pad, flag, y = (torch.from_numpy(np.stack(v)) for v in zip(*[window(srcs[segs[j][0]], *segs[j][1:3], L) for j in part]))
            donor = torch.from_numpy(np.stack([srcs[donors[j][0]].pad[donors[j][2] - 2:donors[j][2] - 2 + L, donors[j][1]].astype(np.int64) for j in part]))
            swap, eq = (torch.from_numpy(np.stack(v)) for v in zip(*[swapped(srcs[segs[j][0]], *segs[j][1:3], L, segs[j][7]) for j in part]))
            out = arms(m, tw, *(v.to(dev) for v in (tok, foot, pad, flag, donor, swap, eq)), P)
            q = torch.tensor([[left(srcs[segs[j][0]].fl, srcs[segs[j][0]].xs, segs[j][2] + t, segs[j][1]) for t in range(P)] for j in part])
            sc = {a: score(*(v.cpu() for v in out[a]), y, foot, pad, q) for a in ARMS}
            d = score(*(v.cpu() for v in out["swapped"]), y, foot, pad, q, out["equiv"][0].cpu(), out["belief"][0].cpu())
            X = torch.stack([sc[a][..., 0] for a in ARMS] + [sc["belief"][..., 1]] + [sc[a][..., 2] for a in ARMS] + [sc["belief"][..., 3], d[..., 4], d[..., 5]], -1)
            for si, sp in enumerate((torch.ones_like(q, dtype=torch.bool), q > SL[0])):
                for j, (lo, hi) in enumerate(BANDS):
                    Z[part, si, j] = (X * sp[..., None])[:, lo:hi].sum(1).numpy()
    return Z


def draws(keys, B, rng, two):
    u, inv = np.unique(keys, return_inverse=True)
    if not two:
        return rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), B).astype(np.float64)
    c, W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), B), np.zeros((B, len(keys)))
    for i in range(len(u)):
        k = np.flatnonzero(inv == i)
        W[:, k] = rng.multinomial(c[:, i] * len(k), np.full(len(k), 1 / len(k)))
    return W


def means(W, Z):
    A, out = len(ARMS), []
    for a, n in ((slice(0, A), A), (slice(A + 1, 2 * A + 1), 2 * A + 1), (slice(2 * A + 2, 2 * A + 4), A)):
        has = Z[..., n] > 0
        x = np.where(has[..., None], Z[..., a] / np.maximum(Z[..., n], 1)[..., None], 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((W @ x.reshape(len(Z), -1)).reshape(len(W), *x.shape[1:]) / (W @ has)[..., None])
    return out


def contrasts(E):
    with np.errstate(invalid="ignore", divide="ignore"):
        return {(c, kind): v for i, c in enumerate(ARMS[1:], 1) for kind, v in (("rel", 1 - E[..., 0] / E[..., i]), ("diff", E[..., i] - E[..., 0]))}


def ratio(D):
    with np.errstate(invalid="ignore", divide="ignore"):
        return D[..., 0] / D[..., 1]


def ci(v):
    return [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])] if np.isfinite(v).any() else None


def report(Z, segs, B=10000, seed=0):
    rng, out, A = np.random.default_rng(seed), {}, len(ARMS)
    gr, body = np.array([g[5] for g in segs]), np.array([g[0] * 10000 + g[1] for g in segs])
    j0, j1 = BANDS.index(BASE), BANDS.index(LATE)
    for g in [g for g in GROUPS["all"] if (gr == g).any()]:
        sel = gr == g
        Ws = {"body": draws(body[sel], B, rng, True), "onset": draws(body[sel], B, rng, False)}
        for si, sp in enumerate(SPLITS):
            Zg = Z[sel, si]
            pt = means(np.ones((1, sel.sum())), Zg)
            est, pt = [contrasts(E) for E in pt[:2]], [E[0] for E in pt]
            mw = {k: means(W, Zg) for k, W in Ws.items()}
            bs, rb = {k: [contrasts(E) for E in v[:2]] for k, v in mw.items()}, {k: ratio(v[2]) for k, v in mw.items()}
            curve = []
            for j, band in enumerate(BANDS):
                has = Zg[:, j, A] > 0
                c = {"band": list(band), "onsets": int(has.sum()), "bodies": len(np.unique(body[sel][has])), "slots": int(Zg[:, j, A].sum()), "nll_slots": int(Zg[:, j, 2 * A + 1].sum()),
                     "err": {a: round(float(pt[0][j, i]), 3) for i, a in enumerate(ARMS)}, "nll": {a: round(float(pt[1][j, i]), 4) for i, a in enumerate(ARMS)}}
                for q, qi in (("err", 0), ("nll", 1)):
                    c[q + "_vs"] = {f"{arm}_{kind}": {"est": round(float(est[qi][arm, kind][0, j]), 4), **{f"ci_{k}": ci(v[qi][arm, kind][:, j]) for k, v in bs.items()}} for arm, kind in est[qi]}
                c["R"] = {"d_eq": round(float(pt[2][j, 0]), 3), "d_base": round(float(pt[2][j, 1]), 3), "est": round(float(ratio(pt[2])[j]), 4), **{f"ci_{k}": ci(v[:, j]) for k, v in rb.items()}}
                curve.append(c)
            change = {f"{arm}_{kind}": {"est": round(float(est[0][arm, kind][0, j1] - est[0][arm, kind][0, j0]), 4), **{f"ci_{k}": ci(v[0][arm, kind][:, j1] - v[0][arm, kind][:, j0]) for k, v in bs.items()}}
                      for arm, kind in est[0]}
            out[f"{g}/{sp}"] = {"curve": curve, "change": {"late": list(LATE), "base": list(BASE)} | change}
    return out


def step(path):
    m = re.search(r"_s(\d+)\.pt$", str(path))
    return int(m[1]) if m else int(torch.load(path, map_location="cpu").get("step", -1))


def matched(twin, paths):
    n, got = step(twin), [(step(p), str(p)) for p in paths]
    got = [g for g in got if g[0] <= n]
    return max(got)[1] if got else None


def table(name, rep):
    lines = []
    for k, r in rep.items():
        lines.append(f"{name} {k}: band onsets bodies slots | err belief twin shuffled swapped | g_twin [body CI] | g_shuf [body CI] | g_swap [body CI] | equiv R [body CI]")
        for c in r["curve"]:
            v = c["err_vs"]
            lines.append(f"  [{c['band'][0]:2d},{c['band'][1]:2d}) {c['onsets']:4d} {c['bodies']:2d} {c['slots']:6d} | {c['err']['belief']:6.2f} {c['err']['twin']:6.2f} {c['err']['shuffled']:6.2f} {c['err']['swapped']:6.2f}"
                         f" | {v['twin_rel']['est']:+.3f} {v['twin_rel']['ci_body']} | {v['shuffled_rel']['est']:+.3f} {v['shuffled_rel']['ci_body']} | {v['swapped_rel']['est']:+.3f} {v['swapped_rel']['ci_body']}"
                         f" | {c['err']['equiv']:6.2f} {c['R']['est']:.3f} {c['R']['ci_body']}")
        ch = r["change"]
        lines.append(f"  change {ch['late']} - {ch['base']}: d_twin {ch['twin_diff']['est']:+.3f} px {ch['twin_diff']['ci_body']} g_twin {ch['twin_rel']['est']:+.4f} {ch['twin_rel']['ci_body']}"
                     f" | d_shuf {ch['shuffled_diff']['est']:+.3f} px {ch['shuffled_diff']['ci_body']} | d_swap {ch['swapped_diff']['est']:+.3f} px {ch['swapped_diff']['ci_body']} g_swap {ch['swapped_rel']['est']:+.4f} {ch['swapped_rel']['ci_body']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output: <outdir>/<name>.json")
    ap.add_argument("--model", default=None, help="comma-separated belief checkpoints")
    ap.add_argument("--match", default=None, help="glob of belief checkpoints: each twin gets the one with the largest step <= the twin's step")
    ap.add_argument("--twin", required=True, help="comma-separated twins, paired with --model in order; one twin pairs with every model; a twin with a belief runs with its own belief")
    ap.add_argument("--runs", default=None, help="comma-separated run dirs; default every store with a maps.bin")
    ap.add_argument("--bodies", default="held", choices=sorted(GROUPS), help="held: bodies under held-out maps; ref: held-out bodies under training maps; all: also the training bodies")
    ap.add_argument("--after", type=int, default=None, help="only onsets whose window starts at or after this drive tick")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=str(OUT))
    a = ap.parse_args()
    t0, dev = time.time(), torch.device(a.device)
    torch.set_num_threads(a.threads)
    roots = [Path(r) / "store" for r in a.runs.split(",")] if a.runs else [s for s in stores() if (s.parent / "maps.bin").exists()]
    srcs = [Source(r) for r in roots]
    segs, donors, info = prepare(srcs, GROUPS[a.bodies], a.after, a.seed)
    print(json.dumps(info), flush=True)
    twins = a.twin.split(",")
    if a.match:
        models = [matched(t, glob.glob(a.match)) for t in twins]
        if None in models:
            raise ValueError(f"no checkpoint in {a.match} at or below the step of {twins[models.index(None)]}")
    else:
        models = a.model.split(",")
        twins = twins * len(models) if len(twins) == 1 else twins
    evals = []
    for mpath, tpath in zip(models, twins):
        m, tw = CRL.load(mpath, dev), CRL.load(tpath, dev)
        if not m.belief:
            raise ValueError(f"{mpath} has no belief")
        Z = evaluate(m, tw, srcs, segs, donors, dev, a.batch)
        rep = report(Z, segs, a.boot, a.seed)
        ms, ts = step(mpath), step(tpath)
        evals.append({"model": mpath, "twin": tpath, "model_step": ms, "twin_step": ts, "step_ratio": round(ms / max(ts, 1), 4), "twin_belief": tw.belief, "curves": rep})
        print(table(Path(mpath).stem, rep), flush=True)
    out = Path(a.outdir) / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(info | {"bands": BANDS, "boot": a.boot, "evals": evals, "seconds": round(time.time() - t0, 1)}, open(out, "w"), indent=1)
    print("wrote", out, "seconds", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
