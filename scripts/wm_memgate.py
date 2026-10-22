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

from couch.adapter.remap import HELD
from couch.agent.crl import Source
from couch.agent.motor import H
from couch.agent.wm import CTX, L, WM, device, fetch, prep, stack

RUNS = Path("/home/yezus/agent/runs")
SETS = {"lantern2": RUNS / "s4/lantern2/probe/store", "x2M": RUNS / "s3/x2M/store"}
BL, EDGES, LAMS = 10, (10, 30, 80, 145), (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)


def steps(out, name):
    return {int(re.search(r"_s(\d+)\.pt$", p)[1]): p for p in glob.glob(f"{out}/{name}_s*.pt")}


def pick(out, names, dirs=None):
    st = [steps(d, n) for d, n in zip(dirs or [out] * len(names), names)]
    common = set.intersection(*[set(s) for s in st]) if all(st) else set()
    if common and all(max(s) - max(common) <= 2000 for s in st):
        S = max(common)
        return {n: s[S] for n, s in zip(names, st)}, S
    return {n: s[max(s)] for n, s in zip(names, st) if s}, None


def window_ok(s, b, t):
    w0 = t - CTX + 1
    return w0 >= 1 and w0 + L <= s.R and s.cont[w0 - 1, b] == s.cont[w0 + L - 1, b]


def chomp(s):
    e = np.asarray(s.ent[:s.R])
    on = (e["id"] > 0) & (e["vis"] > 0)

    def xy(m):
        c = m.sum(-1)
        x = np.where(m, e["x"].astype(np.float32), 0).sum(-1) / np.maximum(c, 1)
        y = np.where(m, e["y"].astype(np.float32), 0).sum(-1) / np.maximum(c, 1)
        return np.where(c > 0, x, np.nan), np.where(c > 0, y, np.nan)

    ax, ay = xy(on & (e["cls"] == 1))
    cx, cy = xy(on & (e["id"] == 2) & (e["cls"] == 2))
    return np.stack([np.hypot(cx - ax, cy - ay), cx, cy, ax, ay], -1)


def lantern_windows(s, d, cap, seed):
    rng, out = np.random.default_rng(seed), []
    for split, bodies in (("test", [b for b in range(s.n) if b % 6 == 5]), ("train", [b for b in range(s.n) if b % 6 != 5])):
        cand = [(b, t) for b in bodies for t in range(CTX, s.R - CTX - 1) if np.isfinite(d[t, b, 0]) and window_ok(s, b, t)]
        sel = rng.choice(len(cand), min(cap, len(cand)), replace=False)
        out += [(split, *cand[i]) for i in np.sort(sel)]
    return out


def onsets(s):
    out = []
    for b in range(s.n):
        m, ms, c = s.map[:, b], s.mseg[:, b], s.cont[:, b]
        ends = np.r_[np.flatnonzero(np.diff(ms) != 0) + 1, s.R]
        for o in np.flatnonzero(np.diff(m) != 0) + 1:
            if o >= 2 and m[o] >= 0 and m[o - 1] >= 0 and c[o - 2] == c[o]:
                P = min(80, int(ends[np.searchsorted(ends, o, "right")]) - o - H)
                if P > 0:
                    out.append((b, int(o), int(m[o]), P + H))
    return out


def x2m_windows(s, cap, seed):
    rng, out = np.random.default_rng(seed), []
    for b, o, m, span in onsets(s):
        for dd in (20, 25, 30, 35, 40):
            t = o + dd
            if m not in HELD and dd + 10 < span and window_ok(s, b, t) and (s.map[o:t + 1, b] == m).all():
                out.append(("test" if b % 6 == 5 else "train", b, t, o, m))
    keep = []
    for sp in ("train", "test"):
        ix = [i for i, r in enumerate(out) if r[0] == sp]
        keep += list(rng.choice(ix, min(cap, len(ix)), replace=False)) if ix else []
    return [out[i] for i in sorted(keep)]


def arms(models):
    return ("wm", "wm.blind10", "t0" if "t0" in models else "m2")


def ctl(feats):
    c = "t0" if "t0" in feats else "m2"
    return (("wm", c), ("wm.blind10", c))


def state(m, x, mem):
    old = m.mem
    m.mem = mem or old
    try:
        return m.state(x)[0][:, 0]
    finally:
        m.mem = old


@torch.no_grad()
def extract(models, s, wins, dev, B=2):
    f, put = {}, lambda k, v: f.setdefault(k, []).append(v)
    for i in range(0, len(wins), B):
        part = wins[i:i + B]
        bt = device(stack([fetch(s, int(w[1]), int(w[2]) - CTX + 1, np.array([CTX - 1])) for w in part]), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for arm in arms(models):
                x = bt | {"m": torch.full((len(part),), BL, dtype=torch.int64, device=dev)} if arm.endswith(".blind10") else bt
                put(arm, state(models["wm" if arm == "m2" else arm.split(".")[0]], x, 2 if arm == "m2" else 0).flatten(1).float().cpu().half().numpy())
        put("ent0", bt["ent"][:, CTX - 1].flatten(1).float().cpu().numpy())
        put("pad", bt["pad"][:, :CTX].cpu().numpy())
        put("foot", bt["foot"][:, :CTX].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in f.items()}


def lantern_labels(d, b, t):
    dd = d[..., 0]
    ap = np.zeros_like(dd, bool)
    ap[:-5] = np.isfinite(dd[5:]) & np.isfinite(dd[:-5]) & (np.nan_to_num(dd[5:] - dd[:-5]) < -10)
    prev = np.zeros_like(ap)
    for k in range(1, 6):
        prev[k:] |= ap[:-k]
    on = ap & ~prev
    on[:5] = False
    n = len(b)
    rad, rok, since, hist = np.zeros(n, np.int64), np.zeros(n, bool), np.zeros(n, np.int64), np.zeros((n, 450), np.float32)
    for i, (bb, tt) in enumerate(zip(b, t)):
        x = dd[tt + 10, bb] - dd[tt, bb]
        rok[i], rad[i] = np.isfinite(x) and abs(x) >= 3, x < 0
        past = np.flatnonzero(on[tt - 145:tt - 4, bb])
        since[i] = np.searchsorted(EDGES, 145 - past[-1] if len(past) else 999, "right")
        h = d[tt - 149:tt + 1, bb, :3]
        hist[i] = np.nan_to_num(np.concatenate([h[:, 0] / 100, np.isfinite(h[:, 0]).astype(np.float32), np.nan_to_num(h[:, 1]) / 160 - 1]))
    return rad, rok, since, hist


def control(pad, foot, t, onset):
    ctl = []
    for i in range(len(t)):
        w0 = t[i] - CTX + 1
        rows = np.arange(onset[i], t[i] - 3)
        st = pad[i, rows - w0 + 1, 0]
        si, sj = st % 5 - 2.0, st // 5 - 2.0
        btn = pad[i, rows - w0 + 1, 1:4].astype(np.float32)
        v = []
        for lag in (1, 2, 3, 4):
            fa, fb = foot[i, rows - w0 + lag], foot[i, rows - w0 + lag - 1]
            dxy = np.nan_to_num(fa[:, :2] - fb[:, :2])
            v += [(si * dxy[:, 0]).sum(), (si * dxy[:, 1]).sum(), (sj * dxy[:, 0]).sum(), (sj * dxy[:, 1]).sum()]
            v += list((btn[:, :, None] * np.c_[dxy[:, 1:2], np.nan_to_num(fa[:, 2:5])][:, None]).sum(0).ravel())
        v = np.array(v, np.float32)
        ctl.append(v / (np.abs(v[:4]).sum() + 1))
    return np.array(ctl)


def train(X, y, C, lam, it=200):
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    W = torch.zeros(X.shape[1] + 1, C, requires_grad=True)
    opt = torch.optim.LBFGS([W], max_iter=it, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lo = torch.nn.functional.cross_entropy(X @ W[:-1] + W[-1], y) + lam * (W[:-1] ** 2).sum() / 2 / 100
        lo.backward()
        return lo

    opt.step(closure)
    return W.detach().numpy()


def auc(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, bool)
    P, N = y.sum(), (~y).sum()
    if not P or not N:
        return float("nan")
    u, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((rk[y].sum() - P * (P + 1) / 2) / (P * N))


def score(logit, y, C):
    return auc(logit[:, 1] - logit[:, 0], y == 1) if C == 2 else float((logit.argmax(1) == y).mean())


def boot(units, f, B=1000, seed=0):
    rng, us = np.random.default_rng(seed), sorted(set(units.tolist()))
    groups = [np.flatnonzero(units == u) for u in us]
    v = [f(np.concatenate([groups[i] for i in rng.integers(0, len(us), len(us))])) for _ in range(B)]
    v = [x for x in v if np.isfinite(x)]
    return [round(float(q), 3) for q in np.percentile(v, [5, 95])] if v else None


def fit(Xtr, ytr, Xva, yva, C):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
    best = None
    for lam in LAMS:
        W = train((Xtr - mu) / sd, ytr, C, lam)
        sc = score((Xva - mu) / sd @ W[:-1] + W[-1], yva, C)
        if best is None or sc > best[0]:
            best = (sc, lam)
    return mu, sd, best[1]


def probe(feats, y, ok, split, b, C, vb=lambda b: b % 6 == 4):
    tr, te = ok & (split == "train"), ok & (split == "test")
    va, fi = tr & vb(b), tr & ~vb(b)
    yy, bb, lg, lams = y[te], b[te], {}, {}
    for name, X in feats.items():
        mu, sd, lams[name] = fit(X[fi], y[fi], X[va], y[va], C)
        W = train((X[tr] - mu) / sd, y[tr], C, lams[name])
        lg[name] = (X[te] - mu) / sd @ W[:-1] + W[-1]
    sc = lambda n: lambda s: score(lg[n][s], yy[s], C)
    al = np.arange(len(yy))
    res = {"n": int(te.sum()), "n_train": int(tr.sum()), "bodies": len(set(bb.tolist())), "chance": round(float(np.bincount(yy, minlength=C).max() / len(yy)), 3) if C > 2 else 0.5}
    for n in lg:
        res[n] = {"est": round(sc(n)(al), 3), "ci90": boot(bb, sc(n)), "lam": lams[n]}
    for a, c in ctl(feats):
        d = lambda s, a=a, c=c: sc(a)(s) - sc(c)(s)
        res[f"{a}-{c}"] = {"est": round(d(al), 3), "ci90": boot(bb, d)}
    return res


def ci(r, sign=""):
    c = r["ci90"]
    return f"{r['est']:{sign}.3f} " + ("[n/a]" if c is None else f"[{c[0]:{sign}.3f}, {c[1]:{sign}.3f}]")


TARGETS = (("lantern2.since", "lantern2 since-onset bucket (5 cls), acc"), ("lantern2.radial10", "lantern2 radial sign 10 ticks, AUC"), ("x2M.stick", "x2M stick class (8 cls), acc"))


def table(res):
    c = res.get("control", "t0")
    how = "control m2 = the same checkpoint with its context cut to 2 frames" if c == "m2" else ("step-matched" if res["matched"] else "NOT step-matched")
    head = f"\n## G5 memory{' ' + res['tag'].upper() if res['tag'] else ''} (hour {res['hour']}, steps {res['steps']}, {how}) {res['stamp']}, {res['seconds']} s\n"
    rows = [f"| target (test bodies b%6==5) | n test / train | bodies | chance | wm | wm.blind10 | {c} | wm-{c} | wm.blind10-{c} | input oracles |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, title in TARGETS:
        r = res.get(k)
        if r:
            orc = "; ".join(f"{n[6:]} {ci(v)}" for n, v in r.items() if n.startswith("input."))
            rows.append(f"| {title} | {r['n']} / {r['n_train']} | {r['bodies']} | {r['chance']:.3f} | {ci(r['wm'])} | {ci(r['wm.blind10'])} | {ci(r[c])} | {ci(r[f'wm-{c}'], '+')} | {ci(r[f'wm.blind10-{c}'], '+')} | {orc} |")
    return head + "\n".join(rows) + "\nState = all last-layer tokens at CTX-1 (18, or 19 with the recurrent summary); wm.blind10 = the last 10 context frames blinded (grid, foot, entities, events; pads kept); L2-logistic probes, lambda chosen on train bodies b%6==4; CI90 body bootstrap.\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/yezus/agent/runs/s4/wm")
    ap.add_argument("--dev", default="cuda:2")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--hour", type=float, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control", default="m2", choices=("m2", "t0"), help="m2: the same wm checkpoint with its context cut to 2 frames; t0: the latest t0_s*.pt of --ref (else of --out)")
    ap.add_argument("--ref", default="", help="dir holding the t0 checkpoints for --control t0")
    ap.add_argument("--md", default="", help="markdown log to append the table to (default OUT/GATES.md)")
    a = ap.parse_args()
    dev, out, t0 = torch.device(a.dev), Path(a.out), time.time()
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    torch.set_num_threads(16)
    names = ["wm"] + (["t0"] if a.control == "t0" else [])
    paths, S = pick(out, names, [out, Path(a.ref or out)][:len(names)])
    assert set(paths) == set(names), f"missing checkpoints: {set(names) - set(paths)} in {out} {a.ref}"
    models = {}
    for n, p in paths.items():
        torch.manual_seed(0)
        models[n] = WM.load(p, dev)
    res = {"stamp": time.strftime("%Y-%m-%d %H:%M"), "hour": a.hour, "tag": a.tag, "paths": paths, "steps": {n: m.step for n, m in models.items()}, "matched": S is not None or a.control == "m2", "control": a.control, "n_per_set": a.n, "blind": BL, "sec": {}}
    for name, root in SETS.items():
        t1 = time.time()
        s = prep(Source(root))
        d = chomp(s) if name == "lantern2" else None
        wins = lantern_windows(s, d, a.n // 2, a.seed) if d is not None else x2m_windows(s, a.n // 2, a.seed)
        z = extract(models, s, wins, dev, a.B)
        res["sec"][f"extract.{name}"] = round(time.time() - t1, 1)
        t1 = time.time()
        split, b, t = np.array([w[0] for w in wins]), np.array([w[1] for w in wins]), np.array([w[2] for w in wins])
        feats = {k: z[k].astype(np.float32) for k in arms(models)}
        if d is not None:
            rad, rok, since, hist = lantern_labels(d, b, t)
            orc = {"input.track_hist15s": hist, "input.track_now": np.c_[hist[:, 149], hist[:, 299], hist[:, 449], z["ent0"] / 100]}
            res["lantern2.since"] = probe(feats | orc, since, np.ones(len(b), bool), split, b, 5)
            res["lantern2.radial10"] = probe(feats | orc, rad, rok, split, b, 2)
        else:
            mp = np.array([w[4] for w in wins])
            orc = {"input.pad_x_foot_since_onset": control(z["pad"], z["foot"], t, np.array([w[3] for w in wins]))}
            res["x2M.stick"] = probe(feats | orc, mp // 6, np.ones(len(b), bool), split, b, 8)
        res["sec"][f"probe.{name}"] = round(time.time() - t1, 1)
    res["seconds"] = round(time.time() - t0, 1)
    (out / "gates").mkdir(exist_ok=True)
    json.dump(res, open(out / "gates" / f"mem_{time.strftime('%m%d_%H%M')}{'_' + a.tag if a.tag else ''}.json", "w"), indent=1, default=str)
    with open(a.md or out / "GATES.md", "a") as fh:
        fh.write(table(res))
    print(table(res), flush=True)


if __name__ == "__main__":
    main()
