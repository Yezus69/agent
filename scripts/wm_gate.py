import argparse
import glob
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from couch.adapter.remap import HELD, apply, chosen
from couch.agent.crl import Source
from couch.agent.motor import decode
from couch.agent.wm import CTX, KS, L, WM, device, fetch, prep, stack, stores

RUNS = Path("/home/yezus/agent/runs")
G1 = ("s4/lantern/probe", "s4/lantern2/probe", "s4/full/run")
G1K, G4K, G2K, G3K = (10, 20, 30), (50,), (10, 20), (5, 10)
spec = importlib.util.spec_from_file_location("crl_adapt", Path(__file__).resolve().parent / "crl_adapt.py")
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)


def steps(out, name):
    return {int(re.search(r"_s(\d+)\.pt$", p)[1]): p for p in glob.glob(f"{out}/{name}_s*.pt")}


def pick(out, names):
    st = [steps(out, n) for n in names]
    common = set.intersection(*[set(s) for s in st]) if all(st) else set()
    if common and all(max(s) - max(common) <= 2000 for s in st):
        S = max(common)
        return {n: s[S] for n, s in zip(names, st)}, S
    return {n: s[max(s)] for n, s in zip(names, st) if s}, None


def window_ok(s, b, t):
    w0 = t - CTX + 1
    return w0 >= 1 and w0 + L <= s.R and s.cont[w0 - 1, b] == s.cont[w0 + L - 1, b]


def auc(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, bool)
    P, N = y.sum(), (~y).sum()
    if not P or not N:
        return float("nan")
    u, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((rk[y].sum() - P * (P + 1) / 2) / (P * N))


def boot(units, f, B=1000, seed=0):
    rng, us = np.random.default_rng(seed), sorted(set(units))
    arr = np.array([us.index(u) for u in units])
    groups = [np.flatnonzero(arr == i) for i in range(len(us))]
    v = []
    for _ in range(B):
        sel = np.concatenate([groups[i] for i in rng.integers(0, len(us), len(us))])
        x = f(sel)
        if np.isfinite(x):
            v.append(x)
    return [round(float(q), 4) for q in np.percentile(v, [5, 95])] if v else None


@torch.no_grad()
def run(models, bt, dev, futpad=None):
    bt = device(bt, dev)
    out = {}
    for k, m in models.items():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if futpad is None:
                o = m(bt)
            else:
                b2 = dict(bt)
                b2["pad"] = torch.cat([bt["pad"][:, :CTX], futpad.to(dev)[:, CTX:]], 1)
                o = m(b2)
        out[k] = {q: v.float() for q, v in o.items()}
    return bt, out


def cells(ent, f):
    x, y = (np.arange(20) * 16 + 8)[None], (np.arange(15) * 16 + 8)[:, None]
    m = np.zeros((15, 20), bool)
    for e in ent:
        if e[0] > 0 and e[1] == 2 and e[10] > 0:
            m |= (np.abs(x - e[2]) <= e[4] / 2 + 8) & (np.abs(y - e[3]) <= e[5] / 2 + 8)
    return m.ravel() if f else m


def g1(models, dev, cap, seed, B=6):
    ks = G1K + G4K
    ki = [KS.index(k) for k in ks]
    rec = []
    for nm in G1:
        s = prep(Source(RUNS / nm / "store"))
        rng = np.random.default_rng([seed, s.sid])
        hb = [b for b in range(s.n) if b % 6 == 5]
        cand = []
        for _ in range(cap * 20):
            b, t = int(rng.choice(hb)), int(rng.integers(CTX, s.R - CTX - 1))
            if window_ok(s, b, t):
                cand.append((b, t))
            if len(cand) >= cap:
                break
        for i in range(0, len(cand), B):
            part = cand[i:i + B]
            rows = [fetch(s, b, t - CTX + 1, np.array([CTX - 1])) for b, t in part]
            bt, out = run(models, stack(rows), dev)
            x0 = decode(bt["tok"][:, -1]).flatten(1, 2)
            tg = decode(bt["tg"][:, 0]).flatten(2, 3)
            for j, (b, t) in enumerate(part):
                for q, (k, kk) in enumerate(zip(ks, ki)):
                    if not rows[j]["gm"][0, kk]:
                        continue
                    e0, ek = rows[j]["ent"][CTX - 1], rows[j]["ent"][CTX - 1 + k]
                    m = cells(e0, True) | cells(ek, True)
                    src = "ent"
                    if not m.any():
                        ch = (tg[j, kk] - x0[j]).abs().mean(-1).cpu().numpy()
                        m = ch >= np.quantile(ch, 0.9)
                        src = "top10"
                    mt = torch.from_numpy(m).to(dev)
                    xr = decode(bt["tok"][j, -1 - k]).flatten(0, 1)
                    pr = {n: o["grid"][j, 0, :, kk].mean(0) for n, o in out.items()} | {"nochange": x0[j], "cv": 2 * x0[j] - xr}
                    err = {n: float((p - tg[j, kk]).abs().mean(-1)[mt].mean()) for n, p in pr.items()}
                    rec.append({"run": nm, "b": b, "t": t, "k": k, "src": src, "n": int(m.sum())} | err)
        print("g1", nm, len(cand), flush=True)
    return rec


def g1report(rec, names, ks, seed):
    rs = [r for r in rec if r["k"] in ks]
    if not rs:
        return None
    units = [(r["run"], r["b"]) for r in rs]
    E = {n: np.array([r[n] for r in rs]) for n in names + ["nochange", "cv"]}
    rel = lambda a, c: (lambda sel: 1 - E[a][sel].mean() / E[c][sel].mean())
    out = {"n": len(rs), "bodies": len(set(units)), "ent_rows": sum(r["src"] == "ent" for r in rs), "err": {n: round(float(v.mean()), 4) for n, v in E.items()}}
    for c in [n for n in names if n != "wm"] + ["nochange", "cv"]:
        out[f"wm_vs_{c}"] = {"est": round(float(rel("wm", c)(np.arange(len(rs)))), 4), "ci90": boot(units, rel("wm", c), seed=seed)}
    return out


def g2(models, dev, cap, seed, B=6):
    ki = [KS.index(k) for k in G2K]
    rec, info = [], {}
    for root in stores():
        s = Source(root)
        if not s.sensed[1]:
            continue
        s = prep(s)
        fr, fb, _ = s.forced
        x = [(int(b), int(r)) for r, b in zip(fr, fb) if b % 6 == 5 and window_ok(s, int(b), int(r)) and (s.bad is None or not s.bad[r - CTX:r + 1, b].any())]
        x = sorted(set(x))
        rng = np.random.default_rng([seed, s.sid])
        if cap and len(x) > cap:
            x = [x[i] for i in np.sort(rng.choice(len(x), cap, replace=False))]
        if len(x) < 2:
            continue
        info[str(root)] = len(x)
        other = x[len(x) // 2:] + x[:len(x) // 2]
        for i in range(0, len(x), B):
            part, op = x[i:i + B], other[i:i + B]
            rows = [fetch(s, b, t - CTX + 1, np.array([CTX - 1])) for b, t in part]
            fpad = torch.from_numpy(np.stack([s.pad[t - CTX:t - CTX + L + 1, b].astype(np.int64) for b, t in op]))
            bt = stack(rows)
            _, oe = run(models, bt, dev)
            _, of = run(models, bt, dev, fpad)
            for j, (b, t) in enumerate(part):
                for q, kk in enumerate(ki):
                    r = {"run": str(root), "b": b, "t": t, "k": G2K[q], "y": float(rows[j]["y"][0, kk, 0])}
                    for n in models:
                        r[n] = [float(torch.sigmoid(oe[n]["out"][j, 0, :, kk, 0]).mean()), float(torch.sigmoid(of[n]["out"][j, 0, :, kk, 0]).mean())]
                    rec.append(r)
        print("g2", root, len(x), flush=True)
    return rec, info


def g2report(rec, names, k, seed):
    rs = [r for r in rec if r["k"] == k]
    if not rs:
        return None
    y = np.array([r["y"] for r in rs]) > 0.5
    units = [(r["run"], r["b"]) for r in rs]
    P = {n: np.array([r[n] for r in rs]) for n in names}
    pair = lambda n: (lambda sel: auc(P[n][sel, 0] - P[n][sel, 1], y[sel]))
    ex = lambda n: (lambda sel: auc(P[n][sel, 0], y[sel]))
    al = np.arange(len(rs))
    out = {"n": len(rs), "positives": int(y.sum()), "bodies": len(set(units))}
    for n in names:
        out[n] = {"exec": round(ex(n)(al), 4), "foreign": round(auc(P[n][:, 1], y), 4), "pair": round(pair(n)(al), 4), "pair_ci90": boot(units, pair(n), seed=seed)}
    for c in [n for n in names if n != "wm"]:
        d = lambda sel, c=c: pair("wm")(sel) - pair(c)(sel)
        out[f"wm_minus_{c}_pair"] = {"est": round(d(al), 4), "ci90": boot(units, d, seed=seed)}
    return out


def g3(models, dev, seed, B=6):
    s = prep(Source(RUNS / "s3/x2M/store"))
    rng = np.random.default_rng(seed)
    rows, meta = [], []
    for b, o, m, Lw, grp, tick in ad.onsets(s):
        if m not in HELD:
            continue
        P = Lw - 2 - 20
        m2 = int(rng.choice([k for k in HELD if k != m]))
        for d in (20, 25, 30, 35, 40):
            t = o + d
            if d + max(G3K) < P + 20 and window_ok(s, b, t):
                meta.append((b, o, t, m2))
    rec = []
    ki = [KS.index(k) for k in G3K]
    names = [n for n in models if n != "ta"]
    for i in range(0, len(meta), B):
        part = meta[i:i + B]
        rows = [fetch(s, b, t - CTX + 1, np.array([CTX - 1])) for b, o, t, m2 in part]
        sw = []
        for (b, o, t, m2), r in zip(part, rows):
            w0 = t - CTX + 1
            p = r["pad"].copy()
            mp = s.map[w0 - 1:w0 + L, b].astype(np.int64)
            j0 = o - (w0 - 1)
            seg = slice(j0, CTX)
            ok = mp[seg] >= 0
            phys = apply(p[seg], np.maximum(mp[seg], 0))
            p[seg] = np.where(ok[:, None], chosen(phys, np.full(len(phys), m2)), p[seg])
            sw.append(p)
        bt = stack(rows)
        _, oe = run({n: models[n] for n in names}, bt, dev)
        b2 = dict(bt)
        b2["pad"] = torch.from_numpy(np.stack(sw))
        _, osw = run({"wm": models["wm"]}, b2, dev)
        f0 = bt["foot"][:, CTX - 1]
        for j, (b, o, t, m2) in enumerate(part):
            for q, (k, kk) in enumerate(zip(G3K, ki)):
                fk = bt["foot"][j, CTX - 1 + k]
                if not (torch.isfinite(f0[j]).all() and torch.isfinite(fk).all() and f0[j, 2] > 0.5 and fk[2] > 0.5 and rows[j]["gm"][0, kk]):
                    continue
                pr = {n: oe[n]["foot"][j, 0, :, kk, :2].mean(0).cpu() * 60 + f0[j, :2] for n in names}
                pr["swapped"] = osw["wm"]["foot"][j, 0, :, kk, :2].mean(0).cpu() * 60 + f0[j, :2]
                rec.append({"b": b, "o": o, "t": t, "k": k} | {n: float((p - fk[:2]).norm()) for n, p in pr.items()})
    print("g3", len(meta), len(rec), flush=True)
    return rec


def g3report(rec, seed):
    if not rec:
        return None
    units = [r["b"] for r in rec]
    E = {n: np.array([r[n] for r in rec]) for n in ("wm", "t0", "base", "swapped") if n in rec[0]}
    rel = lambda c: (lambda sel: 1 - E["wm"][sel].mean() / E[c][sel].mean())
    al = np.arange(len(rec))
    out = {"n": len(rec), "bodies": len(set(units)), "err_px": {n: round(float(v.mean()), 3) for n, v in E.items()}}
    if "t0" in E:
        out["g_twin"] = {"est": round(rel("t0")(al), 4), "ci90": boot(units, rel("t0"), seed=seed)}
    if "base" in E:
        out["g_base"] = {"est": round(rel("base")(al), 4), "ci90": boot(units, rel("base"), seed=seed)}
    out["g_swap"] = {"est": round(rel("swapped")(al), 4), "ci90": boot(units, rel("swapped"), seed=seed)}
    return out


def fmt(ci):
    return "n/a" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def table(res):
    L = [f"\n## {res['stamp']} (hour {res['hour']}) steps {res['steps']}{' step-matched' if res['matched'] else ' NOT step-matched'}\n"]
    for key, title in (("G1", "G1 opponent cells 1-3 s"), ("G4", "G4 opponent cells 5 s")):
        r = res.get(key)
        if r:
            e = r["err"]
            L.append(f"{title}: n {r['n']} bodies {r['bodies']} (ent-box rows {r['ent_rows']}); L1 err wm {e.get('wm')} t0 {e.get('t0')} ta {e.get('ta')} base {e.get('base')} nochange {e['nochange']} cv {e['cv']}")
            L.append("  " + "; ".join(f"1-wm/{c} {r[f'wm_vs_{c}']['est']:+.4f} {fmt(r[f'wm_vs_{c}']['ci90'])}" for c in ("t0", "ta", "base", "nochange", "cv") if f"wm_vs_{c}" in r))
    for k, r in res.get("G2", {}).items():
        if r:
            L.append(f"G2 hit within {k}: n {r['n']} pos {r['positives']} bodies {r['bodies']}; " + "; ".join(f"{n} exec {r[n]['exec']:.3f} foreign {r[n]['foreign']:.3f} pair {r[n]['pair']:.3f} {fmt(r[n]['pair_ci90'])}" for n in ("wm", "ta", "t0", "base") if n in r))
            L.append("  " + "; ".join(f"wm-{c} pair {r[f'wm_minus_{c}_pair']['est']:+.4f} {fmt(r[f'wm_minus_{c}_pair']['ci90'])}" for c in ("ta", "t0", "base") if f"wm_minus_{c}_pair" in r))
    r = res.get("G3")
    if r:
        L.append(f"G3 remap (x2M held maps, foot k 5/10, 2-4 s after onset): n {r['n']} bodies {r['bodies']} err px {r['err_px']}; " + "; ".join(f"{g} {r[g]['est']:+.4f} {fmt(r[g]['ci90'])}" for g in ("g_twin", "g_swap", "g_base") if g in r))
    L.append(f"KILL rule (hour 1: G1 wm-t0 and G2 wm-ta both CI incl 0): {res['kill']}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/yezus/agent/runs/s4/wm")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--cap1", type=int, default=300)
    ap.add_argument("--cap2", type=int, default=1500)
    ap.add_argument("--hour", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gates", default="1,2,3")
    ap.add_argument("--ref", default="", help="another lineage dir: its wm checkpoint at this dir's wm step (else its latest) is gated as 'base', the same model trained without the change")
    a = ap.parse_args()
    dev, out, t0 = torch.device(a.dev), Path(a.out), time.time()
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    paths, S = pick(out, ["wm", "t0", "ta"])
    if a.ref:
        sr = steps(a.ref, "wm")
        paths["base"] = sr.get(int(re.search(r"_s(\d+)\.pt$", paths["wm"])[1]), sr[max(sr)])
    models = {n: WM.load(p, dev) for n, p in paths.items()}
    names = list(models)
    res = {"stamp": time.strftime("%Y-%m-%d %H:%M"), "hour": a.hour, "paths": paths, "steps": {n: m.step for n, m in models.items()}, "matched": len({m.step for m in models.values()}) == 1}
    gs = a.gates.split(",")
    if "1" in gs:
        r1 = g1(models, dev, a.cap1, a.seed)
        res["G1"], res["G4"] = g1report(r1, names, G1K, a.seed), (g1report(r1, names, G4K, a.seed) if a.hour >= 2 else None)
    if "2" in gs:
        r2, res["G2_rows"] = g2(models, dev, a.cap2, a.seed)
        res["G2"] = {k: g2report(r2, names, k, a.seed) for k in G2K}
    if "3" in gs:
        res["G3"] = g3report(g3(models, dev, a.seed), a.seed)
    c1 = (res.get("G1") or {}).get("wm_vs_t0", {}).get("ci90")
    c2 = ((res.get("G2") or {}).get(20) or {}).get("wm_minus_ta_pair", {}).get("ci90")
    flat = lambda c: c is None or c[0] <= 0 <= c[1] or c[1] < 0
    res["kill"] = bool(a.hour and a.hour <= 1.5 and not a.ref and flat(c1) and flat(c2))
    res["seconds"] = round(time.time() - t0, 1)
    (out / "gates").mkdir(exist_ok=True)
    json.dump(res, open(out / "gates" / f"gate_{time.strftime('%m%d_%H%M')}.json", "w"), indent=1, default=str)
    with open(out / "GATES.md", "a") as fh:
        fh.write(table(res))
    print(table(res), flush=True)
    sys.exit(3 if res["kill"] else 0)


if __name__ == "__main__":
    main()
