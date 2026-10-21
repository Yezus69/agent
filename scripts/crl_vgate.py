import argparse
import glob
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crl_gate import CTX, F_, RUNS, Run, chunks, fetch, held, stages
from couch.agent.crl import CRL, DEATH, HIT, Source
from couch.agent.motor import H, Chunks, Planner
from couch.agent.scorer import ROW, Scorer, checksum, price, worth
from couch.agent.trigger import auc

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
NAMES = ("s3/x1K", "s3/x3A", "s3/x3B", "s3/x3C", "s3/x3D", "s4/gbN", "s4/gbR", "s4/n1")
HEADS = (("hit", 1, 0, 20), ("fade", 0, 0, 20), ("u_death", 0, 0, 150), ("u_hit", 1, 0, 150), ("u_dealt", 2, 0, 150), ("u_milestone", 3, 0, 150), ("hz_hit2", 1, 20, 40), ("hz_hit5", 1, 20, 70),
         ("hz_dealt5", 2, 20, 70), ("worth_death", 0, 0, 150), ("worth_hit", 1, 0, 70), ("worth_dealt", 2, 0, 70), ("cost", 1, 0, 70))


def launch(d):
    p, seed, samples = d / "launch.sh", 0, 1024
    if p.exists():
        s = p.read_text()
        seed = int((re.findall(r"--seed (\d+)", s) or [0])[-1])
        samples = int((re.findall(r"--samples (\d+)", s) or [1024])[-1])
    return seed, samples


class Pools:
    def __init__(self, name, dev):
        d = RUNS / name
        self.run, self.dev = Run(name), dev
        r, n = self.run, self.run.n
        self.seed, self.samples = launch(d)
        arms = tuple(json.load(open(d / "crl_arms.json"))["arms"]) if (d / "crl_arms.json").exists() else ("C",)
        prop = json.load(open(d / "prop_arms.json"))["k"] if (d / "prop_arms.json").exists() else 0
        self.sc = Scorer(n, F_, BUTTONS, ("A", "B", "Z"), tempfile.mkdtemp(), seed=self.seed, arms=arms, prop=prop)
        self.ch, self.stops = Chunks(n, F_, self.seed), Planner(1, None).stops
        pl = np.fromfile(d / "plan.bin", ROW) if (d / "plan.bin").exists() else np.zeros(0, ROW)
        self.pl = pl[:len(pl) // n * n].reshape(-1, n)
        ev = d / "store/ev.bin"
        if ev.exists():
            e = np.fromfile(ev, np.uint8)
            e = e[:r.R * n].reshape(-1, n)
            self.hit, self.death = (e & HIT) > 0, (e & DEATH) > 0
        else:
            self.hit, self.death = (r.edge if r.edge is not None else np.zeros((r.R, n), bool)), np.zeros((r.R, n), bool)
        t = stages.telem(d / "telem")
        hp = np.full((r.R, n), -1, np.int64)
        if t is not None and "health" in t:
            ok = (r.trow >= 0) & (r.trow < len(t["health"]))
            hp[ok] = t["health"][r.trow[ok], :n].astype(np.int64) >> 8
        drop = np.r_[np.zeros((1, n), bool), (hp[1:] < hp[:-1]) & (hp[1:] >= 0) & (hp[:-1] >= 0)]
        wet = np.cumsum(np.r_[np.zeros((1, n), np.int64), r.wet], 0)
        self.thit, self.wetw = drop, wet
        self.xpinfo = {}
        if (d / "experiments.jsonl").exists():
            for line in open(d / "experiments.jsonl"):
                if '"xp"' in line:
                    j = json.loads(line)
                    if j.get("kind") == "xp" and "row" in j and "control" in j:
                        self.xpinfo[j["env"], j["tick"]] = (j["row"], bool(j["control"]))

    def rows(self):
        r = self.run
        if not len(r.xp) or not len(self.pl):
            return np.zeros((0, 5), np.int64)
        x = r.xp[held(r.xp[:, 1]) & r.fits(r.xp[:, 0], CTX) & (r.xp[:, 0] + H + 1 < r.R)]
        return x[r.lv[x[:, 0], x[:, 1]] == 9]

    def labels(self, t, b):
        win = lambda a: bool(a[t + 1:t + H + 1, b].any())
        lo = max(0, t - 30)
        wet = self.wetw[min(t + H + 1, len(self.wetw) - 1), b] - self.wetw[lo, b] > 0
        return win(self.hit), win(self.thit) if not wet else None, bool(self.death[t + 1:t + 151, b].any())

    def pool(self, t, b):
        pt = self.pl["tick"][:, 0]
        i = int(np.searchsorted(pt, self.run.tk[t]))
        if i >= len(pt) or pt[i] != self.run.tk[t] or self.pl["i"][i, b] < 0:
            return None
        row = self.pl[i, b]
        futs = self.sc.regen(self.ch, row, b, self.samples, self.stops, self.dev)
        if int(self.sc.check(futs)[0]) != int(row["sum"]):
            return None
        ex = chunks(self.run, [b], [t])[0].to(futs.device)
        futs[0, -1] = ex
        cf = None
        x = self.xpinfo.get((b, int(self.run.tk[t])))
        if x is not None:
            cf = self.sc.raw[0, x[0]].clone() if x[1] else ex.clone()
            if not x[1]:
                cf[:, 1:] = 0
        return futs[0], cf


@torch.no_grad()
def risk(m, p, t, b, futs, dev):
    tok, foot, pad, flag = (x.to(dev) for x in fetch(p.run, [b], [t], CTX))
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        e, bel = m.context(tok, foot, torch.cat([pad, pad[:, -1:]], 1), flag)
        s, bb = m.start(e[:, -1], bel[:, -2]), bel[:, -2]
        S = len(futs)
        h = m.roll(s.expand(S, -1), futs.to(dev))
        ev = torch.sigmoid(m.ev(h).float())
        u = torch.sigmoid(m.risk(h[:, -1], bb.expand(S, -1)).float())
    out = {"u": u, "hz": torch.sigmoid(m.near(h[:, -1], bb.expand(S, -1)).float()), "hit": ev[..., 4], "fade": ev[..., 3]}
    return (worth(out, m) * torch.as_tensor(price(m, np.ones(1, np.float32)), device=u.device)).sum(-1).cpu().numpy()


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def heads(out, m):
    u, hz, w = out["u"], out["hz"], worth(out, m)
    c = (w * torch.as_tensor(price(m, np.ones(1, np.float32)), device=u.device)).sum(-1)
    return torch.stack([out["hit"].amax(-1), out["fade"].amax(-1), *u.unbind(-1), *hz.unbind(-1), w[..., 0], w[..., 1], w[..., 2], c], -1)


def frows(s, cap, rng, C=CTX, far=150 + H):
    fr, fb, _ = s.forced
    k = (fb % 6 == 5) & (fr >= C) & (fr + far < s.R)
    r, b = fr[k], fb[k]
    ok = (s.mseg[r - C + 1, b] == s.mseg[r, b]) & (s.mseg[r + H, b] == s.mseg[r, b])
    ok &= np.ones_like(ok) if s.bad is None else ~s.bad[r, b]
    x = np.unique(np.c_[r[ok], b[ok]], axis=0)
    return x[np.sort(rng.choice(len(x), cap, replace=False))] if cap and len(x) > cap else x


@torch.no_grad()
def predict_rows(models, s, x, other, dev, C=CTX, B=32):
    out = {k: [] for k in models}
    for i in range(0, len(x), B):
        r, b = x[i:i + B, 0], x[i:i + B, 1]
        idx = r[:, None] + np.arange(-C + 1, 1)[None]
        tok = torch.from_numpy(np.stack([s.frames(int(bb), int(rr) - C + 1, C, np.empty((C, 15, 20, 64), np.int8)) for rr, bb in zip(r, b)])).to(dev)
        foot = torch.nan_to_num(torch.from_numpy(np.asarray(s.foot[idx, b[:, None]], np.float32))).to(dev)
        pad, flag = torch.from_numpy(s.pad[idx, b[:, None]].astype(np.int64)).to(dev), torch.from_numpy(s.flag[idx, b[:, None]].astype(np.int64)).to(dev)
        ex = s.pad[r[:, None] + np.arange(H)[None], b[:, None]].astype(np.int64)
        fo = s.pad[other[i:i + B, 0, None] + np.arange(H)[None], other[i:i + B, 1, None]].astype(np.int64)
        futs = torch.from_numpy(np.stack([ex, fo], 1)).to(dev)
        for k, m in models.items():
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                _, bel = m.context(tok, foot, pad, flag)
                o = m.predict(tok[:, -3:], pad[:, -3:-1], foot[:, -3:], futs, bel[:, -2].float())
            out[k].append(heads({q: o[q].float() for q in ("u", "hz", "hit", "fade")}, m).cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros((0, 2, len(HEADS))) for k, v in out.items()}


def ci(f, units, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [f([units[j] for j in rng.integers(0, len(units), len(units))]) for _ in range(B)]
    v = [x for x in v if np.isfinite(x)]
    return [round(float(q), 4) for q in np.percentile(v, [5, 95])] if v else None


def head_gate(models, names, dev, cap, seed=0):
    rec, info = [], {}
    for nm in names:
        root = RUNS / nm / "store"
        if not (root / "meta.json").exists():
            continue
        s = Source(root)
        rng = np.random.default_rng([seed, s.sid])
        x = frows(s, cap, rng)
        info[nm] = {"rows": len(x), "sensed": s.sensed.tolist(), "outcomes": s.count, "hit_source": "ev" if s.sense and (s.root / "ev.json").exists() else ("sense.bin" if s.sense else None)}
        if not len(x):
            continue
        other = x[np.r_[1:len(x), 0]] if len(x) > 1 else x
        p = predict_rows(models, s, x, other, dev)
        for j, (r, b) in enumerate(x):
            y = [s.within(int(r), int(b), e, lo, hi) for _, e, lo, hi in HEADS]
            rec.append({"run": nm, "b": int(b), "y": y} | {k: p[k][j] for k in models})
        print(nm, info[nm], flush=True)
    return rec, info


def head_report(rec, models, seed=0):
    units = sorted({(r["run"], r["b"]) for r in rec})
    out = {}
    for h, (name, e, lo, hi) in enumerate(HEADS):
        def a(k, us, which):
            uu = set(us) if us is not None else None
            rs = [r for r in rec if r["y"][h] is not None and (uu is None or (r["run"], r["b"]) in uu)]
            if not rs:
                return float("nan")
            y = np.array([r["y"][h] for r in rs], float)
            p = np.array([r[k][:, h] for r in rs])
            q = logit(p) if name != "cost" else p
            return auc({"exec": p[:, 0], "foreign": p[:, 1], "pair": p[:, 0] - p[:, 1], "lpair": q[:, 0] - q[:, 1]}[which], y)
        rs = [r for r in rec if r["y"][h] is not None]
        row = {"window": [lo, hi], "outcome": e, "n": len(rs), "positives": int(sum(r["y"][h] for r in rs)), "units": len({(r["run"], r["b"]) for r in rs})}
        for k in models:
            row[k] = {w: round(a(k, None, w), 4) for w in ("exec", "foreign", "pair", "lpair")}
            row[k]["pair_ci90"] = ci(lambda us: a(k, us, "pair"), units, seed=seed) if row["positives"] >= 5 else None
            row[k]["lpair_ci90"] = ci(lambda us: a(k, us, "lpair"), units, seed=seed) if row["positives"] >= 5 else None
            d = np.array([(lambda v: v[0] - v[1])(logit(r[k][:, h]) if name != "cost" else r[k][:, h]) for r in rs if r["y"][h]])
            row[k]["pos_up_down"] = [int((d > 1e-6).sum()), int((d < -1e-6).sum())]
        if "F" in models and "Fs" in models and row["positives"] >= 5:
            row["F_minus_Fs_pair_ci90"] = ci(lambda us: a("F", us, "pair") - a("Fs", us, "pair"), units, seed=seed)
            row["F_minus_Fs_lpair_ci90"] = ci(lambda us: a("F", us, "lpair") - a("Fs", us, "lpair"), units, seed=seed)
            row["F_minus_Fs_exec_ci90"] = ci(lambda us: a("F", us, "exec") - a("Fs", us, "exec"), units, seed=seed)
        row["undecided"] = row["positives"] < 100
        out[name] = row
    return out


def score(models, pools, dev, cap):
    rec = []
    for name, p in pools.items():
        rows = p.rows()
        if cap and len(rows) > cap:
            rows = rows[np.random.default_rng(0).choice(len(rows), cap, replace=False)]
        miss = 0
        for t, b in rows[:, :2]:
            got = p.pool(int(t), int(b))
            if got is None:
                miss += 1
                continue
            futs, cf = got
            if cf is not None:
                futs = torch.cat([futs, cf[None]])
            ys, yt, yd = p.labels(int(t), int(b))
            r = {"run": name, "b": int(b), "t": int(t), "ys": ys, "yt": yt, "yd": yd, "xp": cf is not None}
            for k, m in models.items():
                x = risk(m, p, int(t), int(b), futs, dev)
                pool, ex = (x[:-2], x[-2]) if cf is not None else (x[:-1], x[-1])
                r[k] = {"qe": float((pool < ex).mean()), "qn": float((pool < pool[0]).mean()), "dx": float(ex - x[-1]) if cf is not None else None}
            rec.append(r)
        print(name, "rows", len(rows), "regen misses", miss, flush=True)
    return rec


def units(rec):
    return sorted({(r["run"], r["b"]) for r in rec})


def top(rec, k, key="ys", us=None):
    by = {}
    for r in rec:
        if r[key]:
            a = by.setdefault((r["run"], r["b"]), [0, 0])
            a[0] += r[k]["qe"] >= 0.75
            a[1] += 1
    us = us if us is not None else list(by)
    n = sum(by.get(u, [0, 0])[1] for u in us)
    return sum(by.get(u, [0, 0])[0] for u in us) / max(1, n), n, by


def report(rec, models, seed=0):
    out = {"rows": len(rec), "units": len(units(rec)), "xp_rows": sum(r["xp"] for r in rec)}
    for k in models:
        i, n, by = top(rec, k)
        it, nt, _ = top(rec, k, "yt")
        xs = [r for r in rec if r["xp"]]
        a = auc(np.array([r[k]["dx"] for r in xs]), np.array([r["ys"] for r in xs], float)) if xs and any(r["ys"] for r in xs) else None
        iii = float(np.mean([r[k]["qn"] <= 0.25 for r in rec])) if rec else None
        out[k] = {"i_top_quartile": round(i, 4), "i_positives": n, "i_tel": round(it, 4), "i_tel_positives": nt, "ii_auc": None if a is None else round(float(a), 4), "ii_rows": len(xs),
                  "iii_neutral_safest": None if iii is None else round(iii, 4), "deaths": sum(r["yd"] for r in rec), "per_unit": {f"{u[0]}:{u[1]}": v for u, v in by.items()}}
    if "F" in models and "Fs" in models:
        us, rng = units(rec), np.random.default_rng(seed)
        bs = []
        for _ in range(1000):
            s = [us[j] for j in rng.integers(0, len(us), len(us))]
            bs.append(top(rec, "F", us=s)[0] - top(rec, "Fs", us=s)[0])
        f, w = out["F"], out["Fs"]
        out["i_diff_ci90"] = [round(float(v), 4) for v in np.percentile(bs, [5, 95])]
        out["undecided"] = f["i_positives"] < 100
        out["pass"] = bool(not out["undecided"] and f["i_top_quartile"] > 0.40 and out["i_diff_ci90"][0] > 0 and f["ii_auc"] is not None and f["ii_auc"] >= 0.6 and f["iii_neutral_safest"] <= 0.35)
    return out


def hours(path):
    p = Path(path)
    h0 = p.with_name(re.sub(r"_s\d+$", "_h0", p.stem) + ".pt")
    return 0.0 if p == h0 or not h0.exists() else round((p.stat().st_mtime - h0.stat().st_mtime) / 3600, 3)


def curve(paths, out, seed=0, B=1000):
    gs = sorted([g for g in (json.load(open(p)) | {"path": p} for p in paths) if "F" in g and "Fs" in g], key=lambda g: g["hours"])
    us = sorted(set().union(set(), *(set(g["F"]["per_unit"]) | set(g["Fs"]["per_unit"]) for g in gs)))
    frac = lambda g, k, s: sum(g[k]["per_unit"].get(u, [0, 0])[0] for u in s) / max(1, sum(g[k]["per_unit"].get(u, [0, 0])[1] for u in s))
    x = np.log1p([g["hours"] for g in gs])
    fit = len(set(x)) > 1
    slope = lambda k, s: float(np.polyfit(x, [frac(g, k, s) for g in gs], 1)[0]) if fit else float("nan")
    rng = np.random.default_rng(seed)
    S = [[us[j] for j in rng.integers(0, len(us), len(us))] for _ in range(B)] if us else []
    c90 = lambda v: [round(float(q), 4) for q in np.percentile(v, [5, 95])] if len(v) and np.isfinite(v).all() else None
    pts = []
    for g in gs:
        f, w = g["F"], g["Fs"]
        bf, bw = np.array([frac(g, "F", s) for s in S]), np.array([frac(g, "Fs", s) for s in S])
        pts.append({"gate": g["path"], "hours": g["hours"], "n": f["i_positives"], "units": g.get("units"), "F": f["i_top_quartile"], "F_ci90": c90(bf), "Fs": w["i_top_quartile"], "Fs_ci90": c90(bw),
                    "diff": round(f["i_top_quartile"] - w["i_top_quartile"], 4), "diff_ci90": c90(bf - bw), "F_tel": f["i_tel"], "Fs_tel": w["i_tel"], "n_tel": f["i_tel_positives"],
                    "F_auc": f["ii_auc"], "Fs_auc": w["ii_auc"], "ii_rows": f["ii_rows"], "F_iii": f["iii_neutral_safest"], "Fs_iii": w["iii_neutral_safest"], "pass": g.get("pass"), "undecided": g.get("undecided")})
    bs = {k: np.array([slope(k, s) for s in S]) for k in ("F", "Fs")}
    r = {"gates": len(gs), "x": "log(1+hours)", "points": pts, "slope_F": slope("F", us), "slope_F_ci90": c90(bs["F"]) if fit else None, "slope_Fs": slope("Fs", us),
         "slope_Fs_ci90": c90(bs["Fs"]) if fit else None, "slope_diff": slope("F", us) - slope("Fs", us), "slope_diff_ci90": c90(bs["F"] - bs["Fs"]) if fit else None,
         "adjacent_spread_F": float(np.mean(np.abs(np.diff([p["F"] for p in pts])))) if len(pts) > 1 else None}
    r["claim"] = bool(r["slope_diff_ci90"] is not None and r["slope_diff_ci90"][0] > 0 and not pts[-1]["undecided"])
    L = [f"curve of gate (i) over {len(gs)} checkpoints, x = log(1+h); CI90 by body bootstrap ({len(us)} units, {B} draws); (ii) and (iii) are point values",
         f"{'hours':>6} {'n':>4} {'F (i)':>7} {'CI90':>18} {'Fs (i)':>7} {'CI90':>18} {'F-Fs':>7} {'CI90':>18} {'tel F/Fs (n)':>18} {'ii F/Fs (rows)':>20} {'iii F/Fs':>12}"]
    for p in pts:
        L.append(f"{p['hours']:6.2f} {p['n']:4d} {p['F']:7.3f} {str(p['F_ci90']):>18} {p['Fs']:7.3f} {str(p['Fs_ci90']):>18} {p['diff']:+7.3f} {str(p['diff_ci90']):>18} {p['F_tel']:.3f}/{p['Fs_tel']:.3f} ({p['n_tel']:3d})"
                 f" {str(p['F_auc']):>6}/{str(p['Fs_auc']):<6}({p['ii_rows']:5d}) {str(p['F_iii']):>6}/{str(p['Fs_iii']):<6}")
    L.append(f"slope F {r['slope_F']:.4f} {r['slope_F_ci90']}  Fs {r['slope_Fs']:.4f} {r['slope_Fs_ci90']}  F-Fs {r['slope_diff']:.4f} {r['slope_diff_ci90']}  adjacent spread F {r['adjacent_spread_F']}  claim {r['claim']}")
    r["table"] = L
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(out, "w"), indent=1)
    Path(out).with_suffix(".txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--twin", default=None)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=",".join(NAMES))
    ap.add_argument("--cap", type=int, default=0, help="at most this many rows per run (seeded), 0 = all")
    ap.add_argument("--heads", type=int, default=0, help="1: every head on held-out FORCED rows, executed vs foreign chunk AUC (exec, foreign, pair = exec - foreign), F vs twin, body-bootstrap CI90")
    ap.add_argument("--curve", default=None, help="glob of gate jsons: write the learning curve of (i) against log(1+h) to --out")
    a = ap.parse_args()
    t0 = time.time()
    if a.curve:
        curve(sorted(glob.glob(a.curve)), a.out)
        return
    dev = torch.device(a.dev)
    models = {"F": CRL.load(a.ckpt, dev)} | ({"Fs": CRL.load(a.twin, dev)} if a.twin else {})
    if a.heads:
        rec, info = head_gate(models, a.runs.split(","), dev, a.cap)
        rep = {"ckpt": a.ckpt, "twin": a.twin, "hours": hours(a.ckpt), "runs": info, "rows": len(rec), "units": len({(r["run"], r["b"]) for r in rec}),
               "models": {k: {"events": m.events, "hzevents": m.hzevents, "p_dh": m.p_dh, "p_md": m.p_md, "t_ms": m.t_ms} for k, m in models.items()}, "heads": head_report(rec, models), "seconds": round(time.time() - t0, 1)}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rep, open(a.out, "w"), indent=1)
        L = [f"{'head':12} {'win':>9} {'n':>6} {'pos':>5} " + " ".join(f"{k + ' exec/for/pair/lpair':>24}" for k in models) + "  F-Fs pair CI90  F-Fs lpair CI90  (lpair = logit(exec) - logit(foreign), scale-free; up/down = positives with exec above/below foreign)"]
        for nm, r in rep["heads"].items():
            L.append(f"{nm:12} {str(r['window']):>9} {r['n']:6d} {r['positives']:5d} " + " ".join(f"{r[k]['exec']:7.3f}/{r[k]['foreign']:6.3f}/{r[k]['pair']:6.3f}/{r[k]['lpair']:6.3f} {str(r[k]['lpair_ci90']):>0} {r[k]['pos_up_down']}" for k in models) + f"  {r.get('F_minus_Fs_pair_ci90')}  {r.get('F_minus_Fs_lpair_ci90')}")
        Path(a.out).with_suffix(".txt").write_text("\n".join(L) + "\n")
        print("\n".join(L), flush=True)
        return
    pools = {nm: Pools(nm, dev) for nm in a.runs.split(",") if (RUNS / nm / "store/meta.json").exists()}
    rec = score(models, pools, dev, a.cap)
    rep = {"ckpt": a.ckpt, "twin": a.twin, "hours": hours(a.ckpt), "runs": list(pools), "p_dh": {k: m.p_dh for k, m in models.items()}} | report(rec, models)
    rep["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("F", "Fs")} | {k: {q: w for q, w in rep[k].items() if q != "per_unit"} for k in models}), flush=True)


if __name__ == "__main__":
    main()
