import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import LAND, NEAR, POST, SUMMIT
from landings import telemetry

ZN = ("commute", "lower", "plateau", "base", "hill", "foot", "slope", "climb", "chomp", "post", "other")
FRONT = ("foot", "slope", "climb", "chomp", "post")
FRONT2 = FRONT + ("plateau",)


def lives_of(run):
    return [json.loads(x) for x in open(Path(run) / "lives.jsonl") if x.strip()]


def zones(D, lives):
    lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
    T, n = lv.shape
    mark = np.zeros((T + 1, n), bool)
    mark[0] = True
    for L in lives:
        if 0 < L["end"] <= T:
            mark[L["end"], L["body"]] = True
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    ds, dp = np.linalg.norm(pos - np.array(SUMMIT), axis=-1), np.hypot(x - POST[0], z - POST[1])
    course = (lv == 9) & (act != 0) & (np.abs(pos).sum(-1) > 0)
    cs = np.cumsum(course & (y <= LAND), 0)
    st = np.maximum.accumulate(np.where(mark[:T], np.arange(T)[:, None], 0), 0)
    landed = course & ((cs - np.where(st > 0, np.take_along_axis(cs, np.maximum(st - 1, 0), 0), 0)) > 0)
    Z = np.full((T, n), ZN.index("commute"), np.int8)
    Z[(act != 0) & (lv != 0) & ~np.isin(lv, (6, 9, 16, 26))] = ZN.index("other")
    near = landed & (ds < NEAR)
    for cond, k in ((landed & ~near, "lower"), (landed & ~near & (y >= 600) & (dp < 2500), "plateau"), (landed & (dp < 1000), "chomp"), (landed & (dp < 300), "post"), (near & (y < 1000), "base"),
                    (near & (y >= 1000) & (y < 1450), "foot"), (near & (y >= 1450) & (y < 1600), "slope"), (near & (y >= 1600), "climb"),
                    (near & (x >= 3000) & (y > 500) & (y < 1600), "hill")):
        Z[cond] = ZN.index(k)
    return Z


def samples(run):
    fs = sorted((Path(run) / "progress").glob("p*.npz"))
    tk, P = [], []
    for f in fs:
        with np.load(f) as z:
            tk.append(z["tick"])
            P.append(z["p"])
    return np.concatenate(tk), np.concatenate(P).astype(np.float64)


def simulate(tk, P, lives, rule, q=75, W=64, pooled=True, alpha=0.9, M=20, theta=0.5, step=10):
    K, n = P.shape
    a = alpha ** step
    ends = sorted(((L["end"], L["body"], L["why"]) for L in lives if L["end"] > 0), key=lambda e: e[0])
    sm, ring, pos, lv = np.full(n, np.nan), np.full((M, n), np.nan), np.zeros(n, int), np.full(n, np.nan)
    ref, peak, hist, own = np.full(n, np.nan), np.full(n, np.nan), [], [[] for _ in range(n)]
    sess, pays, trace, j = np.zeros(n, int), [], {"lv": np.full((K, n), np.nan), "bar": np.full((K, n), np.nan)}, 0
    for k in range(K):
        t = tk[k]
        while j < len(ends) and ends[j][0] <= t:
            _, i, why = ends[j]
            sm[i], ring[:, i], pos[i], lv[i] = np.nan, np.nan, 0, np.nan
            if why != "death":
                if np.isfinite(peak[i]):
                    hist.append(peak[i])
                    own[i].append(peak[i])
                peak[i] = np.nan
                sess[i] += 1
                if rule != "b":
                    ref[i] = np.nan
            j += 1
        p = P[k]
        lit = np.isfinite(p)
        sm = np.where(lit, np.where(np.isnan(sm), p, a * sm + (1 - a) * p), sm)
        on = np.flatnonzero(lit)
        ring[pos[on] % M, on] = sm[on]
        pos[on] += 1
        lvn = np.where(pos >= M, np.median(ring, 0), np.nan)
        ok = lit & np.isfinite(lvn)
        lv = np.where(ok, lvn, lv)
        peak = np.where(ok, np.fmax(peak, lvn), peak)
        ref = np.where(ok & np.isnan(ref), lvn, ref)
        if rule == "c":
            if pooled:
                bar = np.full(n, np.percentile(hist[-W:], q) if len(hist) >= 8 else -np.inf)
            else:
                bar = np.array([np.percentile(h[-W:], q) if len(h) >= 2 else -np.inf for h in own])
        else:
            bar = np.full(n, -np.inf)
        trace["lv"][k], trace["bar"][k] = lv, bar
        eff = np.fmax(ref, bar)
        gap = np.where(ok, lvn - eff, np.nan)
        for i in np.flatnonzero(ok & (gap >= theta)):
            pays.append((int(t), int(i), float(gap[i]), int(sess[i]), float(ref[i])))
        ref = np.where(ok & (gap >= theta), lvn, ref)
    return pays, trace


def reviews_of(run, lives, frames=96):
    from squirrel import review_ticks
    out = []
    p = Path(run) / "judge.jsonl"
    if not p.exists():
        return out
    for r in map(json.loads, open(p)):
        if r.get("kind") != "review" or not r.get("progress"):
            continue
        kk = review_ticks(r["born"], r["end"], r.get("frames", frames))
        v = np.array(r["progress"], float)
        if len(v) != len(kk) or len(v) < 3:
            continue
        L = next((L for L in lives if L["body"] == r["body"] and r["born"] - 10 <= L["start"] <= r["born"]), None)
        out.append({"body": r["body"], "end": r["end"], "kk": kk, "sm": np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid"), "began": L["began"] if L else "restart"})
    return sorted(out, key=lambda x: x["end"])


def relabel_sim(revs, rule, trace=None, tk=None, q=90, W=64):
    out, hist = [], []
    for x in revs:
        sm, kk, i, k0, top = x["sm"], x["kk"], x["body"], 0, None
        if rule == "Ta":
            if x["began"] == "death":
                continue
            top = sm[0]
        elif rule == "c":
            if x["began"] == "death":
                continue
            idx = np.clip(np.searchsorted(tk, np.array(kk)), 0, len(tk) - 1)
            bar = trace["bar"][idx, i]
            if not np.isfinite(bar).all():
                continue
            over = np.flatnonzero(trace["lv"][idx, i] >= bar)
            if not len(over):
                continue
            k0 = int(over[0])
            top = sm[k0]
        elif rule == "Tc":
            hist.append(sm.max())
            if len(hist) <= 16:
                continue
            top = np.percentile(hist[-W - 1:-1], q)
            k0 = -1
        for k in range(k0 + 1, len(sm)):
            g = (sm[k] - top) / 5.0
            if g >= 0.1:
                out.append((int(kk[k]), i, float(g)))
                top = sm[k]
    return out


def tally(pays, Z, back):
    by = np.zeros(len(ZN))
    T = Z.shape[0]
    for t, i, g, *_ in pays:
        by[Z[min(max(t - back, 0), T - 1), i]] += g
    return by


def report(by, tz, sessions):
    tot = by.sum()
    sh = by / tot if tot else by * 0
    pt = np.where(tz > 0, sh / np.maximum(tz, 1e-12), 0.0)
    front = lambda F: float(sh[[ZN.index(z) for z in F]].sum())
    sc = tz[ZN.index("slope")] + tz[ZN.index("climb")]
    hill_ok = bool(pt[ZN.index("hill")] <= ((sh[ZN.index("slope")] + sh[ZN.index("climb")]) / sc if sc > 0 else np.inf))
    return {"total": round(float(tot), 2), "per_session": round(float(tot) / max(sessions, 1), 3), "frontier": round(front(FRONT), 4), "frontier_plateau": round(front(FRONT2), 4),
            "commute": round(float(sh[ZN.index("commute")]), 4), "share": {z: round(float(sh[k]), 4) for k, z in enumerate(ZN)},
            "pay_per_time": {z: round(float(pt[k]), 2) for k, z in enumerate(ZN)}, "hill_ok": hill_ok}


def main():
    ap = argparse.ArgumentParser(description="offline pay rules on stored live play: the sense's own samples, zones from evaluation-only telemetry")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    live_rules = [("a", {}), ("b", {})] + [("c", {"q": q, "W": W, "pooled": pl}) for q in (50, 75, 90) for W, pl in ((64, True), (256, True), (8, False))]
    terra_rules = [("Ta", {}), ("Tc", {"q": 75, "W": 64}), ("Tc", {"q": 90, "W": 64}), ("Tc", {"q": 95, "W": 200})]
    agg, tz, runs_out = {}, np.zeros(len(ZN)), []
    for run in [r for r in a.runs.split(",") if r]:
        D, lives = telemetry(run), lives_of(run)
        tk, P = samples(run)
        T = min(D["level"].shape[0], int(tk[-1]) + 1)
        D = {k: v[:T] for k, v in D.items()}
        keep = tk < T
        tk, P = tk[keep], P[keep]
        Z = zones(D, lives)
        zc = np.bincount(Z[tk].ravel(), minlength=len(ZN)).astype(float)
        tz += zc
        n = P.shape[1]
        sessions = max(sum(1 for L in lives if L["why"] != "death" and L["end"] > 0) - n, 1)
        revs = reviews_of(run, lives)
        one = {"run": run, "bodies": n, "ticks": int(T), "sessions": sessions, "reviews": len(revs), "zone_time": {z: round(zc[k] / zc.sum(), 4) for k, z in enumerate(ZN)}}
        for name, kw in live_rules:
            key = name + ("" if not kw else f"_q{kw['q']}_W{kw['W']}{'' if kw['pooled'] else '_body'}")
            pays, tr = simulate(tk, P, lives, name, **kw)
            warm = [p for p in pays if p[3] >= 1]
            rel = relabel_sim(revs, "Ta" if name != "c" else "c", tr, tk)
            unheld = 0.0
            for t, i, g, s_, r0 in warm:
                k = np.searchsorted(tk, t)
                w = tr["lv"][k + 1:k + 11, i]
                unheld += g * bool(np.isfinite(w).any() and np.nanmin(w) < r0)
            A = agg.setdefault(key, {"live": np.zeros(len(ZN)), "live_at_pay": np.zeros(len(ZN)), "relabel": np.zeros(len(ZN)), "unheld": 0.0, "pos": 0.0, "sessions": 0, "paid": 0})
            A["live"] += tally(warm, Z, 100)
            A["live_at_pay"] += tally(warm, Z, 0)
            A["relabel"] += tally(rel, Z, 0)
            A["unheld"] += unheld
            A["pos"] += sum(p[2] for p in warm)
            A["sessions"] += sessions
            A["paid"] += len({(p[1], p[3]) for p in warm})
        for name, kw in terra_rules:
            key = name + ("" if not kw else f"_q{kw['q']}_W{kw['W']}")
            A = agg.setdefault(key, {"relabel": np.zeros(len(ZN)), "sessions": 0, "paid_lives": 0, "front_lives": 0, "front_paid": 0})
            rel = relabel_sim(revs, name, **kw)
            A["relabel"] += tally(rel, Z, 0)
            A["sessions"] += sessions
            paid = {(i, t) for t, i, _ in rel}
            for x in revs:
                fr = bool(np.isin(Z[np.minimum(x["kk"], T - 1), x["body"]], [ZN.index(z) for z in FRONT2]).any())
                hit = any(i == x["body"] and t in set(x["kk"]) for i, t in paid)
                A["front_lives"] += fr
                A["front_paid"] += fr and hit
                A["paid_lives"] += hit
        runs_out.append(one)
        print(json.dumps({"run": run, "reviews": len(revs), "zone_time": one["zone_time"]}), flush=True)
    tz = tz / tz.sum()
    summary = {}
    for key, A in agg.items():
        row = {src: report(A[src], tz, A["sessions"]) for src in ("live", "live_at_pay", "relabel") if src in A}
        if "unheld" in A:
            row["unheld_share"] = round(A["unheld"] / max(A["pos"], 1e-9), 4)
            row["paid_session_share"] = round(A["paid"] / A["sessions"], 4)
            lv = row["live"]
            row["pass"] = {"frontier_half": lv["frontier"] >= 0.5, "commute_fifth": lv["commute"] <= 0.2, "unheld_low": row["unheld_share"] <= 0.2, "hill_not_above_slope": lv["hill_ok"]}
            row["pass_plateau"] = dict(row["pass"]) | {"frontier_half": lv["frontier_plateau"] >= 0.5}
        else:
            rl = row["relabel"]
            row["paid_lives"], row["frontier_lives_paid"] = A["paid_lives"], f"{A['front_paid']}/{A['front_lives']}"
            row["pass"] = {"frontier_half": rl["frontier"] >= 0.5, "commute_fifth": rl["commute"] <= 0.2, "hill_not_above_slope": rl["hill_ok"]}
            row["pass_plateau"] = dict(row["pass"]) | {"frontier_half": rl["frontier_plateau"] >= 0.5}
        row["passes"], row["passes_plateau"] = all(row["pass"].values()), all(row["pass_plateau"].values())
        summary[key] = row
    Path(a.out).write_text(json.dumps({"zone_time": {z: round(float(v), 4) for z, v in zip(ZN, tz, strict=True)}, "summary": summary, "runs": runs_out}, indent=1))
    print("zone time", json.dumps({z: round(float(v), 4) for z, v in zip(ZN, tz, strict=True)}))
    for key, row in summary.items():
        src = row.get("live") or row["relabel"]
        print(f"{key:16s} {'PASS' if row['passes'] else 'fail'} plateau:{'PASS' if row['passes_plateau'] else 'fail'}", json.dumps(
            {"frontier": src["frontier"], "front+plateau": src["frontier_plateau"], "commute": src["commute"], "per_session": src["per_session"], "unheld": row.get("unheld_share"),
             "relabel_front+plateau": row["relabel"]["frontier_plateau"], "relabel_commute": row["relabel"]["commute"], "relabel_per_session": row["relabel"]["per_session"],
             "front_lives_paid": row.get("frontier_lives_paid")}))


if __name__ == "__main__":
    main()
