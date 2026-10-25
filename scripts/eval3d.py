import argparse
import collections
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HZ, R_ARRIVE, HORIZON_S, BAR_PP, MIN_TRIALS, MIN_BODIES, B = 10, 300.0, 20.0, 0.15, 200, 12, 2000
LEVEL, TARGET, REGION, BY_MIN = 9, (260.0, 1920.0), 900.0, 120.0
STUCK_R, STUCK_L, FALL_DY, FALL_AIR, AIR = 150.0, 300, 250.0, 60, 1 << 11
LATE_BAR, HELD_BAR = 0.01, 0.01
MIN_EXTENT, MIN_FLAT, PREFIX, CUT_CAM, CUT_TICK = 50.0, 0.05, 0.5, 500.0, 60.0
LOCAL_BARS = {"avatar_rel_med": 150.0, "avatar_rel_p95": 300.0, "goal_offset_med": 150.0, "entity_offset_med": 150.0, "link_med": 150.0, "queue_p95_s": 1.0, "coverage": 0.95, "cut_windows": 0}
MERGE_ERR, CATASTROPHE, MIN_CLOSURES, REV_D, REV_GAP, REV_RUN, REV_LAG = 300.0, 1000.0, 100, 300.0, 600, 50, 100
SCORING = {"scripts/eval3d.py": "this evaluator", "scripts/score_bob.py": "prints scores", "scripts/funnel.py": "evaluation funnel and stop watcher, writes reports only",
           "scripts/s4_summary.py": "writes SUMMARY.md from funnel outputs", "scripts/success_audit.py": "prints an audit"}
PINNED = {
    "couch/adapter/doom.py": ("ViZDoom fleet: worker fills the telemetry buffer, telem() exposes it for the recorder", {"72aafe8d2e": 1, "54acbd2cdc": 1, "dc02ae9571": 1, "405858ef7a": 1, "f3b6208bdf": 1}),
    "couch/adapter/fleet.py": ("SM64 fleet: TELEMv2 dtype, worker buffer, telem() for the recorder", {"dea6a94497": 1, "dbacbb2d3a": 1, "f3b6208bdf": 2, "23b43fd111": 1, "e419de0331": 1, "1a0c7acf7e": 1}),
    "couch/adapter/sm64.py": ("bridge: telem() returns the process's last telemetry bytes", {"5e9fe9c47b": 1, "e268d6d7ce": 1}),
    "couch/adapter/sm64_process.py": ("bridge: reads the TELEMv2 bytes from the game socket", {"5a3c81c760": 1, "a5e61eda9e": 1, "36712b0fd5": 1}),
    "couch/adapter/sm64_rt.py": ("real-time fleet: telem() for the recorder", {"f3b6208bdf": 1}),
    "couch/agent/loop.py": ("the loop's own focus field in loop.json, not telemetry", {"27f9e5e272": 1}),
    "couch/agent/play.py": ("env.telem() only when the recorder (watch) is set, passed only to it; live() (the learner loop) hands it to the evaluation-only Route of scripts/drive.py", {"41ed122ae0": 1, "8309ffcf18": 1, "442118aaed": 1, "aa0e226a9e": 1, "a2babe25b4": 1}),
    "scripts/drive.py": ("Route: the recorder that writes run/telem and route.json (read by nothing in couch/)",
                         {"36e2086685": 1, "06340b26dc": 1, "5c5b5732dc": 1, "3b2b5a8191": 1, "7286adef4b": 1, "68d609955f": 1, "fcc35c2912": 1, "101237bc2d": 1, "79fe8d9ffa": 1, "244d2f4ced": 1}),
}
PATTERNS = (("file", r"run/telem|[\"'/]telem[\"'/]|telem[\w*]*\.npz|\bt\*\.npz|:08d\}\.npz"), ("key", r"[\"'](cam|focus)[\"']"), ("accessor", r"\btelem\b|\btel\b|\btelemetry\("))
ART_FAIL = rb"run/telem|/telem\b|telem/|telem\*|t\d{8}\.npz|[\"']telem(etry)?[\"']\s*:"
ART_FIELDS = {"cam", "focus", "pos", "level", "health", "action"}
SCHEMAS = {
    "goal3d": "<run>/goal3d.jsonl, one row per goal the run sets: {kind: goal3d, trial: unique id, arm, body: fleet env index (= telemetry column), tick: fleet tick the goal was set (= trial start), "
              "identity: the goal's telemetry-free id as the agent names it (place pid | entity eid | anchor kid), goal: the goal as the agent holds it ({anchor: {kid, offset}} | {eid} | {relation}; not read here), "
              "ref: {body, tick} = the remembered moment (the goal is where that body's avatar stood then; resolved here by telemetry), truth: optional {level, xyz} written only by evaluation tooling for goals that are "
              "not a remembered avatar moment (entities), source: schedule | thinker, thinker: bool (thinker on in this block)}",
    "local3d": "<run>/local3d.jsonl: per published estimate {kind: local3d, body, tick (the tick the estimate is for), window (id, unique per body), status: measurement | prediction, cam: [x,y,z] | null (this frame's camera "
               "centre in the window frame; required on measurement rows: the Sim(3) per window is fitted on the first half of its measurement rows and frozen), self: [x,y,z] | null (avatar feet, window frame), ents: {eid: [x,y,z]}, goal: {trial, xyz} | null (the current goal in the window frame), times: {capture, publish, decision} "
               "(wall seconds)}; per window link {kind: link3d, body, tick, window, prev, S: 4x4 mapping points of window into prev's frame, unc}",
    "map": "couch/agent/map3d.py event log (<map>/log.json list or a .jsonl): keyframe {kid, body (namespaced; the last component ends in the env index), tick, submap, T: 4x4 camera-to-submap, version}, "
           "pose_update {kid, version, T, tick}, constraint_add {id, submap_a, submap_b, S_ab: 4x4 mapping points of b into a, unc, evidence, tick}, constraint_retract {id, reason, tick}",
    "telemetry": "<run>/telem/t{start:08d}.npz with level (k,n), pos (k,n,3), health, action, cam (k,n,3), focus (k,n,3); row = fleet tick; read by this evaluator only",
    "minute log": "<run>/log.jsonl rows: minutes, tick, tps, late (lock-step --hz), decisions / late_decisions / controller_intervals / held_intervals (real-time adapter, flat or under deadlines), "
                  "luna_asks, luna_fx_asks, verify_calls, s2_weekly",
}


def jl(p):
    out = []
    if Path(p).exists():
        for line in open(p, errors="replace"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def telem(run):
    zs = []
    for f in sorted((Path(run) / "telem").glob("t*.npz")):
        try:
            z = np.load(f)
            zs.append((int(f.stem[1:]), {k: z[k] for k in z.files}))
        except Exception:
            continue
    if not zs:
        raise SystemExit(f"no telemetry in {run}/telem")
    T, n = zs[-1][0] + len(zs[-1][1]["level"]), zs[0][1]["level"].shape[1]
    D = {"level": np.full((T, n), -1, np.int16), "pos": np.full((T, n, 3), np.nan, np.float32), "cam": np.full((T, n, 3), np.nan, np.float32), "health": np.zeros((T, n), np.int16), "action": np.zeros((T, n), np.uint32)}
    for t0, z in zs:
        for k in D:
            if k in z:
                D[k][t0:t0 + len(z["level"])] = z[k]
    D["cam"][(np.abs(np.nan_to_num(D["cam"])).sum(-1) == 0)] = np.nan
    D["alive"] = D["health"] >= 0x100
    D["dead0"] = ~D["alive"] & (D["action"] != 0) & np.r_[np.zeros((1, n), bool), D["alive"][:-1]]
    D["T"], D["n"] = T, n
    return D


def col(body):
    if isinstance(body, (int, np.integer)):
        return int(body)
    m = re.search(r"(\d+)$", str(body).split("/")[-1])
    return int(m.group(1)) if m else None


def r4(x):
    return None if x is None else round(float(x), 4)


def met(name, value, n=None, bodies=None, ci=None, bar=None, ok=None):
    return {"name": name, "value": r4(value) if isinstance(value, (float, np.floating)) else value, "n": n, "bodies": bodies, "ci90": None if ci is None else [r4(ci[0]), r4(ci[1])], "bar": bar, "pass": ok}


def ratio(num, den, rng, b=B):
    num, den = np.asarray(num, float), np.asarray(den, float)
    if not len(num) or den.sum() <= 0:
        return None, None, None
    idx = rng.integers(0, len(num), (b, len(num)))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return num.sum() / den.sum(), (np.percentile(bs, 5), np.percentile(bs, 95)), bs


def quant(groups, q, rng, b=500):
    groups = [np.asarray(g, float) for g in groups if len(g)]
    if not groups:
        return None, None
    v = np.percentile(np.concatenate(groups), q)
    bs = [np.percentile(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]), q) for _ in range(b)]
    return v, (np.percentile(bs, 5), np.percentile(bs, 95))


def cdf(k, n, p):
    if k < 0:
        return 0.0
    if p <= 0 or k >= n:
        return 1.0
    if p >= 1:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq) for i in range(k + 1)))


def cp90(k, n):
    if not n:
        return None

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    return (0.0 if k == 0 else solve(lambda p: 1 - cdf(k - 1, n, p) < 0.05), 1.0 if k == n else solve(lambda p: cdf(k, n, p) > 0.05))


def sim3(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    E = np.eye(3)
    E[2, 2] = np.sign(np.linalg.det(U @ Vt)) or 1.0
    R = U @ E @ Vt
    s = (D * np.diag(E)).sum() / max((Xc ** 2).sum() / len(X), 1e-12)
    return s * R, my - s * R @ mx


def fit(X, Y):
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if len(X) < 3:
        return None, "few"
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    sv = np.linalg.svd(Yc, compute_uv=False)
    if np.linalg.norm(Yc, axis=1).max() < MIN_EXTENT or np.linalg.norm(Xc, axis=1).max() < 1e-9:
        return None, "static"
    if sv[1] < MIN_FLAT * sv[0]:
        return None, "collinear"
    return sim3(X, Y), "ok"


def h4(S):
    return np.asarray(S, float).reshape(4, 4)


def runs_of(specs):
    return [(lab or None, Path(d)) for lab, _, d in (s.rpartition("=") for s in specs)]


def arm_spec(s):
    out = {}
    for part in filter(None, (s or "").split(",")):
        arm, _, rng_ = part.partition(":")
        for r in rng_.split("+"):
            a, _, b = r.partition("-")
            out |= {i: arm for i in range(int(a), int(b or a) + 1)}
    return out


def goal_rows(run):
    p = Path(run) / "goal3d.jsonl"
    return [r for r in jl(p if p.exists() else Path(run) / "events.jsonl") if r.get("kind") == "goal3d"]


def truth(r, D):
    if r.get("truth"):
        return int(r["truth"]["level"]), np.asarray(r["truth"]["xyz"], float)
    ref = r.get("ref") or {}
    b, t = col(ref.get("body")), ref.get("tick")
    if b is None or t is None or not 0 <= t < D["T"] or b >= D["n"] or D["level"][t, b] < 0 or not np.isfinite(D["pos"][t, b]).all():
        return None, None
    return int(D["level"][t, b]), D["pos"][t, b].astype(float)


def gdist(D, w, b, gl, g):
    return np.where(D["level"][w, b] == gl, np.linalg.norm(D["pos"][w, b] - g, axis=-1), np.inf)


def score_trials(name, rows, D, hz=HZ, R=R_ARRIVE, horizon=HORIZON_S):
    H, out = int(round(horizon * hz)), []
    by = collections.defaultdict(list)
    for r in rows:
        by[col(r["body"])].append(r)
    for b, rs in by.items():
        rs.sort(key=lambda r: r["tick"])
        for j, r in enumerate(rs):
            t0, nxt = int(r["tick"]), int(rs[j + 1]["tick"]) if j + 1 < len(rs) else None
            gl, g = truth(r, D)
            rec = {"trial": r.get("trial"), "run": name, "arm": r.get("arm"), "body": b, "key": f"{name}:{b}", "tick": t0, "source": r.get("source"), "thinker": r.get("thinker"), "identity": r.get("identity"), "d0": None, "ticks": None}
            if g is None or b is None or b >= D["n"] or not 0 <= t0 < D["T"] or D["level"][t0, b] < 0:
                out.append(rec | {"out": "unscorable"})
                continue
            rec["d0"] = r4(gdist(D, slice(t0, t0 + 1), b, gl, g)[0])
            rec["start_level"], rec["goal_level"] = int(D["level"][t0, b]), gl
            if rec["d0"] <= R:
                out.append(rec | {"out": "trivial"})
                continue
            stop = min(t0 + H, nxt - 1 if nxt is not None else t0 + H)
            last = min(stop, D["T"] - 1)
            w = slice(t0 + 1, last + 1)
            ok = np.flatnonzero(D["alive"][w, b] & (np.nan_to_num(gdist(D, w, b, gl, g), nan=np.inf) <= R))
            dd = np.flatnonzero(D["dead0"][w, b])
            if len(ok) and (not len(dd) or ok[0] < dd[0]):
                o, k = "arrived", int(ok[0]) + 1
            elif len(dd):
                o, k = "death", int(dd[0]) + 1
            elif last < stop:
                o, k = "censored", last - t0
            elif stop < t0 + H:
                o, k = "superseded", stop - t0
            else:
                o, k = "timeout", H
            out.append(rec | {"out": o, "ticks": k})
    return out


SCORED = ("arrived", "death", "timeout", "superseded")


def arm_rate(ts, rng):
    ts = [t for t in ts if t["out"] in SCORED]
    keys = sorted({t["key"] for t in ts})
    num = [sum(t["out"] == "arrived" for t in ts if t["key"] == k) for k in keys]
    den = [sum(t["key"] == k for t in ts) for k in keys]
    v, ci, bs = ratio(num, den, rng)
    return {"rate": v, "ci": ci, "bs": bs, "n": len(ts), "bodies": len(keys)}


def exposure(a):
    return a["n"] >= MIN_TRIALS and a["bodies"] >= MIN_BODIES


def cmd_trials(a):
    rng, ts = np.random.default_rng(a.seed), []
    for lab, run in runs_of(a.run):
        rows = [r | ({"arm": lab} if lab and not r.get("arm") else {}) for r in (jl(a.goals) if a.goals else goal_rows(run))]
        ts += score_trials(lab or run.name, rows, telem(run), a.hz, a.radius, a.horizon)
    sel = [t for t in ts if (a.source == "all" or t["source"] == a.source) and (a.thinker == "all" or bool(t["thinker"]) == (a.thinker == "on"))]
    arms = sorted({t["arm"] for t in sel}, key=str)
    S = {x: arm_rate([t for t in sel if t["arm"] == x], rng) for x in arms}
    M, comp = [], {}
    for x in arms:
        s = S[x]
        M.append(met(f"arrival rate {x} (20 s, {a.radius:g} u)", s["rate"], s["n"], s["bodies"], s["ci"], f">= {MIN_TRIALS} trials, >= {MIN_BODIES} bodies", exposure(s)))
        for th in ("on", "off"):
            u = arm_rate([t for t in sel if t["arm"] == x and bool(t["thinker"]) == (th == "on")], rng)
            if u["n"]:
                M.append(met(f"arrival rate {x}, thinker {th}", u["rate"], u["n"], u["bodies"], u["ci"]))
    p = S.get(a.arm)
    for c in a.controls.split(","):
        q = S.get(c)
        if p is None or q is None or p["bs"] is None or q["bs"] is None:
            comp[c] = "inconclusive"
            M.append(met(f"{a.arm} - {c}", None, bar=f">= +{BAR_PP:g} and CI90 > 0", ok=None))
            continue
        diff, bs = p["rate"] - q["rate"], p["bs"] - q["bs"]
        ci = (np.percentile(bs, 5), np.percentile(bs, 95))
        good = bool(diff >= BAR_PP and ci[0] > 0)
        comp[c] = "inconclusive" if not (exposure(p) and exposure(q)) else "pass" if good else "fail"
        M.append(met(f"{a.arm} - {c}", diff, p["n"] + q["n"], p["bodies"] + q["bodies"], ci, f">= +{BAR_PP:g} and CI90 > 0", good))
    verdict = "inconclusive" if "inconclusive" in comp.values() or not comp else "pass" if set(comp.values()) == {"pass"} else "fail"
    tab = {x: dict(collections.Counter(t["out"] for t in ts if t["arm"] == x)) for x in sorted({t["arm"] for t in ts}, key=str)}
    for x in arms:
        sx = [t for t in sel if t["arm"] == x and t["out"] in SCORED]
        tab[x] |= {"d0_median": r4(np.median([t["d0"] for t in sx])) if sx else None, "arrival_s_median": r4(np.median([t["ticks"] / a.hz for t in sx if t["out"] == "arrived"])) if any(t["out"] == "arrived" for t in sx) else None}
    res = {"cmd": "trials", "args": vars(a) | {"func": None}, "verdict": verdict, "comparisons": comp, "metrics": M, "outcomes": tab, "trials": ts}
    return res, f"trials: {verdict} " + json.dumps(comp) + "\n" + "\n".join(f"  {x}: rate {r4(S[x]['rate'])} CI90 {[r4(v) for v in S[x]['ci']] if S[x]['ci'] else None} n {S[x]['n']} bodies {S[x]['bodies']} {tab.get(x)}" for x in arms)


def spells(mask):
    t = np.flatnonzero(mask)
    return [(int(g[0]), int(g[-1])) for g in np.split(t, np.flatnonzero(np.diff(t) > 1) + 1)] if len(t) else []


def stuck(D, b):
    p, lv, al, T, t, n = D["pos"][:, b, [0, 2]], D["level"][:, b], D["alive"][:, b], D["T"], 0, 0
    while t < T - STUCK_L:
        if not al[t] or lv[t] <= 0 or (np.hypot(*(p[t:t + STUCK_L] - p[t]).T) > STUCK_R).any():
            t += 10
            continue
        bad = (np.hypot(*(p[t:] - p[t]).T) > STUCK_R) | (lv[t:] != lv[t]) | ~al[t:]
        k = int(np.argmax(bad)) if bad.any() else T - t
        if k < STUCK_L:
            t += 10
            continue
        n, t = n + k, t + k
    return n


def falls(D, b):
    y, lv, al = D["pos"][:, b, 1], D["level"][:, b], D["alive"][:, b]
    air, k = ((D["action"][:, b] & AIR) > 0) & al & (lv > 0), 0
    for s, e in spells(air):
        if 1 <= s and e + 1 < D["T"] and e - s <= FALL_AIR and al[s - 1] and al[e + 1] and lv[s - 1] == lv[e + 1] and y[s - 1] - y[e + 1] > FALL_DY:
            k += 1
    return k


def at_min(log, m, T):
    r = next((x for x in log if x.get("minutes", 0) >= m), None)
    return (min(int(r["tick"]), T - 1), False) if r is not None else (T - 1, True)


def minute(log):
    if not log:
        return {}
    last = log[-1] | (log[-1].get("deadlines") or {})
    tps = [r["tps"] for r in log if "tps" in r]
    out = {"minutes": last.get("minutes"), "tick": last.get("tick"), "tps_median": r4(np.median(tps)) if tps else None}
    out |= {k: last.get(k) for k in ("late", "decisions", "late_decisions", "controller_intervals", "held_intervals", "luna_asks", "luna_fx_asks", "verify_calls")}
    out["s2_weekly"] = [log[0].get("s2_weekly"), last.get("s2_weekly")]
    return out


def cmd_nav(a):
    rng, B_ = np.random.default_rng(a.seed), []
    spec, M, fleet = arm_spec(a.arms), [], {}
    for lab, run in runs_of(a.run):
        D, log = telem(run), jl(run / "log.jsonl")
        gm = {col(r["body"]): r.get("arm") for r in goal_rows(run)}
        lim, cens = at_min(log, a.by, D["T"])
        fleet[lab or run.name] = minute(log) | {"by_tick": lim, "by_censored": cens}
        for b in range(D["n"]):
            arm = lab or spec.get(b) or gm.get(b) or "all"
            sp = []
            for s, e in spells(D["level"][:, b] == a.level):
                dist = np.hypot(D["pos"][s:e + 1, b, 0] - a.target[0], D["pos"][s:e + 1, b, 2] - a.target[1])
                ok, dd = np.flatnonzero(D["alive"][s:e + 1, b] & (dist < a.region)), np.flatnonzero(D["dead0"][s:e + 1, b])
                hit = len(ok) and (not len(dd) or ok[0] < dd[0])
                sp.append({"t": s, "reached": bool(hit), "s": ok[0] / a.hz if hit else None, "by": s <= lim and hit and s + ok[0] <= lim})
            live = int((D["alive"][:, b] & (D["level"][:, b] > 0)).sum())
            B_.append({"key": f"{lab or run.name}:{b}", "arm": arm, "entered": bool(sp), "spells": sp, "by": any(x["by"] for x in sp), "live": live, "stuck": stuck(D, b), "falls": falls(D, b), "deaths": int(D["dead0"][:, b].sum())})
    for x in sorted({b["arm"] for b in B_}, key=str):
        bs = [b for b in B_ if b["arm"] == x]
        v, ci, _ = ratio([b["by"] for b in bs], [1] * len(bs), rng)
        M.append(met(f"{x}: P(objective region by {a.by:g} min)", v, len(bs), len(bs), ci))
        v, ci, _ = ratio([sum(s["reached"] for s in b["spells"]) for b in bs], [len(b["spells"]) for b in bs], rng)
        M.append(met(f"{x}: course entries reaching the region", v, sum(len(b["spells"]) for b in bs), sum(b["entered"] for b in bs), ci))
        q, ci = quant([[s["s"] for s in b["spells"] if s["reached"]] for b in bs], 50, rng)
        M.append(met(f"{x}: median s from course entry to the region", q, sum(s["reached"] for b in bs for s in b["spells"]), sum(any(s["reached"] for s in b["spells"]) for b in bs), ci))
        h = [b["live"] / (3600 * a.hz) for b in bs]
        v, ci, _ = ratio([b["stuck"] for b in bs], [b["live"] for b in bs], rng)
        M.append(met(f"{x}: stuck fraction of live ticks", v, sum(b["live"] for b in bs), len(bs), ci))
        for k in ("falls", "deaths"):
            v, ci, _ = ratio([b[k] for b in bs], h, rng)
            M.append(met(f"{x}: {k} per body-hour", v, sum(b[k] for b in bs), len(bs), ci))
    for name, f in fleet.items():
        dec, late, iv, held = (f.get(k) for k in ("decisions", "late_decisions", "controller_intervals", "held_intervals"))
        M.append(met(f"fleet {name}: tps median", f["tps_median"]))
        M.append(met(f"fleet {name}: tick at {a.by:g} min", f"{f['by_tick']}" + (f" (run ended at {f.get('minutes')} min: censored)" if f["by_censored"] else "")))
        if dec:
            M.append(met(f"fleet {name}: late decisions", late / dec, dec, None, cp90(late, dec), f"<= {LATE_BAR:g}", late / dec <= LATE_BAR))
            M.append(met(f"fleet {name}: held intervals", held / max(iv, 1), iv, None, cp90(held, iv) if iv else None, f"<= {HELD_BAR:g}", held / max(iv, 1) <= HELD_BAR))
        elif f.get("late") is not None and f.get("tick"):
            M.append(met(f"fleet {name}: late ticks (lock-step --hz)", f["late"] / f["tick"], f["tick"], None, cp90(f["late"], f["tick"]), f"<= {LATE_BAR:g}", f["late"] / f["tick"] <= LATE_BAR))
        else:
            M.append(met(f"fleet {name}: deadlines", "no deadline clock in this run (lock-step)"))
        M.append(met(f"fleet {name}: thinker budget (luna asks / fx asks / verify calls / weekly)", f"{f.get('luna_asks')} / {f.get('luna_fx_asks')} / {f.get('verify_calls')} / {f.get('s2_weekly')}"))
    res = {"cmd": "nav", "args": vars(a) | {"func": None}, "metrics": M, "fleet": fleet, "bodies": B_}
    return res, "nav:\n" + "\n".join(f"  {m['name']}: {m['value']} n {m['n']} bodies {m['bodies']} CI90 {m['ci90']}" + (f" bar {m['bar']} {'PASS' if m['pass'] else 'FAIL'}" if m["bar"] else "") for m in M)


def tel_ok(D, b, t):
    return b is not None and b < D["n"] and 0 <= t < D["T"] and D["level"][t, b] >= 0 and np.isfinite(D["cam"][t, b]).all() and np.isfinite(D["pos"][t, b]).all()


def cmd_local3d(a):
    rng, M = np.random.default_rng(a.seed), []
    ents_truth = json.load(open(a.truth)) if a.truth else {}
    E = collections.defaultdict(lambda: collections.defaultdict(list))
    agg = {"windows": 0, "scored": 0, "cut": 0, "why": collections.Counter(), "cov": [], "links": collections.defaultdict(list), "scale": collections.defaultdict(list), "unknown_ents": 0}
    for lab, run in runs_of(a.run):
        D, name = telem(run), lab or run.name
        rows = jl(a.rows) if a.rows else jl(run / "local3d.jsonl")
        goals = {r.get("trial"): truth(r, D) for r in goal_rows(run)}
        W, fits = collections.defaultdict(list), {}
        for r in rows:
            if r.get("kind") == "local3d":
                W[(col(r["body"]), r["window"])].append(r)
        for (b, w), rs in W.items():
            key = f"{name}:{b}"
            rs = sorted((r for r in rs if tel_ok(D, b, int(r["tick"]))), key=lambda r: r["tick"])
            agg["windows"] += 1
            if not rs:
                agg["why"]["no telemetry"] += 1
                continue
            tk = np.array([int(r["tick"]) for r in rs])
            C = D["cam"][tk, b].astype(float)
            jump = np.linalg.norm(np.diff(C, axis=0), axis=1) > CUT_CAM + CUT_TICK * (np.diff(tk) - 1) if len(tk) > 1 else np.zeros(0, bool)
            agg["cut"] += int(jump.any() or len(set(D["level"][tk, b].tolist())) > 1)
            for r in rs:
                tm = r.get("times") or {}
                if tm.get("publish") is not None and tm.get("capture") is not None:
                    E["queue_s"][key].append(float(tm["publish"]) - float(tm["capture"]))
            meas = [j for j, r in enumerate(rs) if r.get("status", "measurement") == "measurement" and r.get("cam") is not None]
            pre = meas[:max(3, math.ceil(PREFIX * len(meas)))]
            G, why = fit([rs[j]["cam"] for j in pre], C[pre])
            agg["why"][why] += 1
            if G is None:
                continue
            agg["scored"] += 1
            A, c = G
            s = np.linalg.norm(A[:, 0])
            fits[(b, w)] = (A, c, s)
            for j, r in enumerate(rs):
                t, P, Ct = int(r["tick"]), D["pos"][int(r["tick"]), b].astype(float), C[j]
                cw = None if r.get("cam") is None else np.asarray(r["cam"], float)
                if cw is not None and j in meas and j > pre[-1]:
                    E["cam_heldout"][key].append(np.linalg.norm(A @ cw + c - Ct))
                if r.get("self") is None or not D["alive"][t, b]:
                    continue
                sw = np.asarray(r["self"], float)
                E["avatar_abs"][key].append(np.linalg.norm(A @ sw + c - P))
                if cw is not None:
                    E["avatar_rel"][key].append(np.linalg.norm(A @ (sw - cw) - (P - Ct)))
                    E[f"avatar_rel_{r.get('status', 'measurement')}"][key].append(E["avatar_rel"][key][-1])
                g = r.get("goal")
                if g and goals.get(g.get("trial"), (None, None))[0] == int(D["level"][t, b]):
                    E["goal_offset"][key].append(np.linalg.norm(A @ (np.asarray(g["xyz"], float) - sw) - (goals[g["trial"]][1] - P)))
                for eid, xyz in (r.get("ents") or {}).items():
                    tr = ents_truth.get(eid)
                    if tr is None or int(tr["level"]) != int(D["level"][t, b]):
                        agg["unknown_ents"] += 1
                        continue
                    E["entity_offset"][key].append(np.linalg.norm(A @ (np.asarray(xyz, float) - sw) - (np.asarray(tr["xyz"], float) - P)))
        for r in rows:
            if r.get("kind") != "link3d":
                continue
            b, key = col(r["body"]), f"{name}:{col(r['body'])}"
            prev, cur = fits.get((b, r["prev"])), W.get((b, r["window"]), [])
            if prev is None:
                agg["links"]["unfitted prev"].append(1)
                continue
            S = h4(r["S"])
            e = [np.linalg.norm(prev[0] @ (S[:3, :3] @ np.asarray(x["cam"], float) + S[:3, 3]) + prev[1] - D["cam"][int(x["tick"]), b]) for x in cur if tel_ok(D, b, int(x["tick"]))]
            if e:
                E["link"][key].append(float(np.median(e)))
            if (b, r["window"]) in fits:
                agg["scale"][key].append(abs(math.log(fits[(b, r["window"])][2] / (prev[2] * np.cbrt(abs(np.linalg.det(S[:3, :3])))))))
        per = collections.defaultdict(list)
        for r in rows:
            if r.get("kind") == "local3d":
                per[col(r["body"])].append((int(r["tick"]), r.get("self") is not None))
        for b, xs in sorted(per.items()):
            tk = np.array([t for t, _ in xs])
            span = np.arange(tk.min(), min(tk.max() + 1, D["T"]))
            span = span[D["alive"][span, b] & (D["level"][span, b] > 0)]
            agg["cov"].append((f"{name}:{b}", int(np.isin(span, [t for t, h in xs if h]).sum()), len(span)))
    bars = LOCAL_BARS
    for nm, q, bar in (("avatar_rel", 50, bars["avatar_rel_med"]), ("avatar_rel", 95, bars["avatar_rel_p95"]), ("avatar_abs", 50, None), ("avatar_rel_measurement", 50, None), ("avatar_rel_prediction", 50, None),
                       ("goal_offset", 50, bars["goal_offset_med"]), ("entity_offset", 50, bars["entity_offset_med"]), ("cam_heldout", 50, None), ("link", 50, bars["link_med"]), ("queue_s", 50, None), ("queue_s", 95, bars["queue_p95_s"])):
        g = E.get(nm, {})
        v, ci = quant(list(g.values()), q, rng)
        M.append(met(f"{nm} {'median' if q == 50 else f'p{q}'}", v, sum(len(x) for x in g.values()), len(g), ci, None if bar is None else f"<= {bar:g}", None if bar is None or v is None else bool(v <= bar)))
    v, ci = quant(list(agg["scale"].values()), 50, rng)
    M.append(met("|log scale ratio| across links, median", v, sum(len(x) for x in agg["scale"].values()), len(agg["scale"]), ci))
    v, ci, _ = ratio([c[1] for c in agg["cov"]], [c[2] for c in agg["cov"]], rng)
    M.append(met("coverage (live ticks with a self estimate)", v, sum(c[2] for c in agg["cov"]), len(agg["cov"]), ci, f">= {bars['coverage']:g}", None if v is None else bool(v >= bars["coverage"])))
    M.append(met("windows spanning a cut", agg["cut"], agg["windows"], None, cp90(agg["cut"], agg["windows"]), "== 0", agg["cut"] == 0))
    M.append(met("windows scored (prefix Sim(3) fitted)", agg["scored"], agg["windows"], None, cp90(agg["scored"], agg["windows"])))
    res = {"cmd": "local3d", "args": vars(a) | {"func": None}, "metrics": M, "unscored": dict(agg["why"]), "links_unfitted": len(agg["links"]["unfitted prev"]), "entities_without_truth": agg["unknown_ents"]}
    return res, "local3d:\n" + "\n".join(f"  {m['name']}: {m['value']} n {m['n']} bodies {m['bodies']} CI90 {m['ci90']}" + (f" bar {m['bar']} {'PASS' if m['pass'] else 'FAIL'}" if m["bar"] else "") for m in M) + f"\n  unscored windows {dict(agg['why'])}"


def map_events(p):
    p = Path(p)
    p = p / "log.json" if p.is_dir() else p
    return json.loads(p.read_text()) if p.suffix == ".json" else jl(p)


def merge_eval(ev, D):
    kf, poses = {}, collections.defaultdict(list)
    for e in ev:
        if e["kind"] == "keyframe" and (e["kid"] not in kf or e.get("version", 0) > kf[e["kid"]].get("version", 0)):
            kf[e["kid"]] = e
        if e["kind"] in ("keyframe", "pose_update"):
            poses[e["kid"]].append((int(e["tick"]), int(e.get("version", 0)), h4(e["T"])))
    sub = collections.defaultdict(list)
    for k, e in kf.items():
        b, t = col(e["body"]), int(e["tick"])
        if tel_ok(D, b, t):
            sub[e["submap"]].append((k, b, t))

    def centres(s, at):
        out = []
        for k, b, t in sub.get(s, []):
            ps = sorted((p for p in poses[k] if p[0] <= max(at, t)), key=lambda p: p[:2]) or sorted(poses[k], key=lambda p: p[:2])
            out.append((ps[-1][2][:3, 3], D["cam"][t, b].astype(float), int(D["level"][t, b]), b, t))
        return out

    def level_fit(cs):
        lv = collections.Counter(c[2] for c in cs).most_common(1)
        cs = [c for c in cs if lv and c[2] == lv[0][0]]
        G, why = fit([c[0] for c in cs], [c[1] for c in cs]) if cs else (None, "few")
        return G, why, (lv[0][0] if lv else None)
    gone = {e["id"]: int(e["tick"]) for e in ev if e["kind"] == "constraint_retract"}
    out = []
    for c in (e for e in ev if e["kind"] == "constraint_add"):
        t, S = int(c["tick"]), h4(c["S_ab"])
        ca, cb = centres(c["submap_a"], t), centres(c["submap_b"], t)
        rec = {"id": c["id"], "a": c["submap_a"], "b": c["submap_b"], "tick": t, "retracted": gone.get(c["id"]), "bodies": sorted({x[3] for x in ca + cb})}
        if ca and cb:
            rec["cand_d"] = r4(min(np.linalg.norm(x[1] - y[1]) for x in ca for y in cb))
            rec["closure"] = bool({x[3] for x in ca} != {y[3] for y in cb} or abs(np.mean([x[4] for x in ca]) - np.mean([y[4] for y in cb])) >= REV_GAP)
        Ga, wa, la = level_fit(ca)
        Gb, wb, lb = level_fit(cb)
        if Ga is not None:
            G, M_, moved, lv_fit, own = Ga, S, cb, la, ca
        elif Gb is not None:
            G, M_, moved, lv_fit, own = Gb, np.linalg.inv(S), ca, lb, cb
        else:
            out.append(rec | {"scored": False, "why": f"{wa}/{wb}"})
            continue
        if any(x[2] != lv_fit for x in moved):
            out.append(rec | {"scored": True, "err": None, "false": True, "catastrophic": True, "why": "other level"})
            continue
        A, t0 = G
        err = float(np.median([np.linalg.norm(A @ (M_[:3, :3] @ x[0] + M_[:3, 3]) + t0 - x[1]) for x in moved]))
        own_err = float(np.median([np.linalg.norm(A @ x[0] + t0 - x[1]) for x in own]))
        out.append(rec | {"scored": True, "err": r4(err), "own_err": r4(own_err), "false": err > MERGE_ERR, "catastrophic": err > CATASTROPHE})
    return out, sub


def revisits(sub, D, cons):
    pts = sorted(((b, t, s, D["cam"][t, b].astype(float), int(D["level"][t, b])) for s, xs in sub.items() for _, b, t in xs), key=lambda x: (x[0], x[1]))
    grid = collections.defaultdict(list)
    for p in pts:
        grid[(p[4], *np.floor(p[3] / REV_D).astype(int).tolist())].append(p)
    ok = collections.defaultdict(list)
    for c in cons:
        if c.get("scored") and not c["false"]:
            ok[c["a"]].append((c["b"], c["tick"]))
            ok[c["b"]].append((c["a"], c["tick"]))
    ev, cur = [], None
    for b, t, s, C, lv in pts:
        c0 = np.floor(C / REV_D).astype(int)
        near = (q for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for q in grid.get((lv, c0[0] + dx, c0[1] + dy, c0[2] + dz), ()))
        mt = {s2 for b2, t2, s2, C2, l2 in near if s2 != s and (b2 != b or t2 <= t - REV_GAP) and t2 <= t and np.linalg.norm(C2 - C) <= REV_D}
        if not mt:
            continue
        if cur is not None and cur["body"] == b and t - cur["t1"] <= REV_RUN:
            cur["t1"], cur["subs"], cur["matched"] = t, cur["subs"] | {s}, cur["matched"] | mt
        else:
            cur = {"body": b, "t0": t, "t1": t, "subs": {s}, "matched": mt}
            ev.append(cur)
    for e in ev:
        e["found"] = any(o in e["matched"] and tk <= e["t1"] + REV_LAG for s in e["subs"] for o, tk in ok[s])
    return ev


def cmd_merges(a):
    rng, M = np.random.default_rng(a.seed), []
    lab, run = runs_of(a.run)[0]
    D = telem(run)
    cons, sub = merge_eval(map_events(a.map), D)
    allc = [c | {"run": lab or run.name} for c in cons]
    allr = [e | {"key": f"{lab or run.name}:{e['body']}", "subs": sorted(e["subs"]), "matched": sorted(e["matched"])} for e in revisits(sub, D, cons)]
    sc = [c for c in allc if c["scored"]]
    for nm, cs in (("all constraints", sc), ("closures", [c for c in sc if c.get("closure")])):
        k, n, bodies = sum(c["false"] for c in cs), len(cs), len({(c["run"], b) for c in cs for b in c["bodies"]})
        M.append(met(f"false merges by transform error > {MERGE_ERR:g} u, {nm}", k, n, bodies, cp90(k, n)))
        kc = sum(c["catastrophic"] for c in cs)
        M.append(met(f"catastrophic false merges (> {CATASTROPHE:g} u or another level), {nm}", kc, n, bodies, cp90(kc, n), f"0 among >= {MIN_CLOSURES}" if nm == "closures" else None,
                     (kc == 0 and n >= MIN_CLOSURES) if nm == "closures" else None))
    fl = [c for c in sc if c["false"]]
    M.append(met("false merges later retracted", sum(c["retracted"] is not None for c in fl), len(fl), None, cp90(sum(c["retracted"] is not None for c in fl), len(fl))))
    lat = [c["retracted"] - c["tick"] for c in fl if c["retracted"] is not None]
    M.append(met("median ticks from a false merge to its retraction", float(np.median(lat)) if lat else None, len(lat)))
    good = [c for c in sc if not c["false"]]
    M.append(met("correct constraints retracted", sum(c["retracted"] is not None for c in good), len(good), None, cp90(sum(c["retracted"] is not None for c in good), len(good))))
    dist_true = [c for c in sc if c.get("cand_d") is not None and c["cand_d"] <= MERGE_ERR * 2]
    M.append(met(f"false merges a candidate-distance rule (<= {MERGE_ERR * 2:g} u) would call true", sum(c["false"] for c in dist_true), len(dist_true)))
    keys = sorted({e["key"] for e in allr})
    v, ci, _ = ratio([sum(e["found"] for e in allr if e["key"] == k) for k in keys], [sum(e["key"] == k for e in allr) for k in keys], rng)
    M.append(met(f"revisit recall (telemetry revisit within {REV_D:g} u, correct direct constraint within {REV_LAG} ticks)", v, len(allr), len(keys), ci))
    M.append(met("constraints unscored (degenerate submap fits)", len(allc) - len(sc), len(allc)))
    res = {"cmd": "merges", "args": vars(a) | {"func": None}, "metrics": M, "constraints": allc, "revisits": [{k: v for k, v in e.items()} for e in allr]}
    return res, "merges:\n" + "\n".join(f"  {m['name']}: {m['value']} n {m['n']} bodies {m['bodies']} CI90 {m['ci90']}" + (f" bar {m['bar']} {'PASS' if m['pass'] else 'FAIL'}" if m["bar"] else "") for m in M)


def hits(path, rel):
    out = []
    for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        for kind, pat in PATTERNS:
            if re.search(pat, line):
                out.append({"file": rel, "line": i, "kind": kind, "text": line.strip()[:200], "h": hashlib.sha1(line.strip().encode()).hexdigest()[:10]})
                break
    return out


def scan_artifact(p):
    found, mention = [], []

    def look(name, blob):
        m = re.search(ART_FAIL, blob, re.I)
        if m:
            found.append(f"{name}: ...{blob[max(0, m.start() - 40):m.end() + 40].decode(errors='replace')}...")
        if re.search(rb"telemetry", blob, re.I) and not found:
            mention.append(name)
    try:
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for i in z.infolist():
                    stem = Path(i.filename).stem
                    if p.suffix == ".npz" and stem in ART_FIELDS:
                        found.append(f"{p}:{i.filename}: telemetry field name")
                    if re.search(r"/data/\d+$", i.filename) or i.file_size > 64 << 20:
                        continue
                    look(f"{p}:{i.filename}", z.read(i))
        else:
            with open(p, "rb") as fh:
                look(str(p), fh.read(64 << 20))
    except Exception as e:
        found.append(f"{p}: unreadable ({type(e).__name__}), provenance unknown")
    return found, mention


def in_loop(root):
    names, todo, seen = {f.stem for f in (root / "scripts").glob("*.py")}, ["drive", "play"], set()
    while todo:
        x = todo.pop()
        if x in seen or x not in names:
            continue
        seen.add(x)
        todo += re.findall(r"^\s*(?:from|import)\s+(\w+)", (root / "scripts" / f"{x}.py").read_text(errors="replace"), re.M)
    return {f"scripts/{x}.py" for x in seen}


def cmd_leaks(a):
    root = Path(a.root)
    allow = dict(SCORING) | {x: "allowed by the launcher" for x in a.allow}
    H, pinned_seen, loop = [], collections.Counter(), in_loop(root)
    for d in ("couch", "scripts"):
        for f in sorted((root / d).rglob("*.py")):
            rel = f.relative_to(root).as_posix()
            if "/tests/" in rel or rel in allow:
                continue
            for h in hits(f, rel):
                pin = PINNED.get(rel, ("", {}))[1]
                pinned_seen[(rel, h["h"])] += 1
                h["pinned"] = pinned_seen[(rel, h["h"])] <= pin.get(h["h"], 0)
                h["where"] = "in-loop" if rel.startswith("couch/") or rel in loop else "off-loop script"
                H.append(h)
    bad = [h for h in H if not h["pinned"]]
    arts, ments = [], []
    for d in [root / "couch" / "configs"] + [Path(x) for x in a.artifacts]:
        for f in ([d] if d.is_file() else sorted(x for x in d.rglob("*") if x.is_file())):
            fo, me = scan_artifact(f)
            arts += fo
            ments += me
    if a.print_pins:
        pins = collections.defaultdict(collections.Counter)
        for h in H:
            pins[h["file"]][h["h"]] += 1
        print(json.dumps({k: dict(v) for k, v in sorted(pins.items())}, indent=1))
    ok = not bad and not arts
    M = [met("telemetry reads outside the scoring scripts and the reviewed recorder lines", len(bad), None, None, None, "== 0", not bad), met("artifacts whose provenance names telemetry", len(arts), None, None, None, "== 0", not arts)]
    res = {"cmd": "leaks", "args": vars(a) | {"func": None}, "verdict": "pass" if ok else "FAIL", "metrics": M, "hits": bad, "pinned": [h for h in H if h["pinned"]], "artifacts": arts, "mentions": ments, "allowed": allow}
    txt = [f"leaks: {'pass' if ok else 'FAIL'}: {len(bad)} unreviewed telemetry reads in code ({sum(h['where'] == 'in-loop' for h in bad)} in-loop), {len(arts)} artifacts naming telemetry; "
           f"{sum(h['pinned'] for h in H)} reviewed recorder lines; allowed files {sorted(allow)}"]
    txt += [f"  LEAK {h['where']} {h['file']}:{h['line']} [{h['kind']}] {h['text']}" for h in sorted(bad, key=lambda h: (h["where"], h["file"], h["line"]))] + [f"  LEAK artifact {x}" for x in arts] + [f"  mention (not failing) {x}" for x in ments[:20]]
    return res, "\n".join(txt)


def cmd_report(a):
    R = [json.load(open(p)) for p in a.inputs]
    L = ["# RUN3D evaluation report", "", "Telemetry is used here for scoring only. Every number carries n (trials, ticks, constraints or events), bodies and a body-clustered bootstrap CI90 (Clopper-Pearson for counts of rare events).", ""]
    for r in R:
        if r["cmd"] == "trials":
            L += [f"**Primary (20-s remembered-goal arrival, {r['args']['arm']} vs {r['args']['controls']}): {r['verdict'].upper()}** {json.dumps(r['comparisons'])}", ""]
        if r["cmd"] == "leaks":
            L += [f"**Leak audit: {r['verdict']}**", ""]
    for r in R:
        L += [f"## {r['cmd']}", "", "| metric | value | n | bodies | CI90 | bar | pass |", "|---|---|---|---|---|---|---|"]
        L += [f"| {m['name']} | {m['value']} | {m['n'] if m['n'] is not None else '-'} | {m['bodies'] if m['bodies'] is not None else '-'} | {m['ci90'] if m['ci90'] is not None else '-'} | {m['bar'] or '-'} | {'-' if m['pass'] is None else 'PASS' if m['pass'] else 'FAIL'} |" for m in r["metrics"]]
        if r["cmd"] == "trials":
            L += ["", "Outcomes per arm (scored = arrived + death + timeout + superseded; trivial starts within the radius, censored and unscorable trials are excluded and listed): " + json.dumps(r["outcomes"])]
        if r["cmd"] == "local3d":
            L += ["", f"Unscored windows by reason: {json.dumps(r['unscored'])}; links with an unfitted previous window {r['links_unfitted']}; entity estimates without an evaluation truth {r['entities_without_truth']}."]
        if r["cmd"] == "leaks":
            L += [""] + [f"- LEAK {h['where']} {h['file']}:{h['line']} `{h['text']}`" for h in r["hits"]] + [f"- LEAK artifact {x}" for x in r["artifacts"]]
        L.append("")
    Path(a.out).write_text("\n".join(L) + "\n")
    return {"cmd": "report", "out": a.out}, f"wrote {a.out}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="RUN3D evaluator (telemetry scoring only, separate from couch/)", epilog="schemas: " + " || ".join(f"{k}: {v}" for k, v in SCHEMAS.items()))
    sp = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run", action="append", default=[], help="run dir, or ARM=dir when the whole fleet is one arm (repeatable)")
    common.add_argument("--out", default="", help="write the JSON result here")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--hz", type=float, default=HZ)
    p = sp.add_parser("trials", parents=[common])
    p.add_argument("--goals", default="", help="goal3d JSONL instead of <run>/goal3d.jsonl")
    p.add_argument("--radius", type=float, default=R_ARRIVE)
    p.add_argument("--horizon", type=float, default=HORIZON_S)
    p.add_argument("--arm", default="A")
    p.add_argument("--controls", default="J,S")
    p.add_argument("--source", default="all", help="all | schedule | thinker")
    p.add_argument("--thinker", default="all", choices=("all", "on", "off"))
    p.set_defaults(func=cmd_trials)
    p = sp.add_parser("nav", parents=[common])
    p.add_argument("--arms", default="", help="A:0-13,J:14-27,S:28-39 (else ARM=dir, else the goal3d rows' arms)")
    p.add_argument("--level", type=int, default=LEVEL)
    p.add_argument("--target", type=lambda s: tuple(float(x) for x in s.split(",")), default=TARGET)
    p.add_argument("--region", type=float, default=REGION)
    p.add_argument("--by", type=float, default=BY_MIN)
    p.set_defaults(func=cmd_nav)
    p = sp.add_parser("local3d", parents=[common])
    p.add_argument("--rows", default="", help="local3d JSONL instead of <run>/local3d.jsonl")
    p.add_argument("--truth", default="", help="evaluation-only JSON {eid: {level, xyz}} for entity offsets")
    p.set_defaults(func=cmd_local3d)
    p = sp.add_parser("merges", parents=[common])
    p.add_argument("--map", required=True, help="map dir (log.json) or event JSONL")
    p.set_defaults(func=cmd_merges)
    p = sp.add_parser("report")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_report)
    p = sp.add_parser("leaks")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--allow", action="append", default=[], help="another reviewed evaluation-only script (repo-relative); named in the pre-registration")
    p.add_argument("--artifacts", nargs="*", default=[], help="checkpoints, caches and prompts the run loads")
    p.add_argument("--out", default="")
    p.add_argument("--print-pins", action="store_true")
    p.set_defaults(func=cmd_leaks)
    p = sp.add_parser("schema")
    p.set_defaults(func=lambda a: ({"cmd": "schema", "schemas": SCHEMAS}, "\n\n".join(f"{k}: {v}" for k, v in SCHEMAS.items())))
    a = ap.parse_args(argv)
    res, txt = a.func(a)
    print(txt)
    if getattr(a, "out", "") and a.cmd != "report":
        Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if a.cmd == "leaks" and res["verdict"] != "pass":
        sys.exit(1)
    return res


if __name__ == "__main__":
    if not {"-h", "--help"} & set(__import__("sys").argv) and f"/runs/lab/{__import__('os').environ.get('LAB_CARD', '-')}/" not in str(__import__("pathlib").Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
