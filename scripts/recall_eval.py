import json, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch.agent.archive import Archive
from couch.agent.recall import Recall
sys.path.insert(1, "/home/yezus/agent/runs/s5/learner/eval")
from common import STORES, telem, tile

OUT = Path("/home/yezus/agent/runs/s5/recall")
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda:0")
torch.cuda.set_per_process_memory_fraction(3.5 / 23.5, 0)
SETS = {"stake": "approach_tether_stake", "bars": "reach_barred_star_enclosure", "enter": "enter_bob_omb_battlefield"}
NPAIR = {"stake": 100, "bars": 100, "enter": 50, "own": 250, "near": 50}
rng = np.random.default_rng(0)
FULL = sys.argv[1:] == ["13"]
use = list(range(len(STORES))) if FULL else [i for i, s in enumerate(STORES) if telem(i) is not None]
A = Archive([str(Path("/home/yezus/agent") / STORES[i]) for i in use])
si = dict(enumerate(use))
IX = OUT / ("index13.pt" if FULL else "index11.pt")
t0 = time.time()
if IX.exists():
    rec = Recall(A, DEV, split=None if FULL else "train", build=False)
    rec.load(torch.load(IX, weights_only=False))
else:
    rec = Recall(A, DEV, split=None if FULL else "train")
    torch.save(rec.state(), IX)
print("index", rec.stats(), round(time.time() - t0, 1), "s", flush=True)

T = {i: telem(si[i]) for i in range(len(A.runs))}
def tel(s, r, b):
    D = T[s]
    if D is None:
        return np.full(np.shape(r), -1), np.full(np.shape(r) + (3,), np.nan)
    ok = (r < D["T"])
    r = np.minimum(r, D["T"] - 1)
    return np.where(ok, D["level"][r, b], -1), np.where(ok[..., None], D["pos"][r, b], np.nan)
NL = np.full(rec.N, -1, np.int16)
NP = np.full((rec.N, 3), np.nan, np.float32)
for s in range(len(A.runs)):
    m = rec.S == s
    NL[m], NP[m] = tel(s, rec.R[m], rec.B[m])
xz = lambda p: np.asarray(p)[..., [0, 2]]

def far(u, v):
    has = (NL[u] >= 0) & (NL[v] >= 0)
    u, v = u[has], v[has]
    return np.where(NL[u] == NL[v], np.hypot(*(xz(NP[u]) - xz(NP[v])).T), np.inf), int((~has).sum())
fin = lambda x: {"n": int(len(x)), "median_u": round(float(np.median(x)), 1) if len(x) else None, "over_300": round(float((x > 300).mean()), 4) if len(x) else None, "over_1000": round(float((x > 1000).mean()), 4) if len(x) else None, "other_level": round(float(np.isinf(x).mean()), 4) if len(x) else None}

def edges():
    j = np.flatnonzero(rec.jmp)
    dj, nj = far(j, rec.nxt[j])
    dr, nr = far(rec.pairs[:, 0], rec.pairs[:, 1])
    t = np.flatnonzero((rec.nxt >= 0) & ~rec.jmp)
    dt, nt = far(t, rec.nxt[t])
    return {"retrieval_kept": fin(dr) | {"unscored_no_telemetry": nr}, "jump_edges": fin(dj) | {"unscored_no_telemetry": nj, "level_change": round(float(np.isinf(dj).mean()), 4) if len(dj) else None},
            "temporal_non_jump": fin(dt) | {"unscored_no_telemetry": nt}}

if FULL:
    res = json.load(open(OUT / "results.json")) if (OUT / "results.json").exists() else {}
    res["index13"] = {"stores": [STORES[i] for i in use], "bodies": "all", "stats": rec.stats(), "state_file": str(IX), "state_mb": round(IX.stat().st_size / 2 ** 20, 1), "edges": edges()}
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    print(json.dumps(res["index13"], indent=1), flush=True)
    held = np.zeros(rec.N, bool)
    for s in range(len(A.runs)):
        m = rec.S == s
        held[m] = np.isin(rec.B[m], A.bodies["held"][s])
    rec.F[torch.as_tensor(np.flatnonzero(held), device=DEV)] = 0
    for x in (rec.nxt, rec.prv):
        x[held] = -1
        x[(x >= 0) & held[np.maximum(x, 0)]] = -1
    rec.pairs = rec.pairs[~held[rec.pairs].any(1)]
    rec.S = np.where(held, -1, rec.S).astype(np.int32)
    rec.lookup = {}
    rec.graph()
    print("held-out bodies masked", int(held.sum()), "nodes; retrieval edges left", len(rec.pairs), flush=True)
SUF = "13" if FULL else ""

if FULL:
    use11 = [i for i, x in enumerate(STORES) if telem(i) is not None]
    pairs = []
    for p in json.load(open(OUT / "perpair.json"))["pairs"]:
        st = A.where[str((Path("/home/yezus/agent") / STORES[use11[p["start"][0]]]).resolve())]
        pairs.append(p | {"start": (st, *p["start"][1:]), "sp": np.array(p["sp"]), "gp": np.array(p["gp"])})
else:
    def held_ticks(s, level):
        run, D = A.runs[s], T[s]
        R = min(run.R, D["T"])
        hb = A.bodies["held"][s]
        ok = D["ok"][:R][:, hb] & (D["level"][:R][:, hb] == level) & ~run.scene[:R][:, hb]
        r, j = np.nonzero(ok)
        return np.stack([np.full(len(r), s), r, hb[j]], 1)

    course = np.concatenate([held_ticks(s, 9) for s in range(len(A.runs))])
    castle = np.concatenate([held_ticks(s, 6) for s in range(len(A.runs))])
    pairs, EX = [], {}
    for name, slug in SETS.items():
        g = json.load(open(f"/home/yezus/agent/runs/s5/goals/{slug}.json"))
        ex = []
        for e in g["exemplars"]:
            s = A.where[str((Path("/home/yezus/agent") / e["run"] / "store").resolve())]
            lv, p = tel(s, np.array(e["tick"]), np.array(e["body"]))
            ex.append((s, int(e["tick"]), int(e["body"]), int(lv), p))
        EX[name] = ex
        if name == "enter":
            got = 0
            for _ in range(200000):
                if got >= NPAIR[name]:
                    break
                s, r, b = castle[rng.integers(len(castle))]
                run, D = A.runs[s], T[s]
                hi = min(r + 600, D["T"] - 1, int(run.lend[r, b]))
                lv = D["level"][r + 1:hi + 1, b]
                k = np.flatnonzero(lv == 9)
                if not len(k) or k[0] + 1 < 200 or (D["level"][r + 1:r + 1 + k[0], b] != 6).any():
                    continue
                e = r + k[0]
                x = ex[rng.integers(len(ex))]
                pairs.append({"set": name, "start": (int(s), int(r), int(b)), "goal": {"store": str(A.runs[x[0]].root), "row": x[1], "body": x[2]}, "gl": 9, "gp": xz(D["pos"][e, b]), "sl": 6, "sp": xz(D["pos"][r, b])})
                got += 1
        else:
            got = 0
            for _ in range(200000):
                if got >= NPAIR[name]:
                    break
                s, r, b = course[rng.integers(len(course))]
                x = ex[rng.integers(len(ex))]
                sp = xz(T[s]["pos"][r, b])
                if x[3] != 9 or np.hypot(*(sp - xz(x[4]))) < 300:
                    continue
                pairs.append({"set": name, "start": (int(s), int(r), int(b)), "goal": {"store": str(A.runs[x[0]].root), "row": x[1], "body": x[2]}, "gl": 9, "gp": xz(x[4]), "sl": 9, "sp": sp})
                got += 1
    got = 0
    for _ in range(200000):
        if got >= NPAIR["own"]:
            break
        s, r, b = course[rng.integers(len(course))]
        run, D = A.runs[s], T[s]
        lag = int(rng.integers(50, 301))
        q = r - lag
        if q < run.lbeg[r, b] or not D["ok"][q, b] or D["level"][q, b] != 9 or run.scene[q, b]:
            continue
        sp, gp = xz(D["pos"][r, b]), xz(D["pos"][q, b])
        if np.hypot(*(sp - gp)) < 300:
            continue
        pairs.append({"set": "own", "start": (int(s), int(r), int(b)), "goal": {"store": str(run.root), "row": int(q), "body": int(b)}, "gl": 9, "gp": gp, "sl": 9, "sp": sp, "lag": lag})
        got += 1
    ent = []
    for s in range(len(A.runs)):
        D, run = T[s], A.runs[s]
        R = min(run.R, D["T"]) - 1
        for b in A.bodies["held"][s]:
            lv = D["level"][:R + 1, b]
            for t in np.flatnonzero((lv[:-1] == 6) & (lv[1:] == 9) & D["ok"][:R, b]):
                ent.append((s, int(t), int(b)))
    for k in rng.permutation(len(ent)):
        if sum(p["set"] == "near" for p in pairs) >= NPAIR["near"]:
            break
        s, t, b = ent[k]
        run, D = A.runs[s], T[s]
        r = t - int(rng.integers(5, 21))
        if r < run.lbeg[t, b] or run.lend[r, b] < t or run.scene[r, b] or not D["ok"][r, b] or (D["level"][r:t + 1, b] != 6).any():
            continue
        x = EX["enter"][rng.integers(len(EX["enter"]))]
        pairs.append({"set": "near", "start": (int(s), int(r), int(b)), "goal": {"store": str(A.runs[x[0]].root), "row": x[1], "body": x[2]}, "gl": 9, "gp": xz(D["pos"][t, b]), "sl": 6, "sp": xz(D["pos"][r, b])})
    print("entries", len(ent), flush=True)
print("pairs", {k: sum(p["set"] == k for p in pairs) for k in NPAIR}, flush=True)
tok = np.stack([np.asarray(A.runs[p["start"][0]].v["tok"][p["start"][1], p["start"][2]]) for p in pairs])

def score(p, res):
    f, c = res
    d0 = float(np.hypot(*(p["sp"] - p["gp"])))
    if f is None:
        return {"path": False, "closer": False, "red": 0.0, "wrong": False, "d0": d0, "jump": False}
    v = f["node"]
    lv, sp = int(NL[v]), xz(NP[v])
    if lv < 0:
        return {"path": True, "closer": False, "red": 0.0, "wrong": False, "d0": d0, "sub": v, "at": f["at"], "conf": c, "step": np.inf, "jump": bool(f.get("jump")), "unscored": True}
    st = float(np.hypot(*(sp - p["sp"]))) if lv == p["sl"] else np.inf
    if p["set"] in ("enter", "near") and lv == 9:
        return {"path": True, "closer": True, "red": d0, "wrong": False, "d0": d0, "sub": v, "at": f["at"], "conf": c, "step": st, "jump": bool(f.get("jump"))}
    if lv != p["sl"]:
        return {"path": True, "closer": False, "red": 0.0, "wrong": True, "d0": d0, "sub": v, "at": f["at"], "conf": c, "step": st, "jump": bool(f.get("jump"))}
    d1 = float(np.hypot(*(sp - p["gp"])))
    return {"path": True, "closer": d1 < d0, "red": d0 - d1, "wrong": False, "d0": d0, "d1": d1, "sub": v, "at": f["at"], "conf": c, "step": st, "jump": bool(f.get("jump"))}

def run_variant(name, pr, temporal=True):
    rec.graph(pr, temporal)
    out, tcall = [], []
    for a in range(0, len(pairs), 40):
        g = [p["goal"] for p in pairs[a:a + 40]]
        q = torch.as_tensor(tok[a:a + 40])
        rec.subgoals(q, g)
        t = time.time()
        res = rec.subgoals(q, g)
        tcall.append((time.time() - t) / len(g))
        out += [score(p, x) for p, x in zip(pairs[a:a + 40], res)]
    return out, float(np.median(tcall))

json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()} for p in pairs], open(OUT / f"pairs{SUF}.json", "w"))
gp = rec.pairs.copy()
sh = gp.copy()
sh[:, 1] = rng.permutation(sh[:, 1])
tt = np.flatnonzero((rec.nxt >= 0) & ~rec.jmp)
strict = float(np.percentile(rec.cos(tt, rec.nxt[tt]), 10))
keep = (rec.cos(gp[:, 0], gp[:, 1]) >= strict) & (rec.guard(gp[:, 0], gp[:, 1]) >= strict)
st_pairs = gp[keep]
print("strict tie", strict, "keeps", int(keep.sum()), "of", len(gp), flush=True)
V = {}
for name, pr, tmp in (("full", gp, True), ("strict", st_pairs, True), ("shuffled", sh, True), ("temporal", np.zeros((0, 2), np.int64), True)):
    t = time.time()
    V[name], tc = run_variant(name, pr, tmp)
    print(name, "done", round(time.time() - t, 1), "s, per-body cached call", round(1000 * tc, 3), "ms", flush=True)
    V[name + "_tcall_ms"] = tc
rec.graph(gp)
fs, fn = rec.locate(rec.feats(torch.as_tensor(tok)), 1)
fw = []
for p, c, u in zip(pairs, fs[:, 0], fn[:, 0]):
    v, t = int(u), 0
    while t < 15 and rec.nxt[v] >= 0:
        t += rec.gap[v]
        v = int(rec.nxt[v])
    fw.append(score(p, ({"node": v, "at": int(u)}, float(c)) if c >= rec.tie else (None, 0.0)))
V["forward"], V["forward_tcall_ms"] = fw, 0.0

bodies = np.array([p["start"][0] * 1000 + p["start"][2] for p in pairs])
ub = np.unique(bodies)
def summary(res, sel):
    idx = np.flatnonzero(sel)
    def m(ix):
        r = [res[i] for i in ix if not res[i].get("unscored")]
        withp = [x for x in r if x["path"]]
        return [np.mean([x["closer"] for x in r]), np.median([x["red"] for x in r]), np.mean([not x["path"] for x in r]),
                np.mean([x["closer"] for x in withp]) if withp else np.nan, np.median([x["red"] for x in withp]) if withp else np.nan, np.mean([x["wrong"] for x in r]),
                np.median([x["step"] for x in withp]) if withp else np.nan, np.mean([x["step"] > 1000 for x in withp]) if withp else np.nan, np.mean([x["jump"] for x in r]), np.mean([x["closer"] and x.get("step", np.inf) <= 1000 for x in r]), np.mean([x["path"] and NL[x["sub"]] == 9 for x in r])]
    point = m(idx)
    bs = []
    groups = {u: idx[bodies[idx] == u] for u in np.unique(bodies[idx])}
    keys = list(groups)
    for _ in range(1000):
        pick = rng.choice(len(keys), len(keys))
        ix = np.concatenate([groups[keys[k]] for k in pick])
        bs.append(m(ix))
    bs = np.array(bs)
    names = ["closer", "median_reduction_u", "no_path", "closer_given_path", "median_reduction_given_path_u", "wrong_level", "median_step_u", "step_over_1000", "subgoal_before_jump", "closer_and_step_le_1000", "subgoal_on_course"]
    return {n: [round(float(point[k]), 3), round(float(np.nanpercentile(bs[:, k], 5)), 3), round(float(np.nanpercentile(bs[:, k], 95)), 3)] for k, n in enumerate(names)} | {"n": len(idx), "bodies": len(keys), "unscored": int(sum(bool(res[i].get("unscored")) for i in idx))}

sel = {"all": np.array([p["set"] != "near" for p in pairs])} | {k: np.array([p["set"] == k for p in pairs]) for k in NPAIR}
report = {"index": rec.stats(), "pairs": {k: int(v.sum()) for k, v in sel.items()}}
report["strict_tie"] = {"value": strict, "kept_edges": int(keep.sum())}
for name in ("full", "strict", "forward", "shuffled", "temporal"):
    report[name] = {k: summary(V[name], v) for k, v in sel.items()} | {"per_body_call_ms": round(1000 * V[name + "_tcall_ms"], 3)}

f = rec.feats(torch.as_tensor(tok))
sim, nb = rec.locate(f, 1)
loc = []
for p, s, n in zip(pairs, sim[:, 0], nb[:, 0]):
    ok = NL[n] == p["sl"]
    loc.append(np.nan if NL[n] < 0 else float(np.hypot(*(xz(NP[n]) - p["sp"]))) if ok else np.inf)
loc = np.array(loc)
sc = ~np.isnan(loc)
nloc, loc, conf_ok = int((~sc).sum()), loc[sc], (sim[:, 0] >= rec.tie)[sc]
report["localisation"] = {"unscored_no_telemetry": nloc, "median_u": round(float(np.median(loc)), 1), "within_300": round(float((loc < 300).mean()), 4), "wrong_level": round(float(np.isinf(loc).mean()), 4),
                          "confident_share": round(float(conf_ok.mean()), 4), "median_u_confident": round(float(np.median(loc[conf_ok])), 1), "within_300_confident": round(float((loc[conf_ok] < 300).mean()), 4)}

q = rng.choice(rec.N, 20000, replace=False)
v, i, ok = rec.knn(q)
qq, ii, vv = np.repeat(q, rec.k)[ok.ravel()], i.ravel()[ok.ravel()], v.ravel()[ok.ravel()]
mut = (vv >= rec.ksim[ii].min(1)) & (vv >= rec.tie)
qq, ii = qq[mut], ii[mut]
gd = rec.guard(qq, ii) >= rec.tie
dm = np.where(NL[qq] == NL[ii], np.hypot(*(xz(NP[qq]) - xz(NP[ii])).T), np.inf)
fin = lambda x: {"n": int(len(x)), "median_u": round(float(np.median(x)), 1) if len(x) else None, "over_300": round(float((x > 300).mean()), 4) if len(x) else None, "over_1000": round(float((x > 1000).mean()), 4) if len(x) else None, "other_level": round(float(np.isinf(x).mean()), 4) if len(x) else None}
report["edges"] = edges() | { "sample_mutual_before_guard": fin(dm), "sample_guard_kept": fin(dm[gd]), "sample_guard_cut": fin(dm[~gd])}

rt = []
for p in pairs[:20]:
    g = rec.goal(p["goal"])
    rec.routes.pop(g, None)
    t = time.time()
    rec.route(g)
    rt.append(time.time() - t)
report["timing"] = {"route_s_median": round(float(np.median(rt)), 3), "route_iters_last": rec.info.get("route_iters"), "build": {k: rec.info.get(k) for k in ("t_index", "t_knn", "t_build")}}
json.dump(report, open(OUT / f"results{SUF}.json", "w"), indent=1)
json.dump({"pairs": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()} for p in pairs]} | {k: [{a: (int(b) if isinstance(b, (np.integer, np.bool_)) else b) for a, b in x.items()} for x in V[k]] for k in ("full", "strict", "forward", "shuffled", "temporal")}, open(OUT / f"perpair{SUF}.json", "w"))
print(json.dumps(report, indent=1), flush=True)

W, H, S = 192, 144, 192
good = [k for k, r in enumerate(V["full"]) if r["path"]]
pick = list(rng.choice(good, min(24, len(good)), replace=False))
rows = []
def topdown(level, pts, cols):
    img = np.full((S + 40, S, 3), 245, np.uint8)
    m = NL == level
    P = xz(NP[m])
    P = P[np.isfinite(P).all(1)]
    lo, hi = np.percentile(P, 1, 0) - 200, np.percentile(P, 99, 0) + 200
    sc = (S - 8) / (hi - lo).max()
    to = lambda p: (int(4 + (p[0] - lo[0]) * sc), int(4 + (p[1] - lo[1]) * sc))
    for p in P[::max(1, len(P) // 6000)]:
        cv2.circle(img, to(p), 1, (200, 200, 200), -1)
    for p, c in zip(pts, cols):
        if p is not None and np.isfinite(p).all():
            cv2.circle(img, to(p), 5, c, 2)
    return img
for k in pick:
    p, r = pairs[k], V["full"][k]
    s, row, b = p["start"]
    sub, at = r["sub"], r["at"]
    g = rec.goal(p["goal"])
    lines = lambda nm, lv, pp: [nm, f"lv{lv} x{pp[0]:.0f} z{pp[1]:.0f}" if np.isfinite(pp).all() else nm]
    a = tile(si[s], b, row, [f"{p['set']} START b{b}"] + lines("", p["sl"], p["sp"])[1:], W, H, 40)
    c = tile(si[int(rec.S[sub])], int(rec.B[sub]), int(rec.R[sub]), [f"SUB {'closer' if r['closer'] else 'NOT closer'} red {r['red']:.0f}"] + lines("", NL[sub], xz(NP[sub]))[1:], W, H, 40)
    gs = A.where[str(Path(p["goal"]["store"]).resolve())]
    d = tile(si[gs], p["goal"]["body"], p["goal"]["row"], [f"GOAL d0 {r['d0']:.0f}"] + lines("", p["gl"], p["gp"])[1:], W, H, 40)
    top = topdown(p["sl"], [p["sp"], xz(NP[at]), xz(NP[sub]), p["gp"] if p["gl"] == p["sl"] else None], [(0, 160, 0), (0, 140, 255), (255, 80, 0), (0, 0, 220)])
    rows.append(np.concatenate([a, c, d, cv2.resize(top, (S, H + 40))], 1))
pairs_rows = [np.concatenate(rows[j:j + 2], 1) if j + 1 < len(rows) else np.concatenate([rows[j], np.zeros_like(rows[j])], 1) for j in range(0, len(rows), 2)]
sheet = np.concatenate(pairs_rows, 0)
cv2.imwrite(str(OUT / f"routes{SUF}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("sheet", sheet.shape, flush=True)
