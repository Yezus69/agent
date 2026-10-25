import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.attempts import AFTER, REWARD, read, strip

POST, LEVEL, TOP, FLOOR, FOOT, NEAR, GP_LAND, AIR, MASK, HZ = (260.0, 1920.0), 9, 973.0, 768.0, 53.0, 900.0, 0x0080023C, 0x080, 0x1C0, 10.0
RAISE = 60.0
ANSWERS = ("success", "partial", "fail")


def jl(p):
    out = []
    if Path(p).exists():
        for line in open(p, errors="replace"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def goals_module():
    spec = importlib.util.spec_from_file_location("eval_goals", Path(__file__).with_name("eval_goals.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def telemetry(run):
    try:
        return goals_module().telemetry(run)
    except SystemExit:
        return None


def pound(D, b, w):
    lv, pos, act = D["level"][w, b], D["pos"][w, b], D["action"][w, b].astype(np.int64)
    d, y = np.hypot(pos[:, 0] - POST[0], pos[:, 2] - POST[1]), pos[:, 1]
    return (lv == LEVEL) & (act == GP_LAND) & (d < FOOT) & (y > FLOOR + 10) & (y < TOP + 60)


def top(D, b, w):
    lv, pos, act = D["level"][w, b], D["pos"][w, b], D["action"][w, b].astype(np.int64)
    return (lv == LEVEL) & ((act & MASK) != AIR) & (np.hypot(pos[:, 0] - POST[0], pos[:, 2] - POST[1]) < 150) & (pos[:, 1] > 900)


def raised(D, b, w):
    lv, y, grp = D["level"][w, b], D["pos"][w, b, 1], D["action"][w, b].astype(np.int64) & MASK
    air = np.maximum.accumulate((grp == AIR) & (lv == lv[0]))
    return air & (grp != AIR) & (grp != 0x0C0) & (lv == lv[0]) & (y > y[0] + RAISE)


def near(D, b, w):
    pos = D["pos"][w, b]
    return (D["level"][w, b] == LEVEL) & (np.hypot(pos[:, 0] - POST[0], pos[:, 2] - POST[1]) < NEAR) & D["alive"][w, b]


def predicates(spec):
    out, arrive = {}, None
    for x in [x for x in spec.split(",") if x and x != "none"]:
        if x in ("pound", "top", "raised"):
            out[x], arrive = {"pound": pound, "top": top, "raised": raised}[x], arrive or near
        else:
            p, m = json.loads(Path(x).read_text())["predicate"], goals_module()
            out[Path(x).stem] = arrive = (lambda p: lambda D, b, w: m.sat_set(D, b, w, w.start, p))(p)
    return out, arrive


def truth(D, f, a):
    lo, hi = a["tick0"] - 1, max(a["tick0"] + 40, a["tick1"] + AFTER)
    if D is None or hi >= D["T"] or lo < 0 or not np.isfinite(D["pos"][lo:hi + 1, a["body"]]).all():
        return None
    return bool(f(D, a["body"], slice(lo, hi + 1)).any())


def boot(rows, num, den, rng, B=2000):
    by = collections.defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        by[r["body"]][0] += num(r)
        by[r["body"]][1] += den(r)
    if not by or sum(v[1] for v in by.values()) == 0:
        return None
    x, y = np.array([v[0] for v in by.values()]), np.array([v[1] for v in by.values()])
    idx = rng.integers(len(x), size=(B, len(x)))
    s = x[idx].sum(1) / np.where(y[idx].sum(1) > 0, y[idx].sum(1), np.nan)
    return [round(float(x.sum() / y.sum()), 4), round(float(np.nanpercentile(s, 5)), 4), round(float(np.nanpercentile(s, 95)), 4)]


def confusion(pairs):
    m = {v: {"true": 0, "false": 0} for v in ANSWERS + ("abstain", "error")}
    for v, t in pairs:
        if t is not None:
            m[v if v in m else "error"]["true" if t else "false"] += 1
    claim, pos = m["success"]["true"] + m["success"]["false"], sum(m[v]["true"] for v in ANSWERS)
    loose = claim + m["partial"]["true"] + m["partial"]["false"]
    return {"matrix": m, "n": sum(m[v][k] for v in m for k in m[v]), "precision": round(m["success"]["true"] / claim, 4) if claim else None, "recall": round(m["success"]["true"] / pos, 4) if pos else None,
            "precision_with_partial": round((m["success"]["true"] + m["partial"]["true"]) / loose, 4) if loose else None,
            "recall_with_partial": round((m["success"]["true"] + m["partial"]["true"]) / pos, 4) if pos else None, "claimed": claim, "positives": pos}


def agreement(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x in ANSWERS and y in ANSWERS]
    if not pairs:
        return {"n": 0}
    k = len(ANSWERS)
    m = np.zeros((k, k))
    for x, y in pairs:
        m[ANSWERS.index(x), ANSWERS.index(y)] += 1
    po, pe = np.trace(m) / m.sum(), (m.sum(0) * m.sum(1)).sum() / m.sum() ** 2
    return {"n": len(pairs), "agree": round(float(po), 4), "kappa": round(float((po - pe) / (1 - pe)), 4) if pe < 1 else None, "success_agree": round(float(np.mean([(x == "success") == (y == "success") for x, y in pairs])), 4),
            "matrix": {x: {y: int(m[i, j]) for j, y in enumerate(ANSWERS)} for i, x in enumerate(ANSWERS)}}


def meter(calls, tag):
    v = [(c["meter0"], c["meter1"]) for c in calls if c.get("tag") == tag and c.get("meter0") is not None and c.get("meter1") is not None]
    return {"calls": sum(c.get("tag") == tag for c in calls), "first": v[0][0] if v else None, "last": v[-1][1] if v else None, "used": (max(x[1] for x in v) - min(x[0] for x in v)) if v else None,
            "secs_p50": round(float(np.median([c["secs"] for c in calls if c.get("tag") == tag])), 2) if any(c.get("tag") == tag for c in calls) else None}


def returns(run, D, arrive):
    own = jl(Path(run) / "returns.jsonl")
    s = [r["secs"] for r in own if r.get("secs") is not None]
    out = {"own": {"deaths": len(own), "returned": len(s), "censored": len(own) - len(s), "median_s": round(float(np.median(s)), 1) if s else None}}
    if D is not None and arrive is not None:
        got, cens = [], 0
        for b in range(D["n"]):
            ok = arrive(D, b, slice(0, D["T"]))
            for t in np.flatnonzero(D["dead0"][:, b]):
                j = np.flatnonzero(ok[t:])
                got, cens = (got + [j[0] / HZ], cens) if len(j) else (got, cens + 1)
        out["telemetry"] = {"deaths": len(got) + cens, "returned": len(got), "censored": cens, "median_s": round(float(np.median(got)), 1) if got else None}
    return out


def verdicts(a):
    own = {1.0: "success", 0.5: "partial", 0.0: "fail"}.get(a.get("own_reward"))
    return {"own": own, "vlm": (a.get("vlm") or {}).get("verdict"), "audit": (a.get("audit") or {}).get("verdict")}


def arm(run, preds, arrive, rng, B):
    run = Path(run)
    A = sorted([r for r in read(run) if "end" in r], key=lambda r: (r["tick0"], r["body"]))
    D, logs, calls = telemetry(run), jl(run / "log.jsonl"), jl(run / "judge" / "calls.jsonl")
    for a in A:
        a["v"], a["truth"] = verdicts(a), {k: truth(D, f, a) for k, f in preds.items()}
    n = D["n"] if D is not None else len({a["body"] for a in A}) or 1
    ticks = (D["T"] if D is not None else 0) or (logs[-1]["tick"] - logs[0]["start_tick"] if logs else 0)
    bh, wall = n * ticks / HZ / 3600, (logs[-1]["minutes"] / 60 if logs else None)
    t0 = logs[0]["start_tick"] if logs else 0
    asked = lambda j: [a for a in A if a["v"][j] in ANSWERS + ("abstain", "error")]
    V, Au = asked("vlm"), asked("audit")
    R = [a for a in V if a.get("sampled_random")]
    w = lambda a: 1.0 / max(a.get("q") or 1.0, 1e-6)
    ok = lambda j: (lambda a: a["v"][j] in ANSWERS)
    res = {"run": str(run), "attempts": len(A), "bodies": n, "body_hours": round(bh, 3), "wall_hours": None if wall is None else round(wall, 3),
           "attempts_per_body_hour": round(len(A) / bh, 2) if bh else None, "ends": dict(collections.Counter(a["end"] for a in A)),
           "deaths_per_attempt": boot(A, lambda a: a["end"] == "death", lambda a: 1, rng, B), "lanes": dict(collections.Counter(a.get("lane") or "unsampled" for a in A)),
           "own": {"n": len(A), "words": dict(collections.Counter(a.get("own_word") for a in A)), "hud": dict(collections.Counter(k for a in A for k in a.get("own_hud") or {})),
                   "success_rate": boot(A, lambda a: a["v"]["own"] == "success", lambda a: 1, rng, B), "with_event": sum(a.get("event") is not None for a in A)},
           "vlm": {"judged": len(V), "judged_per_hour": round(len(V) / wall, 2) if wall else None, "verdicts": dict(collections.Counter(a["v"]["vlm"] for a in V)),
                   "skipped": dict(collections.Counter((a.get("vlm") or {}).get("why") for a in A if a["v"]["vlm"] == "skipped")),
                   "abstain_rate": round(sum(a["v"]["vlm"] == "abstain" for a in V) / len(V), 4) if V else None, "judges": dict(collections.Counter((a.get("vlm") or {}).get("judge") for a in V)),
                   "random": {"judged": len(R), "answered": sum(map(ok("vlm"), R)), "abstain": sum(a["v"]["vlm"] == "abstain" for a in R),
                              "success_rate": boot([a for a in R if ok("vlm")(a)], lambda a: w(a) * (a["v"]["vlm"] == "success"), w, rng, B),
                              "reward_mean": boot([a for a in R if ok("vlm")(a)], lambda a: w(a) * REWARD[a["v"]["vlm"]], w, rng, B),
                              "own_success_rate_same_attempts": boot(R, lambda a: w(a) * (a["v"]["own"] == "success"), w, rng, B)}},
           "audit": {"judged": len(Au), "verdicts": dict(collections.Counter(a["v"]["audit"] for a in Au)), "abstain_rate": round(sum(a["v"]["audit"] == "abstain" for a in Au) / len(Au), 4) if Au else None,
                     "judges": dict(collections.Counter((a.get("audit") or {}).get("judge") for a in Au))},
           "meter": {"vlm": meter(calls, "vlm"), "audit": meter(calls, "audit")},
           "agreement": {f"{x}_vs_{y}": agreement([a["v"][x] for a in A], [a["v"][y] for a in A]) for x, y in (("own", "vlm"), ("own", "audit"), ("vlm", "audit"))}}
    res["telemetry"] = {}
    for k in preds:
        pairs = lambda rows, j: [(a["v"][j], a["truth"][k]) for a in rows]
        res["telemetry"][k] = {"rate_all": boot([a for a in A if a["truth"][k] is not None], lambda a: a["truth"][k], lambda a: 1, rng, B),
                               "rate_vlm_random": boot([a for a in R if a["truth"][k] is not None], lambda a: w(a) * a["truth"][k], w, rng, B),
                               "own": confusion(pairs(A, "own")), "own_on_vlm_random": confusion(pairs(R, "own")), "vlm": confusion(pairs(V, "vlm")), "vlm_random": confusion(pairs(R, "vlm")),
                               "audit": confusion(pairs(Au, "audit")), "own_on_audited": confusion(pairs(Au, "own")), "vlm_on_audited": confusion(pairs(Au, "vlm")),
                               "random_negatives": {j: [sum(a["truth"][k] is True for a in R if a["v"][j] == "fail"), sum(a["truth"][k] is not None for a in R if a["v"][j] == "fail")] for j in ("own", "vlm")},
                               "per_hour": {j: {str(h): confusion(pairs([a for a in rows if (a["tick0"] - t0) // 36000 == h], j)) for h in sorted({(a["tick0"] - t0) // 36000 for a in rows})} for j, rows in (("own", A), ("vlm", V), ("audit", Au))},
                               "per_body": {j: {str(b): confusion(pairs([a for a in rows if a["body"] == b], j)) for b in sorted({a["body"] for a in rows})} for j, rows in (("own", A), ("vlm", V), ("audit", Au))}}
    res["return"] = returns(run, D, arrive)
    return res, A


def sheet(rows, path, rng, k=24, frames=8):
    J = [a for a in rows if a["v"]["vlm"] in ANSWERS + ("abstain",) and Path(a.get("clip", "")).exists()]
    pick = [J[j] for j in sorted(rng.permutation(len(J))[:k])]
    out = []
    for a in pick:
        fr, ts = strip(a["clip"], a, frames)
        tiles = [cv2.resize(x, (160, 120)) for x in fr] + [np.zeros((120, 160, 3), np.uint8)] * (frames - len(fr))
        for j, s in enumerate(ts):
            cv2.putText(tiles[j], f"{s:+.1f}s", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        panel = np.full((120, 420, 3), 255, np.uint8)
        vl, au = a.get("vlm") or {}, a.get("audit") or {}
        for j, s in enumerate([a["id"][-46:], f"lane {a.get('lane')}  end {a['end']}", f"own: {a['v']['own']} '{a.get('own_word')}' gain {a.get('own_height_gain')} hud {','.join(a.get('own_hud') or {}) or '-'}",
                               f"vlm {vl.get('judge')}: {vl.get('verdict')} '{vl.get('word')}'", f"audit {au.get('judge')}: {au.get('verdict')} '{au.get('word')}'" if au else "audit -",
                               "TELEM (eval only): " + " ".join(f"{k}={v}" for k, v in a["truth"].items())]):
            cv2.putText(panel, str(s), (4, 15 + 19 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(np.hstack(tiles + [panel]))
    if out:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.ascontiguousarray(np.vstack(out)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return len(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="arm=path (repeatable); a bare path is named after its folder")
    ap.add_argument("--pred", default="pound,top,raised", help="comma-separated telemetry predicates (evaluation only): pound (ground-pound landing on the stake's footprint), top (standing on the stake top), raised (after an airborne tick, supported >= 60 u above the attempt start: the truth for own_landed), goal-set JSON files (their predicate), or none")
    ap.add_argument("--sheet", default="", help="contact sheet of 24 judged attempts (default <first run>/judge/sheet.jpg; none = off)")
    ap.add_argument("--out", default="")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng, (preds, arrive) = np.random.default_rng(a.seed), predicates(a.pred)
    res, first = {"pred": a.pred, "arms": {}}, None
    for spec in a.run:
        name, path = spec.split("=", 1) if "=" in spec else (Path(spec).name, spec)
        res["arms"][name], rows = arm(path, preds, arrive, rng, a.boot)
        first = first or ((path, rows) if any(r["v"]["vlm"] for r in rows) else None)
    if a.sheet != "none" and first:
        res["sheet"] = str(a.sheet or Path(first[0]) / "judge" / "sheet.jpg")
        res["sheet_rows"] = sheet(first[1], res["sheet"], rng)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return res


if __name__ == "__main__":
    main()
