import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keeps import fisher_greater
from ladder import LAND, POST
from landings import telemetry
from payrule import FRONT2, ZN, lives_of, zones
from squirrel import smooth3

GP_LAND = 0x0080023C


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def minute_of(arm):
    rows = [r for r in jl(Path(arm) / "log.jsonl") if "tick" in r and "minutes" in r]
    tk, mn = np.array([0] + [r["tick"] for r in rows], float), np.array([0.0] + [r["minutes"] for r in rows])
    return lambda t: float(np.interp(t, tk, mn))


MOUNT = ("foot", "slope", "climb")


def course_lives(arm, D, lives=None):
    T = D["level"].shape[0]
    pos, lv, act = D["pos"], D["level"], D["action"].astype(np.int64)
    dp = np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1])
    lives = lives_of(arm) if lives is None else lives
    Z = zones(D, lives)
    mz = [ZN.index(z) for z in MOUNT]
    out = []
    for L in lives:
        s, e, i = L["start"], min(L["end"], T), L["body"]
        if e - s < 50:
            continue
        on = (lv[s:e, i] == 9) & (act[s:e, i] != 0) & (np.abs(pos[s:e, i]).sum(-1) > 0)
        land = np.flatnonzero(on & (pos[s:e, i, 1] <= LAND))
        if not len(land):
            continue
        seg = slice(s + land[0], e)
        c = lv[seg, i] == 9
        hi = pos[seg, i, 1]
        out.append({"start": s, "body": i, "post_min": float(dp[seg, i][c].min()) if c.any() else 1e9, "mount": bool(np.isin(Z[seg, i], mz).any()),
                    "climb": bool((Z[seg, i] == ZN.index("climb")).sum() >= 20), "y_max": float(hi[c].max()) if c.any() else 0.0})
        out[-1]["front"] = out[-1]["post_min"] < 1000 or out[-1]["mount"]
    return out


def frozen_bodies(d):
    D = telemetry(d)
    T, n = D["level"].shape
    lives = [{"body": i, "start": 0, "end": T, "why": "restart", "began": "restart"} for i in range(n)]
    hp, act = D["health"].astype(int), D["action"].astype(np.int64)
    out = []
    for i in range(n):
        dead = np.flatnonzero((hp[:-1, i] >= 0x100) & (hp[1:, i] < 0x100) & (act[1:, i] != 0)) + 1
        end = int(dead[0]) if len(dead) else T
        L = course_lives(d, {k: v[:end] for k, v in D.items()}, [{"body": i, "start": 0, "end": end, "why": "restart", "began": "restart"}])
        out.append(L[0]["front"] if L else False)
    return out


def pounds(D):
    lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
    dp = np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1])
    hit = (lv == 9) & (dp < 60) & (pos[..., 1] > 800) & (act == GP_LAND)
    return int((hit & np.r_[np.ones((1, hit.shape[1]), bool), act[:-1] != GP_LAND]).sum())


def pay_zones(arm, D, Z):
    T = Z.shape[0]
    by = np.zeros(len(ZN))
    for p in jl(Path(arm) / "pays.jsonl"):
        if p["pay"] > 0 and p["tick"] < T:
            by[Z[max(p["tick"] - 100, 0), p["body"]]] += p["pay"]
    rel = np.zeros(len(ZN))
    for j in jl(Path(arm) / "judge.jsonl"):
        r = j.get("relabel") or {}
        if j.get("kind") != "review" or "bar" not in r or not j.get("tk"):
            continue
        sm, top = smooth3(j["progress"]), r["bar"]
        for k, t in enumerate(j["tk"]):
            g = (sm[k] - top) / 5.0
            if g >= 0.1:
                if t < T:
                    rel[Z[t, j["body"]]] += g
                top = sm[k]
    return by, rel


def share(by):
    tot = by.sum()
    return {"total": round(float(tot), 3), "frontier": round(float(by[[ZN.index(z) for z in FRONT2]].sum() / tot), 4) if tot else None,
            "commute": round(float(by[ZN.index("commute")] / tot), 4) if tot else None, "by_zone": {z: round(float(by[k]), 3) for k, z in enumerate(ZN) if by[k] > 0}}


def perm_greater(a, b, n=20000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return None
    d0, both, rng = np.median(a) - np.median(b), np.r_[a, b], np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        p = rng.permutation(both)
        hits += np.median(p[:len(a)]) - np.median(p[len(a):]) >= d0
    return (hits + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser(description="L7-run's five sign-of-life bars (telemetry for evaluation only)")
    ap.add_argument("run")
    ap.add_argument("--first", type=float, default=15.0)
    ap.add_argument("--last", type=float, default=15.0)
    ap.add_argument("--front", default="front")
    ap.add_argument("--plain", default="plain")
    ap.add_argument("--frozen", default="front60_s9001")
    ap.add_argument("--l8", type=int, default=0, help="score L8-run's bars (no plain arm; hillside pay share; the frozen trend from 15 to 60 minutes)")
    a = ap.parse_args()
    R = Path(a.run)
    out = {}
    arms = {}
    for arm in (a.front, a.plain):
        d = R / arm
        if not (d / "telem").exists():
            continue
        D = telemetry(d)
        mo = minute_of(d)
        end = max(mo(D["level"].shape[0] - 1), 1e-9)
        cl = course_lives(d, D)
        early = [x for x in cl if mo(x["start"]) < a.first]
        late = [x for x in cl if mo(x["start"]) >= end - a.last]
        arms[arm] = {"D": D, "mo": mo, "end": end, "early": early, "late": late}
        out[arm] = {"minutes": round(end, 1), "course_lives": len(cl), "early_front": [sum(x["front"] for x in early), len(early)], "late_front": [sum(x["front"] for x in late), len(late)],
                    "early_mount": [sum(x["mount"] for x in early), len(early)], "late_mount": [sum(x["mount"] for x in late), len(late)],
                    "climbs_1600": sum(x["climb"] for x in cl), "early_1000": [sum(x["post_min"] < 1000 for x in early), len(early)],
                    "late_1000": [sum(x["post_min"] < 1000 for x in late), len(late)], "early_300": [sum(x["post_min"] < 300 for x in early), len(early)],
                    "late_300": [sum(x["post_min"] < 300 for x in late), len(late)], "pounds_on_post_training": pounds(D)}
    f = out.get(a.front)
    bars = {}
    if f:
        D = arms[a.front]["D"]
        Z = zones(D, lives_of(R / a.front))
        live, rel = pay_zones(R / a.front, D, Z)
        out[a.front]["pay_live"], out[a.front]["pay_relabel"], out[a.front]["pay_all"] = share(live), share(rel), share(live + rel)
        pa = out[a.front]["pay_all"]
        bars["1_pay"] = bool(pa["frontier"] is not None and pa["frontier"] >= 0.5 and pa["commute"] <= 0.2)
        e, l_ = out[a.front]["early_front"], out[a.front]["late_front"]
        p_up = fisher_greater(l_[0], l_[1], e[0], e[1]) if e[1] and l_[1] else None
        r_e, r_l = e[0] / max(e[1], 1), l_[0] / max(l_[1], 1)
        pl = out.get(a.plain, {}).get("late_front", [0, 0])
        p_vs = fisher_greater(l_[0], l_[1], pl[0], pl[1]) if pl[1] and l_[1] else None
        out[a.front]["visits"] = {"early_rate": round(r_e, 4), "late_rate": round(r_l, 4), "p_late_gt_early": p_up, "plain_late_rate": round(pl[0] / max(pl[1], 1), 4), "p_late_gt_plain": p_vs}
        bars["2_visits"] = bool(r_l >= 2 * r_e and p_up is not None and p_up < 0.05 and p_vs is not None and p_vs < 0.05)
        fz = R / "watch" / f"read_{a.frozen}_u0"
        frozen_pounds = pounds(telemetry(fz)) if (fz / "telem").exists() else 0
        out[a.front]["pounds_on_post_frozen"] = frozen_pounds
        frozen_climbs = sum(x["climb"] for x in course_lives(fz, telemetry(fz), [{"body": i, "start": 0, "end": 10 ** 9, "why": "restart", "began": "restart"} for i in range(48)])) if (fz / "telem").exists() else 0
        out[a.front]["climbs_1600_frozen"] = frozen_climbs
        bars["3_pound_or_climb"] = bool(out[a.front]["pounds_on_post_training"] + frozen_pounds + out[a.front]["climbs_1600"] + frozen_climbs > 0)
        mo, end = arms[a.front]["mo"], arms[a.front]["end"]
        rv = [j for j in jl(R / a.front / "judge.jsonl") if j.get("kind") == "review" and j.get("progress")]
        pe = [max(smooth3(j["progress"])) for j in rv if mo(j["end"]) < a.first]
        pk = [max(smooth3(j["progress"])) for j in rv if mo(j["end"]) >= end - a.last]
        p_t = perm_greater(pk, pe)
        out[a.front]["terra_peak"] = {"early_median": round(float(np.median(pe)), 2) if pe else None, "late_median": round(float(np.median(pk)), 2) if pk else None, "n": [len(pe), len(pk)], "p": p_t}
        bars["4_terra"] = bool(pe and pk and np.median(pk) - np.median(pe) >= 2.0 and p_t is not None and p_t < 0.05)
        rows = {r["arm"]: r for r in jl(R / "watch" / "watch.jsonl")}
        par, fr = rows.get("parent_s9001"), rows.get(a.frozen)
        if par and fr:
            out["frozen"] = {k: {"BoB_before_death": r["BoB_before_death"], "deaths": r["deaths"], "post_1000": r["bob"].get("bodies_post_1000"), "post_300": r["bob"].get("bodies_post_300"),
                                 "summit_5000": r["bob"].get("bodies_summit_5000"), "high_median": r["bob"].get("high_median")} for k, r in rows.items()}
            fb = {k: sum(frozen_bodies(R / "watch" / f"read_{k}_u0")) for k in rows if (R / "watch" / f"read_{k}_u0" / "telem").exists()}
            out["frozen_front_bodies"] = fb
            bars["5_frozen"] = bool(fr["BoB_before_death"] >= 0.9 * par["BoB_before_death"] and fb.get(a.frozen, 0) >= fb.get("parent_s9001", 0))
    if a.l8 and f:
        pa, e, l_ = out[a.front]["pay_all"], out[a.front]["early_front"], out[a.front]["late_front"]
        hill = pa["by_zone"].get("hill", 0.0) / pa["total"] if pa["total"] else 0.0
        r_e, r_l = e[0] / max(e[1], 1), l_[0] / max(l_[1], 1)
        p_up = fisher_greater(l_[0], l_[1], e[0], e[1]) if e[1] and l_[1] else None
        fb = out.get("frozen_front_bodies", {})
        rows = {r["arm"]: r for r in jl(R / "watch" / "watch.jsonl")}
        par, f60 = rows.get("parent_s9001"), rows.get("front60_s9001")
        bars = {"1_pay": bool(pa["frontier"] is not None and pa["frontier"] >= 0.5 and pa["commute"] <= 0.2 and hill <= 0.05),
                "2_visits": bool(r_l >= 1.5 * r_e and p_up is not None and p_up < 0.05), "3_pound_or_climb": bars.get("3_pound_or_climb", False),
                "4_frozen": bool(par and f60 and f60["BoB_before_death"] >= 0.9 * par["BoB_before_death"] and fb.get("front60_s9001", 0) >= fb.get("parent_s9001", 0)),
                "5_frozen_trend": bool(fb.get("front60_s9001", 0) > fb.get("front15_s9001", 10 ** 9))}
        out[a.front]["l8"] = {"hill_pay_share": round(hill, 4), "early_rate": round(r_e, 4), "late_rate": round(r_l, 4), "p_late_gt_early": p_up}
    out["bars"], out["held"] = bars, sum(bars.values())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
