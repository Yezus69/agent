import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import POST
from landings import telemetry
from payrule import FRONT, FRONT2, ZN, lives_of, zones


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []


def pay_by_zone(arm):
    arm = Path(arm)
    D, lives = telemetry(arm), lives_of(arm)
    T = D["level"].shape[0]
    Z = zones(D, lives)
    z = np.load(arm / "learner_replay.npz", mmap_mode="r")
    t_end, n = int(z["t"]), z["r"].shape[1]
    off = t_end - json.load(open(arm / "meta.json"))["ticks"]
    c = z["r"].shape[0]
    rows = np.arange(max(off, t_end - c), t_end)
    k = rows % c
    r, cnt, dead = np.asarray(z["r"][k]), np.asarray(z["cnt"][k]), np.asarray(z["dead"][k])
    prog = np.where(dead, 0.0, r - cnt)
    by, nby = np.zeros(len(ZN)), np.zeros(len(ZN))
    ticks = rows - off
    ok = ticks < T
    for j, i in np.argwhere((prog > 0) & ok[:, None]):
        by[Z[ticks[j], i]] += prog[j, i]
        nby[Z[ticks[j], i]] += 1
    tz = np.bincount(Z.ravel(), minlength=len(ZN)).astype(float)
    tot = by.sum()
    dp = np.hypot(D["pos"][..., 0] - POST[0], D["pos"][..., 2] - POST[1])
    return {"positive_progress_pay": round(float(tot), 3), "writes": int(nby.sum()), "share": {zn: round(float(by[q] / tot), 4) for q, zn in enumerate(ZN) if by[q] > 0} if tot else {},
            "frontier": round(float(by[[ZN.index(x) for x in FRONT]].sum() / tot), 4) if tot else None,
            "frontier_plateau": round(float(by[[ZN.index(x) for x in FRONT2]].sum() / tot), 4) if tot else None, "commute": round(float(by[ZN.index("commute")] / tot), 4) if tot else None,
            "zone_time": {zn: round(float(tz[q] / tz.sum()), 4) for q, zn in enumerate(ZN) if tz[q] > 0},
            "post_300_body_seconds": round(float(((D["level"] == 9) & (dp < 300)).sum() / 10), 1), "post_1000_body_seconds": round(float(((D["level"] == 9) & (dp < 1000)).sum() / 10), 1),
            "ground_pounds_on_post": int(((D["level"] == 9) & (dp < 60) & (D["pos"][..., 1] > 800) & (D["action"].astype(np.int64) == 0x0080023C) &
                                          np.r_[np.ones((1, D["level"].shape[1]), bool), D["action"][:-1] != 0x0080023C]).sum()),
            "body_hours": round(T * D["level"].shape[1] / 36000, 2)}


def commute_live_pays(arm):
    arm = Path(arm)
    D, lives = telemetry(arm), lives_of(arm)
    T = D["level"].shape[0]
    Z = zones(D, lives)
    rows = jl(arm / "log.jsonl")
    set_at = next((r["tick"] for r in rows if (r.get("progress") or {}).get("bar") is not None), None)
    tr = jl(arm / "trace.json") if False else []
    z = np.load(arm / "learner_replay.npz", mmap_mode="r")
    t_end = int(z["t"])
    off = t_end - json.load(open(arm / "meta.json"))["ticks"]
    c = z["r"].shape[0]
    out = {"bar_set_tick": set_at}
    if set_at is None:
        return out
    revs = {(j["body"], int(t)) for j in jl(arm / "judge.jsonl") if j.get("kind") == "review" for t in j.get("tk", [])}
    rr = np.arange(off + set_at, t_end)
    k = rr % c
    r, cnt, dead = np.asarray(z["r"][k]), np.asarray(z["cnt"][k]), np.asarray(z["dead"][k])
    prog = np.where(dead, 0.0, r - cnt)
    bad = [(int(j + set_at), int(i)) for j, i in np.argwhere(prog > 0) if j + set_at < T and ZN[Z[j + set_at, i]] == "commute" and (int(i), int(j + set_at)) not in revs]
    out["commute_live_writes"] = len(bad)
    out["examples"] = bad[:5]
    return out


def reviews(arm):
    arm = Path(arm)
    js = jl(arm / "judge.jsonl")
    rv = [j for j in js if j.get("kind") == "review"]
    zs = [j for j in js if j.get("kind") == "zoom"]
    s2 = jl(arm / "s2.jsonl")
    fails = sum(1 for x in s2 if x.get("error") or x.get("failed"))
    rel = [j["relabel"] for j in rv if isinstance(j.get("relabel"), dict) and "new" in j["relabel"]]
    out = {"reviews": len(rv), "answered": sum(j["answered"] > 0 for j in rv), "zooms": len(zs), "zooms_answered": sum(j["answered"] > 0 for j in zs), "zoom_pairs": sum(j["pairs"] for j in zs),
           "s2_rows": len(s2), "s2_failures": fails, "relabelled": len(rel), "relabel_paid_lives": sum(r["new"] > 0 for r in rel), "relabel_new": round(sum(r["new"] for r in rel), 3),
           "relabel_old": round(sum(r["old"] for r in rel), 3), "warm": sum(1 for j in rv if (j.get("relabel") or {}).get("skipped") == "warm"),
           "life_peak_rating_median": float(np.median([max(j["progress"]) for j in rv if j.get("progress")])) if rv else None}
    rub = arm / "rubrics" / "stars0.json"
    if rub.exists():
        st = json.load(open(rub))["stars"]
        out["notebook"] = {s["star"]: len(s["milestones"]) for s in st}
    return out


def learner_rows(arm, keys=("sil_w", "imag_cam_minus_none", "pawr_cam_minus_none", "sil_pos", "adv_sense_abs", "ps_val_acc")):
    rows = jl(Path(arm) / "learn.jsonl")
    return {k: [round(r[k], 4) for r in rows[-3:] if k in r] for k in keys}


def play_rows(arm):
    rows = [r for r in jl(Path(arm) / "log.jsonl") if "press" in r]
    if not rows:
        return {}
    ps = [sum(r["press"].values()) for r in rows]
    return {"press_first": round(ps[0], 4), "press_last": round(ps[-1], 4), "entropy_last": rows[-1]["stick_entropy"], "entropy_min": min(r["stick_entropy"] for r in rows),
            "bar_last": (rows[-1].get("progress") or {}).get("bar"), "bar_n": (rows[-1].get("progress") or {}).get("bar_n"),
            "deaths": sum(r["death"] for r in rows), "coins": sum(r["coin"] for r in rows), "stars": sum(r["star"] for r in rows), "minutes": round(rows[-1]["minutes"], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arms", default="front,plain")
    a = ap.parse_args()
    out = {}
    for arm in a.arms.split(","):
        d = Path(a.run) / arm
        o = {"play": play_rows(d), "learn": learner_rows(d), "reviews": reviews(d)}
        if (d / "learner_replay.npz").exists() and (d / "meta.json").exists():
            o["pay"] = pay_by_zone(d)
            o["commute_live"] = commute_live_pays(d)
        out[arm] = o
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
