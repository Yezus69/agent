import glob
import math
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import POST

GP_LAND = 0x0080023C
STAGES = ("castle", "course", "chomp_1200", "post_300", "post_top", "pound", "release", "star")


def load(run):
    zs, nxt = [], None
    for f in sorted(glob.glob(str(Path(run) / "telem" / "t*.npz"))):
        k = int(Path(f).stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in ("level", "pos", "action", "stars")})
        nxt = k + len(zs[-1]["level"])
    return {c: np.concatenate([z[c] for z in zs]) for c in zs[0]}


def stage(lv, pos, act, stars, b, s, e):
    if e <= s:
        return -1, {}
    l, p, a, st = lv[s:e, b], pos[s:e, b], act[s:e, b].astype(np.int64), stars[s:e, b].astype(np.int64)
    course = l == 9
    dp = np.where(course, np.hypot(p[:, 0] - POST[0], p[:, 2] - POST[1]), np.inf)
    land = np.r_[False, (a[1:] == GP_LAND) & (a[:-1] != GP_LAND)] & (dp < 60) & (p[:, 1] > 800)
    hit = [bool((l == 6).any()), bool(course.any()), bool((dp < 1200).any()), bool((dp < 300).any()), bool(((dp < 60) & (p[:, 1] > 950)).any()),
           bool(land.any()), int(land.sum()) >= 3, bool((st[1:] > st[:-1]).any() if len(st) > 1 else False)]
    first = {}
    for name, m in zip(STAGES[:5], ((l == 6), course, dp < 1200, dp < 300, (dp < 60) & (p[:, 1] > 950))):
        if m.any():
            first[name] = round(float(np.argmax(m)) / 10, 1)
    return max([k for k, h in enumerate(hit) if h], default=-1), first | {"pounds": int(land.sum())}


def read(run, lo=0):
    run = Path(run)
    D = load(run)
    lv, pos, act, stars = D["level"], D["pos"], D["action"], D["stars"]
    T, B = lv.shape
    lives = [json.loads(x) for x in open(run / "lives.jsonl")]
    ends = {}
    for L in lives:
        ends.setdefault(L["body"], []).append(L)
    rows = [(L["body"], max(0, L["start"]), min(T, L["end"]), L["why"], L.get("plan"), L.get("coins", 0)) for L in lives]
    for b in range(B):
        last = max((L["end"] for L in ends.get(b, [])), default=0)
        if last < T - 1:
            rows.append((b, last, T, "running", None, 0))
    reach = np.zeros(len(STAGES), int)
    pounds = releases = star_lives = 0
    modes = {}
    for b, s, e, why, plan, coins in rows:
        k, f = stage(lv, pos, act, stars, b, s, e)
        reach[:k + 1] += 1
        pounds += f.get("pounds", 0)
        if plan is not None and e > s >= lo:
            m = modes.setdefault("search" if plan else "policy", {"lives": 0, "ticks": 0, "course_ticks": 0, "coins": 0, "deaths": 0, "pounds": 0, "reach": np.zeros(len(STAGES), int), "secs": []})
            m["lives"], m["ticks"], m["coins"], m["deaths"], m["pounds"] = m["lives"] + 1, m["ticks"] + e - s, m["coins"] + coins, m["deaths"] + (why == "death"), m["pounds"] + f.get("pounds", 0)
            m["course_ticks"] += int((lv[s:e, b] == 9).sum())
            m["reach"][:k + 1] += 1
            m["secs"].append((e - s) / 10)
    first_reach, firsts = np.zeros(len(STAGES), int), []
    for b in range(B):
        L = sorted(ends.get(b, []), key=lambda x: x["start"])
        e = min(T, L[0]["end"]) if L else T
        k, f = stage(lv, pos, act, stars, b, 0, e)
        first_reach[:k + 1] += 1
        firsts.append(f | {"body": b, "life_s": round(e / 10, 1), "ended": L[0]["why"] if L else "running"})
    bh = T * B / 36000
    out = {"run": str(run), "bodies": int(B), "ticks": int(T), "body_hours": round(bh, 2), "lives": len(rows),
           "lives_reaching": dict(zip(STAGES, reach.tolist())), "per_body_hour": {k: round(v / bh, 3) for k, v in zip(STAGES, reach.tolist())},
           "first_life_from_power_on": dict(zip(STAGES, first_reach.tolist())), "pounds_on_post": int(pounds), "pounds_per_body_hour": round(pounds / bh, 3),
           "star_events": sum(1 for x in open(run / "events.jsonl") if '"kind": "star"' in x), "telemetry_star_increases": int((np.diff(stars.astype(np.int64), axis=0) > 0).sum()),
           "first_lives": firsts}
    out["by_mode"] = {k: {"lives": m["lives"], "life_hours": round(m["ticks"] / 36000, 2), "course_hours": round(m["course_ticks"] / 36000, 2), "median_life_s": float(np.median(m["secs"])),
                          "coins": m["coins"], "coins_per_life_hour": round(m["coins"] / max(m["ticks"] / 36000, 1e-9), 2), "coins_per_course_hour": round(m["coins"] / max(m["course_ticks"] / 36000, 1e-9), 2),
                          "deaths_per_life_hour": round(m["deaths"] / max(m["ticks"] / 36000, 1e-9), 2), "pounds": m["pounds"],
                          "reach_per_life_hour": {st: round(v / max(m["ticks"] / 36000, 1e-9), 3) for st, v in zip(STAGES, m["reach"].tolist())}, "lives_reaching": dict(zip(STAGES, m["reach"].tolist()))}
                      for k, m in modes.items()}
    logs = [json.loads(x) for x in open(run / "log.jsonl")] if (run / "log.jsonl").exists() else []
    rt = [r["rt"] for r in logs if r.get("rt") and r["rt"]["frame_to_pad_ms"]]
    if rt:
        out["real_time"] = {"windows": len(rt), "frame_to_pad_ms_p50_median": float(np.median([r["frame_to_pad_ms"]["p50"] for r in rt])),
                            "frame_to_pad_ms_p95_max": max(r["frame_to_pad_ms"]["p95"] for r in rt), "frame_to_pad_ms_max": max(r["frame_to_pad_ms"]["max"] for r in rt),
                            "late_pads_mean": round(float(np.mean([r["late_pads"] for r in rt])), 4), "late_pads_max": max(r["late_pads"] for r in rt),
                            "booting_mean": round(float(np.mean([r["booting"] for r in rt])), 4), "dropped_frames": rt[-1]["dropped_frames"]}
    return out


def above(k1, h1, k2, h2):
    n, p = k1 + k2, h1 / (h1 + h2)
    if not n:
        return 1.0
    c = math.lgamma(n + 1)
    return min(1.0, sum(math.exp(c - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)) for k in range(k1, n + 1)))


if __name__ == "__main__":
    lo = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
    res = [read(r, lo) for r in sys.argv[1:] if r != "--from" and not r.isdigit()]
    if len(res) > 1:
        a, b = res[0], res[-1]
        res[0]["vs_last"] = {k: {"rate_ratio": round(a["per_body_hour"][k] / b["per_body_hour"][k], 3) if b["per_body_hour"][k] else None,
                                 "p_one_sided": round(above(a["lives_reaching"][k], a["body_hours"], b["lives_reaching"][k], b["body_hours"]), 5)} for k in STAGES}
    for r in res:
        print(json.dumps({k: v for k, v in r.items() if k != "first_lives"}))
    print(f"{'stage':<12}" + "".join(f"{Path(r['run']).name:>22}" for r in res))
    for k in STAGES:
        print(f"{k:<12}" + "".join(f"{r['lives_reaching'][k]:>8} lives {r['per_body_hour'][k]:>6.2f}/bh" for r in res))
    print(f"{'first life':<12}" + "".join(f"{'  '.join(str(r['first_life_from_power_on'][k]) for k in STAGES):>22}" for r in res))
    for r in res:
        for k, m in r.get("by_mode", {}).items():
            print(f"{Path(r['run']).name:>10} {k:<7} lives {m['lives']:>5}  life-h {m['life_hours']:>6}  course-h {m['course_hours']:>6}  coins/life-h {m['coins_per_life_hour']:>6}  coins/course-h {m['coins_per_course_hour']:>6}"
                  f"  deaths/life-h {m['deaths_per_life_hour']:>5}  course {m['reach_per_life_hour']['course']:>6}  post_300 {m['reach_per_life_hour']['post_300']:>6}  post_top {m['reach_per_life_hour']['post_top']:>6}  pounds {m['pounds']}")
    json.dump(res, open(Path(res[0]["run"]).parent / (f"frozen_read_from{lo}.json" if lo else "frozen_read.json"), "w"), indent=1)
