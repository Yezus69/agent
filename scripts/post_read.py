import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from ladder import POST
from landings import telemetry

GP, GP_LAND, AIR = 0x008008A9, 0x0080023C, 0x800
R = sys.argv[1]
D = telemetry(R)
lv, pos, act, hp = D["level"], D["pos"], D["action"].astype(np.int64), D["health"].astype(np.int64)
T, B = lv.shape
course = lv == 9
dp = np.where(course, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
y = pos[..., 1]
air = (act & AIR) > 0


def starts(m):
    return m & ~np.r_[np.zeros((1, B), bool), m[:-1]]


def runs(m, b):
    x = np.r_[False, m[:, b], False].astype(np.int8)
    d = np.diff(x)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


cbh = course.sum() / 36000
out = {"ticks": int(T), "bodies": int(B), "course_body_h": round(float(cbh), 2)}
band = {}
edges = [0, 60, 150, 300, 600, 1000, 2000, 4000, 1e9]
for lo, hi in zip(edges[:-1], edges[1:]):
    band[f"{int(lo)}-{int(hi) if hi < 1e9 else 'far'}"] = round(float(((dp >= lo) & (dp < hi)).sum() / course.sum() * 100), 3)
out["course_time_pct_by_distance_to_post"] = band
gps = starts(act == GP) & course
out["ground_pounds_in_course"] = int(gps.sum())
out["ground_pounds_per_course_bh"] = round(float(gps.sum() / cbh), 2)
out["ground_pounds_by_distance"] = {f"<{r}": int((gps & (dp < r)).sum()) for r in (60, 150, 300, 1000)}
land = starts(act == GP_LAND)
out["pound_landings_on_post"] = int((land & (dp < 60) & (y > 800)).sum())
top = (dp < 60) & (y > 950)
above_air = top & air
out["stake_top"] = {"episodes": int(starts(top).sum()), "seconds": round(float(top.sum() / 10), 1), "seconds_airborne_above": round(float(above_air.sum() / 10), 1),
                    "pound_starts_while_above": int((gps & top).sum())}
dur, after = [], {"pound": 0, "jump_again_above": 0, "fell_or_walked_off": 0}
for b in range(B):
    for s, e in runs(top, b):
        dur.append((e - s) / 10)
        w = slice(s, min(T, e + 20))
        if gps[w, b].any():
            after["pound"] += 1
        elif (above_air[e:min(T, e + 20), b]).any():
            after["jump_again_above"] += 1
        else:
            after["fell_or_walked_off"] += 1
out["stake_top"]["median_s"] = float(np.median(dur)) if dur else None
out["stake_top"]["then"] = after
hit = np.r_[np.zeros((1, B), bool), (hp[1:] < hp[:-1] - 128)] & course
out["damage_hits_in_course"] = int(hit.sum())
out["damage_hits_by_distance"] = {f"<{r}": int((hit & (dp < r)).sum()) for r in (150, 300, 600)}
lives = [json.loads(l) for l in open(f"{R}/lives.jsonl")]
deaths = [L for L in lives if L.get("why") == "death" and L["end"] <= T]
dd = []
for L in deaths:
    b, s0, e0 = L["body"], max(0, L["start"]), L["end"]
    c = np.where(course[s0:e0, b] & (np.abs(pos[s0:e0, b]).sum(-1) > 1))[0]
    dd.append(dp[s0 + c[-1], b] if len(c) and e0 - (s0 + c[-1]) <= 200 else -1.0)
dd = np.array(dd)
out["deaths"] = {"all": len(deaths), "outside_course": int((dd < 0).sum()), "course_lt300": int(((dd >= 0) & (dd < 300)).sum()),
                 "course_300_1200": int(((dd >= 300) & (dd < 1200)).sum()), "course_1200_2000": int(((dd >= 1200) & (dd < 2000)).sum()), "course_ge2000": int((dd >= 2000).sum())}
pound_ticks = [(int(t), int(b)) for t, b in zip(*np.nonzero(land & (dp < 60) & (y > 800)))]
per_life = {}
for t_, b in pound_ticks:
    L = next((L for L in lives if L["body"] == b and L["start"] <= t_ < L["end"]), None)
    per_life[(b, L["life"] if L else -1)] = per_life.get((b, L["life"] if L else -1), 0) + 1
out["pounds"] = {"ticks": pound_ticks, "lives_with_2": sum(v >= 2 for v in per_life.values()), "lives_with_3": sum(v >= 3 for v in per_life.values()),
                 "per_life": sorted(per_life.values(), reverse=True)[:8]}
level_share = {int(k): round(float((lv == k).mean()), 4) for k in np.unique(lv)}
out["level_share"] = level_share
W = int(float(sys.argv[2]) * 600) if len(sys.argv) > 2 else 36000
win = []
for a0 in range(0, T, W):
    w = slice(a0, min(T, a0 + W))
    cw = course[w]
    win.append({"from_tick": a0, "course_bh": round(float(cw.sum() / 36000), 2), "course_share": round(float(cw.mean()), 3),
                "within_300_pct_of_course": round(float(((dp[w] < 300) & cw).sum() / max(cw.sum(), 1) * 100), 3),
                "pounds": int(sum(1 for t_, _ in pound_ticks if a0 <= t_ < a0 + W)), "stake_top_episodes": int(starts(top)[w].sum()),
                "deaths": int(sum(1 for L in deaths if a0 <= L["end"] < a0 + W))})
out["windows"] = win
vis, visit_end = [], {"death_within_10s": 0, "left": 0}
death_at = {(L["body"], L["end"]) for L in deaths}
dend = {}
for L in deaths:
    dend.setdefault(L["body"], []).append(L["end"])
for b in range(B):
    ends = np.array(sorted(dend.get(b, [])))
    for s, e in runs(dp < 300, b):
        vis.append((e - s) / 10)
        if len(ends) and ((ends >= s) & (ends <= e + 100)).any():
            visit_end["death_within_10s"] += 1
        else:
            visit_end["left"] += 1
out["visits_within_300"] = {"count": len(vis), "median_s": float(np.median(vis)) if vis else None, "p90_s": float(np.percentile(vis, 90)) if vis else None, "ended_by": visit_end}
commute, reach = [], 0
for L in lives:
    b, s, e = L["body"], max(0, L["start"]), min(T, L["end"])
    c = np.where(course[s:e, b])[0]
    if not len(c):
        continue
    f = np.where(dp[s:e, b] < 300)[0]
    if len(f):
        reach += 1
        commute.append((f[0] - c[0]) / 10)
out["lives_entering_course"] = int(sum(1 for L in lives if course[max(0, L["start"]):min(T, L["end"]), L["body"]].any()))
out["lives_reaching_300"] = reach
out["seconds_course_entry_to_300_median"] = float(np.median(commute)) if commute else None
rp, mp = __import__("pathlib").Path(R) / "learner_replay.npz", __import__("pathlib").Path(R) / "meta.json"
if rp.exists():
    off = json.load(open(mp)).get("off", 0) if mp.exists() else 0
    z = np.load(rp)
    mode, rt_ = z["mode"], int(z["t"])
    c = mode.shape[0]
    ts = np.arange(max(0, rt_ - c - off), min(T - 1, rt_ - off - 1))
    m = mode[(ts + off + 1) % c]
    inc = course[ts]
    dec = inc & (m >= 1) & (m <= 4)
    out["in_course_decisions_pct"] = {k: round(float((dec & (m == v)).sum() / max(dec.sum(), 1) * 100), 1) for k, v in (("free", 1), ("return", 2), ("practice", 3), ("random", 4))}
    near = dp[ts] < 1000
    out["practice_decisions_within_1000_pct"] = round(float((dec & near & (m == 3)).sum() / max((dec & (m == 3)).sum(), 1) * 100), 1)
    on = dec & top[ts]
    out["stake_top_decisions"] = {"rows": int(on.sum()), "practice_pct": round(float((on & (m == 3)).sum() / max(on.sum(), 1) * 100), 1)}
out["grounds_share_by_window"] = [round(float((lv[a0:a0 + W] == 16).mean()), 3) for a0 in range(0, T, W)]
ev_ = [json.loads(l) for l in open(f"{R}/events.jsonl")]
out["lost_restarts"] = sum(1 for e in ev_ if e.get("kind") == "reset" and e.get("why") == "lost")
STAR6 = (1550.0, 300.0)
rel = []
for (b, life), k in per_life.items():
    if k < 3:
        continue
    t3 = sorted(t_ for t_, bb in pound_ticks if bb == b and any(L["body"] == b and L["life"] == life and L["start"] <= t_ < L["end"] for L in lives))[2]
    L = next((L for L in lives if L["body"] == b and L["life"] == life), {"end": T, "why": "running"})
    e = min(T, L["end"])
    q = pos[t3:e, b]
    ds = np.where(course[t3:e, b], np.hypot(q[:, 0] - STAR6[0], q[:, 2] - STAR6[1]), np.inf)
    rel.append({"body": int(b), "life": int(life), "tick": int(t3), "seconds_after": round((e - t3) / 10, 1), "ended_by": L.get("why"),
                "min_to_star": round(float(ds.min()), 1), "min_to_star_5min": round(float(ds[:3000].min()), 1) if len(ds) else None,
                "s_within_600": round(float((ds < 600).sum() / 10), 1), "s_within_200": round(float((ds < 200).sum() / 10), 1)})
out["after_release"] = rel
print(json.dumps(out, indent=1))
