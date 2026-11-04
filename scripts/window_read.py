import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import POST
from landings import telemetry

GP, GP_LAND, AIR, SWIM = 0x008008A9, 0x0080023C, 0x800, 0x2000
R = Path(sys.argv[1])
D = telemetry(str(R))
lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
T, B = lv.shape
course = lv == 9
dp = np.where(course, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
y = pos[..., 1]
swim = (act & SWIM) > 0
top = (dp < 60) & (y > 950)
out = {"ticks": int(T), "bodies": int(B), "course_share": round(float(course.mean()), 3), "swim_share": round(float(swim.mean()), 3)}
lives = [json.loads(x) for x in open(R / "lives.jsonl")]
grounds = reach = drown = 0
for L in lives:
    b, s, e = L["body"], max(0, L["start"]), min(T, L["end"])
    if e - s < 30 or lv[min(T - 1, s + 20), b] != 16:
        continue
    grounds += 1
    if course[s:e, b].any():
        reach += 1
    elif L["why"] == "death" and swim[max(s, e - 150):e, b].any():
        drown += 1
out["grounds_lives"], out["grounds_reach_course"], out["grounds_drowned"] = grounds, round(reach / max(grounds, 1), 3), round(drown / max(grounds, 1), 3)
starts = lambda m: m & ~np.r_[np.zeros((1, B), bool), m[:-1]]
land = starts(act == GP_LAND)
on_post = land & (dp < 60) & (y > 800)
out["pounds_on_post"] = int(on_post.sum())
per_life = {}
for L in lives:
    b, s, e = L["body"], max(0, L["start"]), min(T, L["end"])
    k = int(on_post[s:e, b].sum())
    if k:
        per_life[(b, L["life"])] = k
out["lives_with_2_pounds"] = sum(v >= 2 for v in per_life.values())
out["lives_with_3_pounds"] = sum(v >= 3 for v in per_life.values())
out["stake_top_s"] = round(float(top.sum() / 10), 1)
out["stake_top_episodes"] = int(starts(top).sum())
jp = R / "judge.jsonl"
tours = [json.loads(x) for x in open(jp) if '"kind": "goal"' in x] if jp.exists() else []
at_ = lambda q: [float(dp[t, b]) for b, t in q if 0 <= t < T and np.isfinite(dp[t, b])]
won = at_([(g["cands"][k - 1][0], g["cands"][k - 1][1]) for g in tours for k in g["best"]])
cand = at_([(c[0], c[1]) for g in tours for c in g["cands"]])
out["terra_picks"] = {"tournaments": len(tours), "picked": len(won), "picked_median_u": round(float(np.median(won)), 0) if won else None,
                      "picked_within_300": round(float(np.mean(np.array(won) < 300)), 3) if won else None, "candidates_median_u": round(float(np.median(cand)), 0) if cand else None,
                      "candidates_within_300": round(float(np.mean(np.array(cand) < 300)), 3) if cand else None}
rp = R / "learner_replay.npz"
if rp.exists():
    z = np.load(rp)
    off = json.load(open(R / "meta.json")).get("off", 0) if (R / "meta.json").exists() else 0
    mode, a, h, rt_ = z["mode"], z["a"], z["h"], int(z["t"])
    c = mode.shape[0]
    ts = np.arange(max(0, rt_ - c - off), min(T - 1, rt_ - off - 1))
    m, nxt = mode[(ts + off + 1) % c], (ts + off + 1) % c
    fresh = ~h[nxt]
    prac = course[ts] & (m == 3) & fresh
    out["practice_decisions_in_course"] = int(prac.sum())
    out["practice_within_300_pct"] = round(float((prac & (dp[ts] < 300)).sum() / max(prac.sum(), 1) * 100), 2)
    out["practice_within_150_pct"] = round(float((prac & (dp[ts] < 150)).sum() / max(prac.sum(), 1) * 100), 2)
    on_top = top[ts] & fresh & (m >= 1)
    stick = a[nxt][..., 0]
    zed = (a[nxt][..., 3] > 0)
    out["top_decisions"] = int(on_top.sum())
    out["top_still_decisions"] = int((on_top & (stick == 12)).sum())
    above_air = (dp[ts] < 60) & (y[ts] > 950) & ((act[ts] & AIR) > 0)
    out["z_in_air_above_top"] = int((above_air & zed).sum())
print(json.dumps(out, indent=1))
