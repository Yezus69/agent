import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import POST
from landings import telemetry

GP_LAND = 0x0080023C
R = Path(sys.argv[1])
D = telemetry(R)
lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
T, B = lv.shape
course = lv == 9
dp = np.where(course, np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1]), np.inf)
land = (act == GP_LAND) & np.r_[np.zeros((1, B), bool), act[:-1] != GP_LAND] & (dp < 60) & (pos[..., 1] > 800)
pounds = [(int(t), int(b)) for t, b in zip(*np.nonzero(land))]
lives = [json.loads(x) for x in open(R / "lives.jsonl") if x.strip()]
rows = [json.loads(x) for x in open(R / "judge.jsonl") if x.strip()]
cks = [r for r in rows if r.get("kind") == "check"]
tp = fp = fn = tn = 0
hits, misses, falses, near = [], [], [], []
covered = set()
for c in cks:
    b, tk = c["body"], c["ticks"]
    lo, hi = tk[c.get("ctx", 0)], min(T - 1, tk[-1] + 2)
    if hi < lo or lo >= T:
        continue
    truth = [t for t, bb in pounds if bb == b and lo <= t <= hi]
    covered.update((t, b) for t in truth)
    near.append(float(np.min(dp[lo:hi + 1, b])))
    done = bool(c.get("ladder", c.get("done")))
    what = (c.get("answer") or {}).get("what", "")
    if truth and done:
        tp += 1
        hits.append((b, truth[0], what))
    elif truth:
        fn += 1
        misses.append((b, truth[0], what))
    elif done:
        fp += 1
        falses.append((b, lo, round(near[-1]), what))
    else:
        tn += 1
near = np.array(near) if near else np.zeros(1)
out = {"checks": len(cks), "answered": sum(1 for c in cks if c.get("answer")), "ladder_done": sum(1 for c in cks if c.get("ladder", c.get("done"))),
       "other_done": sum(1 for c in cks if c.get("done") and not c.get("ladder", c.get("done"))), "paid": round(sum(c.get("paid", 0.0) for c in cks), 2),
       "reverted": sum(c.get("reverted", 0) for c in cks), "ev_anchored": sum(1 for c in cks if c.get("anchor") == 1),
       "pounds_on_post": len(pounds), "pounds_in_checked_clips": len(covered), "true_pos": tp, "false_pos": fp, "false_neg": fn, "true_neg": tn,
       "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / (tp + fn), 3) if tp + fn else None,
       "clip_closest_to_post_u": {q: round(float(np.percentile(near[np.isfinite(near)], q)), 0) if np.isfinite(near).any() else None for q in (10, 50, 90)},
       "clips_within_300_share": round(float((near < 300).mean()), 3), "hits": hits[:8], "misses": misses[:8], "false_examples": falses[:8]}
out["pounds"] = pounds
out["pound_clips_checked_by_tick"] = {f"{t}/{b}": [c["key"] for c in cks if c["body"] == b and c["ticks"][c.get("ctx", 0)] - 30 <= t <= c["ticks"][-1] + 30] for t, b in pounds}
print(json.dumps(out, indent=1))
