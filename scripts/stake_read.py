import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aim_fit import members, mm

run = Path(sys.argv[1])
AIR, GPL = 0x800, 0x0080023C
fs = sorted(glob.glob(str(run / "telem/t*.npz")))
lv = np.concatenate([np.load(f)["level"] for f in fs])
pos = np.concatenate([np.load(f)["pos"] for f in fs])
act = np.concatenate([np.load(f)["action"] for f in fs]).astype(np.int64)
T = len(lv)
course = lv == 9
dp = np.hypot(pos[..., 0] - 260, pos[..., 2] - 1920)
y = pos[..., 1]
air = (act & AIR) > 0
start = np.zeros_like(air)
start[1:] = air[1:] & ~air[:-1]
top = course & (dp < 60) & (y > 950)
bh = course.sum() / 36000
res = {"ticks": int(T), "course_body_h": round(float(bh), 2), "all_body_h": round(float(lv.size / 36000), 2)}
mode = None
rp = run / "learner_replay.npz"
if rp.exists():
    info = members(str(rp))
    t_end = int(mm(str(rp), "t", info))
    md = mm(str(rp), "mode", info)
    meta = json.load(open(run / "meta.json"))
    off = meta["off"]
    c = md.shape[0]
    rows = np.arange(T) + off
    ok = (rows >= t_end - c) & (rows < t_end)
    mode = np.zeros_like(lv, dtype=np.uint8)
    mode[ok] = np.asarray(md[rows[ok] % c])
if mode is not None:
    pr = mode == 2
    res["practice_share"] = round(float(pr.mean()), 4)
    res["practice_in_course"] = round(float((pr & course).sum() / max(1, pr.sum())), 3)
    for r in (150, 300, 1000):
        res[f"practice_share_within{r}"] = round(float((pr & course & (dp < r)).sum() / max(1, pr.sum())), 4)
        near = course & (dp < r)
        res[f"practice_when_within{r}"] = round(float((pr & near).sum() / max(1, near.sum())), 3)
for r in (100, 150, 300):
    near = course & (dp < r) & (y < 900)
    js = start & near
    hit = sum(1 for t, b in zip(*np.nonzero(js)) if top[t:t + 25, b].any())
    res[f"r{r}"] = {"s_per_bh": round(float(near.sum() / 10 / max(bh, 1e-9)), 2), "jumps": int(js.sum()), "jumps_per_bh": round(float(js.sum() / max(bh, 1e-9)), 3), "to_top": hit}
ep = {(int(b), int(t) // 50) for t, b in zip(*np.nonzero(top))}
res["top_ticks"], res["top_episodes"] = int(top.sum()), len(ep)
gpl = np.zeros_like(air)
gpl[1:] = (act[1:] == GPL) & (act[:-1] != GPL)
res["pound_land_course"] = int((gpl & course).sum())
res["pound_land_within300"] = int((gpl & course & (dp < 300)).sum())
res["pounds_on_post"] = int((gpl & course & (dp < 70) & (y > 850)).sum())
res["pounds_on_post_where"] = [[int(t), int(b), round(float(dp[t, b])), round(float(y[t, b]))] for t, b in zip(*np.nonzero(gpl & course & (dp < 70) & (y > 850)))][:20]
if mode is not None:
    res["top_in_practice"] = int((top & (mode == 2)).sum())
lives = [json.loads(l) for l in open(run / "lives.jsonl")] if (run / "lives.jsonl").exists() else []
per_life = {}
for t, b in zip(*np.nonzero(gpl & course & (dp < 70) & (y > 850))):
    key = next(((int(b), l["start"]) for l in lives if l["body"] == b and l["start"] <= t < l["end"]), (int(b), -1 - int(t)))
    per_life[key] = per_life.get(key, 0) + 1
res["pounds_per_life_max"] = max(per_life.values()) if per_life else 0
res["lives_with_2_pounds"] = sum(v >= 2 for v in per_life.values())
res["lives_with_3_pounds"] = sum(v >= 3 for v in per_life.values())
res["lives_ended"] = len(lives)
res["deaths"] = sum(1 for l in lives if l["why"] == "death")
first_course = 0
for b in range(lv.shape[1]):
    c_ = course[:, b]
    first_course += int(np.sum(c_[1:] & ~c_[:-1]))
res["course_entries"] = first_course
res["deaths_per_bh"] = round(res["deaths"] / max(1e-9, lv.size / 36000), 2)
tp = run / "targets.pt"
if tp.exists():
    items = torch.load(tp, map_location="cpu", weights_only=False)["items"]
    tl = []
    for j, it in enumerate(items):
        m = it["meta"]
        t, b = m.get("tick"), m.get("body")
        where = None
        if t is not None and 0 <= t < T:
            where = [int(lv[t, b]), round(float(dp[t, b]))]
        tl.append({"id": j, "place": m.get("place"), "practise": m.get("practise"), "buttons": m.get("buttons"), "rating": m.get("rating"), "eval_level_dpost": where})
    res["targets"] = tl
print(json.dumps(res, indent=1))
