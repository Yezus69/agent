import argparse
import collections
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser(description="evaluation only: Bob-omb Battlefield milestones per arm and hour from a run's telemetry traces (never read by the agent)")
p.add_argument("run")
p.add_argument("--rotate", type=int, default=0, help="the last k envs are the rotated-command control arm")
p.add_argument("--blank", type=int, default=0, help="the k envs before them are the no-command arm")
p.add_argument("--task", type=int, default=0, help="the first k envs play task mode")
p.add_argument("--envs", type=int, default=24)
p.add_argument("--since", type=float, default=0.0, help="unix time; older trace files are skipped")
a = p.parse_args()
POST, BRIDGE = (260.0, 1920.0), (-921.0, 768.0, 5376.0, 5888.0)
arm = lambda e: "task" if e < a.task else "rotated" if e >= a.envs - a.rotate else "blank" if e >= a.envs - a.rotate - a.blank else "real"
by = collections.defaultdict(collections.Counter)
t0 = min((os.path.getmtime(f) for f in glob.glob(a.run + "/eval_trace/e*.npz") if os.path.getmtime(f) >= a.since), default=0)
for f in sorted(glob.glob(a.run + "/eval_trace/e*.npz")):
    if os.path.getmtime(f) < a.since:
        continue
    try:
        t = np.load(f)
        L, x, y, z, act = t["level"], t["x"], t["y"], t["z"], t["action"].astype(np.int64) & 0xFFFFFFFF
    except Exception:
        continue
    e, h = int(os.path.basename(f)[1:3]), int((os.path.getmtime(f) - t0) // 3600)
    c = by[(arm(e), h)]
    moving = np.r_[False, (np.abs(np.diff(x)) + np.abs(np.diff(z))) > 1]
    c["ticks"] += len(L)
    c["course"] += int(((L == 9) & moving).sum())
    surf = 256 + (x - BRIDGE[0]) / (BRIDGE[1] - BRIDGE[0]) * 512
    on = (L == 9) & (x >= BRIDGE[0]) & (x <= BRIDGE[1]) & (z >= BRIDGE[2]) & (z <= BRIDGE[3]) & (y >= surf - 30)
    st, en = np.flatnonzero(on & ~np.r_[False, on[:-1]]), np.flatnonzero(on & ~np.r_[on[1:], False])
    for s, k in zip(st, en):
        if s == 0 or k + 1 >= len(L) or x[s - 1] >= BRIDGE[0]:
            continue
        c["entries"] += 1
        after = slice(k + 1, min(k + 61, len(L)))
        if x[k + 1] > BRIDGE[1] and y[k + 1] >= 700:
            c["crossed"] += 1
        elif (y[after] < 200).any():
            c["fell"] += 1
    d = np.hypot(x - POST[0], z - POST[1])
    c["near_post"] += int(((L == 9) & (d < 300) & moving).sum())
    c["on_post"] += int(((L == 9) & (d < 60) & (np.abs(y - 973) < 5)).sum())
    c["post_hit"] += int(((L == 9) & (d < 60) & (y > 800) & (act == 0x0080023C) & np.r_[True, act[:-1] != 0x0080023C]).sum())
    c["stars"] = max(c["stars"], int(t["stars"].max()))
size = {"task": a.task, "rotated": a.rotate, "blank": a.blank, "real": a.envs - a.task - a.rotate - a.blank}
rows = [{"arm": k[0], "hour": k[1], "envs": size[k[0]]} | dict(v) for k, v in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0]))]
for r in rows:
    r |= {"course_share": round(r["course"] / max(r["ticks"], 1), 3), "cross_per_entry": round(r.get("crossed", 0) / max(r.get("entries", 0), 1), 3),
          "near_post_share": round(r.get("near_post", 0) / max(r["ticks"], 1), 4)}
    print(json.dumps(r))
