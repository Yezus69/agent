import json, sys, numpy as np
from pathlib import Path
P = np.array([260., 1920.]); GP = 0x008008A9; GPL = 0x0080023C
R = []
for run in sys.argv[1:]:
    for l in open(f"{run}/skill.jsonl"):
        e = json.loads(l)
        if e["event"] != "mount": continue
        f = Path(f"{run}/eval_trace/e{e['env']:02d}_{e['ep']:05d}.npz")
        if not f.exists(): continue
        t = np.load(f); k = e["tick"] - (1 if e["ep"] == 0 else 0)
        if k + 15 >= len(t["x"]) or k < 3: continue
        d0 = np.hypot(t["x"][k] - P[0], t["z"][k] - P[1])
        if d0 > 400 or abs(t["y"][k] - 768) > 40: continue
        a = t["action"]
        gp = next((j for j in range(k + 1, k + 8) if a[j] == GP), None)
        if gp is None: continue
        hdg = np.array([t["x"][k + 1] - t["x"][k - 1], t["z"][k + 1] - t["z"][k - 1]]); hdg /= np.linalg.norm(hdg) + 1e-9
        rel = np.array([t["x"][gp] - P[0], t["z"][gp] - P[1]])
        along, lat = float(rel @ hdg), float(rel[0] * hdg[1] - rel[1] * hdg[0])
        hit = any(a[j] == GPL and a[j - 1] != GPL and np.hypot(t["x"][j] - P[0], t["z"][j] - P[1]) < 90 and t["y"][j] - 768 > 30 for j in range(gp, gp + 12))
        sp = float(np.hypot(t["x"][k] - t["x"][k - 1], t["z"][k] - t["z"][k - 1]))
        R.append((along, lat, hit, d0, sp, float(t["y"][gp] - 768)))
R = np.array(R); print("leaps with GP", len(R), "hits", int(R[:, 2].sum()))
print("along (+ = past the post) pct", np.percentile(R[:, 0], [10, 25, 50, 75, 90]).round(0))
print("lateral |.| pct", np.percentile(np.abs(R[:, 1]), [25, 50, 75, 90]).round(0))
print("GP height pct", np.percentile(R[:, 5], [10, 50, 90]).round(0))
m = np.abs(R[:, 1]) < 45; print("lateral<45:", m.sum(), "of which along within +-45:", (m & (np.abs(R[:, 0]) < 45)).sum(), "hits", int(R[m, 2].sum()))
