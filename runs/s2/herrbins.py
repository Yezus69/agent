import json, sys, numpy as np
from pathlib import Path
P = np.array([260., 1920.]); GP = 0x008008A9; GPL = 0x0080023C
R = []
for run in sys.argv[1:]:
    for l in open(f"{run}/skill.jsonl"):
        e = json.loads(l)
        if e["event"] != "mount" or e.get("herr") is None: continue
        f = Path(f"{run}/eval_trace/e{e['env']:02d}_{e['ep']:05d}.npz")
        if not f.exists(): continue
        t = np.load(f); k = e["tick"] - (1 if e["ep"] == 0 else 0)
        if k + 20 >= len(t["x"]) or k < 3: continue
        a = t["action"]
        gp = next((j for j in range(k + 1, k + 9) if a[j] == GP), None)
        hit = gp is not None and any(a[j] == GPL and a[j - 1] != GPL and np.hypot(t["x"][j] - P[0], t["z"][j] - P[1]) < 90 and t["y"][j] - 768 > 30 for j in range(gp, gp + 14))
        v = np.array([t["x"][k] - t["x"][k - 1], t["z"][k] - t["z"][k - 1]]); to = P - np.array([t["x"][k], t["z"][k]])
        true = float(np.degrees(np.arctan2(v[0] * to[1] - v[1] * to[0], v @ to))) if np.linalg.norm(v) > 3 else np.nan
        R.append((e["herr"], true, hit, e["dist"], e["speed"]))
R = np.array(R, float); h = R[:, 2] > 0
print("mounts with herr", len(R), "hit", h.mean().round(3))
ok = np.isfinite(R[:, 1]); print("corr(herr, true heading err)", np.corrcoef(R[ok, 0], R[ok, 1])[0, 1].round(2))
for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 90), (90, 181)):
    m = (np.abs(R[:, 0]) >= lo) & (np.abs(R[:, 0]) < hi)
    if m.sum(): print(f"|herr| [{lo},{hi}): n={m.sum():4d} hit={h[m].mean():.2f}  median est dist {np.median(R[m,3]):.0f} speed {np.median(R[m,4]):.0f}")
for lo, hi in ((0, 60), (60, 90), (90, 121)):
    for hl, hh in ((0, 10), (10, 181)):
        m = (R[:, 4] >= lo) & (R[:, 4] < hi) & (np.abs(R[:, 0]) >= hl) & (np.abs(R[:, 0]) < hh)
        if m.sum(): print(f"speed [{lo},{hi}) |herr| [{hl},{hh}): n={m.sum()} hit={h[m].mean():.2f}")
