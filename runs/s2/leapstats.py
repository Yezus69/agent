import json, sys, numpy as np
from pathlib import Path
P = np.array([260., 1920.]); GPL = 0x0080023C
rows = []
for run in sys.argv[1:]:
    for l in open(f"{run}/skill.jsonl"):
        e = json.loads(l)
        if e["event"] != "mount": continue
        f = Path(f"{run}/eval_trace/e{e['env']:02d}_{e['ep']:05d}.npz")
        if not f.exists(): continue
        t = np.load(f); k = e["tick"] - (1 if e["ep"] == 0 else 0)
        if k + 15 >= len(t["x"]) or k < 5: continue
        d = np.hypot(t["x"] - P[0], t["z"] - P[1]); y = t["y"] - 768; a = t["action"]
        if d[k] > 400 or y[k] < -50: continue
        hit = any(a[j] == GPL and a[j - 1] != GPL and d[j] < 90 and y[j] > 30 for j in range(k + 1, k + 15))
        sp = float(np.hypot(t["x"][k] - t["x"][k - 1], t["z"][k] - t["z"][k - 1]))
        rows.append((e["dist"], e.get("speed", -1), float(d[k]), sp, hit, float(y[k])))
R = np.array(rows, dtype=float); print("near mounts", len(R), "hits", int(R[:, 4].sum()))
for lo, hi in ((0, 60), (60, 100), (100, 140), (140, 180), (180, 250), (250, 400)):
    m = (R[:, 2] >= lo) & (R[:, 2] < hi); print(f"true d {lo}-{hi}: n {m.sum()} hit {R[m, 4].mean() if m.any() else 0:.2f}")
for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 200)):
    m = (R[:, 3] >= lo) & (R[:, 3] < hi); print(f"true speed/tick {lo}-{hi}: n {m.sum()} hit {R[m, 4].mean() if m.any() else 0:.2f} true d med {np.median(R[m, 2]) if m.any() else 0:.0f}")
