import json, sys, numpy as np
from pathlib import Path
P = np.array([260., 1920.]); GP = 0x008008A9; GPL = 0x0080023C
for run in sys.argv[1:]:
    ev = [json.loads(l) for l in open(f"{run}/skill.jsonl")]
    last = {}
    rows = []
    for e in ev:
        k = (e["env"], e["ep"])
        if e["event"] in ("reapproach", "approach", "knocked", "again"):
            last[k] = (e["event"], e["tick"])
        if e["event"] != "mount": continue
        f = Path(f"{run}/eval_trace/e{e['env']:02d}_{e['ep']:05d}.npz")
        if not f.exists(): continue
        t = np.load(f); i = e["tick"] - (1 if e["ep"] == 0 else 0)
        if i + 20 >= len(t["x"]) or i < 3: continue
        a = t["action"]; d0 = float(np.hypot(t["x"][i] - P[0], t["z"][i] - P[1]))
        gp = next((j for j in range(i + 1, i + 8) if a[j] == GP), None)
        hit = gp is not None and any(a[j] == GPL and a[j - 1] != GPL and np.hypot(t["x"][j] - P[0], t["z"][j] - P[1]) < 90 and t["y"][j] - 768 > 30 for j in range(gp, gp + 12))
        sp = float(np.hypot(t["x"][i] - t["x"][i - 1], t["z"][i] - t["z"][i - 1]))
        src = last.get(k, ("?", 0)); rows.append((src[0], e["tick"] - src[1], d0, sp, hit, e["speed"], e["dist"]))
    for s in ("reapproach", "approach", "knocked", "again"):
        R = [r for r in rows if r[0] == s]
        if R: print(run, s, "n", len(R), "hit", round(np.mean([r[4] for r in R]), 2), "true d med", round(np.median([r[2] for r in R])), "true sp med", round(np.median([r[3] for r in R])), "est d med", round(np.median([r[6] for r in R])), "ticks since", round(np.median([r[1] for r in R])))
