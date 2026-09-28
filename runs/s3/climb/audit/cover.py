import glob
import json
import numpy as np
eps = [e.replace("\\", "/") for e in sorted(glob.glob("runs/d1/e4/off/episodes/e0[0-7]_*.npz"))]
plat = set()
for e in eps:
    t = np.load(e.replace("/episodes/", "/eval_trace/"))
    if ((t["level"] == 9) & (t["y"] >= 700) & (t["x"] > -1800) & (t["x"] < 2200) & (t["z"] > 200) & (t["z"] < 4300)).any():
        plat.add(e.replace("\\", "/"))
out = {"film_episodes": len(eps), "reach_plateau": len(plat)}
for tag in ("bridge", "bridge_v3"):
    R = [r for r in json.load(open(f"runs/s3/climb/audit/fires_all_{tag}.json")) if r["run"] >= 2 and r["level"] == 9]
    pe = {r["ep"] for r in R if r["mario"][1] >= 650}
    ae = {r["ep"] for r in R if r["mario"][1] < 650}
    out[tag] = {"episodes_with_held_fire_mario_plateau_height": len(pe), "of_plateau_episodes": len(pe & plat), "episodes_with_held_fire_below": len(ae)}
print(json.dumps(out))
json.dump(out, open("runs/s3/climb/audit/cover.json", "w"), indent=1)
