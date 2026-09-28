import glob
import json
import sys

import numpy as np

POST, GPL = np.array([260.0, 768.0, 1920.0]), 0x0080023C
run = sys.argv[1]
rows = [json.loads(l) for l in open(f"{run}/plan.jsonl")]
out = []
for r in rows:
    if "du" not in r:
        continue
    f = f"{run}/eval_trace/e{r['env']:02d}_{r.get('ep', 0):05d}.npz"
    try:
        t = np.load(f)
    except FileNotFoundError:
        continue
    k = min(r["tick"], len(t["x"]) - 1)
    d = np.hypot(t["x"] - POST[0], t["z"] - POST[2])
    y = t["y"] - POST[1]
    a = t["action"]
    land = [j for j in np.flatnonzero(np.diff((a == GPL).astype(int)) == 1) + 1 if k - 25 <= j <= k + 5]
    row = {"env": r["env"], "ep": r.get("ep", 0), "tick": r["tick"], "du": r["du"], "dv": r["dv"], "r": r["r"], "far": r["far"], "luna": r["answer"],
           "d_trigger": round(float(d[max(k - 22, 0)]), 0), "speed": round(float(t["fvel"][max(k - 22, 0)]), 1),
           "d_land": round(float(d[land[0]]), 0) if land else None, "on_post": bool(land and d[land[0]] < 90 and y[land[0]] > 100)}
    out.append(row)
json.dump(out, open(f"{run}/attempts.json", "w"), indent=0)
n = len(out)
landed = [o for o in out if o["d_land"] is not None]
print(json.dumps({"attempts": n, "with_pound_landing": len(landed), "on_post": sum(o["on_post"] for o in out), "luna_true": sum(1 for o in out if o["luna"] and any(o["luna"])),
                  "d_trigger_med": float(np.median([o["d_trigger"] for o in out])) if out else None, "d_land_med": float(np.median([o["d_land"] for o in landed])) if landed else None}))
for lo, hi in ((0, 10), (10, 20), (20, 35), (35, 60), (60, 200)):
    b = [o for o in out if lo <= o["dv"] < hi]
    bl = [o for o in b if o["d_land"] is not None]
    if b:
        print(json.dumps({"dv_px": [lo, hi], "n": len(b), "d_trigger_med": float(np.median([o["d_trigger"] for o in b])), "d_land_med": float(np.median([o["d_land"] for o in bl])) if bl else None,
                          "on_post": sum(o["on_post"] for o in b), "luna_true": sum(1 for o in b if o["luna"] and any(o["luna"]))}))
